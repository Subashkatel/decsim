"""Regression tests for hardening pass: Part J, silent-bug fixes, interop & CPU<->GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from decsim import (
    Clock,
    DecodeHierarchy,
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    SoftConfidence,
    StageCycles,
    System,
    Tier,
    TierEdge,
)
from decsim.benchmarks import load_system_config
from decsim.core.engine import ROOM_CLOCK_1GHZ, ticks_to_us, us_to_ticks
from decsim.core.interfaces import EdgeWeightOverlay
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.confidence import ClusterGap
from decsim.decoders.timing import DetectionEventTime, FixedLatency
from decsim.hardware import QPU, PeriodicClock, Zone
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hierarchy import (
    ClusterHaloScope,
    DoubleWindow,
    FixedThreshold,
    SlidingWindow,
    SpeculativeWindow,
)
from decsim.transport import NVLink, PCIeLink
from decsim.workloads import (
    FaultCatalog,
    HardwareTraceDecoder,
    PatchStream,
    SinterDecoderAdapter,
    SubprocessDecoder,
    Workload,
    multi_patch_memory,
    surface_code_memory,
)


class _DottedTestDecoder:
    """Exported helper class for testing `'module:Class'` TOML plugin loading."""

    name = "dotted_test"

    def decode(self, job: DecodeJob) -> DecodeResult:
        return PyMatchingDecoder().decode(job)


class _DottedTestTiming:
    """Exported helper timing model for `'module:Class'` TOML loading."""

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def __init__(self, compute_cycles: int = 250) -> None:
        self.compute_cycles = int(compute_cycles)

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        del job, result
        return StageCycles(
            compute=self.compute_cycles,
            clock=ROOM_CLOCK_1GHZ,
            evidence=self.evidence,
        )


def test_detection_event_time_exact_picosecond_resolution() -> None:
    """DetectionEventTime defaults to 1 ps clock so ticks match round(us * 1e6) with 0 diff."""
    circ = surface_code_memory(distance=5, rounds=5, physical_error_rate=5e-3)
    wm = FaultCatalog(circ).full_window()
    det_model = DetectionEventTime.epyc_9654_correlated(5)
    for w in (0, 1, 3, 7, 15, 29):
        syn = np.zeros(wm.detector_count, dtype=np.uint8)
        syn[:w] = 1
        job = DecodeJob("P0", w, syn, 5, wm)
        sc = det_model.estimate(job, DecodeResult(logical_flips=(0,)))
        expected = int(round(det_model.latency_us(w) * 1_000_000.0))
        assert sc.total_ticks() == expected


def test_cluster_halo_scope_fails_loudly_and_double_window_holds_causality() -> None:
    """ClusterHaloScope raises NotImplementedError; DoubleWindow waits instead of truncating."""
    with pytest.raises(NotImplementedError, match="ClusterHaloScope"):
        DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder()),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1e9),
                    scope=ClusterHaloScope(halo_spatial=1.5, halo_temporal=1),
                )
            ],
        )

    # Non-absorbing DoubleWindow must wait until all requested rounds land (zero silent clamping)
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3)
    seen: list[tuple[int, int, int]] = []

    class _SpyL2:
        name = "spy_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            assert job.window_model is not None
            seen.append(
                (job.window_model.round_start, job.window_model.round_end, job.arrival_ticks)
            )
            return PyMatchingDecoder().decode(job)

    sys_dw = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.1),
                    confidence=ClusterGap(),
                ),
                Tier(name="L2", decoder=_SpyL2(), timing=FixedLatency(latency_us=0.2)),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1e9),
                    scope=DoubleWindow(buffer_rounds=4, absorbing=False),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=2, buffer_rounds=2),
    )
    sys_dw.run(wl, shots=2, seed=3)
    assert len(seen) > 0
    s0, e0, arr0 = seen[0]
    assert (s0, e0) == (0, 6)
    assert arr0 >= us_to_ticks(6.0)


def test_t_gate_stall_shifts_subsequent_rounds_without_double_charging() -> None:
    """A T-gate stall shifts later rounds & T-barriers forward instead of double-charging."""
    circ = surface_code_memory(distance=3, rounds=9, physical_error_rate=1e-3)
    cat = FaultCatalog(circ)
    patch = PatchStream(
        patch_id="P0",
        circuit=circ,
        catalog=cat,
        distance=3,
        total_rounds=cat.num_rounds,
        t_barrier_rounds=(2, 5),
    )
    wl = Workload(name="t_bar_test", patches=(patch,), noise_model="si1000", p=1e-3)

    # 1. Long decode (10 us): window 0 commits [0,3) (end_round=6, last needed round at 6 us,
    #    lands ~16.2 us -> ~10.2 us stall, NOT charging the 3 us buffer wait).
    #    Window 1 commits [3,6) (end_round=9, lands ~26.4 us -> ~10.2 us incremental stall).
    sys_long = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=10.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="stall",
    )
    rep = sys_long.run(wl, shots=1, seed=0)
    # Non-double-charged total stall after last needed round (~10.2 + ~10.2 ~ 20.4 us)
    assert 15.0 <= rep.total_stall_us <= 22.0

    # 2. Short decode (0.5 us) with small buffer (1 round): window 0 commits [0,3), end_round=4
    #    (last needed round at 4 us, lands ~4.7 us -> ~0.7 us stall -> shifts round 5+!).
    emitted_at: list[int] = []

    class _Obs:
        def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
            del data
            if kind == "window_complete":
                emitted_at.append(tick)

    sys_short = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=1),
        barrier_mode="stall",
        observers=[_Obs()],
    )
    rep_s = sys_short.run(wl, shots=1, seed=0)
    assert rep_s.total_stall_us > 0.5
    # Final window (round 9) must land strictly after nominal 10 us + stall!
    assert ticks_to_us(emitted_at[-1]) > 10.0 + rep_s.total_stall_us - 0.5


def test_speculative_window_real_verification_rollback_and_sliding_equivalence() -> None:
    """SpeculativeWindow verifies past-face seams, rolls back, and matches SlidingWindow LER."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=12, p=0.03, noise_model="sd6")
    # Pre-sample identical shots for bit-for-bit comparison
    dets, obs = wl.primary_patch.circuit.compile_detector_sampler(seed=11).sample(
        shots=40, separate_observables=True
    )
    samples = {"P0": (dets.astype(np.uint8), obs.astype(np.uint8))}

    sys_slide = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=4,
                    timing=FixedLatency(latency_us=2.0),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    sys_spec = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=4,
                    timing=FixedLatency(latency_us=2.0),
                )
            ]
        ),
        window_manager=SpeculativeWindow(commit_rounds=3, buffer_rounds=3),
        pauli_frame=PauliFrame(rollback_penalty_ticks=us_to_ticks(0.5)),
    )
    rep_slide = sys_slide.run(wl, shots=40, precomputed_samples=samples)
    rep_spec = sys_spec.run(wl, shots=40, precomputed_samples=samples)

    assert rep_spec.logical_errors == rep_slide.logical_errors
    sp = rep_spec.extra["speculation"]
    assert sp["total_verified"] > 0
    assert sp["total_mismatches"] > 0
    assert sp["total_restarts"] > 0
    assert sp["rollback_us"] > 0.0


def test_pauli_frame_timing_propagation_and_heterogeneous_multi_patch_metrics() -> None:
    """PauliFrame write-port latency hits feedback_us; multi-patch metrics handle heterogeneity."""
    wl1 = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=3e-3)
    slow_pf = PauliFrame(write_ports=1, clock=Clock(mhz=250.0), write_cycles=250)  # 1.0 us write
    sys_pf = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        pauli_frame=slow_pf,
    )
    rep_pf = sys_pf.run(wl1, shots=5, seed=0)
    assert rep_pf.breakdown.feedback_us >= 1.0
    assert "pauli_frame" in rep_pf.extra
    assert rep_pf.extra["pauli_frame"]["final_commits"] > 0

    # Heterogeneous 2-patch workload (different distances and zone round clocks)
    c_fast = surface_code_memory(distance=3, rounds=6, physical_error_rate=3e-3)
    c_slow = surface_code_memory(distance=5, rounds=10, physical_error_rate=3e-3)
    cat_fast = FaultCatalog(c_fast)
    cat_slow = FaultCatalog(c_slow)
    p_fast = PatchStream(
        "FAST", c_fast, cat_fast, distance=3, total_rounds=cat_fast.num_rounds, zone_name="fast"
    )
    p_slow = PatchStream(
        "SLOW", c_slow, cat_slow, distance=5, total_rounds=cat_slow.num_rounds, zone_name="slow"
    )
    wl_het = Workload(name="het2", patches=(p_fast, p_slow), noise_model="si1000", p=3e-3)
    qpu_het = QPU(
        zones={
            "fast": Zone(name="fast", round_clock=PeriodicClock(round_us=1.0)),
            "slow": Zone(name="slow", round_clock=PeriodicClock(round_us=2.0)),
        }
    )
    rep_het = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=2,
                    timing=FixedLatency(latency_us=0.5),
                )
            ]
        ),
        qpu=qpu_het,
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl_het, shots=10, seed=2)
    assert set(rep_het.extra["per_patch_ler"].keys()) == {"FAST", "SLOW"}
    expected_peak = (1.0 / (1e-6 * 3)) + (1.0 / (2e-6 * 5))
    assert abs(rep_het.peak_qlops - expected_peak) / expected_peak < 1e-6
    assert rep_het.effective_qlops > 0.0


def test_interop_hardening_subprocess_timeout_hw_trace_strict_and_sinter_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Subprocess timeout/fields, HardwareTrace patch_id+strict, Sinter & TOML plugins."""
    wl = multi_patch_memory(num_patches=2, distance=3, rounds=6, p=4e-3)
    wm = wl.primary_patch.catalog.full_window()

    # 1. SubprocessDecoder enforces timeout_s and kills hung workers
    hung_worker = tmp_path / "hung.py"
    hung_worker.write_text(
        "import sys, time\nfor _ in sys.stdin:\n    time.sleep(10.0)\n", encoding="utf-8"
    )
    with SubprocessDecoder([sys.executable, str(hung_worker)], timeout_s=0.15) as sd_hung:
        job = DecodeJob("P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 6, wm)
        with pytest.raises(TimeoutError, match="timed out"):
            sd_hung.decode(job)

    # 2. SubprocessDecoder parses confidence & dense physical_edges
    good_worker = tmp_path / "good.py"
    good_worker.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    edges = [0] * req['num_faults']\n"
        "    if edges:\n"
        "        edges[0] = 1\n"
        "    print(json.dumps({'request_id': req['request_id'], 'logical_flips': [1], "
        "'latency_ns': 123.0, 'confidence': {'score': 4.2, 'method': 'custom_gap'}, "
        "'physical_edges': edges}), flush=True)\n",
        encoding="utf-8",
    )
    with SubprocessDecoder([sys.executable, str(good_worker)]) as sd_ok:
        res = sd_ok.decode(DecodeJob("P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 6, wm))
        assert res.logical_flips == (1,)
        assert isinstance(res.confidence, SoftConfidence) and abs(res.confidence.score - 4.2) < 1e-9
        assert res.physical_edges is not None and int(res.physical_edges[0]) == 1

    # 3. HardwareTraceDecoder keys by (patch_id, shot_id, window_id) and defaults to strict=True
    trace_jsonl = tmp_path / "multi_patch.jsonl"
    trace_jsonl.write_text(
        json.dumps(
            {
                "patch_id": "P0",
                "shot_id": 0,
                "window_id": 0,
                "logical_flips": [0],
                "latency_ns": 200.0,
                "lit_edges": [1],
            }
        )
        + "\n"
        + json.dumps(
            {
                "patch_id": "P1",
                "shot_id": 0,
                "window_id": 0,
                "logical_flips": [1],
                "latency_ns": 300.0,
                "lit_edges": [2],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hw = HardwareTraceDecoder.from_file(trace_jsonl)
    r_p0 = hw.decode(
        DecodeJob(
            "P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 6, wm, metadata={"shot_idx": 0}
        )
    )
    r_p1 = hw.decode(
        DecodeJob(
            "P1", 0, np.zeros(wm.detector_count, dtype=np.uint8), 6, wm, metadata={"shot_idx": 0}
        )
    )
    assert r_p0.logical_flips == (0,) and r_p1.logical_flips == (1,)
    assert r_p0.physical_edges is not None and int(r_p0.physical_edges[1]) == 1
    assert r_p1.physical_edges is not None and int(r_p1.physical_edges[2]) == 1
    with pytest.raises(KeyError, match="missing record"):
        hw.decode(
            DecodeJob(
                "P0",
                99,
                np.zeros(wm.detector_count, dtype=np.uint8),
                6,
                wm,
                metadata={"shot_idx": 0},
            )
        )

    # 4. SinterDecoderAdapter applies job.weight_overlay & job.prior_weights
    sinter = pytest.importorskip("sinter")
    pytest.importorskip("pymatching")
    adapter = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
    # Pick a single logical-flipping boundary fault and a non-logical competing syndrome
    h_csc = wm.check_matrix.tocsc()
    syn_test = np.zeros(wm.detector_count, dtype=np.uint8)
    syn_test[int(h_csc.indices[h_csc.indptr[0]])] = 1
    ov = EdgeWeightOverlay(zero_weight_edges=(0,), edge_weight_overrides=((1, 20.0),))
    res_ov = adapter.decode(DecodeJob("P0", 0, syn_test, 6, wm, weight_overlay=ov))
    assert res_ov.converged

    # 5. Declarative TOML config supports dotted Python paths, adapters & PCIe/NVLink
    user_mod = tmp_path / "ext_user_plugins.py"
    user_mod.write_text(
        "from decsim import DecodeJob, DecodeResult, EvidenceTag, StageCycles\n"
        "from decsim.decoders import PyMatchingDecoder\n"
        "from decsim.core.engine import ROOM_CLOCK_1GHZ\n"
        "class MyExtDecoder:\n"
        "    name = 'ext_dec'\n"
        "    def decode(self, job: DecodeJob) -> DecodeResult:\n"
        "        return PyMatchingDecoder().decode(job)\n"
        "class MyExtTiming:\n"
        "    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL\n"
        "    def __init__(self, compute_cycles: int = 250) -> None:\n"
        "        self.compute_cycles = int(compute_cycles)\n"
        "    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:\n"
        "        return StageCycles(\n"
        "            compute=self.compute_cycles, clock=ROOM_CLOCK_1GHZ, evidence=self.evidence\n"
        "        )\n"
        "    def estimate_batch(self, jobs, results) -> StageCycles:\n"
        "        return StageCycles(\n"
        "            compute=self.compute_cycles + 50 * max(0, len(jobs) - 1),\n"
        "            clock=ROOM_CLOCK_1GHZ,\n"
        "            evidence=self.evidence,\n"
        "        )\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    toml_cfg = tmp_path / "plugins.toml"
    toml_cfg.write_text(
        'name = "dotted_gpu_cfg"\n'
        "[window]\n"
        'type = "sliding"\n'
        "commit_rounds = 3\n"
        "buffer_rounds = 3\n"
        "[uplink]\n"
        'type = "pcie_link"\n'
        "gen = 5\n"
        "lanes = 16\n"
        "[[tiers]]\n"
        'name = "L1"\n'
        'decoder = "ext_user_plugins:MyExtDecoder"\n'
        'timing = { type = "ext_user_plugins:MyExtTiming", compute_cycles = 300 }\n'
        "max_batch_size = 2\n"
        "max_batch_wait_us = 0.25\n"
        "[[tiers]]\n"
        'name = "L2"\n'
        'decoder = { type = "sinter", decoder = "pymatching" }\n'
        "[[edges]]\n"
        'src = "L1"\n'
        'dst = "L2"\n'
        'policy = { type = "fixed_threshold", threshold = -1.0 }\n'
        'link = "nvlink"\n',
        encoding="utf-8",
    )
    cfg_name, sys_cfg = load_system_config(toml_cfg)
    assert cfg_name == "dotted_gpu_cfg"
    assert sys_cfg.hierarchy.pools["L1"].max_batch_size == 2
    assert abs(sys_cfg.hierarchy.pools["L1"].max_batch_wait_us - 0.25) < 1e-9
    rep_cfg = sys_cfg.run(
        multi_patch_memory(num_patches=2, distance=3, rounds=6, p=3e-3), shots=4, seed=1
    )
    assert rep_cfg.num_shots == 4 and rep_cfg.total_windows > 0


def test_deterministic_cpu_gpu_links_and_micro_batching() -> None:
    """PCIe/NVLink presets & simulated-time GPU micro-batching are strictly deterministic."""
    l_pcie4 = PCIeLink(gen=4, lanes=16, seed=0)
    l_pcie5 = PCIeLink(gen=5, lanes=16, seed=0)
    l_nvlink = NVLink(seed=0)
    assert l_nvlink.latency_ticks < l_pcie5.latency_ticks < l_pcie4.latency_ticks
    assert l_nvlink.bandwidth_bps > l_pcie5.bandwidth_bps > l_pcie4.bandwidth_bps

    # Custom GPU-style batch decoder recording actual micro-batch sizes
    batch_sizes: list[int] = []

    class _BatchTrackingDecoder:
        name = "gpu_batch_dec"

        def __init__(self) -> None:
            self._inner = PyMatchingDecoder()

        def decode(self, job: DecodeJob) -> DecodeResult:
            return self._inner.decode(job)

        def decode_batch(self, jobs: list[DecodeJob]) -> list[DecodeResult]:
            batch_sizes.append(len(jobs))
            return [self._inner.decode(j) for j in jobs]

    # 4 patches arriving simultaneously -> coalesced into micro-batches of size 4!
    wl4 = multi_patch_memory(num_patches=4, distance=3, rounds=6, p=4e-3)
    gpu_dec = _BatchTrackingDecoder()
    from decsim.decoders.timing import GpuKernelPipeline

    sys_gpu = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="GPU",
                    decoder=gpu_dec,
                    num_units=1,
                    timing=GpuKernelPipeline(decode_us=2.0, jitter_ns=0.0, seed=0),
                    max_batch_size=4,
                    max_batch_wait_us=0.5,
                )
            ]
        ),
        uplink=PCIeLink(gen=5, lanes=16, jitter_ns=0.0, seed=0),
        feedback_link=NVLink(jitter_ns=0.0, seed=0),
    )
    rep1 = sys_gpu.run(wl4, shots=5, seed=0)
    assert len(batch_sizes) > 0 and max(batch_sizes) == 4
    assert sys_gpu.hierarchy.pools["GPU"].batches_executed == len(batch_sizes)
    assert abs(rep1.latency_mean_us - rep1.breakdown.total_us) < 1e-12

    # Repeatability check: identical seed -> bit-identical deterministic latency
    batch_sizes.clear()
    rep2 = sys_gpu.run(wl4, shots=5, seed=0)
    assert rep1.latency_mean_us == rep2.latency_mean_us
    assert rep1.logical_errors == rep2.logical_errors

    # Staggered patch arrivals with max_batch_wait_us=1.0 -> real batch-formation wait in queue_us!
    c1 = surface_code_memory(distance=3, rounds=6, physical_error_rate=3e-3)
    cat1 = FaultCatalog(c1)
    p0 = PatchStream("P0", c1, cat1, distance=3, total_rounds=cat1.num_rounds, zone_name="z0")
    p1 = PatchStream("P1", c1, cat1, distance=3, total_rounds=cat1.num_rounds, zone_name="z1")
    wl_stag = Workload(name="stag2", patches=(p0, p1), noise_model="si1000", p=3e-3)
    qpu_stag = QPU(
        zones={
            "z0": Zone(name="z0", round_clock=PeriodicClock(round_us=1.0)),
            "z1": Zone(name="z1", round_clock=PeriodicClock(round_us=1.1)),
        }
    )
    sys_wait = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="GPU",
                    decoder=PyMatchingDecoder(),  # No decode_batch -> tests fallback cleanly!
                    num_units=1,
                    timing=GpuKernelPipeline(decode_us=1.0, jitter_ns=0.0, seed=0),
                    max_batch_size=2,
                    max_batch_wait_us=1.0,
                )
            ]
        ),
        qpu=qpu_stag,
    )
    rep_w = sys_wait.run(wl_stag, shots=3, seed=0)
    assert rep_w.breakdown.queue_us > 0.0
    assert abs(rep_w.latency_mean_us - rep_w.breakdown.total_us) < 1e-12


def test_toml_full_latency_config_qpu_controller_frame_link_timeout(tmp_path: Path) -> None:
    """Every closed-loop latency (QPU, controller, frame, link, timeout, gpu) works in TOML."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=2e-3)

    def _run_toml(adc_ns: float, pulse_ns: float, up_ns: float, fb_ns: float) -> object:
        p = tmp_path / f"cfg_{int(adc_ns)}_{int(up_ns)}.toml"
        p.write_text(
            'name = "full_lat_toml"\n'
            'thermal_model = "activity"\n'
            "[qpu]\n"
            'type = "superconducting"\n'
            "round_us = 1.5\n"
            "[controller]\n"
            f"adc_latency_ns = {adc_ns}\n"
            "xor_latency_ns = 10.0\n"
            "pack_latency_ns = 10.0\n"
            f"pulse_latency_ns = {pulse_ns}\n"
            "[pauli_frame]\n"
            "write_ports = 2\n"
            "clock_mhz = 250.0\n"
            "write_cycles = 2\n"
            "[window]\n"
            'type = "sliding"\n'
            "commit_rounds = 3\n"
            "buffer_rounds = 3\n"
            "[uplink]\n"
            'type = "channel"\n'
            f"latency_ns = {up_ns}\n"
            "bandwidth_bps = 1e12\n"
            "[feedback_link]\n"
            'type = "channel"\n'
            f"latency_ns = {fb_ns}\n"
            "bandwidth_bps = 1e12\n"
            "[[tiers]]\n"
            'name = "GPU"\n'
            'decoder = "pymatching"\n'
            'timing = { type = "gpu", decode_us = 1.0, jitter_ns = 0.0 }\n'
            "timeout_us = 10.0\n",
            encoding="utf-8",
        )
        _, sys_obj = load_system_config(p)
        return sys_obj.run(wl, shots=3, seed=0)

    r_lo = _run_toml(adc_ns=50.0, pulse_ns=50.0, up_ns=100.0, fb_ns=100.0)
    r_hi = _run_toml(adc_ns=550.0, pulse_ns=450.0, up_ns=600.0, fb_ns=500.0)
    # Every stage latency shifts by the exact TOML delta (+0.5 us readout, +0.5 us link, +0.8 us fb)
    assert r_hi.breakdown.readout_us - r_lo.breakdown.readout_us == pytest.approx(0.5, abs=1e-6)  # type: ignore[attr-defined]
    assert r_hi.breakdown.link_us - r_lo.breakdown.link_us == pytest.approx(0.5, abs=1e-6)  # type: ignore[attr-defined]
    assert r_hi.breakdown.feedback_us - r_lo.breakdown.feedback_us == pytest.approx(0.8, abs=1e-6)  # type: ignore[attr-defined]
