"""Oracle regression tests for conservation, causality, and protocol invariants."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from decsim import (
    DecodeHierarchy,
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    PerfettoTraceObserver,
    System,
    Task,
    Tier,
    TierContract,
    TierEdge,
)
from decsim.benchmarks import (
    BUILTIN_PRESETS,
    build_preset,
    collect_streaming,
    list_suites,
    load_jsonl_reports,
    load_system_config,
    merge_shot_reports,
)
from decsim.core.engine import us_to_ticks
from decsim.core.interfaces import EdgeWeightOverlay, TransferItem
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.confidence import ClusterGap
from decsim.decoders.timing import FixedLatency
from decsim.decoders.union_find import decode_union_find
from decsim.hardware import QPU, PeriodicClock, Zone
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hierarchy import (
    AdaptiveWindow,
    DoubleWindow,
    FixedThreshold,
    ParallelWindow,
    RedoWindow,
    SlidingWindow,
    SpeculativeWindow,
)
from decsim.hierarchy.schedulers import FifoScheduler
from decsim.transport import Channel
from decsim.workloads import (
    FaultCatalog,
    HardwareTraceDecoder,
    PatchStream,
    SinterDecoderAdapter,
    SubprocessDecoder,
    WindowErrorModel,
    Workload,
    multi_patch_memory,
    surface_code_memory,
)


def test_p0_1_and_2_undecoded_windows_and_absorbing_double_window_guards() -> None:
    """P0 #1 & #2: undecoded windows raise RuntimeError; absorbing DoubleWindow requires Sliding."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)

    # P0 #1: A broken link plug-in that swallows delivery callbacks MUST raise RuntimeError
    class _BlackHoleLink:
        def send(self, item: TransferItem, now: int, on_deliver: Any) -> None:
            del item, now, on_deliver

    sys_bh = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=PyMatchingDecoder())]),
        uplink=_BlackHoleLink(),
    )
    with pytest.raises(RuntimeError, match="undecoded/uncommitted"):
        sys_bh.run(wl, shots=2, seed=0)

    # P0 #2: Absorbing DoubleWindow MUST raise ValueError with non-SlidingWindow managers
    def _make_abs_hier() -> DecodeHierarchy:
        return DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder()),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=2.0),
                    scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                )
            ],
        )

    for bad_wm in (
        AdaptiveWindow(commit_rounds=3, min_buffer=2, max_buffer=4),
        SpeculativeWindow(commit_rounds=3, buffer_rounds=3),
        ParallelWindow(a_rounds=3, b_rounds=2, buffer_rounds=2),
    ):
        with pytest.raises(ValueError, match="only supported with SlidingWindow"):
            System(hierarchy=_make_abs_hier(), window_manager=bad_wm)


def test_p0_3_speculative_rollback_exact_equivalence_buffer_gt_commit_and_redo_escalation() -> None:
    """P0 #3 + P1 rollback count: SpeculativeWindow matches SlidingWindow bit-for-bit."""
    wl = multi_patch_memory(num_patches=1, distance=5, rounds=15, p=5e-3, noise_model="sd6")
    dets, obs = wl.primary_patch.circuit.compile_detector_sampler(seed=21).sample(
        shots=80, separate_observables=True
    )
    samples = {"P0": (dets.astype(np.uint8), obs.astype(np.uint8))}

    # 1. Single-tier with buffer > commit: (2, 6) and (1, 5)
    for c_r, b_r in ((2, 6), (1, 5)):
        rep_sl = System(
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
            window_manager=SlidingWindow(commit_rounds=c_r, buffer_rounds=b_r),
        ).run(wl, shots=80, precomputed_samples=samples)

        rep_sp = System(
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
            window_manager=SpeculativeWindow(commit_rounds=c_r, buffer_rounds=b_r),
            pauli_frame=PauliFrame(rollback_penalty_ticks=us_to_ticks(0.5)),
        ).run(wl, shots=80, precomputed_samples=samples)

        assert rep_sp.logical_errors == rep_sl.logical_errors
        assert rep_sp.total_windows == rep_sl.total_windows
        assert abs(rep_sp.latency_mean_us - rep_sp.breakdown.total_us) < 1e-12
        assert rep_sp.extra["speculation"]["total_restarts"] > 0

    # 2. Two-tier with RedoWindow escalation (threshold=2.0 AND always escalate)
    for thresh in (2.0, 1e9):

        def _hier(th: float = thresh) -> DecodeHierarchy:
            return DecodeHierarchy(
                tiers=[
                    Tier(
                        name="L1",
                        decoder=UnionFindDecoder(),
                        num_units=4,
                        timing=FixedLatency(latency_us=0.5),
                        confidence=ClusterGap(),
                    ),
                    Tier(
                        name="L2",
                        decoder=PyMatchingDecoder(),
                        num_units=2,
                        timing=FixedLatency(latency_us=4.0),
                    ),
                ],
                edges=[
                    TierEdge(
                        src="L1",
                        dst="L2",
                        policy=FixedThreshold(threshold=th),
                        scope=RedoWindow(),
                    )
                ],
            )

        rep_sl = System(
            hierarchy=_hier(), window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3)
        ).run(wl, shots=80, precomputed_samples=samples)
        rep_sp = System(
            hierarchy=_hier(),
            window_manager=SpeculativeWindow(commit_rounds=3, buffer_rounds=3),
            pauli_frame=PauliFrame(rollback_penalty_ticks=us_to_ticks(0.5)),
        ).run(wl, shots=80, precomputed_samples=samples)

        assert rep_sp.logical_errors == rep_sl.logical_errors
        assert rep_sp.total_windows == rep_sl.total_windows


def test_p0_4_and_5_t_gate_stall_no_buffer_wait_and_speculative_first_commit_violation() -> None:
    """P0 #4: instant decoder has ~0 stall; P0 #5: speculative barrier catches slow first commit."""
    circ = surface_code_memory(distance=3, rounds=12, physical_error_rate=1e-4)
    cat = FaultCatalog(circ)
    patch = PatchStream(
        patch_id="P0",
        circuit=circ,
        catalog=cat,
        distance=3,
        total_rounds=cat.num_rounds,
        t_barrier_rounds=(2, 5),
    )
    wl = Workload(name="tbar_oracle", patches=(patch,), noise_model="si1000", p=1e-4)

    # P0 #4: Instant decoder with buffer=5 rounds MUST NOT charge the 5 us buffer wait as QPU stall
    rep_inst = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=5),
        barrier_mode="stall",
    ).run(wl, shots=20, seed=0)
    # Only controller readout+feedback (~0.22 us/barrier), NEVER the 5 us buffer wait!
    stall_per_barrier_us = rep_inst.total_stall_us / (20 * 2)
    assert stall_per_barrier_us < 0.5

    # P0 #5: Single-tier 50 us slow decoder in barrier_mode="speculative" MUST record violations
    class _FlipOneDecoder:
        name = "flip_one"

        def decode(self, job: DecodeJob) -> DecodeResult:
            phys = (
                np.zeros(job.window_model.fault_count, dtype=np.uint8)
                if job.window_model is not None
                else None
            )
            return DecodeResult(logical_flips=(1,), physical_edges=phys, converged=True)

    rep_spec_bar = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=_FlipOneDecoder(), timing=FixedLatency(latency_us=50.0))]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="speculative",
    ).run(wl, shots=5, seed=0)
    assert rep_spec_bar.barrier_violations > 0
    assert rep_spec_bar.total_stall_us == 0.0


def test_p0_6_and_7_and_8_suites_fallback_and_all_presets() -> None:
    """P0 #6: no fake suites; P0 #7: ALL_OR_FALLBACK falls back; P0 #8: all presets."""
    # P0 #6 + P1 sc-burst
    suite_ids = {s.suite_id for s in list_suites()}
    assert "sc-erasure" not in suite_ids
    assert "sc-burst" not in suite_ids

    # P0 #7: ALL_OR_FALLBACK falls back to L1 on L2 timeout (RedoWindow AND absorbing DoubleWindow)
    wl = multi_patch_memory(num_patches=1, distance=5, rounds=10, p=5e-3, noise_model="sd6")
    dets, obs = wl.primary_patch.circuit.compile_detector_sampler(seed=7).sample(
        shots=60, separate_observables=True
    )
    samples = {"P0": (dets.astype(np.uint8), obs.astype(np.uint8))}

    rep_l1_only = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    confidence=ClusterGap(),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=60, precomputed_samples=samples)

    # Normal ALL_OR_FALLBACK with 100% L2 timeout -> MUST match L1 alone bit-for-bit!
    rep_fb = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    confidence=ClusterGap(),
                ),
                Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=10.0),
                    timeout_ticks=us_to_ticks(1.0),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    contract=TierContract.ALL_OR_FALLBACK,
                    policy=FixedThreshold(threshold=1e9),
                    scope=RedoWindow(),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=60, precomputed_samples=samples)
    assert rep_fb.logical_errors == rep_l1_only.logical_errors
    assert rep_fb.tier_reports["L2"].timeouts > 0

    # Absorbing DoubleWindow with 100% L2 link drop -> falls back to L1 decoder (not zeros!)
    rep_abs_drop = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    confidence=ClusterGap(),
                ),
                Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=5.0),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1e9),
                    scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                    link=Channel(bit_error_rate=0.5, seed=0),  # guarantees packet drop
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=60, precomputed_samples=samples)
    assert rep_abs_drop.logical_errors <= rep_l1_only.logical_errors + 6

    # P0 #8: Every preset in BUILTIN_PRESETS builds & runs without crashing (incl. multi_patch!)
    wl_small = multi_patch_memory(num_patches=2, distance=3, rounds=6, p=3e-3)
    for preset_name in BUILTIN_PRESETS:
        sys_p = build_preset(preset_name, commit_rounds=3, buffer_rounds=3)
        rep_p = sys_p.run(wl_small, shots=3, seed=0)
        assert rep_p.num_shots == 3 and rep_p.total_windows > 0


def test_p0_9_and_10_resume_run_key_guard_and_pooled_histogram_quantiles(tmp_path: Path) -> None:
    """P0 #9: mismatched resume raises ValueError; P0 #10: pooled p99 resists batch bias."""
    wl_a = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=3e-3)
    wl_b = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=1e-2)
    ckpt = tmp_path / "ckpt.jsonl"

    t_a = Task(name="cfg1", system_factory=System.single_tier, workload=wl_a, shots=10, seed=0)
    collect_streaming([t_a], save_resume_filepath=ckpt, batch_shots=5, resume=False)

    # P0 #9: Resuming same name with different p MUST fail loudly
    t_b = Task(name="cfg1", system_factory=System.single_tier, workload=wl_b, shots=20, seed=0)
    with pytest.raises(ValueError, match="Cannot resume"):
        collect_streaming([t_b], save_resume_filepath=ckpt, batch_shots=5, resume=True)

    # Merging incompatible reports directly MUST also fail loudly
    r_a = System.single_tier().run(wl_a, shots=5, seed=0)
    r_b = System.single_tier().run(wl_b, shots=5, seed=0)
    with pytest.raises(ValueError, match="incompatible"):
        merge_shot_reports([r_a, r_b])

    # Loading a JSONL file containing incompatible rows under the same name MUST fail loudly
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        json.dumps({"name": "dup", "report": r_a.to_dict()})
        + "\n"
        + json.dumps({"name": "dup", "report": r_b.to_dict()})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incompatible"):
        load_jsonl_reports(bad_jsonl)

    # P0 #10: Pooled p99 across 1 batch vs 10 batches vs 25 batches stays accurate (no max() bias!)
    wl_q = multi_patch_memory(num_patches=1, distance=5, rounds=10, p=5e-3, noise_model="sd6")
    t_1 = Task(name="q", system_factory=System.two_tier, workload=wl_q, shots=100, seed=3)
    rep_1 = collect_streaming([t_1], batch_shots=100)["q"]
    rep_20 = collect_streaming([t_1], batch_shots=5)["q"]
    assert (
        abs(rep_20.latency_p99_us - rep_1.latency_p99_us) / max(1e-6, rep_1.latency_p99_us) < 0.20
    )


def test_p0_11_plugin_hardening_and_p1_p2_invariants(tmp_path: Path) -> None:
    """P0 #11 + P1/P2: subprocess framing/death, hw_trace guards, strict config, C bounds, UF."""
    wl1 = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
    wl2 = multi_patch_memory(num_patches=2, distance=3, rounds=6, p=4e-3)
    wm1 = wl1.primary_patch.catalog.full_window()

    # 1. SubprocessDecoder rejects unsolicited extra stdout line (no silent desync!)
    noisy_worker = tmp_path / "noisy.py"
    noisy_worker.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    print('DEBUG banner line', flush=True)\n"
        "    out = {'request_id': req['request_id'], 'logical_flips': [0]}\n"
        "    print(json.dumps(out), flush=True)\n",
        encoding="utf-8",
    )
    with SubprocessDecoder([sys.executable, str(noisy_worker)]) as sd:
        with pytest.raises(RuntimeError, match="non-JSON"):
            sd.decode(DecodeJob("P0", 0, np.zeros(wm1.detector_count, dtype=np.uint8), 6, wm1))

    # 2. SubprocessDecoder NEVER silently respawns a dead child & forwards DEM + weight overlays
    dying_worker = tmp_path / "die.py"
    dying_worker.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "assert 'dem' in req and 'pin_past_face' in req and req.get('zero_weight_edges') == [0]\n"
        "print(json.dumps({'request_id': req['request_id'], 'logical_flips': [0]}), flush=True)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    with SubprocessDecoder([sys.executable, str(dying_worker)]) as sd_die:
        ov = EdgeWeightOverlay(zero_weight_edges=(0,))
        r1 = sd_die.decode(
            DecodeJob(
                "P0", 0, np.zeros(wm1.detector_count, dtype=np.uint8), 6, wm1, weight_overlay=ov
            )
        )
        assert r1.logical_flips == (0,)
        # Second call MUST raise because child exited (no silent respawn!)
        with pytest.raises(RuntimeError, match="not running|exited unexpectedly"):
            sd_die.decode(DecodeJob("P0", 1, np.zeros(wm1.detector_count, dtype=np.uint8), 6, wm1))

    # 3. HardwareTraceDecoder rejects missing patch_id on multi-patch AND mismatched window bounds
    no_pid = tmp_path / "no_pid.jsonl"
    no_pid.write_text(
        json.dumps(
            {
                "shot_id": 0,
                "window_id": 0,
                "logical_flips": [0],
                "latency_ns": 200.0,
                "round_start": 0,
                "round_end": 6,
                "commit_start": 0,
                "commit_end": 6,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hw_np = HardwareTraceDecoder.from_file(no_pid)
    with pytest.raises(ValueError, match="patch_id"):
        hw_np.decode(
            DecodeJob(
                "P0", 0, np.zeros(wm1.detector_count, dtype=np.uint8), 6, wm1, is_multi_patch=True
            )
        )
    # Single-patch with mismatched window bounds MUST raise ValueError
    wm_sub = wl1.primary_patch.catalog.slice_window(0, 4, 0, 2)
    with pytest.raises(ValueError, match="window layout mismatch"):
        hw_np.decode(DecodeJob("P0", 0, np.zeros(wm_sub.detector_count, dtype=np.uint8), 4, wm_sub))

    # 4. Strict config schema rejects unknown keys like [[edge]] or [window] next to preset
    with pytest.raises(ValueError, match="Unknown config key"):
        load_system_config({"name": "bad", "preset": "single_tier", "window": {"type": "sliding"}})
    with pytest.raises(ValueError, match="Unknown config key"):
        load_system_config(
            {
                "name": "bad2",
                "tiers": [{"name": "L1", "decoder": "pymatching"}],
                "edge": [{"src": "L1", "dst": "L1"}],
            }
        )

    # 5. Streaming collect_streaming advances global shot_idx via shot_offset across batches
    seen_shots: list[int] = []

    class _ShotSpy:
        name = "shot_spy"

        def decode(self, job: DecodeJob) -> DecodeResult:
            seen_shots.append(int(job.metadata.get("shot_idx", -1)))
            return PyMatchingDecoder().decode(job)

    t_spy = Task(
        name="spy",
        system_factory=lambda: System(
            hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=_ShotSpy())]),
            window_manager=SlidingWindow(
                commit_rounds=wl1.primary_patch.total_rounds, buffer_rounds=0
            ),
        ),
        workload=wl1,
        shots=6,
        seed=0,
    )
    collect_streaming([t_spy], batch_shots=2)
    assert seen_shots == [0, 1, 2, 3, 4, 5]

    # 6. SinterDecoderAdapter content-based cache is immune to id() reuse & tags evidence honestly
    sinter = pytest.importorskip("sinter")
    pytest.importorskip("pymatching")
    adapter = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
    c_a = surface_code_memory(distance=3, rounds=3, physical_error_rate=5e-3)
    c_b = surface_code_memory(distance=5, rounds=3, physical_error_rate=5e-3)
    wm_a = FaultCatalog(c_a).full_window()
    r_a = adapter.decode(DecodeJob("P0", 0, np.zeros(wm_a.detector_count, dtype=np.uint8), 3, wm_a))
    assert (
        r_a.stage_cycles is not None
        and r_a.stage_cycles.evidence is EvidenceTag.SIMULATED_CYCLE_MODEL
    )
    del wm_a
    gc.collect()
    wm_b = FaultCatalog(c_b).full_window()
    r_b = adapter.decode(DecodeJob("P0", 0, np.zeros(wm_b.detector_count, dtype=np.uint8), 3, wm_b))
    assert r_b.converged

    # 7. Reproducibility: same System, same seed, two runs -> bit-identical even with QPU RNG
    qpu_rng = QPU(
        zones={
            "compute": Zone(
                name="compute", round_clock=PeriodicClock(round_us=1.0), idling_rate_per_us=0.05
            )
        },
        seed=42,
    )
    sys_rep = System.two_tier(qpu=qpu_rng)
    rr1 = sys_rep.run(wl1, shots=15, seed=9)
    rr2 = sys_rep.run(wl1, shots=15, seed=9)
    assert rr1.logical_errors == rr2.logical_errors
    assert rr1.latency_mean_us == rr2.latency_mean_us

    # 8. Batching invokes scheduler and uses linear sum timing by default (not free max!)
    sched_calls = [0]

    class _CountingFifo(FifoScheduler):
        def pop_next(self, queue: Any, now: int) -> Any:
            sched_calls[0] += 1
            return super().pop_next(queue, now)

    from decsim.decoders.timing import GpuKernelPipeline

    sys_b = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="GPU",
                    decoder=PyMatchingDecoder(),
                    timing=GpuKernelPipeline(
                        rx_us=0.2,
                        dispatch_us=0.1,
                        decode_us=2.0,
                        tx_us=0.2,
                        jitter_ns=0.0,
                        batch_decode_slope=0.25,
                    ),
                    scheduler=_CountingFifo(),
                    max_batch_size=2,
                    max_batch_wait_us=0.5,
                )
            ]
        )
    )
    rep_b = sys_b.run(wl2, shots=2, seed=0)
    assert sched_calls[0] > 0
    # Batch of 2 on GpuKernelPipeline: strictly > single job (2.5 us) and < 2x serial (5.0 us)
    assert 2.6 < rep_b.breakdown.decode_us < 4.5

    # 9. Perfetto truncation warning
    perf = PerfettoTraceObserver(max_events=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(5):
            perf.record_counter("q", i * 1000, {"v": i})
    assert perf.truncated_events == 3
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    # 10. C binding endpoint bounds validation & UF unsatisfiable syndrome convergence
    bad_wm = WindowErrorModel(
        detector_count=2,
        observable_count=1,
        fault_count=1,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.array([0, 1], dtype=np.int32),
        check_matrix=wm1.check_matrix[:2, :1],
        observable_matrix=np.zeros((1, 1), dtype=np.uint8),
        owned_observable_matrix=np.zeros((1, 1), dtype=np.uint8),
        fault_is_owned=np.array([True]),
        buffer_boundary_edges=np.array([0], dtype=np.uint8),
        priors=np.array([0.01]),
        weights=np.array([4.6]),
        endpoint_a=np.array([99], dtype=np.int32),
        endpoint_b=np.array([-1], dtype=np.int32),
        is_graphlike=True,
    )
    with pytest.raises(ValueError, match="out of range"):
        decode_union_find(bad_wm, np.array([1, 0], dtype=np.uint8))

    # Unsatisfiable single defect with zero boundary edges (two detectors only linked to each other)
    import scipy.sparse

    unsat_h = scipy.sparse.csc_matrix(np.array([[1], [1]], dtype=np.uint8))
    unsat_wm = WindowErrorModel(
        detector_count=2,
        observable_count=1,
        fault_count=1,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.array([0, 1], dtype=np.int32),
        check_matrix=unsat_h,
        observable_matrix=np.array([[1]], dtype=np.uint8),
        owned_observable_matrix=np.array([[1]], dtype=np.uint8),
        fault_is_owned=np.array([True]),
        buffer_boundary_edges=np.array([0], dtype=np.uint8),
        priors=np.array([0.01]),
        weights=np.array([4.6]),
        endpoint_a=np.array([0], dtype=np.int32),
        endpoint_b=np.array([1], dtype=np.int32),
        is_graphlike=True,
    )
    uf_res = UnionFindDecoder().decode(
        DecodeJob("P0", 0, np.array([1, 0], dtype=np.uint8), 1, unsat_wm)
    )
    assert uf_res.converged is False
    cg_score = ClusterGap().score(
        DecodeJob("P0", 0, np.array([1, 0], dtype=np.uint8), 1, unsat_wm), uf_res
    )
    assert cg_score.score == 0.0

    # 11. Lazy CLI --help imports zero heavy libraries
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, decsim.cli; decsim.cli.build_parser(); "
            "mods = ('scipy', 'stim', 'pymatching', 'matplotlib', 'sinter'); "
            "heavy = [m for m in mods if m in sys.modules]; "
            "assert heavy == [], heavy",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
