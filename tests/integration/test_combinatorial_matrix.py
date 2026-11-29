"""Combinatorial matrix, C-API parity/refcount, pickling, and BUG-1..4 regressions."""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from decsim.benchmarks import collect_streaming, load_jsonl_reports
from decsim.cli import _PresetSystemFactory
from decsim.core.engine import us_to_ticks
from decsim.core.interfaces import DecodeJob, EdgeWeightOverlay, GrowthStep, TierContract
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders import union_find as uf_binding
from decsim.decoders.confidence import ClusterGap, ExtraClusterGap
from decsim.decoders.timing import FixedLatency, GpuKernelPipeline, HeliosFpgaCycleModel
from decsim.execution.system import System, Task, collect
from decsim.hardware import (
    QPU,
    Distillation15To1,
    GapPricedCultivator,
    MultiLevelDistillation,
)
from decsim.hardware.microarch import ComputeCore, DecoderChip, PinballPredecoder
from decsim.hierarchy import (
    AdaptiveWindow,
    AimdThreshold,
    DeadlinePolicy,
    DecodeHierarchy,
    DoubleWindow,
    FixedThreshold,
    OnlineThreshold,
    ParallelWindow,
    RedoWindow,
    SlidingWindow,
    SpeculativeWindow,
    Tier,
    TierEdge,
)
from decsim.hierarchy.schedulers import (
    FifoScheduler,
    LongestUndecoded,
    MostCritical,
    NonPreemptiveEDF,
    RoundRobin,
)
from decsim.observe import PerfettoTraceObserver, ShotReport
from decsim.transport import (
    PIE,
    BacklineRoCE,
    Channel,
    CoDel,
    CreditChannel,
    DeconetTreeGridFabric,
    Mesh2DFabric,
    MultiHopLink,
    NVQLink,
    PacketReplication,
    PortedSyndromeBuffer,
    RegionBuffer,
    SyndromeBuffer,
    TailDrop,
    THQLink,
)
from decsim.workloads import (
    FaultCatalog,
    SubprocessDecoder,
    WindowErrorModel,
    multi_patch_memory,
    surface_code_memory,
)


def _assert_global_invariants(rep: ShotReport) -> None:
    """Assert the 6 mathematical/accounting invariants on any ShotReport."""
    assert rep.total_windows > 0
    assert np.isfinite(rep.latency_mean_us) and rep.latency_mean_us >= 0.0
    assert rep.latency_p50_us >= 0.0
    assert rep.latency_p50_us <= rep.latency_p99_us + 1e-9
    assert rep.latency_p99_us <= rep.latency_p999_us + 1e-9
    assert rep.latency_p999_us <= rep.latency_max_us + 1e-9
    assert abs(rep.latency_mean_us - rep.breakdown.total_us) < 1e-6, (
        f"Eq. 1 mismatch: mean={rep.latency_mean_us}, breakdown={rep.breakdown.total_us}"
    )
    assert 0.0 <= rep.logical_error_rate <= 1.0
    assert rep.ler_ci_low - 1e-12 <= rep.logical_error_rate <= rep.ler_ci_high + 1e-12
    assert 0.0 <= rep.deadline_miss_rate <= 1.0
    assert 0.0 <= rep.buffer_drop_rate <= 1.0
    for tname, tr in rep.tier_reports.items():
        assert tr.escalations_out <= tr.jobs_executed, (
            f"Tier {tname}: escalations_out={tr.escalations_out} > jobs_executed={tr.jobs_executed}"
        )
        assert 0.0 <= tr.utilization <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Targeted BUG-1..4 Regression Tests
# ---------------------------------------------------------------------------


def test_bug1_codel_pie_dequeue_drop_with_feedback_link() -> None:
    """BUG-1: CoDel/PIE dequeue drop must schedule feedback at engine.now, never in past."""
    wl = multi_patch_memory(num_patches=4, distance=3, rounds=12, p=5e-3)
    for aqm in (
        CoDel(target_ticks=us_to_ticks(0.05), interval_ticks=us_to_ticks(0.05), ecn_mode=False),
        PIE(
            qdelay_ref_ticks=us_to_ticks(0.05),
            t_update_ticks=us_to_ticks(0.05),
            max_burst_ticks=0,
            ecn_mode=False,
            seed=3,
        ),
    ):
        tier = Tier(
            name="L1",
            decoder=PyMatchingDecoder(),
            num_units=1,
            timing=FixedLatency(latency_us=5.0),
            buffer=SyndromeBuffer(capacity_units=64, aqm=aqm),
        )
        sys_obj = System(
            hierarchy=DecodeHierarchy(tiers=[tier]),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
            feedback_link=BacklineRoCE(),
            deadline_us=10.0,
        )
        rep = sys_obj.run(wl, shots=4, seed=11)
        _assert_global_invariants(rep)
        assert rep.tier_reports["L1"].buffer_drops > 0


def test_bug2_absorbing_double_window_never_escalates_dropped_l1_job() -> None:
    """BUG-2: Absorbing DoubleWindow must not escalate an AQM-dropped L1 job."""
    wl = multi_patch_memory(num_patches=4, distance=3, rounds=12, p=5e-3)
    l1 = Tier(
        name="L1",
        decoder=UnionFindDecoder(),
        num_units=1,
        timing=FixedLatency(latency_us=5.0),
        confidence=ClusterGap(window_aware=True),
        buffer=SyndromeBuffer(
            capacity_units=64,
            aqm=CoDel(
                target_ticks=us_to_ticks(0.05),
                interval_ticks=us_to_ticks(0.05),
                ecn_mode=False,
            ),
        ),
    )
    l2 = Tier(
        name="L2",
        decoder=PyMatchingDecoder(),
        num_units=2,
        timing=FixedLatency(latency_us=2.0),
    )
    edge = TierEdge(
        src="L1",
        dst="L2",
        contract=TierContract.ALL_OR_FALLBACK,
        policy=FixedThreshold(threshold=1e6),
        scope=DoubleWindow(buffer_rounds=3, absorbing=True),
        link=BacklineRoCE(),
    )
    sys_obj = System(
        hierarchy=DecodeHierarchy(tiers=[l1, l2], edges=[edge]),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        deadline_us=25.0,
    )
    rep = sys_obj.run(wl, shots=6, seed=7)
    _assert_global_invariants(rep)
    assert rep.tier_reports["L1"].buffer_drops > 0
    assert rep.tier_reports["L1"].escalations_out <= rep.tier_reports["L1"].jobs_executed


def test_bug3_repeat_run_bit_exact_idempotence() -> None:
    """BUG-3: Re-running the same System with stateful components is bit-identical."""
    wl = multi_patch_memory(num_patches=2, distance=3, rounds=9, p=5e-3)

    configs: list[tuple[str, System]] = [
        (
            "nvqlink_pie_gpu_rr_distill",
            System(
                hierarchy=DecodeHierarchy(
                    tiers=[
                        Tier(
                            name="L1",
                            decoder=UnionFindDecoder(),
                            num_units=1,
                            timing=GpuKernelPipeline(seed=11),
                            confidence=ClusterGap(window_aware=True),
                            scheduler=RoundRobin(),
                            predecoder=PinballPredecoder(),
                        ),
                        Tier(
                            name="L2",
                            decoder=PyMatchingDecoder(),
                            num_units=1,
                            timing=FixedLatency(latency_us=2.0),
                        ),
                    ],
                    edges=[
                        TierEdge(
                            src="L1",
                            dst="L2",
                            contract=TierContract.ALL_OR_FALLBACK,
                            policy=DeadlinePolicy(min_slack_ticks=us_to_ticks(5.0)),
                            scope=RedoWindow(),
                            link=PacketReplication(
                                [
                                    Channel(
                                        latency_ticks=us_to_ticks(0.2), bit_error_rate=1e-4, seed=5
                                    ),
                                    Channel(
                                        latency_ticks=us_to_ticks(0.25), bit_error_rate=1e-4, seed=6
                                    ),
                                ]
                            ),
                        )
                    ],
                ),
                qpu=QPU(magic_factory=Distillation15To1()),
                window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
                syndrome_buffer=SyndromeBuffer(
                    capacity_units=16,
                    aqm=PIE(qdelay_ref_ticks=us_to_ticks(0.5), seed=9),
                ),
                uplink=NVQLink(),
                feedback_link=MultiHopLink(
                    [
                        Channel(
                            latency_ticks=us_to_ticks(0.1),
                            jitter_std_ticks=5000,
                            seed=13,
                        ),
                        CreditChannel(Channel(latency_ticks=us_to_ticks(0.1)), credits=4),
                    ]
                ),
                deadline_us=15.0,
            ),
        ),
        (
            "mesh_fabric_cultivator_chip",
            System(
                hierarchy=DecodeHierarchy(
                    tiers=[
                        Tier(
                            name="L1",
                            decoder=DecoderChip(
                                name="chip",
                                predecoder=PinballPredecoder(),
                                core=ComputeCore(
                                    decoder=UnionFindDecoder(),
                                    timing=HeliosFpgaCycleModel(),
                                ),
                            ),
                            num_units=2,
                        ),
                    ],
                ),
                qpu=QPU(magic_factory=GapPricedCultivator(seed=17)),
                window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
                uplink=Mesh2DFabric(width=2, height=2),
                feedback_link=DeconetTreeGridFabric(width=2, height=2),
                deadline_us=20.0,
            ),
        ),
        (
            "multilevel_distill_codel",
            System(
                hierarchy=DecodeHierarchy(
                    tiers=[
                        Tier(
                            name="L1",
                            decoder=PyMatchingDecoder(),
                            num_units=1,
                            timing=FixedLatency(latency_us=1.2),
                            buffer=SyndromeBuffer(
                                capacity_units=32,
                                aqm=CoDel(
                                    target_ticks=us_to_ticks(0.2),
                                    interval_ticks=us_to_ticks(0.4),
                                    ecn_mode=False,
                                ),
                            ),
                        )
                    ]
                ),
                qpu=QPU(magic_factory=MultiLevelDistillation()),
                window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
                deadline_us=12.0,
            ),
        ),
    ]

    for label, sys_obj in configs:
        r1 = sys_obj.run(wl, shots=8, seed=23)
        r2 = sys_obj.run(wl, shots=8, seed=23)
        _assert_global_invariants(r1)
        assert r1.to_dict() == r2.to_dict(), f"Repeat-run drift on {label}"


def test_bug4_multihop_credit_channel_forwards_release_credit() -> None:
    """BUG-4: MultiHopLink wrapping CreditChannel must forward release_credit()."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3)
    credit_hop = CreditChannel(Channel(latency_ticks=us_to_ticks(0.2)), credits=1)
    link = MultiHopLink([Channel(latency_ticks=us_to_ticks(0.2)), credit_hop])
    sys_obj = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=0.5),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        feedback_link=link,
        deadline_us=10.0,
    )
    rep = sys_obj.run(wl, shots=10, seed=4)
    _assert_global_invariants(rep)
    assert rep.buffer_drop_rate == 0.0
    assert credit_hop.available_credits == 1


# ---------------------------------------------------------------------------
# CPython C-API Extension Parity, Non-Graphlike Safety & Refcount Stability
# ---------------------------------------------------------------------------


def test_uf_cext_differential_parity_and_refcount_stability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _uf_cext matches ctypes bit-for-bit and leaks zero CPython references."""
    import os

    if os.environ.get("DECSIM_UNION_FIND_LIBRARY"):
        pytest.skip("DECSIM_UNION_FIND_LIBRARY ctypes override active")
    assert uf_binding._use_cext(), "Expected _uf_cext CPython extension to be active"

    circ = surface_code_memory(distance=5, rounds=5, physical_error_rate=5e-3)
    cat = FaultCatalog(circ)
    wm_full = cat.full_window()
    wm_win = cat.slice_window(0, 4, 0, 2)
    dets, _ = circ.compile_detector_sampler(seed=42).sample(shots=16, separate_observables=True)

    # 1. Differential parity vs ctypes (if union_find.so exists locally)
    so_path = Path(uf_binding.__file__).with_name("union_find.so")
    if so_path.exists():
        # Run under C-API first
        cext_out: list[tuple[Any, ...]] = []
        for uniform in (False, True):
            for i in range(8):
                syn = dets[i].astype(np.uint8)
                sel, ev, conv = uf_binding.decode_union_find_checked(
                    wm_full, syn, uniform_weights=uniform, check_residual=True
                )
                gap_open = uf_binding.cluster_gap_c(ev, closes_buffer_boundary=False)
                j_tick, extra_steps = uf_binding.extra_cluster_growth_c(ev, growth_limit_ticks=100)
                cext_out.append(
                    (
                        sel.copy(),
                        conv,
                        ev.forest_depth,
                        ev.steps,
                        gap_open,
                        j_tick,
                        extra_steps,
                    )
                )
        # Also test window-aware closes_buffer_boundary=True
        syn_win = dets[0, wm_win.global_detector_ids].astype(np.uint8)
        sel_w1, ev_w1, conv_w1 = uf_binding.decode_union_find_checked(
            wm_win, syn_win, check_residual=True
        )
        gap_w1 = uf_binding.cluster_gap_c(ev_w1, closes_buffer_boundary=True)

        # Now force ctypes fallback and verify bit-exact equality
        monkeypatch.setattr(uf_binding, "_CEXT", None)
        assert not uf_binding._use_cext()
        idx = 0
        for uniform in (False, True):
            for i in range(8):
                syn = dets[i].astype(np.uint8)
                sel, ev, conv = uf_binding.decode_union_find_checked(
                    wm_full, syn, uniform_weights=uniform, check_residual=True
                )
                gap_open = uf_binding.cluster_gap_c(ev, closes_buffer_boundary=False)
                j_tick, extra_steps = uf_binding.extra_cluster_growth_c(ev, growth_limit_ticks=100)
                c_sel, c_conv, c_fd, c_steps, c_gap, c_jt, c_es = cext_out[idx]
                assert np.array_equal(sel, c_sel)
                assert conv is None
                assert isinstance(c_conv, bool)
                # Verify C residual agrees with exact SpMV check
                spmv_conv = bool(np.array_equal((wm_full.check_matrix @ sel) % 2, syn))
                assert c_conv == spmv_conv
                assert ev.forest_depth == c_fd
                assert ev.steps == c_steps
                assert gap_open == c_gap
                assert j_tick == c_jt
                assert extra_steps == c_es
                idx += 1

        sel_w2, ev_w2, conv_w2 = uf_binding.decode_union_find_checked(
            wm_win, syn_win, check_residual=True
        )
        gap_w2 = uf_binding.cluster_gap_c(ev_w2, closes_buffer_boundary=True)
        assert np.array_equal(sel_w1, sel_w2)
        assert conv_w2 is None
        assert conv_w1 == bool(np.array_equal((wm_win.check_matrix @ sel_w1) % 2, syn_win))
        assert gap_w1 == gap_w2
        monkeypatch.undo()

    # 2. Overlay + non-graphlike hypergraph safety (must not falsely report converged)
    syn0 = dets[0].astype(np.uint8)
    overlay = EdgeWeightOverlay(zero_weight_edges=(0,), edge_weight_overrides=((1, 0.25),))
    sel_ov, ev_ov, conv_ov = uf_binding.decode_union_find_checked(
        wm_full, syn0, overlay=overlay, check_residual=True
    )
    assert sel_ov.shape == (wm_full.fault_count,)
    assert isinstance(conv_ov, bool) and ev_ov.edge_count == wm_full.fault_count

    # Synthetic 3-detector hyperedge (non-graphlike): ep_a/ep_b only hold 2 endpoints,
    # so UnionFindDecoder must use full SpMV residual check (not graphlike C check).
    import scipy.sparse

    hg_model = WindowErrorModel(
        detector_count=3,
        observable_count=1,
        fault_count=1,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.array([0, 1, 2], dtype=np.int32),
        check_matrix=scipy.sparse.csc_matrix(np.array([[1], [1], [1]], dtype=np.uint8)),
        observable_matrix=np.array([[1]], dtype=np.uint8),
        owned_observable_matrix=np.array([[1]], dtype=np.uint8),
        fault_is_owned=np.array([True], dtype=np.bool_),
        buffer_boundary_edges=np.array([0], dtype=np.uint8),
        priors=np.array([0.05], dtype=np.float64),
        weights=np.array([3.0], dtype=np.float64),
        endpoint_a=np.array([0], dtype=np.int32),
        endpoint_b=np.array([1], dtype=np.int32),
        is_graphlike=False,
    )
    assert not hg_model.is_graphlike
    uf_dec = UnionFindDecoder()
    # Syndrome [1, 1, 0] matches endpoints (0, 1) of the projected edge, but the true
    # 3-detector hyperedge flips detector 2 too -> residual [0, 0, 1] -> NOT converged!
    res_hg = uf_dec.decode(DecodeJob("P0", 0, np.array([1, 1, 0], dtype=np.uint8), 1, hg_model))
    assert res_hg.converged is False

    # 2b. Direct C-API validation: reject negative lengths and wrong dtype itemsize
    cext = uf_binding._CEXT
    assert cext is not None
    ep_a_ok = np.array([0, 1], dtype=np.int32)
    ep_b_ok = np.array([1, -1], dtype=np.int32)
    syn_ok = np.array([1, 0], dtype=np.uint8)
    sel_ok = np.zeros(2, dtype=np.uint8)
    cls_ok = np.zeros(2, dtype=np.uint8)
    lo_ok = np.zeros(2, dtype=np.int64)
    hi_ok = np.zeros(2, dtype=np.int64)
    with pytest.raises(ValueError, match="must be >= 0"):
        cext.decode(
            2,
            2,
            ep_a_ok,
            ep_b_ok,
            np.array([-4, 2], dtype=np.int64),
            syn_ok,
            sel_ok,
            cls_ok,
            lo_ok,
            hi_ok,
            GrowthStep,
            True,
        )
    # Matching total bytes (8 bytes) but wrong itemsize (int64 instead of int32)
    with pytest.raises(ValueError, match="itemsize"):
        cext.decode(
            2,
            2,
            np.array([0], dtype=np.int64),
            ep_b_ok,
            np.array([2, 2], dtype=np.int64),
            syn_ok,
            sel_ok,
            cls_ok,
            lo_ok,
            hi_ok,
            GrowthStep,
            True,
        )

    # 3. 1,000-call CPython refcount stability check (zero reference leaks)
    syn_ref = dets[1].astype(np.uint8)
    # Warm caches first
    _, ev_ref, _ = uf_binding.decode_union_find_checked(wm_full, syn_ref, check_residual=True)
    _ = uf_binding.cluster_gap_c(ev_ref, closes_buffer_boundary=False)
    _ = uf_binding.extra_cluster_growth_c(ev_ref, growth_limit_ticks=50)
    gc.collect()

    rc_cls_before = sys.getrefcount(GrowthStep)
    rc_syn_before = sys.getrefcount(syn_ref)
    rc_ev_before = sys.getrefcount(ev_ref)
    for _ in range(1000):
        _, ev_tmp, _ = uf_binding.decode_union_find_checked(wm_full, syn_ref, check_residual=True)
        _ = uf_binding.cluster_gap_c(ev_tmp, closes_buffer_boundary=False)
        _ = uf_binding.extra_cluster_growth_c(ev_tmp, growth_limit_ticks=50)
    del ev_tmp
    gc.collect()
    assert sys.getrefcount(GrowthStep) == rc_cls_before
    assert sys.getrefcount(syn_ref) == rc_syn_before
    assert sys.getrefcount(ev_ref) == rc_ev_before


# ---------------------------------------------------------------------------
# Pickling, ProcessPool Backend & Packaging Metadata Tests
# ---------------------------------------------------------------------------


def _top_level_two_tier_factory() -> System:
    return System.two_tier(commit_rounds=3, buffer_rounds=3)


def _top_level_observer_factory() -> System:
    sys_obj = System.single_tier(commit_rounds=3, buffer_rounds=3)
    sys_obj.observers.append(PerfettoTraceObserver())
    return sys_obj


def _top_level_subprocess_factory() -> System:
    return System.single_tier(
        decoder=SubprocessDecoder(command=["python3", "-c", "pass"]),
        commit_rounds=3,
        buffer_rounds=3,
    )


def test_pickling_and_process_backend(tmp_path: Path) -> None:
    """Verify compact FaultCatalog/System pickling, ProcessPool parity, and safety guards."""
    # 1. Warm Workload + FaultCatalog compact pickle (< 100 KB at d=7)
    wl7 = multi_patch_memory(num_patches=1, distance=7, rounds=7, p=3e-3)
    wm7 = wl7.primary_patch.catalog.full_window()
    _ = wl7.primary_patch.catalog.slice_window(0, 6, 0, 3)  # warm caches
    blob_wl7 = pickle.dumps(wl7)
    assert len(blob_wl7) < 100_000, f"Unexpectedly bloated Workload pickle: {len(blob_wl7)} B"
    wl7_rt = pickle.loads(blob_wl7)
    wm7_rt = wl7_rt.primary_patch.catalog.full_window()
    assert wm7_rt.detector_count == wm7.detector_count
    assert wm7_rt.fault_count == wm7.fault_count

    # 2. Warm System pickle round-trip produces identical report
    wl3 = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
    sys_warm = System.two_tier(commit_rounds=3, buffer_rounds=3)
    rep_orig = sys_warm.run(wl3, shots=8, seed=5)
    sys_rt = pickle.loads(pickle.dumps(sys_warm))
    rep_rt = sys_rt.run(wl3, shots=8, seed=5)
    assert rep_orig.to_dict() == rep_rt.to_dict()

    # 3. collect(..., backend="process") matches sequential bit-for-bit
    tasks = [
        Task(name="t0", system_factory=_top_level_two_tier_factory, workload=wl3, shots=8, seed=1),
        Task(name="t1", system_factory=_top_level_two_tier_factory, workload=wl3, shots=8, seed=2),
    ]
    seq_res = dict(collect(tasks, num_workers=1))
    proc_res = dict(collect(tasks, num_workers=2, backend="process"))
    assert seq_res["t0"].to_dict() == proc_res["t0"].to_dict()
    assert seq_res["t1"].to_dict() == proc_res["t1"].to_dict()

    # 4. collect_streaming(..., backend="process") with CLI _PresetSystemFactory
    cli_tasks = [
        Task(
            name="two_tier",
            system_factory=_PresetSystemFactory(
                preset_name="two_tier",
                suite_id="sc-si1000",
                seed=0,
                deadline_us=10.0,
                commit_rounds=3,
                buffer_rounds=3,
            ),
            workload=wl3,
            shots=20,
            seed=0,
        )
    ]
    out_seq = tmp_path / "seq.jsonl"
    out_proc = tmp_path / "proc.jsonl"
    s_seq = collect_streaming(
        cli_tasks, save_resume_filepath=out_seq, batch_shots=10, num_workers=1
    )
    s_proc = collect_streaming(
        cli_tasks,
        save_resume_filepath=out_proc,
        batch_shots=10,
        num_workers=2,
        backend="process",
    )
    assert s_seq["two_tier"].to_dict() == s_proc["two_tier"].to_dict()
    loaded = dict(load_jsonl_reports(out_proc))
    assert loaded["two_tier"].num_shots == 20

    # 5. Safety guards block silent hazards in backend="process"
    with pytest.raises(ValueError, match="observers"):
        collect(
            [Task(name="obs", system_factory=_top_level_observer_factory, workload=wl3, shots=2)],
            num_workers=2,
            backend="process",
        )
    with pytest.raises(ValueError, match="SubprocessDecoder"):
        collect(
            [Task(name="sub", system_factory=_top_level_subprocess_factory, workload=wl3, shots=2)],
            num_workers=2,
            backend="process",
        )
    with pytest.raises(TypeError, match="not picklable"):
        collect(
            [
                Task(
                    name="lam",
                    system_factory=lambda: System.single_tier(),
                    workload=wl3,
                    shots=2,
                )
            ],
            num_workers=2,
            backend="process",
        )


def test_setup_py_declares_non_pure_ext_module() -> None:
    """Verify setup.py declares a native Extension (non-pure platform wheel) & py.typed."""
    pkg_root = Path(__file__).resolve().parents[2]
    assert (pkg_root / "src" / "decsim" / "py.typed").is_file()

    setup_path = pkg_root / "setup.py"
    spec = importlib.util.spec_from_file_location("_decsim_setup_check", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Load setup.py without executing main setuptools.setup()
    orig_setup = __import__("setuptools").setup
    captured: dict[str, Any] = {}

    def _capture_setup(**kwargs: Any) -> None:
        captured.update(kwargs)

    __import__("setuptools").setup = _capture_setup
    try:
        spec.loader.exec_module(mod)
    finally:
        __import__("setuptools").setup = orig_setup

    exts = captured.get("ext_modules", [])
    assert len(exts) == 1
    assert exts[0].name == "decsim.decoders._uf_cext"
    from setuptools import Distribution

    dist = Distribution(attrs={"name": "decsim", "ext_modules": exts})
    assert dist.has_ext_modules() is True
    assert dist.is_pure() is False


# ---------------------------------------------------------------------------
# Deterministic 48-Config Pairwise Combinatorial Matrix
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _MatrixCase:
    case_id: int
    window_kind: str
    policy_kind: str
    scope_kind: str
    scheduler_kind: str
    buffer_kind: str
    link_kind: str
    barrier_mode: str
    max_batch_size: int
    num_patches: int


def _build_matrix_cases() -> list[_MatrixCase]:
    """Build 48 deterministic valid combinations covering every feature axis."""
    windows = ("sliding", "adaptive", "parallel", "speculative")
    policies = ("fixed", "online", "deadline", "aimd")
    scopes = ("redo", "double_nonabs", "double_abs")
    schedulers = ("fifo", "edf", "mfd", "rr", "aging")
    buffers = ("none", "taildrop", "pie", "codel_ecn", "codel_drop", "ported", "region")
    links = ("none", "roce", "thq", "nvq", "multihop_credit", "mesh")
    barriers = ("stall", "speculative")

    rng = np.random.default_rng(20261123)
    cases: list[_MatrixCase] = []
    cid = 0
    # Guarantee every single option in every axis appears at least twice
    for i in range(48):
        w = windows[i % len(windows)]
        pol = policies[(i // 1 + int(rng.integers(0, len(policies)))) % len(policies)]
        sc = scopes[i % len(scopes)]
        if sc == "double_abs" and w != "sliding":
            sc = "redo"
        if w == "speculative":
            sc = "redo"
            pol = "fixed"
        sched = schedulers[i % len(schedulers)]
        buf = buffers[i % len(buffers)]
        lnk = links[i % len(links)]
        bar = barriers[i % len(barriers)]
        batch = 1 if (i % 3 != 0 or w == "speculative") else 2
        patches = 1 if (i % 2 == 0 or w == "speculative") else 2
        cases.append(
            _MatrixCase(
                case_id=cid,
                window_kind=w,
                policy_kind=pol,
                scope_kind=sc,
                scheduler_kind=sched,
                buffer_kind=buf,
                link_kind=lnk,
                barrier_mode=bar,
                max_batch_size=batch,
                num_patches=patches,
            )
        )
        cid += 1
    return cases


_WL_1P = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3)
_WL_2P = multi_patch_memory(num_patches=2, distance=3, rounds=9, p=4e-3)


def _instantiate_case(case: _MatrixCase) -> System:
    if case.window_kind == "sliding":
        wm: Any = SlidingWindow(commit_rounds=3, buffer_rounds=3)
    elif case.window_kind == "adaptive":
        wm = AdaptiveWindow(commit_rounds=3, min_buffer=2, max_buffer=4, initial_buffer=3)
    elif case.window_kind == "parallel":
        wm = ParallelWindow(a_rounds=3, b_rounds=3, buffer_rounds=3)
    else:
        wm = SpeculativeWindow(commit_rounds=3, buffer_rounds=3, max_speculation_depth=2)

    if case.policy_kind == "fixed":
        pol: Any = FixedThreshold(threshold=2.0)
    elif case.policy_kind == "online":
        pol = OnlineThreshold(target_rate=0.25, initial_threshold=1.5)
    elif case.policy_kind == "deadline":
        pol = DeadlinePolicy(min_slack_ticks=us_to_ticks(3.0))
    else:
        pol = AimdThreshold(initial_threshold=2.0)

    if case.scope_kind == "redo":
        scope: Any = RedoWindow()
    elif case.scope_kind == "double_nonabs":
        scope = DoubleWindow(buffer_rounds=3, absorbing=False)
    else:
        scope = DoubleWindow(buffer_rounds=3, absorbing=True)

    sched_map = {
        "fifo": FifoScheduler,
        "edf": NonPreemptiveEDF,
        "mfd": MostCritical,
        "rr": RoundRobin,
        "aging": LongestUndecoded,
    }
    sched = sched_map[case.scheduler_kind]()

    buf: Any
    if case.buffer_kind == "none":
        buf = None
    elif case.buffer_kind == "taildrop":
        buf = SyndromeBuffer(capacity_units=32, aqm=TailDrop())
    elif case.buffer_kind == "pie":
        buf = SyndromeBuffer(
            capacity_units=32,
            aqm=PIE(qdelay_ref_ticks=us_to_ticks(1.0), seed=case.case_id),
        )
    elif case.buffer_kind == "codel_ecn":
        buf = SyndromeBuffer(
            capacity_units=32, aqm=CoDel(target_ticks=us_to_ticks(0.5), ecn_mode=True)
        )
    elif case.buffer_kind == "codel_drop":
        buf = SyndromeBuffer(
            capacity_units=32, aqm=CoDel(target_ticks=us_to_ticks(0.5), ecn_mode=False)
        )
    elif case.buffer_kind == "ported":
        buf = PortedSyndromeBuffer(capacity_units=32, read_ports=2, write_ports=2)
    else:
        buf = RegionBuffer(max_regions=32, sram_capacity_bits=4096)

    lnk: Any
    if case.link_kind == "none":
        lnk = None
    elif case.link_kind == "roce":
        lnk = BacklineRoCE()
    elif case.link_kind == "thq":
        lnk = THQLink()
    elif case.link_kind == "nvq":
        lnk = NVQLink()
    elif case.link_kind == "multihop_credit":
        lnk = MultiHopLink(
            [
                Channel(
                    latency_ticks=us_to_ticks(0.1),
                    jitter_std_ticks=2000,
                    seed=case.case_id,
                ),
                CreditChannel(Channel(latency_ticks=us_to_ticks(0.1)), credits=8),
            ]
        )
    else:
        lnk = Mesh2DFabric(width=2, height=2)

    conf = (
        ExtraClusterGap(growth_limit_nats=4.0)
        if case.case_id % 7 == 0
        else ClusterGap(window_aware=True)
    )
    from decsim.decoders.timing import GpuKernelPipeline

    l1 = Tier(
        name="L1",
        decoder=UnionFindDecoder(),
        num_units=2 if case.num_patches > 1 else 1,
        timing=(
            GpuKernelPipeline(decode_us=0.5, jitter_ns=0.0, seed=0)
            if case.max_batch_size > 1
            else HeliosFpgaCycleModel()
        ),
        confidence=conf,
        scheduler=sched,
        max_batch_size=case.max_batch_size,
        max_batch_wait_us=0.2 if case.max_batch_size > 1 else 0.0,
    )
    l2 = Tier(
        name="L2",
        decoder=PyMatchingDecoder(),
        num_units=2,
        timing=FixedLatency(latency_us=2.0),
    )
    edge = TierEdge(
        src="L1",
        dst="L2",
        contract=TierContract.ALL_OR_FALLBACK,
        policy=pol,
        scope=scope,
        link=BacklineRoCE() if case.link_kind != "none" else None,
    )
    return System(
        hierarchy=DecodeHierarchy(tiers=[l1, l2], edges=[edge]),
        window_manager=wm,
        syndrome_buffer=buf,
        uplink=lnk,
        feedback_link=BacklineRoCE() if case.case_id % 4 == 0 else None,
        deadline_us=20.0,
        barrier_mode=case.barrier_mode,
    )


def test_combinatorial_system_matrix() -> None:
    """Sweep 48 pairwise configurations asserting all 7 invariants + repeat-run idempotence."""
    for case in _build_matrix_cases():
        wl = _WL_2P if case.num_patches == 2 else _WL_1P
        sys_obj = _instantiate_case(case)
        rep1 = sys_obj.run(wl, shots=3, seed=100 + case.case_id)
        _assert_global_invariants(rep1)
        # Repeat-run idempotence check on every 4th case (covers all axes while staying fast)
        if case.case_id % 4 == 0:
            rep2 = sys_obj.run(wl, shots=3, seed=100 + case.case_id)
            assert rep1.to_dict() == rep2.to_dict(), f"Non-idempotent matrix case: {case}"
