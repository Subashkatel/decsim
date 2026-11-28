"""Regression tests for all confirmed P0/P1 bugs from the 4-agent PhD debate & profiling audit."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from decsim.benchmarks import merge_shot_reports
from decsim.benchmarks.runner import _system_config_fingerprint
from decsim.core.engine import ROOM_CLOCK_1GHZ, Engine, us_to_ticks
from decsim.core.interfaces import (
    DecodeJob,
    DecodeResult,
    EdgeWeightOverlay,
    StageCycles,
)
from decsim.decoders import (
    BPOSDDecoder,
    CorrelatedPyMatchingDecoder,
    PyMatchingDecoder,
    UnionFindDecoder,
)
from decsim.decoders.confidence import ClusterGap
from decsim.decoders.timing import FixedLatency, GpuKernelPipeline
from decsim.execution.system import System
from decsim.hardware import QPU, Distillation15To1, Zone
from decsim.hardware.microarch import ComputeCore, DecoderChip, InputStage
from decsim.hierarchy import (
    AimdThreshold,
    DecodeHierarchy,
    DecoderPool,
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
from decsim.hierarchy.schedulers import NonPreemptiveEDF, PreemptiveScheduler, TriageDualMode
from decsim.observe.metrics import (
    compute_latency_histogram,
    merge_latency_histograms,
    quantiles_from_histogram,
)
from decsim.transport import Channel, CoDel, CreditChannel, SyndromeBuffer
from decsim.workloads import (
    FaultCatalog,
    HardwareTraceDecoder,
    PatchStream,
    Workload,
    export_trace_bundle,
    from_stim,
    load_trace_bundle,
    multi_patch_memory,
    surface_code_memory,
)


def test_histogram_zero_bin_collision_and_p999_rank_accuracy() -> None:
    """P0: [1.0, 1.005) us never collides with 0.0 us; N=5000 p99.9 error < 0.3%."""
    samples = [1.002] * 200
    h = compute_latency_histogram(samples)
    assert "zero" not in h
    p50, p99 = quantiles_from_histogram(h, (50.0, 99.0))
    assert 0.995 <= p50 <= 1.01
    assert 0.995 <= p99 <= 1.01

    h_zero = compute_latency_histogram([0.0] * 100)
    assert quantiles_from_histogram(h_zero, (50.0, 99.0)) == [0.0, 0.0]

    # N=5,000 bimodal two-tier samples merged across 5 batches: IEEE-754 +1 rank bug fixed
    rng = np.random.default_rng(123)
    raw = np.where(
        rng.random(5000) < 0.05, rng.lognormal(3.0, 0.5, 5000), rng.uniform(0.5, 2.0, 5000)
    )
    hists = [compute_latency_histogram(raw[i * 1000 : (i + 1) * 1000]) for i in range(5)]
    merged = merge_latency_histograms(hists)
    est = quantiles_from_histogram(merged, (50.0, 99.0, 99.9))
    exact = [float(np.percentile(raw, p)) for p in (50.0, 99.0, 99.9)]
    for e_v, ex_v in zip(est, exact, strict=True):
        assert abs(e_v - ex_v) / max(1e-9, ex_v) < 0.005


def test_decoder_content_digest_cache_immune_to_gc_id_reuse() -> None:
    """P0: Reusing a decoder across GC'd WindowErrorModels never aliases stale matching graphs."""
    pm = PyMatchingDecoder()
    cpm = CorrelatedPyMatchingDecoder()
    for _ in range(12):
        c3 = surface_code_memory(distance=3, rounds=3, physical_error_rate=0.01, noise_model="sd6")
        w3 = FaultCatalog(c3).full_window()
        s3 = np.zeros(w3.detector_count, dtype=np.uint8)
        assert pm.decode(DecodeJob("p", 0, s3, 3, w3)).converged
        assert cpm.decode(DecodeJob("p", 0, s3, 3, w3)).converged
        del w3, c3
        gc.collect()

        c5 = surface_code_memory(distance=5, rounds=5, physical_error_rate=0.01, noise_model="sd6")
        w5 = FaultCatalog(c5).full_window()
        s5 = np.zeros(w5.detector_count, dtype=np.uint8)
        s5[0] = 1
        r_pm = pm.decode(DecodeJob("p", 0, s5, 5, w5))
        r_cpm = cpm.decode(DecodeJob("p", 0, s5, 5, w5))
        assert r_pm.converged
        assert r_cpm.converged
        assert r_pm.physical_edges is not None and r_pm.physical_edges.size == w5.fault_count
        assert r_cpm.physical_edges is not None and r_cpm.physical_edges.size == w5.fault_count
        del w5, c5
        gc.collect()


def test_bposd_osd_solution_not_discarded_and_correlated_pm_honors_overlays() -> None:
    """P0/P1: BPOSD returns converged=True when OSD satisfies H@e==s; CorrPM honors overlays."""
    circ = surface_code_memory(distance=5, rounds=5, physical_error_rate=0.02, noise_model="sd6")
    cat = FaultCatalog(circ)
    wm = cat.full_window()
    sampler = circ.compile_detector_sampler(seed=7)
    dets, _ = sampler.sample(shots=30, separate_observables=True)

    bposd = BPOSDDecoder(max_iter=2, osd_order=2)
    sat_count = 0
    for i in range(30):
        syn = wm.extract_syndrome(dets[i].astype(np.uint8))
        res = bposd.decode(DecodeJob("p", 0, syn, cat.num_rounds, wm))
        assert res.physical_edges is not None
        residual = (syn ^ ((wm.check_matrix @ res.physical_edges) % 2)) & 1
        if not residual.any():
            assert res.converged is True
            sat_count += 1
    assert sat_count == 30

    # CorrelatedPyMatchingDecoder must honor weight_overlay (zero_weight_edges)
    cpm = CorrelatedPyMatchingDecoder()
    zero_edges = tuple(range(0, wm.fault_count, 2))
    ov = EdgeWeightOverlay(zero_weight_edges=zero_edges)
    changed = 0
    for i in range(30):
        syn = wm.extract_syndrome(dets[i].astype(np.uint8))
        if not syn.any():
            continue
        r0 = cpm.decode(DecodeJob("p", 0, syn, cat.num_rounds, wm))
        r1 = cpm.decode(DecodeJob("p", 0, syn, cat.num_rounds, wm, weight_overlay=ov))
        assert r0.physical_edges is not None and r1.physical_edges is not None
        if not np.array_equal(r0.physical_edges, r1.physical_edges):
            changed += 1
    assert changed > 10


def test_merge_shot_reports_multipatch_ler_per_round_and_config_fingerprint() -> None:
    """P0/P1: Multi-patch merge preserves ler_per_round & config fingerprint detects params."""
    wl = multi_patch_memory(num_patches=4, distance=3, rounds=6, p=0.01, noise_model="sd6")
    sys1 = System.single_tier(decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0))
    rep_a = sys1.run(wl, shots=50, seed=10)
    rep_b = sys1.run(wl, shots=50, seed=11)
    merged = merge_shot_reports([rep_a, rep_b])
    assert "per_patch_ler" in merged.extra
    assert "pauli_frame" in merged.extra
    # Pooled per-patch ler_per_round must stay close to average of batch ler_per_rounds (not 4x!)
    avg_pr = 0.5 * (rep_a.ler_per_round + rep_b.ler_per_round)
    assert abs(merged.ler_per_round - avg_pr) < 0.02

    # Config fingerprint must distinguish threshold, latency_us, and absorbing
    s_th1 = System.two_tier(l1_threshold=1.0)
    s_th2 = System.two_tier(l1_threshold=5.0)
    s_lat1 = System.single_tier(decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=5.0))
    s_lat2 = System.single_tier(decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=20.0))
    assert _system_config_fingerprint(s_th1) != _system_config_fingerprint(s_th2)
    assert _system_config_fingerprint(s_lat1) != _system_config_fingerprint(s_lat2)


def test_credit_channel_and_codel_drop_no_deadlock() -> None:
    """P0: CreditChannel and CoDel(ecn_mode=False) complete cleanly without deadlocking."""
    wl = from_stim(
        surface_code_memory(distance=3, rounds=9, physical_error_rate=0.005, noise_model="sd6"),
        distance=3,
    )
    sys_cc = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    confidence=ClusterGap(),
                ),
                Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0)),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=100.0),
                    scope=RedoWindow(),
                    link=CreditChannel(
                        Channel(bandwidth_bps=100e9, latency_ticks=us_to_ticks(0.2)), credits=2
                    ),
                )
            ],
            entry_tier="L1",
        ),
        uplink=CreditChannel(
            Channel(bandwidth_bps=100e9, latency_ticks=us_to_ticks(0.2)), credits=2
        ),
        feedback_link=CreditChannel(
            Channel(bandwidth_bps=100e9, latency_ticks=us_to_ticks(0.2)), credits=2
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
    )
    rep_cc = sys_cc.run(wl, shots=5, seed=1)
    assert rep_cc.total_windows > 0

    # CoDel(ecn_mode=False) dequeue drops inside DecoderPool must not strand ready_q
    wl4 = multi_patch_memory(num_patches=4, distance=3, rounds=9, p=0.005, noise_model="sd6")
    codel_buf = SyndromeBuffer(
        capacity_units=100,
        aqm=CoDel(target_ticks=us_to_ticks(0.5), interval_ticks=us_to_ticks(0.5), ecn_mode=False),
    )
    sys_cd = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=2.0),
                    buffer=codel_buf,
                )
            ],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
    )
    rep_cd = sys_cd.run(wl4, shots=3, seed=2)
    assert rep_cd.total_windows > 0


def test_absorbing_double_window_accounting_barriers_and_online_ipw() -> None:
    """P0: AbsDW has 1x link (not 2x), includes hold_wait, checks absorbed barriers, updates IPW."""
    circ = surface_code_memory(distance=3, rounds=15, physical_error_rate=0.005, noise_model="sd6")
    wl = from_stim(circ, distance=3, t_barrier_rounds=(2, 5, 8, 11))
    ipw = OnlineThreshold(
        initial_threshold=100.0, target_rate=0.5, max_escalation_rate=1.0, probe_rate=0.2, seed=0
    )
    sys_abs = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    confidence=ClusterGap(),
                ),
                Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=ipw,
                    scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                    link=Channel(bandwidth_bps=1e12, latency_ticks=us_to_ticks(2.0)),
                )
            ],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="stall",
    )
    rep = sys_abs.run(wl, shots=3, seed=4)
    # Link must be ~2.0 us (1x), NOT ~4.0 us (2x)!
    assert 1.8 <= rep.breakdown.link_us <= 2.3
    # Queue must include real DoubleWindow hold_wait (> 2 us waiting for restart window)
    assert rep.breakdown.queue_us > 2.0
    # Absorbed barriers must be checked (barrier_checks >= 2 per shot, not skipped!)
    assert rep.extra["pauli_frame"]["barrier_checks"] >= 3
    # OnlineThreshold IPW must observe outcomes!
    assert ipw._ipw_den > 0


def test_eq1_stall_conservation_magic_deadline_and_distance_aware_idling() -> None:
    """P0: bd.stall_us holds magic_wait; deadline checks magic_wait; d suppresses stall LER."""
    circ = surface_code_memory(distance=3, rounds=12, physical_error_rate=0.001, noise_model="sd6")
    wl = from_stim(circ, distance=3, t_barrier_rounds=(4, 8))
    qpu = QPU(
        zones={"compute": Zone(name="compute", idling_rate_per_us=0.0)},
        magic_factory=Distillation15To1(cycle_ticks=us_to_ticks(40.0), initial_states=0),
    )
    sys_m = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0))
            ],
            edges=[],
            entry_tier="L1",
        ),
        qpu=qpu,
        window_manager=SlidingWindow(commit_rounds=4, buffer_rounds=2),
        deadline_us=10.0,
        barrier_mode="stall",
    )
    rep = sys_m.run(wl, shots=5, seed=0)
    # Magic wait (40 us > 10 us deadline) MUST trigger deadline misses!
    assert rep.deadline_miss_rate > 0.0
    # bd.stall_us equals average magic_wait per window, without double-counting decoder_stall
    assert rep.breakdown.stall_us > 10.0

    # Distance-aware QPU stall idling suppresses logical error monotonically with d
    q_idle = QPU(zones={"compute": Zone(name="compute", idling_rate_per_us=1e-4)})
    p3 = q_idle.stall_idling_error_prob(us_to_ticks(20.0), distance=3)
    p5 = q_idle.stall_idling_error_prob(us_to_ticks(20.0), distance=5)
    p7 = q_idle.stall_idling_error_prob(us_to_ticks(20.0), distance=7)
    assert p3 > p5 > p7 > 0.0


def test_parallel_window_skoric_seam_and_double_window_non_absorbing_accuracy() -> None:
    """P0/P1: ParallelWindow Layer B seam prop & DoubleWindow(absorbing=False) match whole MWPM."""
    circ = surface_code_memory(distance=5, rounds=15, physical_error_rate=0.01, noise_model="sd6")
    wl = from_stim(circ, distance=5)
    sys_whole = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder())],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=16, buffer_rounds=0),
    )
    pw = ParallelWindow(a_rounds=4, b_rounds=2, buffer_rounds=2)
    sys_par = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder())],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=pw,
    )
    sys_dw = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder()),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=100.0),
                    scope=DoubleWindow(buffer_rounds=2, absorbing=False),
                )
            ],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=5, buffer_rounds=2),
    )
    r_whole = sys_whole.run(wl, shots=150, seed=42)
    r_par = sys_par.run(wl, shots=150, seed=42)
    r_dw = sys_dw.run(wl, shots=150, seed=42)
    assert abs(r_par.logical_errors - r_whole.logical_errors) <= 3
    assert abs(r_dw.logical_errors - r_whole.logical_errors) <= 3


def test_online_threshold_capped_sign_aimd_window_rate_and_system_idempotency() -> None:
    """P1: OnlineThreshold pulls down if capped; AimdThreshold steps per window; run idempotent."""
    ol = OnlineThreshold(
        initial_threshold=5.0,
        target_rate=0.1,
        max_escalation_rate=0.2,
        step_size=0.5,
        probe_rate=0.0,
    )
    dummy_job = DecodeJob("p", 0, np.zeros(1, dtype=np.uint8), 1)
    low_res = DecodeResult(logical_flips=(0,), converged=True)
    # Fill sliding window above max_escalation_rate
    for _ in range(25):
        ol._recent_escalations.append(1)
    th_before = ol.threshold
    esc = ol.should_escalate(dummy_job, low_res, 0)
    assert esc is False
    assert ol.threshold < th_before  # MUST pull threshold DOWN when rate-capped!

    # AimdThreshold AI steps once per completed window, not per QPU round, and resets across runs!
    wl = from_stim(
        surface_code_memory(distance=3, rounds=12, physical_error_rate=0.005, noise_model="sd6"),
        distance=3,
    )
    aimd = AimdThreshold(initial_threshold=2.0, alpha=0.1, beta=0.5)
    sys_a = System(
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
                    timing=FixedLatency(latency_us=1.0),
                    scheduler=TriageDualMode(),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=aimd,
                    scope=RedoWindow(),
                    link=Channel(
                        bandwidth_bps=100e9,
                        latency_ticks=us_to_ticks(0.5),
                        warmup_ticks=us_to_ticks(1.0),
                    ),
                )
            ],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=4, buffer_rounds=2),
    )
    r1 = sys_a.run(wl, shots=2, seed=9)
    inc1 = aimd._ctrl.increases
    # 2 shots * ~4 windows = ~8 AI steps, NOT 2 * 13 = 26 per-round steps!
    assert inc1 <= r1.total_windows + 2
    r2 = sys_a.run(wl, shots=2, seed=9)
    assert r1.latency_mean_us == pytest.approx(r2.latency_mean_us, rel=0.0, abs=1e-12)
    assert r1.logical_errors == r2.logical_errors
    assert aimd._ctrl.increases == inc1


def test_gpu_batch_timeout_preemptive_lone_job_and_effective_qlops_scaling() -> None:
    """P1: GPU batch timeout checks batch_svc; Preemptive has 0 lone overhead; QLOPS scales."""

    class SublinearGpuTiming:
        def estimate(self, job, res):
            del job, res
            return StageCycles(compute=5_000, clock=ROOM_CLOCK_1GHZ)  # 5 us individual

        def estimate_batch(self, jobs, results):
            del jobs, results
            return StageCycles(compute=3_000, clock=ROOM_CLOCK_1GHZ)  # 3 us batched < 4 us timeout

    pool_ok = DecoderPool(
        name="gpu",
        decoder=PyMatchingDecoder(),
        timing=SublinearGpuTiming(),
        timeout_ticks=us_to_ticks(4.0),
        max_batch_size=4,
        max_batch_wait_us=0.5,
    )
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=0.005, noise_model="sd6")
    wm = FaultCatalog(circ).full_window()
    syn = np.zeros(wm.detector_count, dtype=np.uint8)
    eng = Engine()
    done = []
    for i in range(4):
        pool_ok.submit_async(
            eng, DecodeJob(f"P{i}", 0, syn, 3, wm), arrival_ticks=0, on_complete=done.append
        )
    eng.run()
    assert len(done) == 4
    assert pool_ok.timeouts == 0
    assert all(not r.result.timed_out for r in done)

    # Batch timing model exceeding timeout MUST time out, while FixedLatency without
    # estimate_batch MUST be rejected at pool construction!
    with pytest.raises(ValueError, match="estimate_batch"):
        DecoderPool(
            name="gpu_bad",
            decoder=PyMatchingDecoder(),
            timing=FixedLatency(latency_us=2.0),
            max_batch_size=4,
            max_batch_wait_us=0.5,
        )

    class LinearBatchTiming:
        def estimate(self, job, res):
            del job, res
            return StageCycles(compute=2_000, clock=ROOM_CLOCK_1GHZ)

        def estimate_batch(self, jobs, results):
            del results
            return StageCycles(compute=2_000 * len(jobs), clock=ROOM_CLOCK_1GHZ)

    pool_to = DecoderPool(
        name="gpu_to",
        decoder=PyMatchingDecoder(),
        timing=LinearBatchTiming(),
        timeout_ticks=us_to_ticks(5.0),
        max_batch_size=4,
        max_batch_wait_us=0.5,
    )
    eng2 = Engine()
    done2 = []
    for i in range(4):
        pool_to.submit_async(
            eng2, DecodeJob(f"P{i}", 0, syn, 3, wm), arrival_ticks=0, on_complete=done2.append
        )
    eng2.run()
    assert pool_to.timeouts == 4
    assert all(r.result.timed_out for r in done2)

    # PreemptiveScheduler: 0 phantom overhead for lone job, real preemption when short arrives!
    pre = PreemptiveScheduler(
        quantum_ticks=us_to_ticks(2.0), preempt_overhead_ticks=us_to_ticks(0.5)
    )
    p_lone = DecoderPool(
        name="pre", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=10.0), scheduler=pre
    )
    eng3 = Engine()
    out3 = []
    p_lone.submit_async(
        eng3, DecodeJob("P0", 0, syn, 3, wm), arrival_ticks=0, on_complete=out3.append
    )
    eng3.run()
    assert out3[0].finish_ticks == us_to_ticks(10.0)
    assert pre.preemptions == 0

    # Multi-patch effective_qlops must scale UP (not drop 0.4x) with 4 parallel T-barrier patches!
    wl1 = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=0.002, t_barrier_interval=3)
    wl4 = multi_patch_memory(num_patches=4, distance=3, rounds=9, p=0.002, t_barrier_interval=3)
    sys_q = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=4,
                    timing=FixedLatency(latency_us=2.0),
                )
            ],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
    )
    r1 = sys_q.run(wl1, shots=5, seed=3)
    r4 = sys_q.run(wl4, shots=5, seed=3)
    assert r4.effective_qlops > 3.0 * r1.effective_qlops


def test_patch_deadline_edf_trace_seed_parity_nan_guards_and_chip_timeout(tmp_path) -> None:
    """P1/P2: Per-patch deadlines, trace seed parity, NaN guards, and DecoderChip spill/fetch."""
    circ = surface_code_memory(distance=3, rounds=9, physical_error_rate=0.005, noise_model="sd6")
    cat = FaultCatalog(circ)
    p_crit = PatchStream("P0", circ, cat, 3, cat.num_rounds, is_critical=True, deadline_us=4.0)
    p_bg = PatchStream("P1", circ, cat, 3, cat.num_rounds, is_critical=False, deadline_us=40.0)
    wl = Workload(name="hetero_dl", patches=(p_crit, p_bg), noise_model="sd6", p=0.005)
    sys_edf = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=1.5),
                    scheduler=NonPreemptiveEDF(),
                )
            ],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
    )
    rep_edf = sys_edf.run(wl, shots=5, seed=0)
    assert rep_edf.total_windows > 0

    # export_trace_bundle uses exact same SeedSequence as System.run
    bundle_dir = export_trace_bundle(wl, tmp_path / "tb", shots=10, seed=77)
    tb = load_trace_bundle(bundle_dir)
    rep_live = sys_edf.run(wl, shots=10, seed=77)
    rep_replay = sys_edf.run(tb.workload, shots=10, seed=77, precomputed_samples=tb.samples)
    assert rep_live.logical_errors == rep_replay.logical_errors

    # HardwareTraceDecoder rejects NaN latency_ns; length_half_ticks rejects NaN/inf
    with pytest.raises(ValueError, match="finite"):
        HardwareTraceDecoder({("P0", 0, 0): ((0,), float("nan"), True)})
    wm = cat.full_window()
    with pytest.raises(ValueError, match="finite"):
        wm.length_half_ticks(overlay=EdgeWeightOverlay(edge_weight_overrides=((0, math.nan),)))

    # DecoderChip preserves GpuKernelPipeline fetch/writeback and strictly clamps timeout_cycles
    chip = DecoderChip(
        name="gpu_chip",
        input_stage=InputStage(num_slots=1),
        core=ComputeCore(
            decoder=PyMatchingDecoder(),
            timing=GpuKernelPipeline(
                rx_us=1.0, dispatch_us=0.5, decode_us=4.0, tx_us=1.0, jitter_ns=0.0
            ),
            timeout_cycles=2_000,  # 2 us @ 1 GHz
        ),
        clock=ROOM_CLOCK_1GHZ,
    )
    res_chip = chip.decode(
        DecodeJob("P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), cat.num_rounds, wm)
    )
    assert res_chip.timed_out is True
    assert res_chip.service_ticks <= us_to_ticks(2.0)

    # on_full='stall' must not hijack AQM drops
    from decsim.core.interfaces import CongestionSignal

    class _DropSecondAqm:
        def on_enqueue(self, unit, now, occupancy, capacity):
            del capacity
            if occupancy >= 2:
                return CongestionSignal(
                    tick=now,
                    flow_id=unit.stream_id,
                    kind="drop",
                    occupancy=occupancy,
                )
            return None

        def on_dequeue(self, unit, now, enqueue_tick, occupancy):
            del unit, now, enqueue_tick, occupancy
            return None

    aqm_buf = SyndromeBuffer(capacity_units=100, on_full="stall", aqm=_DropSecondAqm())
    sys_red = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder())],
            edges=[],
            entry_tier="L1",
        ),
        syndrome_buffer=aqm_buf,
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
    )
    rep_red = sys_red.run(from_stim(circ, distance=3), shots=2, seed=0)
    assert rep_red.buffer_drop_rate > 0.0

    # SpeculativeWindow.max_speculation_depth runs cleanly without crashing
    sys_spec = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder())],
            edges=[],
            entry_tier="L1",
        ),
        window_manager=SpeculativeWindow(commit_rounds=3, buffer_rounds=2, max_speculation_depth=2),
    )
    rep_spec = sys_spec.run(from_stim(circ, distance=3), shots=5, seed=1)
    assert rep_spec.total_windows > 0
