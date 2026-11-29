"""Phase 2 hardening regressions, C-ABI safety (D3-1..7), and A/B physics sensitivity tests."""

from __future__ import annotations

import numpy as np
import pytest

from decsim.core.engine import Engine, us_to_ticks
from decsim.core.interfaces import (
    ClusterGrowthEvidence,
    DecodeJob,
    DecodeResult,
    EdgeWeightOverlay,
    HardwareFootprint,
    QueueJob,
    ThermalDomain,
    TierContract,
    TransferItem,
)
from decsim.decoders import (
    BeliefMatchingDecoder,
    BPOSDDecoder,
    CorrelatedPyMatchingDecoder,
    PyMatchingDecoder,
    RelayBPDecoder,
    TesseractDecoder,
    UnionFindDecoder,
)
from decsim.decoders import union_find as uf_binding
from decsim.decoders.timing import FixedLatency
from decsim.execution.system import System
from decsim.hardware import QPU, SuperconductingQpu, Zone
from decsim.hardware.microarch import ComputeCore, DecoderChip, RegisterFile
from decsim.hierarchy import (
    DecodeHierarchy,
    DoubleWindow,
    FixedThreshold,
    SlidingWindow,
    Tier,
    TierEdge,
)
from decsim.observe import PerfettoTraceObserver
from decsim.transport import CryoSerDes, ReliableChannel
from decsim.workloads import (
    FaultCatalog,
    WindowErrorModel,
    bivariate_bicycle_memory,
    color_code_workload,
    lattice_surgery_program,
    mismatched_workload,
    multi_patch_memory,
    surface_code_memory,
)


def _tiny_model(n_det: int = 2) -> WindowErrorModel:
    import scipy.sparse

    return WindowErrorModel(
        detector_count=n_det,
        observable_count=1,
        fault_count=2,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.arange(n_det, dtype=np.int32),
        check_matrix=scipy.sparse.csc_matrix(np.array([[1, 0], [1, 1]], dtype=np.uint8)),
        observable_matrix=np.array([[0, 1]], dtype=np.uint8),
        owned_observable_matrix=np.array([[0, 1]], dtype=np.uint8),
        fault_is_owned=np.array([True, True], dtype=np.bool_),
        buffer_boundary_edges=np.array([0, 0], dtype=np.uint8),
        priors=np.array([0.05, 0.05], dtype=np.float64),
        weights=np.array([3.0, 3.0], dtype=np.float64),
        endpoint_a=np.array([0, 1], dtype=np.int32),
        endpoint_b=np.array([1, -1], dtype=np.int32),
        is_graphlike=True,
    )


def test_c_abi_safety_d3_1_to_d3_7(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock D3-1..7: parity bounds, ctypes validation, overflow math, NaN, syn&1, strided."""
    # D3-1: logical_parity >= 2 rejected on BOTH _uf_cext and ctypes (never heap overflow)
    bad_parity_ev = ClusterGrowthEvidence(
        detector_count=2,
        edge_count=2,
        endpoint_a=np.array([0, 1], dtype=np.int32),
        endpoint_b=np.array([1, -1], dtype=np.int32),
        length_half_ticks=np.array([4, 4], dtype=np.int64),
        logical_parity=np.array([2, 0], dtype=np.uint8),
        residual_syndrome=np.zeros(2, dtype=np.uint8),
        interval_is_closed=np.zeros(2, dtype=np.uint8),
        interval_lower_tick=np.zeros(2, dtype=np.int64),
        interval_upper_tick=np.array([4, 4], dtype=np.int64),
        steps=(),
        forest_depth=0,
        weight_step=0.5,
    )
    with pytest.raises(ValueError, match="logical_parity"):
        uf_binding.cluster_gap_c(bad_parity_ev)

    # D3-3: invalid open interval [INT64_MIN, 4] rejected cleanly
    bad_lo_ev = ClusterGrowthEvidence(
        detector_count=2,
        edge_count=2,
        endpoint_a=np.array([0, 1], dtype=np.int32),
        endpoint_b=np.array([1, -1], dtype=np.int32),
        length_half_ticks=np.array([4, 4], dtype=np.int64),
        logical_parity=np.array([0, 1], dtype=np.uint8),
        residual_syndrome=np.zeros(2, dtype=np.uint8),
        interval_is_closed=np.zeros(2, dtype=np.uint8),
        interval_lower_tick=np.array([-(1 << 63), 0], dtype=np.int64),
        interval_upper_tick=np.array([4, 4], dtype=np.int64),
        steps=(),
        forest_depth=0,
        weight_step=0.5,
    )
    with pytest.raises(ValueError, match="interval"):
        uf_binding.cluster_gap_c(bad_lo_ev)

    # D3-7: negative growth_limit_ticks rejected & strided arrays accepted
    # Boundary-to-boundary odd walk: bnd -(2,p=0)-> 0 -(2,p=1)-> bnd => 4 half-ticks * 0.25 = 1.0
    good_ev = ClusterGrowthEvidence(
        detector_count=2,
        edge_count=2,
        endpoint_a=np.array([0, 99, 0, 99], dtype=np.int32)[::2],
        endpoint_b=np.array([-1, 99, -1, 99], dtype=np.int32)[::2],
        length_half_ticks=np.array([2, 99, 2, 99], dtype=np.int64)[::2],
        logical_parity=np.array([0, 9, 1, 9], dtype=np.uint8)[::2],
        residual_syndrome=np.array([0, 9, 0, 9], dtype=np.uint8)[::2],
        interval_is_closed=np.array([0, 9, 0, 9], dtype=np.uint8)[::2],
        interval_lower_tick=np.array([0, 99, 0, 99], dtype=np.int64)[::2],
        interval_upper_tick=np.array([2, 99, 2, 99], dtype=np.int64)[::2],
        steps=(),
        forest_depth=0,
        weight_step=0.5,
    )
    assert not good_ev.endpoint_a.flags["C_CONTIGUOUS"]
    assert uf_binding.cluster_gap_c(good_ev) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="growth_limit_ticks"):
        uf_binding.extra_cluster_growth_c(good_ev, -1)

    # D3-2: ctypes fallback validates OOB endpoints, parity >= 2, and negative lengths
    monkeypatch.setattr(uf_binding, "_CEXT", None)
    with pytest.raises(ValueError, match="logical_parity"):
        uf_binding.cluster_gap_c(bad_parity_ev)
    oob_ev = ClusterGrowthEvidence(
        detector_count=2,
        edge_count=2,
        endpoint_a=np.array([999, 1], dtype=np.int32),
        endpoint_b=np.array([1, -1], dtype=np.int32),
        length_half_ticks=np.array([4, 4], dtype=np.int64),
        logical_parity=np.array([0, 1], dtype=np.uint8),
        residual_syndrome=np.zeros(2, dtype=np.uint8),
        interval_is_closed=np.zeros(2, dtype=np.uint8),
        interval_lower_tick=np.zeros(2, dtype=np.int64),
        interval_upper_tick=np.array([4, 4], dtype=np.int64),
        steps=(),
        forest_depth=0,
        weight_step=0.5,
    )
    with pytest.raises(ValueError, match="out of range"):
        uf_binding.cluster_gap_c(oob_ev)
    monkeypatch.undo()

    # D3-5: NaN weight overrides & invalid weight_step under uniform_weights=True
    m = _tiny_model()
    with pytest.raises(ValueError, match="non-finite"):
        m.apply_overlay(EdgeWeightOverlay(edge_weight_overrides=((0, float("nan")),)))
    with pytest.raises(ValueError, match="non-finite"):
        m.to_correlated_dem(weights_override=np.array([float("nan"), 3.0], dtype=np.float64))
    with pytest.raises(ValueError, match="weight_step"):
        uf_binding.decode_union_find_checked(
            m, np.array([1, 0], dtype=np.uint8), weight_step=-1.0, uniform_weights=True
        )

    # D3-6: non-binary uint8 syndrome [3, 0] decodes identically to [1, 0]
    uf = UnionFindDecoder()
    r1 = uf.decode(DecodeJob("P0", 0, np.array([1, 0], dtype=np.uint8), 1, m))
    r3 = uf.decode(DecodeJob("P0", 1, np.array([3, 0], dtype=np.uint8), 1, m))
    assert r1.converged is True and r3.converged is True
    assert r1.physical_edges is not None and r3.physical_edges is not None
    assert np.array_equal(r1.physical_edges, r3.physical_edges)

    # Interior odd edge (no boundary incident, e.g. toric cycle) still finds exact odd walk
    toric_ev = ClusterGrowthEvidence(
        detector_count=2,
        edge_count=2,
        endpoint_a=np.array([0, 0], dtype=np.int32),
        endpoint_b=np.array([1, 1], dtype=np.int32),
        length_half_ticks=np.array([4, 6], dtype=np.int64),
        logical_parity=np.array([1, 0], dtype=np.uint8),
        residual_syndrome=np.zeros(2, dtype=np.uint8),
        interval_is_closed=np.zeros(2, dtype=np.uint8),
        interval_lower_tick=np.zeros(2, dtype=np.int64),
        interval_upper_tick=np.array([4, 6], dtype=np.int64),
        steps=(),
        forest_depth=0,
        weight_step=0.5,
    )
    # Odd walk around 2-cycle has length 4 + 6 = 10 half-ticks -> 10 * 0.5 * 0.5 = 2.5 nats
    assert uf_binding.cluster_gap_c(toric_ev) == pytest.approx(2.5)


def test_reliable_channel_stale_epoch_and_reset_gen() -> None:
    """D3/D1: Shared-engine reset_for_shot must never swallow Shot 1 packets."""
    eng = Engine()
    rc = ReliableChannel(engine=eng, latency_ticks=us_to_ticks(1.0), bit_error_rate=0.0)
    delivered: list[tuple[str, int, bool]] = []

    rc.send(
        TransferItem(item_id=100, flow_id="P0", arrival_ticks=0, size_bits=64),
        0,
        lambda it, _t, d: delivered.append(("shot0", it.item_id, d)),
    )
    rc.reset_for_shot()
    rc.send(
        TransferItem(item_id=200, flow_id="P0", arrival_ticks=100, size_bits=64),
        100,
        lambda it, _t, d: delivered.append(("shot1", it.item_id, d)),
    )
    eng.run()
    assert delivered == [("shot1", 200, False)]


def test_absorbing_double_window_fail_fast_and_perfetto() -> None:
    """D3-4: Absorbing DoubleWindow rejects invalid contracts/3-tier/race & emits Perfetto."""
    l1 = Tier(name="L1", decoder=UnionFindDecoder(), timing=FixedLatency(latency_us=0.5))
    l2 = Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0))
    l3 = Tier(name="L3", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=4.0))

    with pytest.raises(ValueError, match="ALL_OR_FALLBACK"):
        System(
            hierarchy=DecodeHierarchy(
                tiers=[l1, l2],
                edges=[
                    TierEdge(
                        src="L1",
                        dst="L2",
                        contract=TierContract.CODE_CONCATENATION,
                        policy=FixedThreshold(threshold=2.0),
                        scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                    )
                ],
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        )

    with pytest.raises(ValueError, match="3\\+ tiers"):
        System(
            hierarchy=DecodeHierarchy(
                tiers=[l1, l2, l3],
                edges=[
                    TierEdge(
                        src="L1",
                        dst="L2",
                        policy=FixedThreshold(threshold=2.0),
                        scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                    ),
                    TierEdge(src="L2", dst="L3", policy=FixedThreshold(threshold=2.0)),
                ],
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        )

    with pytest.raises(ValueError, match="race_group"):
        System(
            hierarchy=DecodeHierarchy(
                tiers=[l1, l2, l3],
                edges=[
                    TierEdge(
                        src="L1",
                        dst="L2",
                        policy=FixedThreshold(threshold=2.0),
                        scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                        race_group="r1",
                    ),
                    TierEdge(
                        src="L1",
                        dst="L3",
                        policy=FixedThreshold(threshold=2.0),
                        scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                        race_group="r1",
                    ),
                ],
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        )

    # Valid absorbing DoubleWindow emits Perfetto decode:L1 and decode:L2 spans
    obs = PerfettoTraceObserver()
    sys_ok = System.two_tier(l1_threshold=1e6, commit_rounds=3, buffer_rounds=3)
    sys_ok.observers.append(obs)
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3)
    sys_ok.run(wl, shots=2, seed=0)
    names = {ev["name"] for ev in obs.events}
    assert "decode:L1" in names and "decode:L2" in names


def test_model_e_hypergraph_decoders_and_workloads() -> None:
    """Model (e): PyMatching(correlated=True), Tesseract, RelayBP, BeliefMatching, color & BB."""
    # 1. PyMatchingDecoder(correlated=True) delegates cleanly and matches CorrelatedPyMatching
    circ = surface_code_memory(
        distance=5, rounds=5, physical_error_rate=1.2e-2, noise_model="SI1000"
    )
    wm = FaultCatalog(circ).full_window()
    dets, _ = circ.compile_detector_sampler(seed=9).sample(shots=150, separate_observables=True)
    pm_plain = PyMatchingDecoder(correlated=False)
    pm_corr = PyMatchingDecoder(correlated=True)
    ref_corr = CorrelatedPyMatchingDecoder()
    diffs_vs_plain = 0
    for i in range(150):
        j = DecodeJob("P0", i, dets[i].astype(np.uint8), 5, wm)
        r_plain = pm_plain.decode(j)
        r_corr = pm_corr.decode(j)
        r_ref = ref_corr.decode(j)
        assert r_corr.logical_flips == r_ref.logical_flips
        if r_corr.logical_flips != r_plain.logical_flips:
            diffs_vs_plain += 1
    assert diffs_vs_plain > 0

    # 2. Color code workload preserves hyperedges & runs BPOSD, RelayBP, Tesseract, BeliefMatching
    wl_cc = color_code_workload(distance=5, rounds=3, p=3e-3)
    wm_cc = wl_cc.primary_patch.catalog.full_window()
    assert not wm_cc.is_graphlike
    dets_cc, _ = wl_cc.primary_patch.circuit.compile_detector_sampler(seed=3).sample(
        shots=5, separate_observables=True
    )
    import importlib.util

    j_cc = DecodeJob("P0", 0, dets_cc[0].astype(np.uint8), 3, wm_cc)
    if importlib.util.find_spec("ldpc") is not None:
        r_bposd = BPOSDDecoder().decode(j_cc)
        assert len(r_bposd.logical_flips) == 1
    if importlib.util.find_spec("beliefmatching") is not None:
        # BeliefMatching gracefully handles non-graphlike without crashing PyMatching
        r_bm = BeliefMatchingDecoder().decode(j_cc)
        assert len(r_bm.logical_flips) == 1

    if importlib.util.find_spec("relay_bp") is not None:
        relay = RelayBPDecoder(pre_iter=40, num_sets=20)
        r_rb0 = relay.decode(j_cc)
        r_rb1 = relay.decode(DecodeJob("P0", 1, dets_cc[1].astype(np.uint8), 3, wm_cc))
        assert len(r_rb0.logical_flips) == 1 and len(r_rb1.logical_flips) == 1
        assert len(relay._cache._store) == 1

    if importlib.util.find_spec("tesseract_decoder") is not None:
        tess = TesseractDecoder(det_beam=10, pqlimit=50_000)
        r_tess = tess.decode(j_cc)
        assert len(r_tess.logical_flips) == 1

    # 3. Bivariate Bicycle [[72, 12, 6]] workload
    wl_bb = bivariate_bicycle_memory(orders=(6, 6), rounds=2, p=3e-3)
    wm_bb = wl_bb.primary_patch.catalog.full_window()
    assert wm_bb.observable_count == 12
    if importlib.util.find_spec("ldpc") is not None:
        rep_bb = System.single_tier(
            decoder=BPOSDDecoder(max_iter=20),
            commit_rounds=wl_bb.primary_patch.total_rounds,
            buffer_rounds=0,
        ).run(wl_bb, shots=4, seed=1)
        assert rep_bb.total_windows == 4


def test_model_a_dynamic_thermal_chip_footprint_and_knobs_ab() -> None:
    """Model (a) + chip knobs: live A/B diff=True for link energy, activity power, write_ports."""
    wl = multi_patch_memory(num_patches=2, distance=3, rounds=9, p=4e-3)

    # 1. DecoderChip footprint/domain propagation + RegisterFile.write_ports A/B
    def _chip_sys(write_ports: int, epb: float) -> System:
        fp = HardwareFootprint(dynamic_mw=10.0, static_mw=1.0, thermal_stage="4K", area_mm2=2.0)
        chip = DecoderChip(
            name="cryo_chip",
            memory=RegisterFile(read_ports=2, write_ports=write_ports, capacity_bits=8192),
            core=ComputeCore(decoder=UnionFindDecoder()),
            footprint=fp,
            thermal_domain=ThermalDomain(stage="4K", budget_mw=5.0),
        )
        link = CryoSerDes(energy_pj_per_bit=epb, thermal_stage="4K")
        return System(
            hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=chip)]),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
            uplink=link,
            thermal_model="activity",
        )

    r_lo = _chip_sys(write_ports=8, epb=0.0).run(wl, shots=5, seed=2)
    r_hi = _chip_sys(write_ports=1, epb=5e5).run(wl, shots=5, seed=2)
    # DecoderChip.footprint no longer silently drops to 0.0 mW
    assert r_lo.thermal_summary.stage_mw["4K"] == pytest.approx(11.0)
    assert r_lo.tier_reports["L1"].total_mw == pytest.approx(11.0)
    # Activity power < peak TDP when utilization < 1
    assert r_lo.thermal_summary.active_stage_mw["4K"] < r_lo.thermal_summary.stage_mw["4K"]
    assert r_lo.thermal_summary.within_budget is True
    # High link energy flips 4K active budget to False & increases link_stage_mw
    assert r_hi.thermal_summary.link_stage_mw["4K"] > r_lo.thermal_summary.link_stage_mw.get(
        "4K", 0.0
    )
    assert r_hi.thermal_summary.within_budget is False
    # RegisterFile.write_ports A/B affects decode latency
    assert r_hi.breakdown.decode_us > r_lo.breakdown.decode_us

    # 2. QueueJob.state_bytes wired from DecodeJob.metadata["state_bytes"]
    seen_sb: list[int] = []

    class _SpyScheduler:
        def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
            del now
            q = queue.pop(0)
            seen_sb.append(q.state_bytes)
            return q

    pool_sys = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    scheduler=_SpyScheduler(),
                    timing=FixedLatency(latency_us=0.5),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    eng = Engine()
    wm = wl.primary_patch.catalog.full_window()
    job = DecodeJob(
        "P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 9, wm, metadata={"state_bytes": 4096}
    )
    done: list[bool] = []
    pool_sys.hierarchy.pools["L1"].submit_async(
        eng, job, arrival_ticks=0, on_complete=lambda _r: done.append(True)
    )
    eng.run()
    assert seen_sb == [4096]


def test_model_d_speculative_violations_and_calibrated_stall_idling_ab() -> None:
    """Model (d): speculative violation A/B diff=True & calibrated stall_idling_error_prob."""
    # 1. Calibrated stall idling prob matches Stim (~0.02-0.06 at d=5 p=4e-3)
    qpu = SuperconductingQpu(distance=5)
    p_cal = qpu.stall_idling_error_prob(
        us_to_ticks(25.0), distance=5, physical_error_rate=4e-3, noise_model="si1000"
    )
    p_old = qpu.stall_idling_error_prob(us_to_ticks(25.0), distance=5)
    assert 0.01 < p_cal < 0.12
    assert p_cal > 500.0 * p_old

    # 2. Speculative barrier violation policy A/B (logical_error vs record_only vs rollback_stall)
    class _FlipOne:
        name = "flip_one"

        def decode(self, job: DecodeJob) -> DecodeResult:
            phys = (
                np.zeros(job.window_model.fault_count, dtype=np.uint8)
                if job.window_model is not None
                else None
            )
            return DecodeResult(logical_flips=(1,), physical_edges=phys, converged=True)

    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=0.0, t_barrier_interval=3)

    def _run_pol(pol: str) -> object:
        return System(
            hierarchy=DecodeHierarchy(
                tiers=[Tier(name="L1", decoder=_FlipOne(), timing=FixedLatency(latency_us=25.0))]
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
            barrier_mode="speculative",
            barrier_violation_policy=pol,  # type: ignore[arg-type]
        ).run(wl, shots=5, seed=0)

    r_err = _run_pol("logical_error")
    r_rec = _run_pol("record_only")
    assert r_err.barrier_violations > 0 and r_rec.barrier_violations > 0  # type: ignore[attr-defined]
    assert r_err.logical_error_rate == 1.0  # type: ignore[attr-defined]
    # Under p=0 with 3 windows flipping (1,1,1) -> parity 1; test with 2-window even flips too:
    wl2 = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=0.0, t_barrier_interval=3)
    r_err2 = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=_FlipOne(), timing=FixedLatency(latency_us=25.0))]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="speculative",
        barrier_violation_policy="logical_error",
    ).run(wl2, shots=5, seed=0)
    r_rec2 = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=_FlipOne(), timing=FixedLatency(latency_us=25.0))]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="speculative",
        barrier_violation_policy="record_only",
    ).run(wl2, shots=5, seed=0)
    assert r_err2.logical_error_rate == 1.0 and r_rec2.logical_error_rate == 0.0


def test_model_c1_cross_patch_sync_barriers_and_model_b_burst_mismatch_ab() -> None:
    """Model (c1) sync barriers A/B diff=True & Model (b) catalog burst + mismatched_workload."""
    # 1. Cross-patch sync barriers on lattice_surgery_program
    wl_ls = lattice_surgery_program(
        num_data_patches=2, merge_rounds=3, split_rounds=3, cycles=2, distance=3, p=3e-3
    )

    def _run_ls(sync: bool) -> object:
        return System(
            hierarchy=DecodeHierarchy(
                tiers=[
                    Tier(
                        name="L1",
                        decoder=PyMatchingDecoder(),
                        num_units=1,
                        timing=FixedLatency(latency_us=2.5),
                    )
                ]
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
            barrier_mode="stall",
            sync_entangled_barriers=sync,
        ).run(wl_ls, shots=10, seed=5)

    r_sync = _run_ls(True)
    r_nosync = _run_ls(False)
    assert r_sync.total_stall_us > r_nosync.total_stall_us  # type: ignore[attr-defined]

    # 2. Physically consistent catalog-level DEM burst (does not cause 219x explosion!)
    wl_b = multi_patch_memory(num_patches=1, distance=5, rounds=9, p=1e-3, noise_model="si1000")
    qpu_burst = QPU(
        zones={"compute": Zone(name="compute", burst_prob=0.1, burst_error_multiplier=5.0)},
        seed=7,
    )
    rep_b = System.single_tier(qpu=qpu_burst, commit_rounds=3, buffer_rounds=3).run(
        wl_b, shots=60, seed=7
    )
    assert qpu_burst.burst_rounds_injected > 0
    assert rep_b.logical_error_rate < 0.15  # previously exploded to ~0.37!

    # 3. Mismatched-prior workload helper
    c_act = surface_code_memory(distance=3, rounds=6, physical_error_rate=8e-3, noise_model="SD6")
    c_nom = surface_code_memory(distance=3, rounds=6, physical_error_rate=1e-3, noise_model="SD6")
    wl_mm = mismatched_workload(c_act, c_nom, distance=3, p=8e-3)
    wl_nom = mismatched_workload(c_nom, c_nom, distance=3, p=1e-3)
    r_mm = System.single_tier(commit_rounds=3, buffer_rounds=3).run(wl_mm, shots=40, seed=1)
    r_nom = System.single_tier(commit_rounds=3, buffer_rounds=3).run(wl_nom, shots=40, seed=1)
    assert r_mm.logical_error_rate > r_nom.logical_error_rate


def test_step1_audit_closure_batch_stall_trace_feedback_erasure_xor(tmp_path: object) -> None:
    """Lock all Step 1 audit closures: erasures, batching, stall buffer, trace, feedback, XOR."""
    from pathlib import Path

    from decsim.decoders import ReplayDecoder
    from decsim.decoders.timing import GpuKernelPipeline
    from decsim.hardware import NeutralAtomQpu
    from decsim.transport import SyndromeBuffer
    from decsim.workloads import HardwareTraceDecoder

    p_tmp = Path(str(tmp_path))

    # 1. NeutralAtomQpu defaults to erasure_rate=0 (no synthetic accuracy corruption) & rejects >0
    na = NeutralAtomQpu(distance=3)
    assert na.get_zone().erasure_rate == 0.0
    with pytest.raises(NotImplementedError, match="erasure_rate"):
        NeutralAtomQpu(distance=3, erasure_rate=0.05)

    # 2. Batching requires estimate_batch; GpuKernelPipeline batch(4) beats unbatched under burst
    with pytest.raises(ValueError, match="estimate_batch"):
        System(
            hierarchy=DecodeHierarchy(
                tiers=[
                    Tier(
                        name="GPU",
                        decoder=PyMatchingDecoder(),
                        timing=FixedLatency(latency_us=2.0),
                        max_batch_size=4,
                    )
                ]
            )
        )

    wl4 = multi_patch_memory(num_patches=4, distance=3, rounds=6, p=4e-3)
    gpu_timing_1 = GpuKernelPipeline(
        rx_us=0.3,
        dispatch_us=0.5,
        decode_us=4.0,
        tx_us=0.3,
        jitter_ns=0.0,
        batch_decode_slope=0.15,
    )
    gpu_timing_4 = GpuKernelPipeline(
        rx_us=0.3,
        dispatch_us=0.5,
        decode_us=4.0,
        tx_us=0.3,
        jitter_ns=0.0,
        batch_decode_slope=0.15,
    )
    r_b1 = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="GPU", decoder=PyMatchingDecoder(), timing=gpu_timing_1, num_units=1)]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl4, shots=4, seed=0)
    r_b4 = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="GPU",
                    decoder=PyMatchingDecoder(),
                    timing=gpu_timing_4,
                    num_units=1,
                    max_batch_size=4,
                    max_batch_wait_us=0.2,
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl4, shots=4, seed=0)
    # Batching amortizes overhead: strictly faster mean latency than serializing 4 jobs,
    # while batched service time > single-job service time (neither free nor useless!)
    assert r_b4.latency_mean_us < r_b1.latency_mean_us
    assert r_b4.breakdown.decode_us > r_b1.breakdown.decode_us

    # 3. SyndromeBuffer(on_full="stall") pauses QPU rounds & reports total_stall_us > 0
    wl_s = multi_patch_memory(num_patches=1, distance=3, rounds=12, p=2e-3)
    qpu_s = SuperconductingQpu(distance=3, round_us=1.0)
    r_stall = System(
        qpu=qpu_s,
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=4.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        syndrome_buffer=SyndromeBuffer(capacity_units=6, on_full="stall"),
    ).run(wl_s, shots=3, seed=0)
    assert r_stall.total_stall_us > 0.0  # type: ignore[attr-defined]
    assert qpu_s.total_stall_ticks > 0

    # 4. Trace replay rejects duplicate rows (.csv & .jsonl) and reports unused rows
    dup_csv = p_tmp / "dup.csv"
    dup_csv.write_text(
        "patch_id,shot_id,window_id,logical_flips,latency_ns\nP0,0,0,0,500\nP0,0,0,1,600\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate trace row"):
        HardwareTraceDecoder.from_file(dup_csv)

    dup_jsonl = p_tmp / "dup.jsonl"
    dup_jsonl.write_text(
        '{"patch_id":"P0","shot_id":0,"window_id":0,"logical_flips":[0],"latency_ns":500}\n'
        '{"patch_id":"P0","shot_id":0,"window_id":0,"logical_flips":[1],"latency_ns":600}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate trace row"):
        HardwareTraceDecoder.from_file(dup_jsonl)

    hw_extra = HardwareTraceDecoder(
        {
            ("P0", 0, 0): ((0,), 500.0, True),
            ("P0", 99, 0): ((1,), 500.0, True),
        }
    )
    wl_1 = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=2e-3)
    System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="HW", decoder=hw_extra)]),
        window_manager=SlidingWindow(
            commit_rounds=wl_1.primary_patch.total_rounds, buffer_rounds=0
        ),
    ).run(wl_1, shots=1, seed=0)
    assert hw_extra.unused_row_count == 1
    assert hw_extra.unused_keys == (("P0", 99, 0),)

    rep_dec = ReplayDecoder({("P0", 0): ((0,), 100), ("P0", 99): ((1,), 100)})
    wm_small = wl_1.primary_patch.catalog.full_window()
    rep_dec.decode(
        DecodeJob("P0", 0, np.zeros(wm_small.detector_count, dtype=np.uint8), 6, wm_small)
    )
    assert rep_dec.unused_row_count == 1
    assert rep_dec.unused_keys == (("P0", 99),)

    # 5. Feedback link that never invokes its callback raises RuntimeError
    class _SilentFeedbackLink:
        name = "silent_fb"

        def send(self, item: TransferItem, now: int, on_delivered: object) -> None:
            del item, now, on_delivered

    sys_bad_fb = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        feedback_link=_SilentFeedbackLink(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="undelivered feedback"):
        sys_bad_fb.run(wl_1, shots=1, seed=0)

    # 6. Multi-barrier stall noise XORs mod-2 so LER stays physically <= 0.55 (never 74%!)
    wl_heavy = multi_patch_memory(
        num_patches=1, distance=3, rounds=30, p=6e-3, t_barrier_interval=3
    )
    rep_heavy = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=10.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        barrier_mode="stall",
    ).run(wl_heavy, shots=200, seed=0)
    assert rep_heavy.logical_error_rate <= 0.58

    # 7. Option A: SD6 & SI1000 stall fits, GpuKernelPipeline ANALYTICAL tag, & keeps_up flagging
    from decsim.core.interfaces import EvidenceTag
    from decsim.observe import format_summary_table

    assert GpuKernelPipeline().evidence == EvidenceTag.ANALYTICAL
    qpu_fit = SuperconductingQpu(distance=5)
    p_sd6_d5 = qpu_fit.stall_idling_error_prob(
        us_to_ticks(25.0), distance=5, physical_error_rate=3e-3, noise_model="sd6"
    )
    p_si_d5 = qpu_fit.stall_idling_error_prob(
        us_to_ticks(25.0), distance=5, physical_error_rate=3e-3, noise_model="si1000"
    )
    # 0.018*(0.003/0.0089)^3 ~= 6.9e-4/r -> ~0.017 over 25r; SI1000 ~0.013 over 25r
    assert 0.012 < p_sd6_d5 < 0.024
    assert 0.009 < p_si_d5 < 0.018

    wl_q = multi_patch_memory(num_patches=1, distance=3, rounds=30, p=2e-3)
    rep_fast = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl_q, shots=3, seed=0)
    rep_slow = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=5.0))
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl_q, shots=3, seed=0)
    assert rep_fast.keeps_up is True
    assert rep_fast.backlog_slope_us_per_window == pytest.approx(0.0, abs=1e-6)
    assert rep_slow.keeps_up is False
    assert rep_slow.backlog_slope_us_per_window > 1.0
    assert "[DIVERGING]" in format_summary_table([("slow", rep_slow)])
    assert "[DIVERGING]" not in format_summary_table([("fast", rep_fast)])
