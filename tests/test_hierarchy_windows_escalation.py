"""Tests for L1/L2/L3 DecodeHierarchy DAG, all 5 TierContracts, racing, windows, and escalation."""

from __future__ import annotations

import numpy as np
import pytest

from decsim.buffers import SyndromeBuffer
from decsim.confidence import ClusterGap
from decsim.decoders import LazyDecoder, PyMatchingDecoder, UnionFindDecoder
from decsim.dem import FaultCatalog, surface_code_memory
from decsim.engine import us_to_ticks
from decsim.escalation import (
    AimdController,
    AimdThreshold,
    ClusterHaloScope,
    DeadlinePolicy,
    DoubleWindow,
    FixedThreshold,
    KeepTable,
    OnlineThreshold,
    RedoWindow,
    jain_fairness_index,
)
from decsim.hierarchy import CommitStage, DecodeHierarchy, Tier, TierEdge
from decsim.interfaces import (
    BufferUnit,
    CongestionSignal,
    DecodeJob,
    DecodeResult,
    SoftConfidence,
    TierContract,
)
from decsim.pauli_frame import PauliFrame
from decsim.timing import FixedLatency
from decsim.windows import (
    AdaptiveWindow,
    ParallelWindow,
    RoundRetention,
    SlidingWindow,
    SpeculativeVerifier,
)


def test_hierarchy_dag_cycle_rejection() -> None:
    t1 = Tier(name="L1", decoder=UnionFindDecoder())
    t2 = Tier(name="L2", decoder=PyMatchingDecoder())
    with pytest.raises(ValueError, match="acyclic"):
        DecodeHierarchy(
            tiers=[t1, t2],
            edges=[TierEdge(src="L1", dst="L2"), TierEdge(src="L2", dst="L1")],
        )


def test_hierarchy_all_five_tier_contracts_and_parallel_racing() -> None:
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=6e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    sampler = circ.compile_detector_sampler(seed=19)
    dets, _ = sampler.sample(shots=30, separate_observables=True)
    # Pick a shot with non-empty syndrome
    syn = next(d.astype(np.uint8) for d in dets if d.any())
    job = DecodeJob(stream_id="P0", window_id=0, syndrome=syn, num_rounds=6, window_model=wm)

    # 1. ALL_OR_FALLBACK + 3-tier L1 -> L2 -> L3
    h3 = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=UnionFindDecoder(),
                timing=FixedLatency(latency_us=0.2),
                confidence=ClusterGap(),
            ),
            Tier(
                name="L2",
                decoder=UnionFindDecoder(),
                timing=FixedLatency(latency_us=1.0),
                confidence=ClusterGap(),
            ),
            Tier(name="L3", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=5.0)),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                contract=TierContract.ALL_OR_FALLBACK,
                policy=FixedThreshold(threshold=1e9),
            ),
            TierEdge(
                src="L2",
                dst="L3",
                contract=TierContract.ALL_OR_FALLBACK,
                policy=FixedThreshold(threshold=1e9),
            ),
        ],
    )
    out3 = h3.process_window(job, arrival_ticks=0)
    assert out3.escalated_tiers == ("L2", "L3")
    assert out3.final_tier == "L3"

    # 2. RESIDUAL_SYNDROME (L1 Lazy residual -> L2 UF XOR)
    h_res = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=LazyDecoder(emit_residual_on_fail=True),
                timing=FixedLatency(latency_us=0.05),
            ),
            Tier(name="L2", decoder=UnionFindDecoder(), timing=FixedLatency(latency_us=0.5)),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                contract=TierContract.RESIDUAL_SYNDROME,
                policy=FixedThreshold(threshold=1e9),
            ),
        ],
    )
    out_res = h_res.process_window(job, arrival_ticks=0)
    assert len(out_res.final_result.logical_flips) == 1

    # 3. PRIOR_STEERING (L1 passes updated_weights / confidence metadata to L2)
    seen_meta: list[dict] = []

    class _SteeredL2:
        name = "steered_l2"

        def decode(self, j: DecodeJob) -> DecodeResult:
            seen_meta.append(dict(j.metadata))
            return PyMatchingDecoder().decode(j)

    h_prior = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
            Tier(name="L2", decoder=_SteeredL2()),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                contract=TierContract.PRIOR_STEERING,
                policy=FixedThreshold(threshold=1e9),
            ),
        ],
    )
    h_prior.process_window(job, arrival_ticks=0)
    assert seen_meta and "upstream_confidence" in seen_meta[0]

    # 4. TIMEOUT_FALLBACK (L1 aborts at timeout_ticks -> hands off to L2)
    h_to = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=UnionFindDecoder(),
                timing=FixedLatency(latency_us=10.0),
                timeout_ticks=us_to_ticks(1.0),
            ),
            Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0)),
        ],
        edges=[TierEdge(src="L1", dst="L2", contract=TierContract.TIMEOUT_FALLBACK)],
    )
    out_to = h_to.process_window(job, arrival_ticks=0)
    assert out_to.records[0].result.timed_out
    assert out_to.final_tier == "L2"

    # 5. CODE_CONCATENATION (Inner L1 logical outputs -> Outer L2 code decoder)
    outer_syns: list[np.ndarray] = []

    class _OuterCodeDecoder:
        name = "outer_ldpc"

        def decode(self, j: DecodeJob) -> DecodeResult:
            outer_syns.append(j.syndrome.copy())
            return DecodeResult(logical_flips=(int(j.syndrome.sum() % 2),), converged=True)

    h_concat = DecodeHierarchy(
        tiers=[
            Tier(name="inner_L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
            Tier(name="outer_L2", decoder=_OuterCodeDecoder()),
        ],
        edges=[TierEdge(src="inner_L1", dst="outer_L2", contract=TierContract.CODE_CONCATENATION)],
    )
    out_c = h_concat.process_window(job, arrival_ticks=0)
    assert out_c.final_tier == "outer_L2"
    assert len(outer_syns) == 1 and outer_syns[0].size == wm.observable_count

    # 6. PARALLEL RACING (`race_group`): fast racer beats slow racer
    h_race = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
            Tier(name="L2_slow", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=8.0)),
            Tier(name="L2_fast", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.5)),
        ],
        edges=[
            TierEdge(
                src="L1", dst="L2_slow", policy=FixedThreshold(threshold=1e9), race_group="r1"
            ),
            TierEdge(
                src="L1", dst="L2_fast", policy=FixedThreshold(threshold=1e9), race_group="r1"
            ),
        ],
    )
    out_r = h_race.process_window(job, arrival_ticks=0)
    assert out_r.final_tier == "L2_fast"


def test_windows_parallel_seam_adaptive_speculative_and_retention() -> None:
    # Sliding
    sw = SlidingWindow(commit_rounds=3, buffer_rounds=3).plan_windows(12)
    assert sw[0].commit_start == 0 and sw[0].commit_end == 3 and sw[0].end_round == 6
    assert sw[-1].is_final and sw[-1].commit_end == 12

    # Parallel A/B + dynamic switching + seam re-decode
    pw = ParallelWindow(a_rounds=4, b_rounds=2, buffer_rounds=2, switch_backlog_rounds=6)
    assert pw.should_switch_to_parallel(8) is True
    assert pw.should_switch_to_parallel(2) is False
    specs = pw.plan_windows(14)
    a_wins = [s for s in specs if s.kind == "parallel_a"]
    b_wins = [s for s in specs if s.kind == "parallel_b"]
    assert all(len(w.depends_on) == 0 for w in a_wins)
    assert all(len(w.depends_on) >= 1 for w in b_wins)
    redecode = pw.build_seam_redecode(a_wins[1], total_rounds=14, new_window_id=99)
    assert redecode.kind == "seam_redecode"
    assert (
        redecode.start_round <= a_wins[1].start_round and redecode.end_round >= a_wins[1].end_round
    )

    # AdaptiveWindow hypertuner
    aw = AdaptiveWindow(commit_rounds=3, min_buffer=1, max_buffer=5, initial_buffer=3)
    assert aw.observe_confidence(0.5) == 4  # expands on low confidence
    assert aw.observe_confidence(6.0) == 3  # contracts on high confidence
    assert aw.expansions == 1 and aw.contractions == 1

    # SpeculativeVerifier: propagating_only_restart + temporal/spatial blast radius
    sv = SpeculativeVerifier(propagating_only_restart=True)
    sv.register(
        0,
        "P0",
        predicted_boundary=(0,),
        speculation_depth=1,
        entangled_patches=("P1",),
        unconfirmed_input=True,
    )
    sv.register(1, "P1", predicted_boundary=(0,), speculation_depth=2, entangled_patches=("P2",))
    # Non-propagating mismatch -> no restart!
    o_local = sv.verify(0, actual_boundary=(1,), propagates=False)
    assert not o_local.matched and not o_local.restarted and o_local.temporal_blast_radius == 0
    # Propagating mismatch -> squashes downstream & measures temporal/spatial blast radius
    sv2 = SpeculativeVerifier(propagating_only_restart=True)
    sv2.register(0, "P0", predicted_boundary=(0,), entangled_patches=("P1",))
    sv2.register(1, "P1", predicted_boundary=(0,), entangled_patches=("P2",))
    o_prop = sv2.verify(0, actual_boundary=(1,), propagates=True)
    assert (
        o_prop.restarted and o_prop.temporal_blast_radius == 2 and o_prop.spatial_blast_radius == 3
    )

    # RoundRetention: pin_until_landed vs shadow_stream
    prim1 = SyndromeBuffer(capacity_units=16)
    ret_pin = RoundRetention(prim1, mode="pin_until_landed")
    key = ("P0", 0)
    ret_pin.ingest(BufferUnit(key, "P0", 32, 0), now=0)
    ret_pin.pin([key], holder_tier="L1", window_id=0)
    ret_pin.pin([key], holder_tier="L2", window_id=0)
    ret_pin.release([key], holder_tier="L1", window_id=0, now=10)
    assert prim1.contains(key)  # still pinned by L2!
    ret_pin.release([key], holder_tier="L2", window_id=0, now=20)
    assert not prim1.contains(key)

    prim2 = SyndromeBuffer(capacity_units=16)
    shad2 = SyndromeBuffer(capacity_units=16)
    ret_sh = RoundRetention(prim2, mode="shadow_stream", shadow_buffer=shad2)
    ret_sh.ingest(BufferUnit(key, "P0", 32, 0), now=0)
    ret_sh.pin([key], holder_tier="L1", window_id=0)
    ret_sh.pin([key], holder_tier="L2", window_id=0)
    ret_sh.release([key], holder_tier="L1", window_id=0, now=10)
    assert not prim2.contains(key)  # freed on-chip SRAM immediately!
    assert shad2.contains(key)  # preserved in shadow DRAM for L2!


def test_escalation_scopes_toshio_ipw_pinpoint_deadline_and_aimd() -> None:
    # Redo vs DoubleWindow (r_strong = r_com + 2 * r_buf)
    redo = RedoWindow().build_slice(
        start_round=3, end_round=9, commit_start=3, commit_end=6, total_rounds=15
    )
    dbl = DoubleWindow(buffer_rounds=3).build_slice(
        start_round=3, end_round=9, commit_start=3, commit_end=6, total_rounds=15
    )
    assert redo.num_rounds == 6
    assert dbl.start_round == 0 and dbl.end_round == 9 and dbl.num_rounds == 9  # 3 + 2*3

    # ClusterHaloScope 3D bounding box + stitching
    halo = ClusterHaloScope(halo_spatial=1.5, halo_temporal=1)
    coords = np.array([[0, 0, 0], [1, 0, 0], [10, 10, 5]], dtype=np.float64)
    syn = np.array([1, 0, 0], dtype=np.uint8)
    selected = halo.select_detectors(syn, coords)
    assert selected == (0, 1)  # excludes distant node 2
    assert halo.stitch_flips((1, 0), (1, 1)) == (0, 1)

    # Pinpoint KeepTable + CommitStage XOR delta reconciliation
    kt = KeepTable()
    pf = PauliFrame(num_observables=1)
    cs = CommitStage(pf, keep_table=kt)
    cs.commit_provisional("P0", 0, (1,), now=0, escalated=True)
    assert pf.get_frame("P0") == (1,)
    cs.commit_final("P0", 0, (0,), now=100)
    assert pf.get_frame("P0") == (0,) and kt.repairs == 1

    # Toshio OnlineThreshold IPW + Theorem 1 rate cap
    ot = OnlineThreshold(
        initial_threshold=5.0,
        target_rate=0.15,
        max_escalation_rate=0.20,
        probe_rate=0.10,
        window_size=100,
        seed=7,
    )
    dummy_job = DecodeJob(
        stream_id="P0", window_id=0, syndrome=np.zeros(4, dtype=np.uint8), num_rounds=3
    )
    for i in range(150):
        res = DecodeResult(
            logical_flips=(0,),
            converged=True,
            confidence=SoftConfidence(score=float(i % 5), method="cg"),
        )
        esc = ot.should_escalate(dummy_job, res, now=i * 1000)
        ot.observe_outcome(
            escalated=esc, probed=(ot.last_propensity == 0.10), disagreed=(i % 10 == 0)
        )
    assert ot.empirical_escalation_rate <= 0.25
    assert ot.ipw_disagreement_estimate >= 0.0

    # DART-Q DeadlinePolicy sheds when slack < min_slack
    dp = DeadlinePolicy(threshold=5.0, min_slack_ticks=us_to_ticks(3.0))
    tight_job = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(4, dtype=np.uint8),
        num_rounds=3,
        deadline_ticks=us_to_ticks(5.0),
    )
    low_res = DecodeResult(
        logical_flips=(0,), converged=True, confidence=SoftConfidence(score=0.5, method="cg")
    )
    assert dp.should_escalate(tight_job, low_res, now=us_to_ticks(1.0)) is True
    assert dp.should_escalate(tight_job, low_res, now=us_to_ticks(3.0)) is False
    assert dp.deadline_sheds == 1

    # Chiu-Jain (1989) AIMD converges Jain's fairness index monotonically toward 1.0
    c1 = AimdController(initial_rate=10.0, alpha=0.5, beta=0.5)
    c2 = AimdController(initial_rate=1.0, alpha=0.5, beta=0.5)
    j0 = jain_fairness_index([c1.rate, c2.rate])
    for _ in range(30):
        congested = (c1.rate + c2.rate) > 10.0
        c1.step(congested=congested)
        c2.step(congested=congested)
    j_end = jain_fairness_index([c1.rate, c2.rate])
    assert j_end > j0 and j_end > 0.99

    at = AimdThreshold(initial_threshold=4.0, alpha=0.1, beta=0.5)
    at.on_congestion(CongestionSignal(tick=0, flow_id="S0", kind="ecn_mark"))
    assert abs(at.threshold - 2.0) < 1e-9


def test_v1_parity_folding_absorbing_double_window_pair_compare_and_detection_event() -> None:
    """Verify folding, absorbing DoubleWindow, PairCompareCount, and DetectionEventTime."""
    from decsim.benchmarks.config import load_system_config
    from decsim.decoders import CorrelatedPyMatchingDecoder
    from decsim.escalation import decibels_to_nats, nats_to_decibels
    from decsim.system import System
    from decsim.timing import DetectionEventTime, PairCompareCount
    from decsim.workloads import from_stim

    # 1. dB <-> nats conversion & FixedThreshold(threshold_db=20.0)
    nats_20 = decibels_to_nats(20.0)
    assert abs(nats_to_decibels(nats_20) - 20.0) < 1e-12
    assert abs(FixedThreshold(threshold_db=20.0).threshold - nats_20) < 1e-12

    # 2. Final-layer folding & SlidingWindow(flush vs lookahead)
    circ = surface_code_memory(distance=3, rounds=12, physical_error_rate=5e-3, noise_model="SD6")
    cat_unfolded = FaultCatalog(circ)
    cat_folded = FaultCatalog(circ, round_count=12)
    assert cat_folded.num_rounds == 12
    assert cat_unfolded.num_rounds == 13
    w_flush = SlidingWindow(commit_rounds=3, buffer_rounds=3, terminal_policy="flush").plan_windows(
        12
    )
    w_look = SlidingWindow(
        commit_rounds=3, buffer_rounds=3, terminal_policy="lookahead"
    ).plan_windows(12)
    assert len(w_flush) == 3 and w_flush[-1].commit_end == 12
    assert len(w_look) == 4 and w_look[-1].commit_start == 9

    # 3. Toshio absorbing DoubleWindow + PairCompareCount + DetectionEventTime end-to-end
    wl = from_stim(circ, name="d3_r12", distance=3, round_count=12)
    dets, obs = circ.compile_detector_sampler(seed=11).sample(shots=25, separate_observables=True)
    dets_u8 = dets.astype(np.uint8)
    obs_u8 = obs.astype(np.uint8)

    sys_weak = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(weight_step=1.0),
                    timing=PairCompareCount.riverlane_2ghz_asic(),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3, terminal_policy="flush"),
    )
    rep_weak = sys_weak.run(wl, shots=25, seed=0, precomputed_samples={"P0": (dets_u8, obs_u8)})
    assert rep_weak.latency_mean_us > 0.0

    sys_abs_never = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(weight_step=1.0),
                    timing=PairCompareCount.riverlane_2ghz_asic(),
                    confidence=ClusterGap(),
                ),
                Tier(
                    name="L2",
                    decoder=CorrelatedPyMatchingDecoder(),
                    timing=DetectionEventTime.epyc_9654_correlated(5),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    contract=TierContract.ALL_OR_FALLBACK,
                    policy=FixedThreshold(threshold=-1.0),
                    scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3, terminal_policy="flush"),
    )
    rep_never = sys_abs_never.run(
        wl, shots=25, seed=0, precomputed_samples={"P0": (dets_u8, obs_u8)}
    )
    assert rep_never.logical_errors == rep_weak.logical_errors
    assert rep_never.tier_reports["L2"].jobs_executed == 0

    sys_abs_20db = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(weight_step=1.0),
                    timing=PairCompareCount.riverlane_2ghz_asic(),
                    confidence=ClusterGap(),
                ),
                Tier(
                    name="L2",
                    decoder=CorrelatedPyMatchingDecoder(),
                    timing=DetectionEventTime.epyc_9654_correlated(5),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    contract=TierContract.ALL_OR_FALLBACK,
                    policy=FixedThreshold(threshold_db=20.0),
                    scope=DoubleWindow(buffer_rounds=3, absorbing=True),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3, terminal_policy="flush"),
    )
    rep_20db = sys_abs_20db.run(wl, shots=25, seed=0, precomputed_samples={"P0": (dets_u8, obs_u8)})
    assert rep_20db.tier_reports["L2"].jobs_executed > 0
    # Absorbing double windows reduce total L1 jobs compared to non-absorbing 25 * 3 = 75
    assert rep_20db.tier_reports["L1"].jobs_executed < 25 * 3

    # 4. Declarative config loader supports pair_compare and detection_event timing
    name_cfg, sys_cfg = load_system_config(
        {
            "name": "paper_18nov_v3",
            "tiers": [
                {
                    "name": "L1",
                    "decoder": {"type": "union_find", "weight_step": 1.0},
                    "timing": {"type": "pair_compare"},
                    "confidence": "cluster_gap",
                },
                {
                    "name": "L2",
                    "decoder": "correlated_pymatching",
                    "timing": {"type": "detection_event", "epyc_distance": 5},
                },
            ],
            "edges": [
                {
                    "src": "L1",
                    "dst": "L2",
                    "policy": {"type": "fixed_threshold", "threshold_db": 20.0},
                    "scope": {"type": "double_window", "buffer_rounds": 3, "absorbing": True},
                }
            ],
        }
    )
    assert name_cfg == "paper_18nov_v3"
    rep_cfg = sys_cfg.run(
        wl, shots=5, seed=0, precomputed_samples={"P0": (dets_u8[:5], obs_u8[:5])}
    )
    assert rep_cfg.num_shots == 5 and rep_cfg.latency_mean_us > 0.0
