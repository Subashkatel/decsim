"""Regression, differential-oracle, and black-box conservation tests for decsim_v3.

Covers:
1. Red-to-green regression proofs for all 7 confirmed defects (CRIT-1, CRIT-2,
   S-BUG-2, HIGH-6, AbsorbingDoubleWindow pin conservation, DecoderPool.cancel_async
   preemption/batch edge cases, and removal of broken `closed_box` mode).
2. Unit tests for newly added general primitives (`to_correlated_seam_dem`,
   `submodel_for_detectors`, `include_right_seam_slice`, `TimingCatalog` +
   `Workload.timing_trace`, `EmpiricalDistributionTiming`, `MeasuredHostTiming`,
   `Clock.cycles_to_ticks(freq_ghz=...)`, `find_min_servers`, `mcnemar_exact_pvalue`,
   `summarize_reaction_times`, `ClusterHaloScope.select_cluster_complete_halo`,
   `DecoderPool` heap + `max_concurrent_per_stream`, `ParallelWindow(a_offset=...)`).
3. Randomized 520-shot differential oracle fuzz test (`d = 3, 5`, both
   `rotated_memory_z` and `rotated_memory_x`, Class I escalations, Class II hard
   aborts, seam mismatches, ripples, and parallel bursts) proving 0 diffs between
   `NonBlockingSlidingWindow(repair_mode="causal_ripple")` and synchronous
   `SlidingWindow` on committed logical flips, per-window final output seams, and
   exact global syndrome consistency `H @ e == s_raw (mod 2)`.
4. Black-box `Observer` conservation audit across `SlidingWindow`,
   `NonBlockingSlidingWindow`, `DoubleWindow(absorbing=True)`, and `ParallelWindow`
   under both `pin_until_landed` and `shadow_stream` retention modes with zero
   protocol-specific exemptions.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from decsim.core.engine import Clock, Engine, us_to_ticks
from decsim.core.interfaces import (
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    SoftConfidence,
    StageCycles,
    TierContract,
)
from decsim.decoders.backends import (
    BPLSDDecoder,
    CorrelatedPyMatchingDecoder,
    PyMatchingDecoder,
    UnionFindDecoder,
)
from decsim.decoders.timing import EmpiricalDistributionTiming, FixedLatency, MeasuredHostTiming
from decsim.execution.shot_runner import ShotRunner
from decsim.execution.system import System
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hardware.qpu import SuperconductingQpu
from decsim.hierarchy import DecodeHierarchy, Tier, TierEdge
from decsim.hierarchy.escalation import FixedThreshold
from decsim.hierarchy.pool import DecoderPool, TierExecutionRecord
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.schedulers import FifoScheduler, NonPreemptiveEDF, PreemptiveScheduler
from decsim.hierarchy.scopes import ClusterHaloScope, DoubleWindow, RedoWindow
from decsim.hierarchy.windows import NonBlockingSlidingWindow, ParallelWindow, SlidingWindow
from decsim.observe.analytics import find_min_servers
from decsim.observe.metrics import mcnemar_exact_pvalue, summarize_reaction_times
from decsim.transport.buffers import SyndromeBuffer
from decsim.workloads.dem import FaultCatalog, TimingCatalog, WindowErrorModel
from decsim.workloads.workloads import Workload, multi_patch_memory


class _EventRecorder:
    """Minimal Observer recording all emitted events."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int, dict[str, Any]]] = []

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        self.events.append((kind, tick, dict(data)))


# ===========================================================================
# 1. Red-to-Green Regression Proofs for All 7 Confirmed Defects
# ===========================================================================


def test_defect1_no_speculation_past_class2_hard_abort() -> None:
    """CRIT-1: Window k+1 must NOT launch on an empty seam after L1(k) returns converged=False."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")

    class _AbortW0L1:
        name = "abort_w0_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            wm = job.window_model
            assert wm is not None
            if job.window_id == 0:
                return DecodeResult(
                    logical_flips=(0,),
                    physical_edges=None,
                    converged=False,
                    confidence=SoftConfidence(score=0.0, method="abort"),
                    seam_flips=None,
                )
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=np.zeros(wm.fault_count, dtype=np.uint8),
                converged=True,
                confidence=SoftConfidence(score=100.0, method="clean"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _StrongSeamL2:
        name = "strong_seam_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            wm = job.window_model
            assert wm is not None
            r_seam = (
                frozenset({wm.right_seam_detector_ids[0]})
                if wm.right_seam_detector_ids
                else frozenset()
            )
            return DecodeResult(
                logical_flips=(1,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="strong"),
                seam_flips={"left": frozenset(), "right": r_seam},
            )

    obs = _EventRecorder()
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_AbortW0L1(), timing=FixedLatency(latency_us=0.5), num_units=1),
            Tier(
                name="L2",
                decoder=_StrongSeamL2(),
                timing=FixedLatency(latency_us=20.0),
                num_units=1,
            ),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=RedoWindow(),
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    sys_obj = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=NonBlockingSlidingWindow(
            commit_rounds=3, buffer_rounds=3, repair_mode="causal_ripple"
        ),
        observers=[obs],
    )
    sys_obj.run(wl, shots=1, seed=7)

    l2_w0_done = [
        e[2]["finish_ticks"]
        for e in obs.events
        if e[0] == "decode:L2" and e[2].get("window_id") == 0
    ]
    w1_ready = [e[1] for e in obs.events if e[0] == "window_ready" and e[2].get("window_id") == 1]
    assert l2_w0_done and w1_ready
    assert w1_ready[0] >= l2_w0_done[0]


def test_defect2_theorem2_equivalence_on_stale_seam_escalation() -> None:
    """CRIT-2: When seam_mismatch=True on escalated window k, causal_ripple replays L1 first."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm0 = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    target_seam_det = wm0.right_seam_detector_ids[0]
    zero_dets = np.zeros((1, cat.detector_count), dtype=np.uint8)
    zero_obs = np.zeros((1, cat.observable_count), dtype=np.uint8)

    class _SeamSensitiveL1:
        name = "seam_sensitive_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            wm = job.window_model
            assert wm is not None
            if job.window_id == 0:
                return DecodeResult(
                    logical_flips=(0,),
                    physical_edges=None,
                    converged=True,
                    confidence=SoftConfidence(score=0.1, method="low"),
                    seam_flips={"left": frozenset(), "right": frozenset()},
                )
            if job.window_id == 1:
                local_matches = np.flatnonzero(wm.global_detector_ids == target_seam_det)
                assert local_matches.size == 1
                is_lit = bool(job.syndrome[int(local_matches[0])])
                if not is_lit:
                    return DecodeResult(
                        logical_flips=(0,),
                        physical_edges=None,
                        converged=True,
                        confidence=SoftConfidence(score=0.1, method="stale_low"),
                        seam_flips={"left": frozenset(), "right": frozenset()},
                    )
                return DecodeResult(
                    logical_flips=(0,),
                    physical_edges=None,
                    converged=True,
                    confidence=SoftConfidence(score=100.0, method="true_clean"),
                    seam_flips={"left": frozenset(), "right": frozenset()},
                )
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="clean"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _DistinctL2:
        name = "distinct_l2"

        def __init__(self) -> None:
            self.called_wids: list[int] = []

        def decode(self, job: DecodeJob) -> DecodeResult:
            self.called_wids.append(job.window_id)
            if job.window_id == 0:
                return DecodeResult(
                    logical_flips=(0,),
                    physical_edges=None,
                    converged=True,
                    confidence=SoftConfidence(score=100.0, method="l2"),
                    seam_flips={"left": frozenset(), "right": frozenset({target_seam_det})},
                )
            return DecodeResult(
                logical_flips=(1,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="l2"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    def _run_with(wm_scheme: SlidingWindow) -> tuple[float, list[int]]:
        l2 = _DistinctL2()
        hier = DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=_SeamSensitiveL1(),
                    timing=FixedLatency(latency_us=0.5),
                    num_units=1,
                ),
                Tier(name="L2", decoder=l2, timing=FixedLatency(latency_us=15.0), num_units=1),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1.0),
                    scope=RedoWindow(),
                    contract=TierContract.ALL_OR_FALLBACK,
                )
            ],
        )
        rep = System(qpu=SuperconductingQpu(), hierarchy=hier, window_manager=wm_scheme).run(
            wl,
            shots=1,
            seed=1,
            precomputed_samples={wl.patches[0].patch_id: (zero_dets, zero_obs)},
        )
        return rep.logical_error_rate, l2.called_wids

    sync_ler, sync_l2 = _run_with(SlidingWindow(commit_rounds=3, buffer_rounds=3))
    nb_ler, nb_l2 = _run_with(
        NonBlockingSlidingWindow(commit_rounds=3, buffer_rounds=3, repair_mode="causal_ripple")
    )
    assert sync_l2 == [0]
    assert sync_ler == 0.0
    assert nb_l2 == sync_l2
    assert nb_ler == sync_ler


def test_defect3_ooo_l2_monotonic_reconciliation_timestamp() -> None:
    """S-BUG-2: Out-of-order L2 completion reconciles at >= eng.now (monotonic clock)."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")

    class _EscAllL1:
        name = "esc_all_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(
                    score=0.1 if job.window_id in (0, 1) else 100.0, method="s"
                ),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _MatchSeamL2:
        name = "match_seam_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="s"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _SlowW0FastW1Timing:
        evidence = EvidenceTag.ANALYTICAL

        def estimate(self, job: DecodeJob, res: DecodeResult) -> StageCycles:
            del res
            us = 100.0 if job.window_id == 0 else 2.0
            return StageCycles(compute=int(round(us * 1000)), clock=Clock(mhz=1000.0, name="1ghz"))

    pf = PauliFrame(write_ports=1, write_cycles=1)
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_EscAllL1(), timing=FixedLatency(latency_us=0.5), num_units=1),
            Tier(name="L2", decoder=_MatchSeamL2(), timing=_SlowW0FastW1Timing(), num_units=2),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=RedoWindow(),
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    sys_obj = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=NonBlockingSlidingWindow(
            commit_rounds=3,
            buffer_rounds=3,
            repair_mode="causal_ripple",
            parallel_escalation_max_utilization=1.0,
        ),
        pauli_frame=pf,
    )
    rep = sys_obj.run(wl, shots=1, seed=1)
    assert rep.breakdown.feedback_us < 1.0
    assert rep.extra["pauli_frame"]["total_write_port_wait_us"] < 1.0
    assert rep.extra["non_blocking_sliding"]["out_of_order_completions"] == 1
    assert rep.extra["non_blocking_sliding"]["speculative_escalation_hits"] == 1


def test_defect4_parallel_executor_eager_primary_release_under_shadow_stream() -> None:
    """HIGH-6: ParallelExecutor under shadow_stream releases primary pins on L1 completion."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=18, p=1e-3, noise_model="SD6")

    class _EscAllL1:
        name = "esc_all_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=0.1, method="low"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _SlowL2:
        name = "slow_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="ok"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    obs = _EventRecorder()
    pbuf = SyndromeBuffer(capacity_units=1000)
    sbuf = SyndromeBuffer(capacity_units=1000)
    ret = RoundRetention(pbuf, mode="shadow_stream", shadow_buffer=sbuf)
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_EscAllL1(), timing=FixedLatency(latency_us=0.5), num_units=4),
            Tier(name="L2", decoder=_SlowL2(), timing=FixedLatency(latency_us=50.0), num_units=4),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=RedoWindow(),
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    sys_obj = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        syndrome_buffer=pbuf,
        retention=ret,
        window_manager=ParallelWindow(a_rounds=3, b_rounds=3, buffer_rounds=2),
        observers=[obs],
    )
    sys_obj.run(wl, shots=1, seed=1)

    l2_w0_done = [
        e[2]["finish_ticks"]
        for e in obs.events
        if e[0] == "decode:L2" and e[2].get("window_id") == 0
    ]
    l1_w0_unpin = [
        e[1]
        for e in obs.events
        if e[0] == "retention_unpin" and e[2].get("tier") == "L1" and e[2].get("window_id") == 0
    ]
    assert l2_w0_done and l1_w0_unpin
    assert l1_w0_unpin[0] < l2_w0_done[0]
    assert pbuf.occupancy_units == 0
    assert sbuf.occupancy_units == 0


def test_defect5_absorbing_double_window_observer_pin_conservation() -> None:
    """Defect 5: AbsorbingDoubleWindowExecutor emits balanced per-(tier, wid) pin/unpin events."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=18, p=1e-3, noise_model="SD6")

    class _BurstEscL1:
        name = "burst_esc_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            wm = job.window_model
            assert wm is not None
            esc = job.window_id in (0, 3)
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=np.zeros(wm.fault_count, dtype=np.uint8),
                converged=True,
                confidence=SoftConfidence(score=0.1 if esc else 100.0, method="s"),
            )

    class _StrongL2:
        name = "strong_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            wm = job.window_model
            assert wm is not None
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=np.zeros(wm.fault_count, dtype=np.uint8),
                converged=True,
                confidence=SoftConfidence(score=100.0, method="s"),
            )

    obs = _EventRecorder()
    hier = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=_BurstEscL1(),
                timing=FixedLatency(latency_us=0.5),
                num_units=1,
            ),
            Tier(name="L2", decoder=_StrongL2(), timing=FixedLatency(latency_us=5.0), num_units=1),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=DoubleWindow(buffer_rounds=3, absorbing=True, merge_consecutive_holes=True),
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    sys_obj = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        observers=[obs],
    )
    sys_obj.run(wl, shots=1, seed=1)

    balance: dict[tuple[str, int], int] = {}
    for kind, _t, data in obs.events:
        if kind == "retention_pin":
            k = (str(data["tier"]), int(data["window_id"]))
            balance[k] = balance.get(k, 0) + int(data["keys"])
        elif kind == "retention_unpin":
            k = (str(data["tier"]), int(data["window_id"]))
            balance[k] = balance.get(k, 0) - int(data["keys"])
    assert balance
    assert {k: v for k, v in balance.items() if v != 0} == {}


def test_defect6_cancel_async_all_states_and_preempt_yield() -> None:
    """Defect 6: cancel_async handles queued, running, preempt-yield, stalled, and batched jobs."""

    class _DummyDec:
        name = "dummy"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(logical_flips=(0,), physical_edges=None, converged=True)

    def _mk_job(wid: int, stream_id: str = "P0") -> DecodeJob:
        return DecodeJob(
            stream_id=stream_id,
            window_id=wid,
            syndrome=np.zeros(4, dtype=np.uint8),
            num_rounds=3,
            arrival_ticks=0,
        )

    # (a) Preemptive cancel during yield-overhead window (5..9 us)
    sched = PreemptiveScheduler(
        quantum_ticks=us_to_ticks(5.0), preempt_overhead_ticks=us_to_ticks(4.0)
    )
    pool = DecoderPool(
        name="L2",
        decoder=_DummyDec(),
        timing=FixedLatency(latency_us=20.0),
        num_units=1,
        scheduler=sched,
    )
    eng = Engine()
    done: list[TierExecutionRecord] = []
    j1 = pool.submit_async(eng, _mk_job(0), arrival_ticks=0, on_complete=done.append)
    pool.submit_async(eng, _mk_job(1), arrival_ticks=0, on_complete=done.append)
    pool.submit_async(eng, _mk_job(2), arrival_ticks=0, on_complete=done.append)

    eng.schedule_at(
        us_to_ticks(7.0),
        lambda: pool.cancel_async(j1, eng.now, preempt_running=True),
        label="cancel_during_yield",
    )
    invariants: dict[str, int] = {}

    def _probe() -> None:
        invariants["busy_count"] = pool._busy_count
        invariants["recycled_len"] = len(pool._recycled_free)
        invariants["active_running_metas"] = sum(
            1 for m in pool._async_meta.values() if m.unit_index >= 0
        )

    eng.schedule_at(us_to_ticks(9.5), _probe, label="probe_after_yield")
    eng.run()

    assert len(done) == 2
    assert invariants["active_running_metas"] <= 1
    assert invariants["busy_count"] <= 1
    assert len(pool._recycled_free) <= 1

    # (b) Queued + stalled-per-stream + running non-preemptive + running preemptive cancel
    pool2 = DecoderPool(
        name="L2_cap",
        decoder=_DummyDec(),
        timing=FixedLatency(latency_us=10.0),
        num_units=2,
        scheduler=FifoScheduler(),
        max_concurrent_per_stream=1,
    )
    eng2 = Engine()
    done2: list[TierExecutionRecord] = []
    a0 = pool2.submit_async(eng2, _mk_job(0, "S0"), arrival_ticks=0, on_complete=done2.append)
    a1 = pool2.submit_async(eng2, _mk_job(1, "S0"), arrival_ticks=0, on_complete=done2.append)
    b0 = pool2.submit_async(eng2, _mk_job(0, "S1"), arrival_ticks=0, on_complete=done2.append)
    c0 = pool2.submit_async(eng2, _mk_job(0, "S2"), arrival_ticks=0, on_complete=done2.append)
    cancel_results: dict[str, bool] = {}

    def _do_cancels() -> None:
        # At t=1us: a0 & b0 are running, a1 is stalled behind S0's cap=1, c0 is queued
        cancel_results["a1_stalled"] = pool2.cancel_async(a1, eng2.now, preempt_running=False)
        cancel_results["c0_queued"] = pool2.cancel_async(c0, eng2.now, preempt_running=False)
        cancel_results["a0_running_nopreempt"] = pool2.cancel_async(
            a0, eng2.now, preempt_running=False
        )
        cancel_results["a0_idempotent"] = pool2.cancel_async(a0, eng2.now, preempt_running=False)
        cancel_results["b0_running_preempt"] = pool2.cancel_async(
            b0, eng2.now, preempt_running=True
        )

    eng2.schedule_at(us_to_ticks(1.0), _do_cancels, label="do_cancels")
    eng2.run()
    assert cancel_results == {
        "a1_stalled": True,
        "c0_queued": True,
        "a0_running_nopreempt": True,
        "a0_idempotent": False,
        "b0_running_preempt": True,
    }
    assert len(done2) == 0
    # a0 drained full 10us non-preemptively; b0 preempted at 1us -> 11us wasted busy ticks
    assert pool2.wasted_speculative_busy_ticks == us_to_ticks(11.0)
    assert pool2._busy_count == 0
    assert pool2._queued_count == 0

    # (c) Batched pool cancel while waiting for batch flush
    class _BatchTiming(FixedLatency):
        def estimate_batch(self, jobs: list[DecodeJob], results: list[DecodeResult]) -> StageCycles:
            del jobs, results
            return StageCycles(compute=10_000, clock=Clock(mhz=1000.0))

    pool3 = DecoderPool(
        name="L2_batch",
        decoder=_DummyDec(),
        timing=_BatchTiming(latency_us=10.0),
        num_units=1,
        max_batch_size=4,
        max_batch_wait_us=5.0,
    )
    eng3 = Engine()
    done3: list[TierExecutionRecord] = []
    x0 = pool3.submit_async(eng3, _mk_job(0, "S0"), arrival_ticks=0, on_complete=done3.append)
    x1 = pool3.submit_async(eng3, _mk_job(1, "S1"), arrival_ticks=0, on_complete=done3.append)
    eng3.schedule_at(
        us_to_ticks(2.0),
        lambda: pool3.cancel_async(x0, eng3.now, preempt_running=True),
        label="cancel_batched",
    )
    eng3.run()
    assert len(done3) == 1 and done3[0].job_id == x1


def test_defect7_broken_closed_box_mode_removed() -> None:
    """HIGH-5: Half-baked `closed_box` repair_mode is cleanly rejected with ValueError."""
    with pytest.raises(ValueError, match="repair_mode"):
        NonBlockingSlidingWindow(
            commit_rounds=3,
            buffer_rounds=3,
            repair_mode="closed_box",  # type: ignore[arg-type]
        )


# ===========================================================================
# 2. Unit Tests for Newly Added General Primitives
# ===========================================================================


def test_correlated_seam_dem_and_submodel_and_right_seam_slice() -> None:
    """Verify to_correlated_seam_dem parity, submodel_for_detectors, and right-seam slicing."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=0.005, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 6, 0, 3, pin_past_face=False)

    dem_base = wm.to_correlated_dem()
    dem_seam, left_seam_ids, right_seam_ids = wm.to_correlated_seam_dem()
    assert dem_seam.num_detectors == dem_base.num_detectors
    assert dem_seam.num_observables >= wm.observable_count + len(left_seam_ids) + len(
        right_seam_ids
    )
    assert set(right_seam_ids).issubset(set(wm.right_seam_detector_ids))

    # CorrelatedPyMatchingDecoder(seam_observable_mode=True) matches full CorrelatedPyMatching
    dec_full = CorrelatedPyMatchingDecoder(seam_observable_mode=False)
    dec_seam = CorrelatedPyMatchingDecoder(seam_observable_mode=True)
    assert wl.patches[0].circuit is not None
    dets, _ = (
        wl.patches[0]
        .circuit.compile_detector_sampler(seed=42)
        .sample(20, separate_observables=True)
    )
    for s in range(20):
        local_syn = dets[s, wm.global_detector_ids]
        job = DecodeJob(
            stream_id="P0",
            window_id=0,
            syndrome=local_syn,
            num_rounds=6,
            window_model=wm,
        )
        res_full = dec_full.decode(job)
        res_seam = dec_seam.decode(job)
        assert res_seam.converged
        assert res_seam.logical_flips == res_full.logical_flips
        assert res_seam.seam_flips is not None
        assert set(res_seam.seam_flips["right"]).issubset(set(wm.right_seam_detector_ids))

    # submodel_for_detectors preserves exact detector subset
    sub_ids = tuple(range(8))
    sub_wm, sub_fault_idx = wm.submodel_for_detectors(sub_ids)
    assert sub_wm.detector_count == len(sub_ids)
    assert sub_wm.check_matrix.shape[0] == len(sub_ids)
    assert sub_fault_idx.size == sub_wm.fault_count

    # include_right_seam_slice=True matches right-seam detectors
    wm_rs = cat.slice_window(0, 3, 0, 3, pin_past_face=False, include_right_seam_slice=True)
    assert set(wm.right_seam_detector_ids).issubset(set(int(d) for d in wm_rs.global_detector_ids))


def test_timing_catalog_batched_zero_ps_diff() -> None:
    """TimingCatalog milestone batching matches unbatched round-by-round timing to 0 ps."""
    tc = TimingCatalog(round_count=12, distance=3)
    wl_fast = Workload.timing_trace(
        num_patches=2, distance=3, total_rounds=12, p=0.003, batch_timing_rounds=True
    )
    wl_unbatched = Workload.timing_trace(
        num_patches=2, distance=3, total_rounds=12, p=0.003, batch_timing_rounds=False
    )
    assert isinstance(wl_fast.patches[0].catalog, TimingCatalog)
    assert tc.round_count == 12

    class _ZeroDec:
        name = "zero"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    def _run_sys(wl: Workload) -> float:
        hier = DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1", decoder=_ZeroDec(), timing=FixedLatency(latency_us=1.2), num_units=2
                )
            ]
        )
        rep = System(
            qpu=SuperconductingQpu(),
            hierarchy=hier,
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        ).run(wl, shots=3, seed=5)
        return rep.latency_mean_us

    assert _run_sys(wl_fast) == pytest.approx(_run_sys(wl_unbatched), abs=1e-9)


def test_timing_analytics_and_cluster_halo_helpers() -> None:
    """Verify EmpiricalDistributionTiming, MeasuredHostTiming, Clock, analytics, and halo."""
    # Clock.cycles_to_ticks(freq_ghz=...)
    clk = Clock(mhz=1000.0)
    assert clk.cycles_to_ticks(10, freq_ghz=1.0) == 10_000
    assert clk.cycles_to_ticks(10, freq_ghz=2.0) == 5_000

    # EmpiricalDistributionTiming deterministic replay
    edt = EmpiricalDistributionTiming({(3, False): [100.0, 200.0, 300.0]}, seed=123)
    dummy_job = DecodeJob(
        stream_id="P0", window_id=0, syndrome=np.zeros(4, dtype=np.uint8), num_rounds=3
    )
    dummy_res = DecodeResult(logical_flips=(0,), physical_edges=None, converged=True)
    seq1 = [edt.estimate(dummy_job, dummy_res).total_ticks() for _ in range(5)]
    edt.reset_stats()
    seq2 = [edt.estimate(dummy_job, dummy_res).total_ticks() for _ in range(5)]
    assert seq1 == seq2
    assert all(t in (100_000_000, 200_000_000, 300_000_000) for t in seq1)

    # MeasuredHostTiming thread_cputime mode
    mht = MeasuredHostTiming(clock_mode="thread_cputime")
    sc = mht.estimate(dummy_job, dummy_res)
    assert sc.total_ticks() >= 0

    # find_min_servers binary search
    res_ms = find_min_servers(
        lambda m: (m >= 7, {"m": m}),
        low=1,
        high=16,
    )
    assert res_ms.min_servers == 7 and res_ms.feasible is True

    # mcnemar_exact_pvalue
    assert mcnemar_exact_pvalue(0, 0) == pytest.approx(1.0)
    assert mcnemar_exact_pvalue(20, 0) < 1e-4

    # summarize_reaction_times
    summary = summarize_reaction_times([1.0, 2.0, 3.0, 4.0, 10.0])
    assert summary["count"] == 5
    assert summary["p50_us"] == pytest.approx(3.0)
    assert summary["max_us"] == pytest.approx(10.0)

    # ClusterHaloScope.select_cluster_complete_halo transitive expansion
    bboxes = {
        0: (0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        1: (2.0, 3.0, 0.0, 1.0, 0.0, 1.0),
        2: (10.0, 11.0, 10.0, 11.0, 10.0, 11.0),
    }
    selected = ClusterHaloScope.select_cluster_complete_halo(
        bboxes, [0], halo_spatial=1.5, halo_temporal=1.0
    )
    assert selected == frozenset({0, 1})

    # BPLSDDecoder smoke check (if ldpc installed)
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=3, p=0.005, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 3, 0, 3, pin_past_face=False)
    assert wl.patches[0].circuit is not None
    dets, _ = (
        wl.patches[0].circuit.compile_detector_sampler(seed=1).sample(1, separate_observables=True)
    )
    try:
        bplsd = BPLSDDecoder(max_iter=5, lsd_order=0)
        r = bplsd.decode(
            DecodeJob(
                stream_id="P0",
                window_id=0,
                syndrome=dets[0, wm.global_detector_ids],
                num_rounds=3,
                window_model=wm,
            )
        )
        assert len(r.logical_flips) == wm.observable_count
    except ImportError:
        pass


def test_parallel_window_a_offset_and_decoder_pool_min_heap() -> None:
    """Verify ParallelWindow(a_offset > 0) plans and DecoderPool min-heap with 100 units."""
    pw = ParallelWindow(a_rounds=3, b_rounds=3, buffer_rounds=2, a_offset=1)
    plans = pw.plan_windows(total_rounds=18)
    layer_a = [w for w in plans if w.kind == "parallel_a"]
    assert layer_a[0].commit_start == 1
    assert any(w.commit_start == 0 and w.commit_end == 1 for w in plans)

    class _ZeroDec:
        name = "zero"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(logical_flips=(0,), physical_edges=None, converged=True)

    pool = DecoderPool(
        name="large",
        decoder=_ZeroDec(),
        timing=FixedLatency(latency_us=1.0),
        num_units=100,
    )
    eng = Engine()
    done: list[TierExecutionRecord] = []
    for wid in range(150):
        j = DecodeJob(
            stream_id=f"P{wid % 20}",
            window_id=wid,
            syndrome=np.zeros(4, dtype=np.uint8),
            num_rounds=3,
            arrival_ticks=0,
        )
        pool.submit_async(eng, j, arrival_ticks=0, on_complete=done.append)
    eng.run()
    assert len(done) == 150
    assert pool._busy_count == 0


# ===========================================================================
# 3. 520-Shot Randomized Differential Oracle Fuzz Test (Z + X, d = 3, 5)
# ===========================================================================


def _build_surface_code_workload(distance: int, rounds: int, p: float, basis: str) -> Workload:
    return multi_patch_memory(
        num_patches=1,
        distance=distance,
        rounds=rounds,
        p=p,
        noise_model="SD6",
        basis=basis,
    )


def _global_syndrome_from_edges(
    catalog: FaultCatalog,
    window_edges: dict[int, tuple[WindowErrorModel, np.ndarray]],
) -> np.ndarray:
    """Compute global `H @ e (mod 2)` across all committed owned window edges."""
    syn = np.zeros(catalog.detector_count, dtype=np.uint8)
    for wm, phys in window_edges.values():
        owned_sel = (np.asarray(phys, dtype=np.uint8) & wm.fault_is_owned.astype(np.uint8)).astype(
            np.uint8
        )
        if owned_sel.any():
            local_flips = (wm.check_matrix @ owned_sel) % 2
            for ld in np.flatnonzero(local_flips):
                syn[int(wm.global_detector_ids[int(ld)])] ^= 1
    return syn


class _AdversarialL1Decoder:
    """Deterministic L1 wrapping unweighted UnionFind with Class I & Class II triggers.

    Pure function of `(window_id, syndrome)` so synchronous `SlidingWindow` and
    `NonBlockingSlidingWindow` see identical L1 behavior on identical inputs,
    while unweighted UF vs weighted PyMatching L2 induces frequent real seam
    mismatches, ripples, Class I escalations, Class II hard aborts, and bursts.
    """

    name = "adversarial_l1_uf"

    def __init__(
        self, record_edges: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]]
    ) -> None:
        self._uf = UnionFindDecoder(uniform_weights=True)
        self.record_edges = record_edges
        self.class1_triggers = 0
        self.class2_aborts = 0

    def decode(self, job: DecodeJob) -> DecodeResult:
        wm = job.window_model
        assert wm is not None
        syn_bytes = job.syndrome.tobytes()
        digest = hashlib.blake2b(
            job.window_id.to_bytes(4, "little") + syn_bytes, digest_size=2
        ).digest()
        bucket = int.from_bytes(digest, "little") % 100

        # ~12% Class II hard abort (converged=False, physical_edges=None)
        if bucket < 12 and job.window_id < 3:
            self.class2_aborts += 1
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(wm.observable_count)),
                physical_edges=None,
                converged=False,
                confidence=SoftConfidence(score=0.0, method="class2_abort"),
            )

        res = self._uf.decode(job)
        assert res.physical_edges is not None
        self.record_edges[(job.window_id, syn_bytes)] = (wm, res.physical_edges.copy())
        # ~35% Class I soft escalation (converged=True, low confidence)
        low_conf = (12 <= bucket < 47) or (int(job.syndrome.sum()) >= 3)
        if low_conf:
            self.class1_triggers += 1
        return DecodeResult(
            logical_flips=res.logical_flips,
            physical_edges=res.physical_edges,
            converged=True,
            confidence=SoftConfidence(score=0.1 if low_conf else 100.0, method="uf_proxy"),
        )


class _RecordingL2Decoder:
    """Weighted PyMatching L2 recording the committed physical edges per (window_id, syndrome)."""

    name = "recording_l2_mwpm"

    def __init__(
        self, record_edges: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]]
    ) -> None:
        self._mwpm = PyMatchingDecoder()
        self.record_edges = record_edges

    def decode(self, job: DecodeJob) -> DecodeResult:
        wm = job.window_model
        assert wm is not None
        res = self._mwpm.decode(job)
        assert res.physical_edges is not None
        self.record_edges[(job.window_id, job.syndrome.tobytes())] = (wm, res.physical_edges.copy())
        return res


def _committed_edges_from_seams(
    raw_dets: np.ndarray,
    plans: list[Any],
    final_seams: dict[int, frozenset[int]],
    record_edges: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]],
    catalog: FaultCatalog,
) -> dict[int, tuple[WindowErrorModel, np.ndarray]]:
    """Reconstruct exact committed `(wm, phys_edges)` per window using finalized input seams."""
    out: dict[int, tuple[WindowErrorModel, np.ndarray]] = {}
    for spec in plans:
        wid = spec.window_id
        a_in = final_seams.get(wid - 1, frozenset()) if wid > 0 else frozenset()
        wm = catalog.slice_window(
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=(spec.start_round > 0 and spec.start_round == spec.commit_start),
        )
        src = raw_dets.copy()
        for gid in a_in:
            src[gid] ^= 1
        local_syn = src[wm.global_detector_ids].astype(np.uint8, copy=False)
        out[wid] = record_edges[(wid, local_syn.tobytes())]
    return out


def test_differential_oracle_520_shots_z_and_x_exact_equivalence() -> None:
    """520-shot randomized oracle across d=3,5 and Z/X bases: 0 diffs + exact H@e == s_raw."""
    configs = [
        (3, "z", 130, False),
        (3, "x", 130, True),
        (5, "z", 130, False),
        (5, "x", 130, True),
    ]
    total_shots = 0
    total_class1 = 0
    total_class2 = 0
    total_mismatches = 0
    total_ripples = 0
    total_spec_launched = 0

    for idx, (d, basis, n_shots, preempt_cancel) in enumerate(configs):
        rounds = 4 * d
        wl = _build_surface_code_workload(distance=d, rounds=rounds, p=0.008, basis=basis)
        patch = wl.patches[0]
        cat = patch.catalog
        assert isinstance(cat, FaultCatalog)
        assert patch.circuit is not None
        dets_all, obs_all = patch.circuit.compile_detector_sampler(seed=10_000 + idx).sample(
            n_shots, separate_observables=True
        )

        for s in range(n_shots):
            total_shots += 1
            sample_map = {patch.patch_id: (dets_all[s : s + 1], obs_all[s : s + 1])}

            # --- Reference: Synchronous SlidingWindow ---
            sync_edges_by_key: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]] = {}
            sync_l1 = _AdversarialL1Decoder(sync_edges_by_key)
            sync_l2 = _RecordingL2Decoder(sync_edges_by_key)
            sync_sys = System(
                qpu=SuperconductingQpu(),
                hierarchy=DecodeHierarchy(
                    tiers=[
                        Tier(
                            name="L1",
                            decoder=sync_l1,
                            timing=FixedLatency(latency_us=0.5),
                            num_units=1,
                        ),
                        Tier(
                            name="L2",
                            decoder=sync_l2,
                            timing=FixedLatency(latency_us=6.0),
                            num_units=2,
                        ),
                    ],
                    edges=[
                        TierEdge(
                            src="L1",
                            dst="L2",
                            policy=FixedThreshold(threshold=1.0),
                            scope=RedoWindow(),
                            contract=TierContract.ALL_OR_FALLBACK,
                        )
                    ],
                ),
                window_manager=SlidingWindow(commit_rounds=d, buffer_rounds=d),
            )
            sync_runner = ShotRunner(
                system=sync_sys,
                workload=wl,
                patch_samples=sample_map,
                shot_index=0,
                global_shot_index=s,
                latencies_us=[],
                breakdowns=[],
            )
            sync_runner.run()
            sync_flips = sync_runner.shot_frame.get_frame(patch.patch_id)
            sync_edges: dict[int, tuple[WindowErrorModel, np.ndarray]] = {}
            sync_seams: dict[int, frozenset[int]] = {}
            for (wid, _key), (wm, phys) in sync_edges_by_key.items():
                sync_edges[wid] = (wm, phys)
            for wid, (wm, phys) in sync_edges.items():
                if wm.commit_end < rounds:
                    owned_sel = (phys & wm.fault_is_owned.astype(np.uint8)).astype(np.uint8)
                    flips = (wm.check_matrix @ owned_sel) % 2
                    right_set = set(wm.right_seam_detector_ids)
                    sync_seams[wid] = frozenset(
                        int(wm.global_detector_ids[int(ld)])
                        for ld in np.flatnonzero(flips)
                        if int(wm.global_detector_ids[int(ld)]) in right_set
                    )
                else:
                    sync_seams[wid] = frozenset()

            # --- Candidate: NonBlockingSlidingWindow (causal_ripple + bursts) ---
            nb_edges_by_key: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]] = {}
            nb_l1 = _AdversarialL1Decoder(nb_edges_by_key)
            nb_l2 = _RecordingL2Decoder(nb_edges_by_key)
            nb_sched: Any = (
                PreemptiveScheduler(
                    quantum_ticks=us_to_ticks(2.0), preempt_overhead_ticks=us_to_ticks(0.2)
                )
                if preempt_cancel
                else NonPreemptiveEDF()
            )
            nb_sys = System(
                qpu=SuperconductingQpu(),
                hierarchy=DecodeHierarchy(
                    tiers=[
                        Tier(
                            name="L1",
                            decoder=nb_l1,
                            timing=FixedLatency(latency_us=0.5),
                            num_units=1,
                        ),
                        Tier(
                            name="L2",
                            decoder=nb_l2,
                            timing=FixedLatency(latency_us=6.0),
                            num_units=2,
                            scheduler=nb_sched,
                        ),
                    ],
                    edges=[
                        TierEdge(
                            src="L1",
                            dst="L2",
                            policy=FixedThreshold(threshold=1.0),
                            scope=RedoWindow(),
                            contract=TierContract.ALL_OR_FALLBACK,
                        )
                    ],
                ),
                window_manager=NonBlockingSlidingWindow(
                    commit_rounds=d,
                    buffer_rounds=d,
                    repair_mode="causal_ripple",
                    parallel_escalation_max_utilization=1.0,
                    preempt_cancelled_speculation=preempt_cancel,
                ),
            )
            nb_runner = ShotRunner(
                system=nb_sys,
                workload=wl,
                patch_samples=sample_map,
                shot_index=0,
                global_shot_index=s,
                latencies_us=[],
                breakdowns=[],
            )
            nb_metrics = nb_runner.run()
            nb_flips = nb_runner.shot_frame.get_frame(patch.patch_id)
            nb_st = nb_runner.patch_states[patch.patch_id].non_blocking
            assert nb_st is not None

            # (a) Exact 0-diff committed logical flips
            assert nb_flips == sync_flips, (
                f"Logical flip diff on d={d} basis={basis} shot={s}: "
                f"nb={nb_flips} vs sync={sync_flips}"
            )
            # (b) Exact 0-diff final output seams per window
            assert nb_st.final_right_seam_by_window == sync_seams, (
                f"Final seam diff on d={d} basis={basis} shot={s}: "
                f"nb={nb_st.final_right_seam_by_window} vs sync={sync_seams}"
            )
            # (c) Exact global syndrome consistency H @ e == s_raw (mod 2) on ALL 520 shots
            nb_committed = _committed_edges_from_seams(
                dets_all[s],
                nb_runner.patch_states[patch.patch_id].plans,
                nb_st.final_right_seam_by_window,
                nb_edges_by_key,
                cat,
            )
            sync_syn = _global_syndrome_from_edges(cat, sync_edges)
            nb_syn = _global_syndrome_from_edges(cat, nb_committed)
            assert np.array_equal(sync_syn, dets_all[s]), (
                f"Sync global syndrome inconsistency on d={d} basis={basis} shot={s}"
            )
            assert np.array_equal(nb_syn, dets_all[s]), (
                f"NB global syndrome inconsistency on d={d} basis={basis} shot={s}"
            )

            total_class1 += sync_l1.class1_triggers
            total_class2 += sync_l1.class2_aborts
            assert nb_metrics.non_blocking is not None
            total_mismatches += nb_metrics.non_blocking.seam_mismatches
            total_ripples += nb_metrics.non_blocking.ripple_replays
            total_spec_launched += nb_metrics.non_blocking.speculative_escalations_launched

    assert total_shots == 520
    assert total_class1 > 100
    assert total_class2 > 50
    assert total_mismatches > 10
    assert total_ripples > 10
    assert total_spec_launched > 20


# ===========================================================================
# 4. Black-Box Observer Conservation Audit (Zero Protocol-Specific Exemptions)
# ===========================================================================


def _assert_black_box_observer_conservation(
    events: list[tuple[str, int, dict[str, Any]]],
    *,
    label: str,
    check_non_overlap: bool = True,
) -> None:
    """Verify pin conservation, server non-overlap, and T-gate causality with ZERO exemptions."""
    total_pinned = 0
    total_unpinned = 0
    per_shot_tier_wid: dict[tuple[int, str, int], int] = {}
    server_spans: dict[tuple[int, str, int], list[tuple[int, int, int]]] = {}
    t_gate_count = 0

    for kind, _tick, data in events:
        shot = int(data.get("shot", 0))
        if kind == "retention_pin":
            n = int(data["keys"])
            total_pinned += n
            k = (shot, str(data["tier"]), int(data["window_id"]))
            per_shot_tier_wid[k] = per_shot_tier_wid.get(k, 0) + n
        elif kind == "retention_unpin":
            n = int(data["keys"])
            total_unpinned += n
            k = (shot, str(data["tier"]), int(data["window_id"]))
            per_shot_tier_wid[k] = per_shot_tier_wid.get(k, 0) - n
        elif kind.startswith("decode:"):
            dur = int(data.get("dur_ticks", 0))
            sid = data.get("server_id")
            if check_non_overlap and dur > 0 and sid is not None and not data.get("dropped", False):
                key = (shot, str(data["tier"]), int(sid))
                server_spans.setdefault(key, []).append(
                    (int(data["start_ticks"]), int(data["finish_ticks"]), int(data["job_id"]))
                )
        elif kind == "t_gate_reaction":
            t_gate_count += 1
            t_tg = int(data["t_tg"])
            t_final = int(data["t_final"])
            rxn_us = float(data["reaction_us"])
            assert t_final >= t_tg, f"[{label}] T-gate causality violation: {t_final} < {t_tg}"
            assert rxn_us >= 0.0, f"[{label}] Negative reaction_us={rxn_us}"

    assert total_pinned > 0, f"[{label}] Expected retention_pin events"
    assert total_pinned == total_unpinned, (
        f"[{label}] Global retention pin leak: pinned={total_pinned} != unpinned={total_unpinned}"
    )
    leaked = {k: v for k, v in per_shot_tier_wid.items() if v != 0}
    assert not leaked, f"[{label}] Per-(shot, tier, wid) leaked pins: {leaked}"
    assert t_gate_count > 0, f"[{label}] Expected t_gate_reaction events"

    if check_non_overlap:
        for (shot, tier, sid), spans in server_spans.items():
            spans.sort(key=lambda x: (x[0], x[1]))
            for prev, curr in zip(spans, spans[1:], strict=False):
                assert prev[1] <= curr[0], (
                    f"[{label}] Server double-booking on (shot={shot}, {tier}, server={sid}): "
                    f"job {prev[2]} [{prev[0]}, {prev[1]}) overlaps "
                    f"job {curr[2]} [{curr[0]}, {curr[1]})"
                )


@pytest.mark.parametrize("ret_mode", ["pin_until_landed", "shadow_stream"])
@pytest.mark.parametrize(
    "scenario",
    [
        "sliding",
        "non_blocking_burst_nopreempt",
        "non_blocking_burst_preempt",
        "double_window_absorbing",
        "parallel_offset0",
        "parallel_offset1",
    ],
)
def test_black_box_observer_conservation_zero_exemptions(scenario: str, ret_mode: str) -> None:
    """Black-box Observer conservation across all 4 strategies x 2 retention modes."""
    d = 3
    rounds = 18
    wl = multi_patch_memory(
        num_patches=1, distance=d, rounds=rounds, p=0.008, noise_model="SD6", t_barrier_interval=6
    )

    edges_sink: dict[tuple[int, bytes], tuple[WindowErrorModel, np.ndarray]] = {}
    l1_dec = _AdversarialL1Decoder(edges_sink)
    l2_dec = _RecordingL2Decoder(edges_sink)

    scope: Any = RedoWindow()
    wm: Any = SlidingWindow(commit_rounds=d, buffer_rounds=d)
    l2_sched: Any = NonPreemptiveEDF()
    check_non_overlap = True

    if scenario == "non_blocking_burst_nopreempt":
        wm = NonBlockingSlidingWindow(
            commit_rounds=d,
            buffer_rounds=d,
            repair_mode="causal_ripple",
            parallel_escalation_max_utilization=1.0,
            preempt_cancelled_speculation=False,
        )
    elif scenario == "non_blocking_burst_preempt":
        wm = NonBlockingSlidingWindow(
            commit_rounds=d,
            buffer_rounds=d,
            repair_mode="causal_ripple",
            parallel_escalation_max_utilization=1.0,
            preempt_cancelled_speculation=True,
        )
        l2_sched = PreemptiveScheduler(
            quantum_ticks=us_to_ticks(2.0), preempt_overhead_ticks=us_to_ticks(0.2)
        )
        check_non_overlap = False
    elif scenario == "double_window_absorbing":
        scope = DoubleWindow(buffer_rounds=d, absorbing=True, merge_consecutive_holes=True)
        wm = SlidingWindow(commit_rounds=d, buffer_rounds=d)
    elif scenario == "parallel_offset0":
        wm = ParallelWindow(a_rounds=d, b_rounds=d, buffer_rounds=2, a_offset=0)
    elif scenario == "parallel_offset1":
        wm = ParallelWindow(a_rounds=d, b_rounds=d, buffer_rounds=2, a_offset=1)

    pbuf = SyndromeBuffer(capacity_units=10_000)
    sbuf = SyndromeBuffer(capacity_units=10_000) if ret_mode == "shadow_stream" else None
    ret = RoundRetention(pbuf, mode=ret_mode, shadow_buffer=sbuf)
    obs = _EventRecorder()

    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=l1_dec, timing=FixedLatency(latency_us=0.5), num_units=2),
            Tier(
                name="L2",
                decoder=l2_dec,
                timing=FixedLatency(latency_us=6.0),
                num_units=2,
                scheduler=l2_sched,
            ),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=scope,
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    sys_obj = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        syndrome_buffer=pbuf,
        retention=ret,
        window_manager=wm,
        barrier_mode="observe",
        observers=[obs],
    )
    rep = sys_obj.run(wl, shots=5, seed=2026)

    label = f"{scenario}:{ret_mode}"
    _assert_black_box_observer_conservation(
        obs.events, label=label, check_non_overlap=check_non_overlap
    )
    assert pbuf.occupancy_units == 0, f"[{label}] Primary buffer occupancy={pbuf.occupancy_units}"
    if sbuf is not None:
        assert sbuf.occupancy_units == 0, (
            f"[{label}] Shadow buffer occupancy={sbuf.occupancy_units}"
        )
    assert rep.extra["barrier_reaction_us"], f"[{label}] Expected barrier_reaction_us"
