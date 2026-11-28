"""Exhaustive corner-edge-case and resource-conservation regression tests.

Covers edge-case defects found across executors, ShotRunner, DecoderPool,
schedulers, RoundRetention, KeepTable, PauliFrame, DEM slicing, DecodeHierarchy,
decoder backends (including C++ segfault guards), timing models, buffers, links,
fabrics, analytics, metrics, and benchmark aggregation.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import stim

from decsim.benchmarks.runner import collect_streaming, merge_shot_reports
from decsim.core.engine import Clock, Engine, us_to_ticks
from decsim.core.interfaces import (
    BufferUnit,
    CongestionSignal,
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    SoftConfidence,
    StageCycles,
    TierContract,
    TransferItem,
)
from decsim.decoders.backends import (
    BeliefMatchingDecoder,
    BPLSDDecoder,
    BPOSDDecoder,
    CorrelatedPyMatchingDecoder,
    PyMatchingDecoder,
)
from decsim.decoders.pair_compare import Chip, passes_of
from decsim.decoders.timing import EmpiricalDistributionTiming, FixedLatency, MeasuredHostTiming
from decsim.execution.system import System, Task
from decsim.hardware.controller import Controller, Digitizer
from decsim.hardware.microarch import ComputeCore, DecoderChip
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hardware.qpu import SuperconductingQpu
from decsim.hierarchy import DecodeHierarchy, Tier, TierEdge
from decsim.hierarchy.escalation import FixedThreshold, KeepTable
from decsim.hierarchy.pool import DecoderPool
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.schedulers import PreemptiveScheduler, WorkStealingScheduler
from decsim.hierarchy.scopes import RedoWindow
from decsim.hierarchy.windows import (
    NonBlockingSlidingWindow,
    SlidingWindow,
    SpeculativeWindow,
)
from decsim.observe.analytics import find_min_servers
from decsim.observe.metrics import (
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    compute_ccdf_quantiles,
    compute_latency_histogram,
    compute_latency_summary,
    summarize_reaction_times,
    wilson_ci,
)
from decsim.transport.buffers import RegionBuffer, SyndromeBuffer
from decsim.transport.channels import Channel, CreditChannel, ReliableChannel
from decsim.transport.fabrics import DeconetTreeGridFabric, Mesh2DFabric, _deterministic_flow_coord
from decsim.workloads.dem import FaultCatalog, TimingCatalog
from decsim.workloads.workloads import Workload, multi_patch_memory


class _EventCollector:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, dict[str, Any]]] = []

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        self.events.append((kind, tick, dict(data)))


class _AlwaysEscalate:
    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        del job, result, now
        return True


# ---------------------------------------------------------------------------
# Track A: Executors & ShotRunner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_shadow", [False, True])
@pytest.mark.parametrize("with_feedback_link", [False, True])
def test_speculative_rollback_retention_pin_conservation(
    use_shadow: bool, with_feedback_link: bool
) -> None:
    """In-flight squash in SpeculativeExecutor (even mid-feedback_link) conserves all pins."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm0 = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    seam_det = wm0.right_seam_detector_ids[0]

    class _L1:
        name = "l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            r = frozenset({seam_det}) if job.window_id == 0 else frozenset()
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=0.1 if use_shadow else 100.0, method="s"),
                seam_flips={"left": frozenset(), "right": r},
            )

    class _SlowW0:
        evidence = EvidenceTag.ANALYTICAL

        def estimate(self, job: DecodeJob, res: DecodeResult) -> StageCycles:
            del res
            # W1 finishes before W0 so W1's feedback is in flight on feedback_link when W0 squashes
            us = 10.0 if job.window_id == 0 else 4.0
            return StageCycles(compute=int(us * 1000), clock=Clock(mhz=1000.0))

    pbuf = SyndromeBuffer(capacity_units=1000)
    sbuf = SyndromeBuffer(capacity_units=1000) if use_shadow else None
    retention = (
        RoundRetention(pbuf, mode="shadow_stream", shadow_buffer=sbuf) if use_shadow else None
    )
    obs = _EventCollector()
    if use_shadow:
        hier = DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=_L1(), timing=FixedLatency(latency_us=0.5), num_units=4),
                Tier(name="L2", decoder=_L1(), timing=_SlowW0(), num_units=4),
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
    else:
        hier = DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=_L1(), timing=_SlowW0(), num_units=4)]
        )
    fb_link = (
        Channel(bandwidth_bps=100e9, latency_ticks=us_to_ticks(5.0)) if with_feedback_link else None
    )
    rep = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        syndrome_buffer=pbuf,
        retention=retention,
        feedback_link=fb_link,
        window_manager=SpeculativeWindow(commit_rounds=3, buffer_rounds=3),
        observers=[obs],
    ).run(wl, shots=1, seed=1)

    bal: dict[tuple[str, int], int] = {}
    for k, _t, d in obs.events:
        if k == "retention_pin":
            key = (str(d["tier"]), int(d["window_id"]))
            bal[key] = bal.get(key, 0) + int(d["keys"])
        elif k == "retention_unpin":
            key = (str(d["tier"]), int(d["window_id"]))
            bal[key] = bal.get(key, 0) - int(d["keys"])

    assert pbuf.occupancy_units == 0
    if sbuf is not None:
        assert sbuf.occupancy_units == 0
    assert {k: v for k, v in bal.items() if v != 0} == {}
    assert rep.extra["speculation"]["total_squashed_windows"] >= 1


def test_nonblocking_link_drop_no_double_credit_or_drop() -> None:
    """Dropped escalation over a credit link releases exactly 1 credit and counts 1 drop."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")

    class _EscL1:
        name = "l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=0.1 if job.window_id == 0 else 100.0, method="s"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    class _AlwaysDropCreditLink:
        def __init__(self) -> None:
            self.credits = 1
            self.releases = 0

        def send(self, item: TransferItem, now: int, on_delivered: Any) -> None:
            self.credits -= 1
            on_delivered(item, now + 1000, True)

        def release_credit(self, now: int, count: int = 1) -> None:
            del now
            self.credits += count
            self.releases += count

        def reset_for_shot(self) -> None:
            pass

        def reset_stats(self) -> None:
            pass

    link = _AlwaysDropCreditLink()
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_EscL1(), timing=FixedLatency(latency_us=0.5), num_units=1),
            Tier(name="L2", decoder=_EscL1(), timing=FixedLatency(latency_us=5.0), num_units=1),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=RedoWindow(),
                link=link,  # type: ignore[arg-type]
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    rep = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=NonBlockingSlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=1, seed=1)
    assert link.credits == 1
    assert link.releases == 1
    assert rep.buffer_drop_rate * rep.total_windows == pytest.approx(1.0)


def test_nonblocking_cancel_spec_l2_releases_link_credit() -> None:
    """Cancelling a speculative L2 escalation releases its reserved link credit."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm0 = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    seam_det = wm0.right_seam_detector_ids[0]

    class _L1:
        name = "l1"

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

    class _L2:
        name = "l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            r = frozenset({seam_det}) if job.window_id == 0 else frozenset()
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=100.0, method="s"),
                seam_flips={"left": frozenset(), "right": r},
            )

    link = CreditChannel(Channel(bandwidth_bps=100e9, latency_ticks=10), credits=2)
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_L1(), timing=FixedLatency(latency_us=0.5), num_units=1),
            Tier(name="L2", decoder=_L2(), timing=FixedLatency(latency_us=20.0), num_units=1),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=FixedThreshold(threshold=1.0),
                scope=RedoWindow(),
                link=link,
                contract=TierContract.ALL_OR_FALLBACK,
            )
        ],
    )
    rep = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=NonBlockingSlidingWindow(
            commit_rounds=3,
            buffer_rounds=3,
            repair_mode="causal_ripple",
            parallel_escalation_max_utilization=2.0,
        ),
    ).run(wl, shots=1, seed=1)
    assert link.available_credits == 2
    assert rep.extra["non_blocking_sliding"]["speculative_escalations_cancelled"] >= 1


def test_nonblocking_replay_on_dst_no_l2_to_l2_escalation() -> None:
    """When `replay_tier == edge.dst`, replay results must not re-escalate L2 -> L2."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm0 = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    seam_det = wm0.right_seam_detector_ids[0]

    class _L1:
        name = "l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=0.1 if job.window_id == 0 else 100.0, method="s"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    l2_calls: list[int] = []

    class _LowConfL2:
        name = "l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            l2_calls.append(job.window_id)
            r = frozenset({seam_det}) if job.window_id == 0 else frozenset()
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=0.1, method="s"),
                seam_flips={"left": frozenset(), "right": r},
            )

    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=_L1(), timing=FixedLatency(latency_us=0.5), num_units=1),
            Tier(name="L2", decoder=_LowConfL2(), timing=FixedLatency(latency_us=5.0), num_units=1),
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
    System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=NonBlockingSlidingWindow(
            commit_rounds=3, buffer_rounds=3, repair_mode="causal_ripple", replay_tier="L2"
        ),
    ).run(wl, shots=1, seed=1)
    assert l2_calls == [0, 1]


def test_nonblocking_modes_single_tier_and_3tier_rejection() -> None:
    """NonBlockingSlidingWindow supports single-tier, none/strong_ripple, and rejects 3-tier."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    for mode in ("none", "strong_ripple"):
        hier = DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    num_units=1,
                ),
                Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=2.0),
                    num_units=1,
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=_AlwaysEscalate(),
                    scope=RedoWindow(),
                    contract=TierContract.ALL_OR_FALLBACK,
                )
            ],
        )
        rep = System(
            qpu=SuperconductingQpu(),
            hierarchy=hier,
            window_manager=NonBlockingSlidingWindow(
                commit_rounds=3, buffer_rounds=3, repair_mode=mode
            ),
        ).run(wl, shots=1, seed=7)
        assert rep.total_windows == 3

    # Single-tier hierarchy runs cleanly without escalation edges
    single = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.5),
                num_units=1,
            )
        ]
    )
    rep1 = System(
        qpu=SuperconductingQpu(),
        hierarchy=single,
        window_manager=NonBlockingSlidingWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=1, seed=7)
    assert rep1.total_windows == 3

    # 3-tier hierarchy is explicitly rejected rather than silently dropping L3
    three = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5)),
            Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)),
            Tier(name="L3", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0)),
        ],
        edges=[
            TierEdge(src="L1", dst="L2", policy=_AlwaysEscalate(), scope=RedoWindow()),
            TierEdge(src="L2", dst="L3", policy=_AlwaysEscalate(), scope=RedoWindow()),
        ],
    )
    with pytest.raises(ValueError, match="1- or 2-tier"):
        System(
            qpu=SuperconductingQpu(),
            hierarchy=three,
            window_manager=NonBlockingSlidingWindow(commit_rounds=3, buffer_rounds=3),
        ).run(wl, shots=1, seed=7)


def test_timing_catalog_batched_readout_latency_causality() -> None:
    """TimingCatalog batched fast path matches per-round readout causality (0-ps diff)."""
    readout_us = 2.5

    def _run(batch: bool) -> ShotReport:
        wl = Workload.timing_trace(
            num_patches=1, distance=3, total_rounds=6, p=1e-3, batch_timing_rounds=batch
        )
        qpu = SuperconductingQpu(round_us=1.0)
        ctrl = Controller(digitizer=Digitizer(adc_latency_ticks=us_to_ticks(readout_us)))
        hier = DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.2),
                    num_units=1,
                )
            ]
        )
        return System(
            qpu=qpu,
            controller=ctrl,
            hierarchy=hier,
            barrier_mode="observe",
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        ).run(wl, shots=1, seed=0)

    rep_batched = _run(True)
    rep_unbatched = _run(False)
    assert rep_batched.latency_mean_us == pytest.approx(rep_unbatched.latency_mean_us)
    assert rep_batched.latency_max_us == pytest.approx(rep_unbatched.latency_max_us)
    assert rep_batched.breakdown.readout_us >= readout_us


def test_multi_barrier_window_serves_all_barriers() -> None:
    """Multiple T-gate barriers within a single commit window must all be serviced."""
    wl = Workload.timing_trace(
        num_patches=1, distance=3, total_rounds=6, p=1e-3, t_barrier_rounds=(1, 2)
    )
    obs = _EventCollector()
    hier = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.5),
                num_units=1,
            )
        ]
    )
    rep = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        observers=[obs],
    ).run(wl, shots=1, seed=0)
    assert len(rep.extra["barrier_reaction_us"]) == 2
    assert rep.extra["pauli_frame"]["barrier_checks"] == 2


def test_single_round_zero_buffer_and_stalled_round_rejection() -> None:
    """Single-round, zero-buffer windows and tight buffer stalls terminate cleanly."""
    wl = Workload.timing_trace(num_patches=1, distance=3, total_rounds=1, p=1e-3)
    hier = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.5),
                num_units=1,
            )
        ]
    )
    rep = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        window_manager=SlidingWindow(commit_rounds=1, buffer_rounds=0),
    ).run(wl, shots=1, seed=0)
    assert rep.total_windows == 1

    # Tiny capacity=2 stall buffer must not deadlock _drain_stalled_rounds
    wl2 = Workload.timing_trace(num_patches=1, distance=3, total_rounds=6, p=1e-3)
    buf = SyndromeBuffer(capacity_units=2, on_full="stall")
    rep2 = System(
        qpu=SuperconductingQpu(),
        hierarchy=hier,
        syndrome_buffer=buf,
        window_manager=SlidingWindow(commit_rounds=2, buffer_rounds=0),
    ).run(wl2, shots=1, seed=0)
    assert rep2.total_windows == 3


# ---------------------------------------------------------------------------
# Track B: Pool, Schedulers, Retention, KeepTable, PauliFrame, DEM, Hierarchy
# ---------------------------------------------------------------------------


def test_work_stealing_scheduler_reset_for_shot() -> None:
    """WorkStealingScheduler exposes reset_for_shot() and clears per-shot worker queues."""
    ws = WorkStealingScheduler(num_workers=2)
    j = DecodeJob(stream_id="P0", window_id=0, syndrome=np.zeros(0, dtype=np.uint8), num_rounds=1)
    ws.enqueue_for_worker(0, j)
    ws.reset_for_shot()
    assert ws.steals == 0
    assert ws.pop_for_worker(0) is None
    assert ws.pop_for_worker(1) is None


def test_decoder_pool_batch_cancel_no_premature_flush() -> None:
    """Cancelling a batched job must not prematurely flush remaining jobs before timeout."""

    class _BatchFixedTiming:
        evidence = EvidenceTag.ANALYTICAL

        def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
            del job, result
            return StageCycles(compute=1000, clock=Clock(mhz=1000.0))

        def estimate_batch(self, jobs: list[DecodeJob], results: list[DecodeResult]) -> StageCycles:
            del jobs, results
            return StageCycles(compute=1000, clock=Clock(mhz=1000.0))

    wm = TimingCatalog(round_count=3, distance=3).slice_window(0, 1, 0, 1)
    eng = Engine()
    pool = DecoderPool(
        name="L1",
        decoder=PyMatchingDecoder(),
        timing=_BatchFixedTiming(),
        num_units=1,
        max_batch_size=2,
        max_batch_wait_us=10.0,
    )
    done_ticks: list[tuple[int, int]] = []
    job0 = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(0, dtype=np.uint8),
        num_rounds=1,
        window_model=wm,
    )
    job1 = DecodeJob(
        stream_id="P0",
        window_id=1,
        syndrome=np.zeros(0, dtype=np.uint8),
        num_rounds=1,
        window_model=wm,
    )

    def _run_submit() -> None:
        jid0 = pool.submit_async(
            eng,
            job0,
            arrival_ticks=0,
            on_complete=lambda rec: done_ticks.append((0, rec.finish_ticks)),
        )
        eng.schedule_at(100, lambda: pool.cancel_async(jid0, now=100))
        eng.schedule_at(
            200,
            lambda: pool.submit_async(
                eng,
                job1,
                arrival_ticks=200,
                on_complete=lambda rec: done_ticks.append((1, rec.finish_ticks)),
            ),
        )

    eng.schedule_at(0, _run_submit)
    eng.run()
    # Job 1 arrived at tick 200 and waits max_batch_wait_us (10 us) before executing (1 us)
    assert len(done_ticks) == 1
    assert done_ticks[0][0] == 1
    assert done_ticks[0][1] == 200 + us_to_ticks(10.0) + us_to_ticks(1.0)


def test_preemptive_scheduler_stream_cap_and_lone_job() -> None:
    """PreemptiveScheduler must not self-preempt on stream cap or lone-job execute_one."""
    wm = TimingCatalog(round_count=3, distance=3).slice_window(0, 1, 0, 1)
    eng = Engine()
    sched = PreemptiveScheduler()
    pool = DecoderPool(
        name="L1",
        decoder=PyMatchingDecoder(),
        timing=FixedLatency(latency_us=5.0),
        num_units=2,
        scheduler=sched,
        max_concurrent_per_stream=1,
    )
    j0 = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(0, dtype=np.uint8),
        num_rounds=1,
        deadline_ticks=us_to_ticks(100.0),
        window_model=wm,
    )
    j1 = DecodeJob(
        stream_id="P0",
        window_id=1,
        syndrome=np.zeros(0, dtype=np.uint8),
        num_rounds=1,
        deadline_ticks=us_to_ticks(2.0),
        window_model=wm,
    )
    completed: list[int] = []
    eng.schedule_at(
        0,
        lambda: pool.submit_async(
            eng, j0, arrival_ticks=0, on_complete=lambda _rec: completed.append(0)
        ),
    )
    eng.schedule_at(
        us_to_ticks(1.0),
        lambda: pool.submit_async(
            eng,
            j1,
            arrival_ticks=us_to_ticks(1.0),
            on_complete=lambda _rec: completed.append(1),
        ),
    )
    eng.run()
    assert completed == [0, 1]
    assert sched.preemptions == 0

    # Standalone execute_one with a lone job must also record 0 preemptions
    pool2 = DecoderPool(
        name="L1",
        decoder=PyMatchingDecoder(),
        timing=FixedLatency(latency_us=1.0),
        num_units=1,
        scheduler=PreemptiveScheduler(),
    )
    pool2.execute_one(j0, arrival_ticks=0)
    assert isinstance(pool2.scheduler, PreemptiveScheduler)
    assert pool2.scheduler.preemptions == 0


def test_round_retention_custom_primary_tier_and_shadow_drops() -> None:
    """RoundRetention respects custom primary_tier, non-pinned release, and tracks shadow_drops."""
    pbuf = SyndromeBuffer(capacity_units=10)
    sbuf = SyndromeBuffer(capacity_units=1, on_full="drop")
    ret = RoundRetention(pbuf, mode="shadow_stream", shadow_buffer=sbuf, primary_tier="L0")

    ok0, _ = ret.ingest(
        BufferUnit(unit_key=("P0", 0), stream_id="P0", size_bits=8, arrival_ticks=0), now=0
    )
    ok1, _ = ret.ingest(
        BufferUnit(unit_key=("P0", 1), stream_id="P0", size_bits=8, arrival_ticks=1), now=1
    )
    assert ok0 and ok1
    assert ret.shadow_drops == 1  # second unit dropped from 1-unit shadow buffer

    ret.pin([("P0", 0)], holder_tier="L0", window_id=0)
    ret.pin([("P0", 0)], holder_tier="L1", window_id=0)
    # Releasing secondary tier L1 must NOT evict primary_buffer
    ret.release([("P0", 0)], holder_tier="L1", window_id=0, now=10)
    assert pbuf.occupancy_units == 2

    # Releasing a key that was never pinned must NOT evict primary_buffer
    ret.release([("P0", 1)], holder_tier="L0", window_id=1, now=11)
    assert pbuf.occupancy_units == 2


def test_keep_table_eviction_protects_unreconciled_escalation() -> None:
    """KeepTable must not evict an unreconciled escalated entry when non-escalated work arrives."""
    kt = KeepTable(max_entries=1)
    kt.record("P0", 0, (1,), escalated=True)
    kt.record("P0", 1, (0,), escalated=False)
    delta = kt.reconcile("P0", 0, (1,))
    assert delta == (0,)


def test_pauli_frame_multi_observable_width_padding() -> None:
    """PauliFrame pads narrower provisional flips to `num_observables` before repair XOR."""
    pf = PauliFrame(num_observables=2)
    pf.commit("P0", 0, (1,), 10, provisional=True)
    pf.apply_repair_delta("P0", 0, (1, 0), 20)
    assert pf.get_frame("P0") == (0, 0)


def test_dem_empty_submodel_seam_bounds_and_override_weights() -> None:
    """Verify DEM edge cases: empty submodel, seam bounds check, and correlated override weights."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 6, 0, 3, pin_past_face=False)

    empty_sub, _keep_cols = wm.submodel_for_detectors([])
    assert empty_sub.detector_count == 0
    assert empty_sub.right_seam_detector_ids == ()
    assert empty_sub.owned_seam_detectors == ()

    # Short residual array must be bounds-checked cleanly (no IndexError)
    flips = wm.apply_commit_seam(
        np.ones(wm.fault_count, dtype=np.uint8), np.zeros(0, dtype=np.uint8)
    )
    assert flips == 0

    # Negative weight override (p = sigmoid(+2) ≈ 0.88 > 0.5) must be emitted, never dropped
    dem_override = wm.to_correlated_dem(
        weights_override=np.full(wm.fault_count, -2.0, dtype=np.float64)
    )
    assert isinstance(dem_override, stim.DetectorErrorModel)
    probs = [inst.args_copy()[0] for inst in dem_override.flattened() if inst.type == "error"]
    assert probs and any(p > 0.8 for p in probs)


def test_hierarchy_race_group_cancels_loser_and_freezes_records() -> None:
    """Race group cancels loser, releases link credits, freezes records, and drops late await."""
    eng = Engine()
    link_fast = CreditChannel(Channel(bandwidth_bps=100e9, latency_ticks=10), credits=2)
    link_slow = CreditChannel(Channel(bandwidth_bps=100e9, latency_ticks=10), credits=2)
    hier = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5)),
            Tier(name="L2_fast", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)),
            Tier(name="L2_slow", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=10.0)),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2_fast",
                policy=_AlwaysEscalate(),
                scope=RedoWindow(),
                link=link_fast,
                race_group="r0",
            ),
            TierEdge(
                src="L1",
                dst="L2_slow",
                policy=_AlwaysEscalate(),
                scope=RedoWindow(),
                link=link_slow,
                race_group="r0",
            ),
        ],
    )
    hier.attach_engine(eng)
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    job = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(wm.detector_count, dtype=np.uint8),
        num_rounds=6,
        window_model=wm,
    )
    snapshot: list[int] = []
    outcomes: list[Any] = []

    def _on_final(outcome: Any) -> None:
        snapshot.append(len(outcome.records))
        outcomes.append(outcome)

    hier.submit_window_async(eng, job, arrival_ticks=0, on_final=_on_final)
    eng.run()
    assert len(snapshot) == 1
    assert hier.pools["L2_slow"].jobs_executed == 0
    # Verify outcome.records was NOT mutated after on_final returned
    assert snapshot[0] == len(outcomes[0].records)
    assert link_fast.available_credits == 2
    assert link_slow.available_credits == 2

    # Also test losing racer held in await_slice: must send 0 packets & 0 dangling flow_start!
    eng2 = Engine()
    obs2 = _EventCollector()
    link_fast2 = Channel(bandwidth_bps=100e9, latency_ticks=10)
    link_slow2 = Channel(bandwidth_bps=100e9, latency_ticks=10)
    hier2 = DecodeHierarchy(
        tiers=[
            Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5)),
            Tier(name="L2_fast", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)),
            Tier(name="L2_slow", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2_fast",
                policy=_AlwaysEscalate(),
                scope=RedoWindow(),
                link=link_fast2,
                race_group="r1",
            ),
            TierEdge(
                src="L1",
                dst="L2_slow",
                policy=_AlwaysEscalate(),
                scope=RedoWindow(),
                link=link_slow2,
                race_group="r1",
            ),
        ],
    )
    hier2.attach_engine(eng2)
    await_call = [0]

    def _await_slow_second(_esc: Any, t_esc: int, resume: Any) -> None:
        idx = await_call[0]
        await_call[0] += 1
        if idx == 0:
            resume(t_esc)
        else:
            eng2.schedule_at(t_esc + us_to_ticks(5.0), lambda: resume(t_esc + us_to_ticks(5.0)))

    hier2.submit_window_async(
        eng2,
        job,
        arrival_ticks=0,
        await_slice=_await_slow_second,
        window_bounds=(0, 6, 0, 3, 6),
        observers=[obs2],
        on_final=lambda _o: None,
    )
    eng2.run()
    assert link_slow2.stats.packets_sent == 0
    slow_starts = [d for k, _t, d in obs2.events if k == "flow_start" and "L2_slow" in str(d)]
    assert slow_starts == []


# ---------------------------------------------------------------------------
# Track C: Decoders, Timing, Buffers, Links, Fabrics, PairCompare, Workloads
# ---------------------------------------------------------------------------


def test_ldpc_and_correlated_zero_fault_window_no_segfault() -> None:
    """BPOSD, BPLSD, BeliefMatching, and CorrelatedPyMatching safely handle 0-fault windows."""
    tc = TimingCatalog(round_count=6, distance=3)
    wm = tc.slice_window(0, 3, 0, 3)
    job = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(0, dtype=np.uint8),
        num_rounds=3,
        window_model=wm,
    )
    for dec in (
        BPOSDDecoder(),
        BPLSDDecoder(),
        BeliefMatchingDecoder(),
        CorrelatedPyMatchingDecoder(seam_observable_mode=True),
    ):
        res = dec.decode(job)
        assert res.logical_flips == (0,)
        assert res.converged is True

    with pytest.raises(ValueError, match="max_iter"):
        BPOSDDecoder(max_iter=0)
    with pytest.raises(ValueError, match="osd_order"):
        BPOSDDecoder(osd_order=-1)
    with pytest.raises(ValueError, match="lsd_order"):
        BPLSDDecoder(lsd_order=-1)


def test_correlated_pymatching_seam_observable_forced_class_weight() -> None:
    """CorrelatedPyMatchingDecoder(seam_observable_mode=True) populates forced_class_weight."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=5e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    syn = np.zeros(wm.detector_count, dtype=np.uint8)
    syn[0] = 1
    job = DecodeJob(stream_id="P0", window_id=0, syndrome=syn, num_rounds=6, window_model=wm)
    res = CorrelatedPyMatchingDecoder(seam_observable_mode=True).decode(job)
    assert res.forced_class_weight is not None
    assert np.isfinite(res.forced_class_weight)


def test_measured_host_timing_nesting_and_decoder_chip_call() -> None:
    """MeasuredHostTiming nests wall outer to thread CPU time and is invoked by DecoderChip."""
    mht = MeasuredHostTiming()
    chip = DecoderChip(core=ComputeCore(decoder=PyMatchingDecoder(), timing=mht))
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=1e-3, noise_model="SD6")
    cat = wl.patches[0].catalog
    assert isinstance(cat, FaultCatalog)
    wm = cat.slice_window(0, 6, 0, 3, pin_past_face=False)
    job = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(wm.detector_count, dtype=np.uint8),
        num_rounds=6,
        window_model=wm,
    )
    chip.decode(job)
    assert mht.last_wall_ns > 0
    assert mht.last_wall_ns >= mht.last_thread_cputime_ns


def test_empirical_timing_copy_independent_rng_and_metadata_override() -> None:
    """EmpiricalDistributionTiming copy uses independent RNG and honors result.escalated."""
    edt = EmpiricalDistributionTiming({("g", True): [50.0], ("g", False): [1.0]}, seed=42)
    edt_copy = copy.copy(edt)
    assert edt_copy._rng is not edt._rng

    job = DecodeJob(
        stream_id="P0",
        window_id=0,
        syndrome=np.zeros(4, dtype=np.uint8),
        num_rounds=3,
        metadata={"geometry": "g", "escalated": False},
    )
    res_esc = DecodeResult(logical_flips=(0,), physical_edges=None, converged=True, escalated=True)
    assert edt.estimate(job, res_esc).total_ticks() == us_to_ticks(50.0)


def test_syndrome_buffer_and_region_buffer_bit_conservation() -> None:
    """Duplicate-key writes and RegionBuffer dequeue_check preserve exact bit accounting."""
    buf = SyndromeBuffer(capacity_units=10)
    buf.write(BufferUnit(unit_key=("k0",), stream_id="P0", size_bits=100, arrival_ticks=0), now=0)
    buf.write(BufferUnit(unit_key=("k0",), stream_id="P0", size_bits=100, arrival_ticks=1), now=1)
    buf.release(("k0",), now=2)
    assert buf.occupancy_units == 0
    assert buf.occupancy_bits == 0

    class _DropOnDequeue:
        def on_enqueue(self, *args: Any, **kwargs: Any) -> CongestionSignal | None:
            del args, kwargs
            return None

        def on_dequeue(self, *args: Any, **kwargs: Any) -> CongestionSignal | None:
            del args, kwargs
            return CongestionSignal(tick=100, flow_id="P0", kind="drop")

        def reset_for_shot(self) -> None:
            pass

    rb = RegionBuffer(max_regions=10, sram_capacity_bits=64)
    rb.aqm = _DropOnDequeue()  # type: ignore[assignment]
    rb.write(BufferUnit(unit_key=("r0",), stream_id="P0", size_bits=64, arrival_ticks=0), now=0)
    rb.write(BufferUnit(unit_key=("r1",), stream_id="P0", size_bits=64, arrival_ticks=1), now=1)
    # Duplicate key update on spilled region
    rb.write(BufferUnit(unit_key=("r1",), stream_id="P0", size_bits=64, arrival_ticks=2), now=2)
    assert rb.occupancy_bits == 128
    # Trigger AQM drop on r0 via dequeue_check at t=100
    dropped, _ready = rb.dequeue_check(("r0",), now=100)
    assert dropped is True
    rb.release(("r1",), now=101)
    assert rb.occupancy_bits == 0
    assert rb._sram_used_bits == 0
    assert rb._dram_used_bits == 0


def test_reliable_channel_gbn_no_double_transmit_on_retry_exhaustion() -> None:
    """Retry exhaustion in ReliableChannel delivers queued packet once without duplicate send."""
    eng = Engine()
    ch = ReliableChannel(
        engine=eng,
        bandwidth_bps=100e9,
        latency_ticks=us_to_ticks(0.5),
        ack_latency_ticks=us_to_ticks(0.5),
        retransmit_timeout_ticks=us_to_ticks(2.0),
        bit_error_rate=0.0,
        retry_count=0,
        window_size=1,
    )
    events: list[tuple[Any, bool]] = []
    it0 = TransferItem(item_id="p0", flow_id="P0", payload=None, size_bits=64, arrival_ticks=0)
    it1 = TransferItem(item_id="p1", flow_id="P0", payload=None, size_bits=64, arrival_ticks=1)
    ch.send(it0, now=0, on_delivered=lambda item, _t, drop: events.append((item.item_id, drop)))
    # Queue p1 behind window_size=1, then force a Go-Back-N timeout on p0 with 0 retries left
    ch.send(it1, now=1, on_delivered=lambda item, _t, drop: events.append((item.item_id, drop)))
    ch._trigger_go_back_n(from_psn=0, now=us_to_ticks(0.1), from_nak=False)
    eng.run()
    # p1 must be transmitted on the physical wire exactly once (not double-sent!)
    p1_deliveries = [e for e in events if e[0] == "p1"]
    assert len(p1_deliveries) == 1
    assert p1_deliveries[0][1] is False
    assert ch._phy.stats.packets_sent == 2
    assert ch.stats.total_bits == it0.total_bits + it1.total_bits


def test_fabrics_deterministic_coords() -> None:
    """Fabric flow-to-coordinate mapping is deterministic and independent of PYTHONHASHSEED."""
    c1 = _deterministic_flow_coord("patch_alpha", 4, 4)
    c2 = _deterministic_flow_coord("patch_alpha", 4, 4)
    assert c1 == c2
    eng = Engine()
    mesh = Mesh2DFabric(width=4, height=4, engine=eng)
    tree = DeconetTreeGridFabric(width=4, height=4, engine=eng)
    assert mesh._coord_for_flow("patch_alpha") == c1
    tree_hops, grid_hops = tree.hop_count(c1, (0, 0))
    assert tree_hops >= 0 and grid_hops >= 0


def test_pair_compare_closed_graph_terminates() -> None:
    """passes_of terminates on a closed component with no boundary edges."""
    # 1 detector (index 0) with no boundary edge (odd defect cannot reach boundary)
    chip = Chip(
        detectors=np.array([0], dtype=np.int32),
        between=np.array([[0]], dtype=np.int32),
        to_boundary=np.array([np.iinfo(np.int64).max], dtype=np.int64),
    )
    passes, roots = passes_of(chip, np.array([0], dtype=np.int32))
    assert len(passes) >= 1
    assert roots.shape == (1,)


def test_workload_timing_trace_validation() -> None:
    """Workload.timing_trace rejects invalid barrier rounds, negative offsets, and bits <= 0."""
    with pytest.raises(ValueError, match="t_barrier_rounds"):
        Workload.timing_trace(
            num_patches=1, distance=3, total_rounds=6, p=1e-3, t_barrier_rounds=(6,)
        )
    with pytest.raises(ValueError, match="start_offsets_ticks"):
        Workload.timing_trace(
            num_patches=1, distance=3, total_rounds=6, p=1e-3, start_offsets_ticks=(-1,)
        )
    with pytest.raises(ValueError, match="bits_per_round"):
        TimingCatalog(round_count=6, distance=3, bits_per_round=0)


# ---------------------------------------------------------------------------
# Track D: Analytics, Metrics & Benchmarks
# ---------------------------------------------------------------------------


def test_find_min_servers_edge_cases() -> None:
    """find_min_servers handles max_high < 64, low > 64, np.bool_, and rejects invalid bounds."""
    res = find_min_servers(lambda m: np.bool_(m >= 10), max_high=32)  # type: ignore[arg-type,return-value]
    assert res.feasible and res.min_servers == 10

    res_hi = find_min_servers(lambda m: m >= 120, low=100)
    assert res_hi.feasible and res_hi.min_servers == 120

    with pytest.raises(ValueError, match="high"):
        find_min_servers(lambda _m: True, low=10, high=5)
    with pytest.raises(ValueError, match="length 2"):
        find_min_servers(lambda _m: (True,), low=1, high=4)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="bool"):
        find_min_servers(lambda _m: 1, low=1, high=4)  # type: ignore[arg-type,return-value]


def test_metrics_ndarray_and_inf_and_wilson_bounds() -> None:
    """Metric summaries accept np.ndarray, filter non-finite values, and validate wilson_ci."""
    arr = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    s = summarize_reaction_times(arr)  # type: ignore[arg-type]
    assert s["p50_us"] == pytest.approx(3.0)

    s_inf = summarize_reaction_times([1.0, float("inf"), float("nan"), 3.0])
    assert np.isfinite(s_inf["p50_us"])
    assert compute_ccdf_quantiles(arr)["50"] == pytest.approx(3.0)  # type: ignore[arg-type]
    bd_ok = LatencyBreakdown(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    bd_inf = LatencyBreakdown(0.0, 0.0, 0.0, 999.0, 0.0, 0.0)
    summary = compute_latency_summary([1.0, float("inf"), 3.0], [bd_ok, bd_inf, bd_ok])
    assert np.isfinite(summary[0])
    assert summary[5].decode_us == pytest.approx(1.0)
    assert summary[6].decode_us == pytest.approx(1.0)
    hist = compute_latency_histogram([1.0, float("nan"), float("inf")])
    assert isinstance(hist, dict) and sum(hist.values()) == 1

    with pytest.raises(ValueError):
        wilson_ci(20, 10)
    with pytest.raises(ValueError):
        wilson_ci(-1, 10)


def test_merge_shot_reports_zero_window_and_collect_streaming_empty() -> None:
    """merge_shot_reports keeps rates <= 1.0 with 0-window batches; collect_streaming guards 0."""
    bd = LatencyBreakdown(0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    r0 = ShotReport(
        workload_name="w",
        noise_model="SD6",
        p=0.001,
        distance=3,
        rounds=9,
        num_patches=1,
        num_shots=1,
        logical_errors=0,
        logical_error_rate=0.0,
        ler_ci_low=0.0,
        ler_ci_high=0.5,
        ler_per_round=0.0,
        latency_mean_us=10.0,
        latency_p50_us=10.0,
        latency_p99_us=10.0,
        latency_p999_us=10.0,
        latency_max_us=10.0,
        breakdown=bd,
        p99_breakdown=bd,
        deadline_miss_rate=1.0,
        buffer_drop_rate=0.0,
        buffer_peak_units=0,
        barrier_violations=0,
        total_stall_us=0.0,
        tier_reports={},
        thermal_summary=ThermalSummary(stage_mw={}, stage_budgets_mw={}),
        peak_qlops=0.0,
        effective_qlops=0.0,
        effective_rounds_per_sec=0.0,
        total_windows=0,
    )
    r1 = ShotReport(**{**r0.__dict__, "total_windows": 10})
    merged = merge_shot_reports([r0, r1])
    assert merged.deadline_miss_rate == pytest.approx(1.0)
    assert merged.deadline_miss_rate <= 1.0

    wl = Workload.timing_trace(num_patches=1, distance=3, total_rounds=3, p=1e-3)
    task = Task(
        name="zero_shots",
        system_factory=lambda: System(
            qpu=SuperconductingQpu(),
            hierarchy=DecodeHierarchy(
                tiers=[
                    Tier(
                        name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5)
                    )
                ]
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=0),
        ),
        workload=wl,
        shots=0,
    )
    with pytest.raises(ValueError, match="0 batches"):
        collect_streaming([task])
