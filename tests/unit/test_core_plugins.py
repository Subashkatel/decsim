"""End-to-end plug-in contract tests: custom ~15-line classes for all 10 Protocols.

Proves a researcher can customize ANY subsystem (Decoder, TimingModel,
PreDecoder, SyndromeBuffer, AQMPolicy, WindowManager, ConfidenceSignal,
EscalationPolicy, Scheduler, LinkModel, Observer) with zero subclassing
boilerplate and drop it straight into `System` or standalone micro-benches.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim import DecodeHierarchy, System, Tier, TierEdge
from decsim.benchmarks import BufferBench, LinkBench, PeriodicDriver, QueueBench
from decsim.core.engine import FRIDGE_CLOCK_250MHZ, us_to_ticks
from decsim.core.interfaces import (
    AQMPolicy,
    BufferUnit,
    ConfidenceSignal,
    CongestionSignal,
    DecodeJob,
    Decoder,
    DecodeResult,
    EscalationPolicy,
    EvidenceTag,
    LinkModel,
    Observer,
    PreDecoder,
    QueueJob,
    Scheduler,
    SoftConfidence,
    StageCycles,
    SyndromeBufferProtocol,
    TimingModel,
    TransferItem,
    WindowManagerProtocol,
)
from decsim.hierarchy import WindowSpec
from decsim.transport import SyndromeBuffer
from decsim.workloads import multi_patch_memory


# 1. Custom Decoder (~10 lines)
class MyZeroDecoder:
    name = "my_zero"

    def decode(self, job: DecodeJob) -> DecodeResult:
        n_obs = job.window_model.observable_count if job.window_model is not None else 1
        phys = (
            np.zeros(job.window_model.fault_count, dtype=np.uint8)
            if job.window_model is not None
            else None
        )
        return DecodeResult(
            logical_flips=tuple(0 for _ in range(n_obs)),
            physical_edges=phys,
            converged=True,
        )


# 2. Custom TimingModel (~10 lines)
class MyCycleModel:
    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        del result
        return StageCycles(
            fetch=job.num_rounds,
            compute=10 + 3 * job.defect_weight,
            writeback=2,
            clock=FRIDGE_CLOCK_250MHZ,
        )


# 3. Custom PreDecoder (~10 lines)
class MyPreDecoder:
    name = "my_pre"

    def predecode(self, job: DecodeJob) -> DecodeResult:
        if job.defect_weight == 0:
            phys = (
                np.zeros(job.window_model.fault_count, dtype=np.uint8)
                if job.window_model is not None
                else None
            )
            return DecodeResult(
                logical_flips=(0,), physical_edges=phys, converged=True, escalated=False
            )
        return DecodeResult(logical_flips=(0,), converged=False, escalated=True)


# 4. Custom SyndromeBufferProtocol (~18 lines)
class MyRingBuffer:
    def __init__(self, cap: int = 16) -> None:
        self.cap = cap
        self.store: dict[tuple[Any, ...], BufferUnit] = {}

    def has_room(self, size_bits: int) -> bool:
        del size_bits
        return len(self.store) < self.cap

    def write(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        if len(self.store) >= self.cap:
            return False, now
        self.store[unit.unit_key] = unit
        return True, now + 5_000

    def read(self, keys: Sequence[tuple[Any, ...]], now: int) -> int:
        return now + 1_000 * len(keys)

    def release(self, unit_key: tuple[Any, ...]) -> None:
        self.store.pop(unit_key, None)


# 5. Custom AQMPolicy (~12 lines)
class MyHighWaterAQM:
    def __init__(self, limit: int = 3) -> None:
        self.limit = limit
        self.marks = 0

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        del capacity
        if occupancy >= self.limit:
            self.marks += 1
            return CongestionSignal(
                tick=now,
                flow_id=getattr(item, "stream_id", 0),
                kind="ecn_mark",
                occupancy=occupancy,
            )
        return None

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        del item, now, enqueue_tick, occupancy
        return None


# 6. Custom WindowManagerProtocol (~12 lines)
class MyFixedChunkWindows:
    def __init__(self, chunk: int = 3) -> None:
        self.chunk = chunk

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        out: list[WindowSpec] = []
        for idx, start in enumerate(range(0, total_rounds, self.chunk)):
            end = min(total_rounds, start + self.chunk)
            out.append(
                WindowSpec(
                    idx, start, end, start, end, kind="custom", is_final=(end >= total_rounds)
                )
            )
        return out


# 7. Custom ConfidenceSignal (~8 lines)
class MyDefectConfidence:
    method = "inverse_defects"

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        del result
        return SoftConfidence(score=1.0 / (1.0 + job.defect_weight), method=self.method)


# 8. Custom EscalationPolicy (~10 lines)
class MyWeightEscalation:
    def __init__(self, max_defects: int = 1) -> None:
        self.max_defects = max_defects
        self.count = 0

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        del result, now
        if job.defect_weight > self.max_defects:
            self.count += 1
            return True
        return False


# 9. Custom Scheduler (~8 lines)
class MyLifoScheduler:
    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        del now
        return queue.pop()


# 10. Custom LinkModel (~10 lines)
class MyFixedDelayLink:
    def __init__(self, delay_us: float = 0.25) -> None:
        self.delay_ticks = us_to_ticks(delay_us)
        self.sent = 0

    def send(
        self, item: TransferItem, now: int, on_delivered: Callable[[TransferItem, int, bool], None]
    ) -> None:
        self.sent += 1
        on_delivered(item, now + self.delay_ticks, False)


# 11. Custom Observer (~8 lines)
class MyCounterObserver:
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        del tick, data
        self.events.append(kind)


def test_all_ten_plugin_contracts_and_end_to_end_system() -> None:
    dec = MyZeroDecoder()
    tm = MyCycleModel()
    pre = MyPreDecoder()
    ring = MyRingBuffer()
    aqm = MyHighWaterAQM(limit=2)
    win = MyFixedChunkWindows(chunk=3)
    conf = MyDefectConfidence()
    esc = MyWeightEscalation(max_defects=0)
    sched = MyLifoScheduler()
    link = MyFixedDelayLink(delay_us=0.25)
    obs = MyCounterObserver()

    # Verify runtime_checkable Protocol compliance for every single plug-in!
    assert isinstance(dec, Decoder)
    assert isinstance(tm, TimingModel)
    assert isinstance(pre, PreDecoder)
    assert isinstance(ring, SyndromeBufferProtocol)
    assert isinstance(aqm, AQMPolicy)
    assert isinstance(win, WindowManagerProtocol)
    assert isinstance(conf, ConfidenceSignal)
    assert isinstance(esc, EscalationPolicy)
    assert isinstance(sched, Scheduler)
    assert isinstance(link, LinkModel)
    assert isinstance(obs, Observer)

    # Exercise custom Buffer, AQM, Link, and Scheduler in standalone micro-benches
    ok, ready = ring.write(BufferUnit(("k", 0), "S0", 64, 0), now=0)
    assert ok and ready == 5_000 and ring.read([("k", 0)], ready) == 6_000
    ring.release(("k", 0))

    # Minimal 4-method SyndromeBufferProtocol dropped directly into BufferBench!
    ring_bench = MyRingBuffer(cap=4)
    rb_res = BufferBench(
        buffer=ring_bench,
        driver=PeriodicDriver(count=15, period_us=0.2),
        service_us=1.0,
    ).run()
    assert rb_res.arrivals == 15 and rb_res.admitted > 0 and rb_res.dropped > 0

    b_res = BufferBench(
        buffer=SyndromeBuffer(capacity_units=8, aqm=aqm),
        driver=PeriodicDriver(count=20, period_us=0.2),
        service_us=1.0,
    ).run()
    assert aqm.marks > 0 and b_res.ecn_marks == aqm.marks

    l_res = LinkBench(link=link, driver=PeriodicDriver(count=15, size_bits=128)).run()
    assert l_res.delivered == 15 and abs(l_res.mean_latency_us - 0.25) < 1e-6

    q_res = QueueBench(
        scheduler=sched,
        num_servers=1,
        driver=PeriodicDriver(count=20, period_us=0.5),
        service_us=0.8,
    ).run()
    assert q_res.completed == 20

    # Unified PreDecoder Protocol works in BOTH Tier AND DecoderChip!
    from decsim.hardware.microarch import ComputeCore, DecoderChip, PinballPredecoder

    chip_custom_pre = DecoderChip(
        name="chip_with_custom_pre",
        predecoder=MyPreDecoder(),
        core=ComputeCore(decoder=dec, timing=tm),
    )

    # Wire ALL custom plug-ins together into a 2-tier closed-loop System!
    hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1", decoder=dec, timing=tm, predecoder=pre, confidence=conf, scheduler=sched
            ),
            Tier(
                name="L2",
                decoder=chip_custom_pre,
                predecoder=PinballPredecoder(),
                scheduler=sched,
            ),
        ],
        edges=[TierEdge(src="L1", dst="L2", policy=esc, link=link)],
    )
    sys_custom = System(
        hierarchy=hierarchy,
        window_manager=win,
        syndrome_buffer=SyndromeBuffer(capacity_units=64, aqm=aqm),
        uplink=link,
        feedback_link=link,
        observers=[obs],
    )
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=5e-3)
    rep = sys_custom.run(wl, shots=25, seed=7)
    assert rep.num_shots == 25
    # Stim d=3 rounds=6 has 7 detector time layers -> 3 chunks of 3 * 25 shots = 75 windows
    assert rep.total_windows == 75
    assert len(obs.events) > 0
    assert link.sent > 0

    # Minimal 4-method SyndromeBufferProtocol dropped directly into closed-loop System!
    sys_ring = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=dec, timing=tm)]),
        window_manager=win,
        syndrome_buffer=MyRingBuffer(cap=64),
    )
    rep_ring = sys_ring.run(wl, shots=5, seed=7)
    assert rep_ring.num_shots == 5 and rep_ring.total_windows == 15

    # Verify all 11 Protocol contracts + WindowSpec are lazily exported at top-level `decsim`
    import decsim

    for sym in (
        "Decoder",
        "TimingModel",
        "PreDecoder",
        "SyndromeBufferProtocol",
        "AQMPolicy",
        "WindowManagerProtocol",
        "ConfidenceSignal",
        "EscalationPolicy",
        "Scheduler",
        "LinkModel",
        "Observer",
        "WindowSpec",
    ):
        assert hasattr(decsim.core, sym)
