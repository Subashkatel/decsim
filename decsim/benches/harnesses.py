"""The 4 standalone micro-benches sharing zero-divergence classes with `System`.

- BufferBench: sweeps buffer capacity, port count, DART-Q SRAM-fit knee, and
  AQM (PIE / CoDel / TailDrop) in milliseconds using exact discrete-event time.
- LinkBench: sweeps Channel / CreditChannel / ReliableChannel (Soft-RoCE BER) /
  PacketReplication (NVQLink) / Mesh2DFabric / DeconetTreeGridFabric.
- QueueBench: sweeps any Scheduler (EDF, SWIPER, Triage, ZygOS, Shinjuku, custom)
  and multi-stream AIMD fairness across `num_servers` without running Stim.
- DecoderBench: sweeps any Decoder or composable DecoderChip over a Workload,
  reporting LER, cycle breakdown, bank conflicts, RAW hazards, k-tolerant
  real-time cutoff L_cutoff^k, and 4K thermal feasibility.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

from decsim.benches.drivers import ArrivalEvent
from decsim.buffers.buffers import SyndromeBuffer
from decsim.engine import Engine, ticks_to_us, us_to_ticks
from decsim.escalation.aimd import jain_fairness_index
from decsim.interfaces import (
    BufferUnit,
    ConfidenceSignal,
    DecodeJob,
    Decoder,
    HardwareFootprint,
    LinkModel,
    QueueJob,
    Scheduler,
    TimingModel,
    TransferItem,
)
from decsim.microarch.chip import DecoderChip, TechLibrary
from decsim.schedulers.policies import (
    FifoScheduler,
    PreemptiveScheduler,
    WorkStealingScheduler,
)
from decsim.windows.schemes import SlidingWindow
from decsim.workloads.workloads import Workload


@dataclasses.dataclass(frozen=True)
class BufferBenchResult:
    """Metrics produced by standalone `BufferBench`."""

    arrivals: int
    admitted: int
    dropped: int
    stalled: int
    spilled: int
    ecn_marks: int
    peak_units: int
    mean_occupancy: float
    mean_sojourn_us: float
    p99_sojourn_us: float
    port_wait_us: float
    spill_us: float
    occupancy_histogram: dict[int, float]


class BufferBench:
    """Standalone micro-bench for any `SyndromeBuffer` / `PortedSRAM` / `RegionBuffer`."""

    def __init__(
        self,
        *,
        buffer: SyndromeBuffer,
        driver: Any,
        service_ticks_fn: Callable[[ArrivalEvent], int] | None = None,
        service_us: float = 1.0,
    ) -> None:
        self.buffer = buffer
        self.driver = driver
        self._service_fn = (
            service_ticks_fn
            if service_ticks_fn is not None
            else (lambda _ev: us_to_ticks(service_us))
        )

    def run(self) -> BufferBenchResult:
        """Execute exact discrete-event buffer benchmark with stall backpressure & CoDel drops."""
        import collections

        events: list[ArrivalEvent] = self.driver.generate()
        eng = Engine()
        sojourns_us: list[float] = []
        # Ready-for-consumer FIFO of (unit_key, event, orig_arrival_ticks, write_ready_tick)
        service_q: collections.deque[tuple[tuple[Any, ...], ArrivalEvent, int, int]] = (
            collections.deque()
        )
        # Upstream backpressure stall queue when buffer.on_full == "stall"
        stalled_q: collections.deque[ArrivalEvent] = collections.deque()
        consumer_busy = [False]

        def _try_drain_stalled() -> None:
            while stalled_q:
                ev = stalled_q[0]
                key = ("bench", ev.seq_id)
                unit = BufferUnit(
                    unit_key=key,
                    stream_id=ev.stream_id,
                    size_bits=ev.size_bits,
                    arrival_ticks=ev.arrival_ticks,
                    deadline_ticks=ev.deadline_ticks,
                )
                if not self.buffer.has_room(size_bits=unit.size_bits, units=1):
                    break
                stalled_q.popleft()
                ok, ready = self.buffer.write(unit, eng.now)
                if ok:
                    service_q.append((key, ev, ev.arrival_ticks, ready))
                    _schedule_consumer()

        def _schedule_consumer() -> None:
            if consumer_busy[0] or not service_q:
                return
            key, ev, orig_arr, write_ready = service_q[0]
            start_at = max(eng.now, write_ready)
            consumer_busy[0] = True

            def _begin_service() -> None:
                if not service_q:
                    consumer_busy[0] = False
                    return
                k, e, arr, _ = service_q.popleft()
                # Check dequeue-time AQM (e.g. CoDel drop mode) in chronological eng.now!
                dropped, read_ready = self.buffer.dequeue_check(k, eng.now)
                if dropped:
                    consumer_busy[0] = False
                    _try_drain_stalled()
                    _schedule_consumer()
                    return
                svc = e.service_ticks if e.service_ticks is not None else self._service_fn(e)
                done = read_ready + max(1, svc)

                def _finish(uk: tuple[Any, ...] = k, oa: int = arr) -> None:
                    self.buffer.release(uk, now=eng.now, notify_aqm=False)
                    sojourns_us.append(ticks_to_us(max(0, eng.now - oa)))
                    consumer_busy[0] = False
                    _try_drain_stalled()
                    _schedule_consumer()

                eng.schedule_at(done, _finish, label=f"rel:{e.seq_id}")

            eng.schedule_at(start_at, _begin_service, label=f"svc:{ev.seq_id}")

        def _handle_arrival(ev: ArrivalEvent) -> None:
            now = eng.now
            key = ("bench", ev.seq_id)
            unit = BufferUnit(
                unit_key=key,
                stream_id=ev.stream_id,
                size_bits=ev.size_bits,
                arrival_ticks=now,
                deadline_ticks=ev.deadline_ticks,
            )
            ok, ready = self.buffer.write(unit, now)
            if not ok:
                if self.buffer.on_full == "stall":
                    stalled_q.append(ev)
                return
            service_q.append((key, ev, now, ready))
            _schedule_consumer()

        for ev in events:
            eng.schedule_at(
                ev.arrival_ticks,
                lambda e=ev: _handle_arrival(e),
                label=f"arr:{ev.seq_id}",
            )

        end_tick = eng.run()
        st = self.buffer.stats
        mean_soj = float(np.mean(sojourns_us)) if sojourns_us else 0.0
        p99_soj = float(np.percentile(sojourns_us, 99)) if sojourns_us else 0.0
        return BufferBenchResult(
            arrivals=len(events),
            admitted=st.writes_admitted,
            dropped=st.writes_dropped,
            stalled=st.writes_stalled,
            spilled=st.writes_spilled,
            ecn_marks=st.ecn_marks,
            peak_units=st.peak_units,
            mean_occupancy=self.buffer.mean_occupancy(max(1, end_tick)),
            mean_sojourn_us=mean_soj,
            p99_sojourn_us=p99_soj,
            port_wait_us=ticks_to_us(st.total_port_wait_ticks),
            spill_us=ticks_to_us(st.total_spill_ticks),
            occupancy_histogram=self.buffer.occupancy_histogram(max(1, end_tick)),
        )


@dataclasses.dataclass(frozen=True)
class LinkBenchResult:
    """Metrics produced by standalone `LinkBench`."""

    sent: int
    delivered: int
    dropped: int
    retransmissions: int
    mean_latency_us: float
    p50_latency_us: float
    p99_latency_us: float
    max_latency_us: float
    throughput_gbps: float
    total_energy_pj: float
    average_power_mw: float


class LinkBench:
    """Standalone micro-bench for any `LinkModel` (Channel, Soft-RoCE, NVQLink, Fabric)."""

    def __init__(
        self,
        *,
        link: LinkModel,
        driver: Any,
        header_bits: int = 64,
    ) -> None:
        self.link = link
        self.driver = driver
        self.header_bits = header_bits

    def run(self) -> LinkBenchResult:
        """Execute exact discrete-event link benchmark."""
        events: list[ArrivalEvent] = self.driver.generate()
        eng = Engine()
        if hasattr(self.link, "attach_engine"):
            self.link.attach_engine(eng)

        latencies_us: list[float] = []
        delivered = [0]
        dropped = [0]
        bits_delivered = [0]

        for ev in events:
            item = TransferItem(
                item_id=ev.seq_id,
                flow_id=ev.stream_id,
                arrival_ticks=ev.arrival_ticks,
                size_bits=ev.size_bits,
                header_bits=self.header_bits,
                deadline_ticks=ev.deadline_ticks,
            )

            def _send(it: TransferItem = item) -> None:
                def _on_rx(rx_it: TransferItem, tick: int, is_drop: bool) -> None:
                    if is_drop:
                        dropped[0] += 1
                    else:
                        delivered[0] += 1
                        bits_delivered[0] += rx_it.total_bits
                        latencies_us.append(ticks_to_us(max(0, tick - rx_it.arrival_ticks)))

                self.link.send(it, eng.now, _on_rx)

            eng.schedule_at(ev.arrival_ticks, _send, label=f"tx:{ev.seq_id}")

        end_tick = eng.run()
        wall_s = max(1e-12, ticks_to_us(max(1, end_tick)) * 1e-6)
        throughput_gbps = (bits_delivered[0] / wall_s) / 1e9
        stats = getattr(self.link, "stats", None)
        rtx = stats.retransmissions if stats is not None else 0
        energy_pj = stats.total_energy_pj if stats is not None else 0.0
        # Power (mW) = Energy (pJ) / time (ns)
        avg_mw = energy_pj / max(1e-9, ticks_to_us(max(1, end_tick)) * 1e3)
        arr = np.asarray(latencies_us, dtype=np.float64) if latencies_us else np.zeros(1)
        return LinkBenchResult(
            sent=len(events),
            delivered=delivered[0],
            dropped=dropped[0],
            retransmissions=rtx,
            mean_latency_us=float(np.mean(arr)) if latencies_us else 0.0,
            p50_latency_us=float(np.percentile(arr, 50)) if latencies_us else 0.0,
            p99_latency_us=float(np.percentile(arr, 99)) if latencies_us else 0.0,
            max_latency_us=float(np.max(arr)) if latencies_us else 0.0,
            throughput_gbps=throughput_gbps,
            total_energy_pj=energy_pj,
            average_power_mw=avg_mw,
        )


@dataclasses.dataclass(frozen=True)
class QueueBenchResult:
    """Metrics produced by standalone `QueueBench`."""

    completed: int
    mean_wait_us: float
    p99_wait_us: float
    mean_sojourn_us: float
    p99_sojourn_us: float
    utilization: float
    deadline_miss_rate: float
    preemptions: int
    steals: int
    stream_jain_fairness: float


class QueueBench:
    """Standalone multi-server queueing bench for any `Scheduler` policy."""

    def __init__(
        self,
        *,
        scheduler: Scheduler | None = None,
        num_servers: int = 2,
        driver: Any,
        service_ticks_fn: Callable[[ArrivalEvent], int] | None = None,
        service_us: float = 1.5,
    ) -> None:
        if num_servers <= 0:
            raise ValueError("num_servers must be >= 1")
        self.scheduler: Scheduler = scheduler if scheduler is not None else FifoScheduler()
        self.num_servers = num_servers
        self.driver = driver
        self._service_fn = (
            service_ticks_fn
            if service_ticks_fn is not None
            else (lambda _ev: us_to_ticks(service_us))
        )

    def run(self) -> QueueBenchResult:
        """Run exact discrete-event GI/G/m queue simulation with pluggable scheduler."""
        events: list[ArrivalEvent] = self.driver.generate()
        eng = Engine()
        ready_q: list[QueueJob] = []
        busy = [False] * self.num_servers
        remaining: dict[int, int] = {}
        first_start: dict[int, int] = {}

        waits_us: list[float] = []
        sojourns_us: list[float] = []
        deadline_misses = [0]
        total_busy_ticks = [0]
        per_stream_done: dict[Any, int] = {}

        is_ws = isinstance(self.scheduler, WorkStealingScheduler)
        is_preempt = isinstance(self.scheduler, PreemptiveScheduler)

        def _dispatch() -> None:
            for srv in range(self.num_servers):
                if busy[srv]:
                    continue
                if is_ws:
                    assert isinstance(self.scheduler, WorkStealingScheduler)
                    job = self.scheduler.pop_for_worker(srv)
                    if job is None:
                        continue
                else:
                    if not ready_q:
                        break
                    job = self.scheduler.pop_next(ready_q, eng.now)

                busy[srv] = True
                if job.job_id not in first_start:
                    first_start[job.job_id] = eng.now
                rem = remaining[job.job_id]

                if is_preempt:
                    assert isinstance(self.scheduler, PreemptiveScheduler)
                    run_t, left_t, preempted = self.scheduler.slice_service(rem)
                else:
                    run_t, left_t, preempted = rem, 0, False

                total_busy_ticks[0] += run_t

                def _on_done(
                    s_idx: int = srv,
                    j: QueueJob = job,
                    left: int = left_t,
                    was_pre: bool = preempted,
                ) -> None:
                    busy[s_idx] = False
                    if was_pre and left > 0:
                        remaining[j.job_id] = left
                        ready_q.append(j)
                    else:
                        soj = max(0, eng.now - j.arrival_ticks)
                        wait = max(0, first_start[j.job_id] - j.arrival_ticks)
                        waits_us.append(ticks_to_us(wait))
                        sojourns_us.append(ticks_to_us(soj))
                        if j.deadline_ticks is not None and eng.now > j.deadline_ticks:
                            deadline_misses[0] += 1
                        per_stream_done[j.stream_id] = per_stream_done.get(j.stream_id, 0) + 1
                    _dispatch()

                eng.schedule_in(run_t, _on_done, label=f"srv{srv}:job{job.job_id}")

        for ev in events:
            svc = max(
                1,
                ev.service_ticks if ev.service_ticks is not None else self._service_fn(ev),
            )
            qjob = QueueJob(
                job_id=ev.seq_id,
                stream_id=ev.stream_id,
                arrival_ticks=ev.arrival_ticks,
                deadline_ticks=ev.deadline_ticks,
                defect_weight=ev.defect_weight,
                service_ticks=svc,
                is_auxiliary=ev.is_auxiliary,
                is_critical=ev.is_critical,
                speculation_depth=ev.speculation_depth,
            )

            def _on_arr(qj: QueueJob = qjob, s: int = svc) -> None:
                remaining[qj.job_id] = s
                if is_ws:
                    assert isinstance(self.scheduler, WorkStealingScheduler)
                    self.scheduler.enqueue_for_worker(qj.job_id % self.num_servers, qj)
                else:
                    ready_q.append(qj)
                _dispatch()

            eng.schedule_at(ev.arrival_ticks, _on_arr, label=f"qarr:{ev.seq_id}")

        end_tick = eng.run()
        util = min(1.0, total_busy_ticks[0] / max(1, end_tick * self.num_servers))
        preempts = (
            self.scheduler.preemptions if isinstance(self.scheduler, PreemptiveScheduler) else 0
        )
        steals = self.scheduler.steals if isinstance(self.scheduler, WorkStealingScheduler) else 0
        fair = jain_fairness_index([float(v) for v in per_stream_done.values()])
        return QueueBenchResult(
            completed=len(sojourns_us),
            mean_wait_us=float(np.mean(waits_us)) if waits_us else 0.0,
            p99_wait_us=float(np.percentile(waits_us, 99)) if waits_us else 0.0,
            mean_sojourn_us=float(np.mean(sojourns_us)) if sojourns_us else 0.0,
            p99_sojourn_us=float(np.percentile(sojourns_us, 99)) if sojourns_us else 0.0,
            utilization=util,
            deadline_miss_rate=deadline_misses[0] / max(1, len(sojourns_us)),
            preemptions=preempts,
            steals=steals,
            stream_jain_fairness=fair,
        )


@dataclasses.dataclass(frozen=True)
class DecoderBenchResult:
    """Metrics produced by standalone `DecoderBench` including k-tolerant cutoff."""

    shots: int
    logical_errors: int
    logical_error_rate: float
    mean_cycles: float
    p99_cycles: float
    mean_us: float
    p99_us: float
    max_us: float
    mean_bank_conflict_cycles: float
    mean_raw_hazard_cycles: float
    k_tolerant_cutoff_us: float
    footprint: HardwareFootprint | None
    feasible_4k: bool


class DecoderBench:
    """Standalone micro-bench for any `Decoder` or composable `DecoderChip`."""

    def __init__(
        self,
        *,
        decoder: Decoder,
        workload: Workload,
        timing: TimingModel | None = None,
        confidence: ConfidenceSignal | None = None,
        window_manager: Any = None,
        k_tolerance: float = 2.0,
        budget_4k_mw: float = 1500.0,
    ) -> None:
        self.decoder = decoder
        self.workload = workload
        self.timing = timing
        self.confidence = confidence
        self.window_manager = window_manager
        self.k_tolerance = k_tolerance
        self.budget_4k_mw = budget_4k_mw

    def run(self, *, shots: int = 100, seed: int = 0) -> DecoderBenchResult:
        """Run standalone decode bench over `shots` Stim samples."""
        patch = self.workload.primary_patch
        sampler = patch.circuit.compile_detector_sampler(seed=seed)
        dets, obs = sampler.sample(shots=shots, separate_observables=True)
        dets = dets.astype(np.uint8, copy=False)
        obs = obs.astype(np.uint8, copy=False)

        wm_mgr = self.window_manager
        plans = (
            wm_mgr.plan_windows(patch.total_rounds)
            if wm_mgr is not None
            else SlidingWindow(commit_rounds=patch.total_rounds, buffer_rounds=0).plan_windows(
                patch.total_rounds
            )
        )
        models = [
            patch.catalog.slice_window(sp.start_round, sp.end_round, sp.commit_start, sp.commit_end)
            for sp in plans
        ]

        logical_errors = 0
        cycles_list: list[int] = []
        us_list: list[float] = []
        bank_list: list[int] = []
        raw_list: list[int] = []

        for s in range(shots):
            acc = [0] * max(1, patch.catalog.num_observables)
            for sp, wm in zip(plans, models, strict=True):
                job = DecodeJob(
                    stream_id=patch.patch_id,
                    window_id=sp.window_id,
                    syndrome=wm.extract_syndrome(dets[s]),
                    num_rounds=sp.num_rounds,
                    window_model=wm,
                )
                res = self.decoder.decode(job)
                stages = res.stage_cycles
                svc_ticks = res.service_ticks
                if self.timing is not None:
                    stages = self.timing.estimate(job, res)
                    svc_ticks = stages.total_ticks()
                if self.confidence is not None and res.confidence is None:
                    c = self.confidence.score(job, res)
                    svc_ticks += c.compute_ticks

                cycles_list.append(stages.total_cycles if stages is not None else 0)
                bank_list.append(stages.bank_conflict_cycles if stages is not None else 0)
                raw_list.append(stages.raw_hazard_cycles if stages is not None else 0)
                us_list.append(ticks_to_us(svc_ticks))

                for i, bit in enumerate(res.logical_flips):
                    if i < len(acc):
                        acc[i] ^= int(bit) & 1

            failed = any((acc[i] ^ int(obs[s, i])) & 1 for i in range(obs.shape[1]))
            if failed:
                logical_errors += 1

        q_pct = min(99.99, 100.0 * (1.0 - 10.0 ** (-self.k_tolerance)))
        fp = self.decoder.footprint if isinstance(self.decoder, DecoderChip) else None
        feasible = (
            TechLibrary.is_4k_feasible(fp, budget_mw=self.budget_4k_mw) if fp is not None else True
        )
        return DecoderBenchResult(
            shots=shots,
            logical_errors=logical_errors,
            logical_error_rate=logical_errors / max(1, shots),
            mean_cycles=float(np.mean(cycles_list)) if cycles_list else 0.0,
            p99_cycles=float(np.percentile(cycles_list, 99)) if cycles_list else 0.0,
            mean_us=float(np.mean(us_list)) if us_list else 0.0,
            p99_us=float(np.percentile(us_list, 99)) if us_list else 0.0,
            max_us=float(np.max(us_list)) if us_list else 0.0,
            mean_bank_conflict_cycles=float(np.mean(bank_list)) if bank_list else 0.0,
            mean_raw_hazard_cycles=float(np.mean(raw_list)) if raw_list else 0.0,
            k_tolerant_cutoff_us=float(np.percentile(us_list, q_pct)) if us_list else 0.0,
            footprint=fp,
            feasible_4k=feasible,
        )
