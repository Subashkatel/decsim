"""Generic L1/L2/L3... DecodeHierarchy DAG, DecoderPool, TierEdge, and CommitStage.

Supports both synchronous single-window calls (`process_window`) and full
continuous-time discrete-event `Engine`-driven concurrent multi-patch execution
(`submit_window_async`), with:
- 1-tier baselines, 2-tier, 3-tier, or arbitrary acyclic N-tier DAGs
- Parallel racing tiers via `race_group`
- All 5 typed inter-tier contracts (`TierContract`)
- Real per-tier bounded input buffer occupancy, AQM congestion signals, and
  pluggable `Scheduler` competition across concurrent patches
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.buffers.buffers import SyndromeBuffer
from decsim.engine import Engine, ticks_to_us, us_to_ticks
from decsim.escalation.policies import FixedThreshold, KeepTable
from decsim.escalation.scopes import ClusterHaloScope, EscalationSlice
from decsim.interfaces import (
    BufferUnit,
    ConfidenceSignal,
    DecodeJob,
    Decoder,
    DecodeResult,
    EscalationPolicy,
    EvidenceTag,
    HardwareFootprint,
    LinkModel,
    Observer,
    PreDecoder,
    QueueJob,
    Scheduler,
    SoftConfidence,
    ThermalDomain,
    TierContract,
    TimingModel,
    TransferItem,
)
from decsim.observe.metrics import TierReport
from decsim.pauli_frame.frame import PauliFrame
from decsim.schedulers.policies import (
    FifoScheduler,
    PreemptiveScheduler,
)


def _buf_has_room(buf: Any, size_bits: int) -> bool:
    try:
        return bool(buf.has_room(size_bits=size_bits, units=1))
    except TypeError:
        return bool(buf.has_room(size_bits))


def _buf_contains(buf: Any, key: tuple[Any, ...]) -> bool:
    return bool(buf.contains(key)) if hasattr(buf, "contains") else True


def _buf_dequeue_check(buf: Any, key: tuple[Any, ...], now: int) -> tuple[bool, int]:
    if hasattr(buf, "dequeue_check"):
        return buf.dequeue_check(key, now)
    return False, buf.read((key,), now)


def _buf_release(buf: Any, key: tuple[Any, ...], now: int, *, notify_aqm: bool = False) -> None:
    try:
        buf.release(key, now=now, notify_aqm=notify_aqm)
    except TypeError:
        try:
            buf.release(key, now=now)
        except TypeError:
            buf.release(key)


@dataclasses.dataclass
class TierExecutionRecord:
    """Detailed execution record for one tier invocation."""

    tier_name: str
    job_id: int
    arrival_ticks: int
    start_ticks: int
    finish_ticks: int
    queue_wait_ticks: int
    service_ticks: int
    link_ticks: int
    dropped: bool
    result: DecodeResult
    escalated: bool


class DecoderPool:
    """Multi-unit hardware pool executing DecodeJobs with pluggable Scheduler & Buffer."""

    def __init__(
        self,
        *,
        name: str,
        decoder: Decoder,
        num_units: int = 1,
        timing: TimingModel | None = None,
        confidence: ConfidenceSignal | None = None,
        buffer: SyndromeBuffer | None = None,
        scheduler: Scheduler | None = None,
        predecoder: PreDecoder | None = None,
        timeout_ticks: int | None = None,
        footprint: HardwareFootprint | None = None,
        thermal_domain: ThermalDomain | None = None,
        max_batch_size: int = 1,
        max_batch_wait_us: float = 0.0,
    ) -> None:
        if num_units <= 0:
            raise ValueError(f"num_units must be >= 1, got {num_units!r}")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size!r}")
        if max_batch_wait_us < 0.0:
            raise ValueError(f"max_batch_wait_us must be >= 0, got {max_batch_wait_us!r}")
        self.name = name
        self.decoder = decoder
        self.num_units = num_units
        self.timing = timing
        self.confidence = confidence
        self.buffer = buffer
        self.scheduler: Scheduler = scheduler if scheduler is not None else FifoScheduler()
        self.predecoder = predecoder
        self.timeout_ticks = timeout_ticks
        self.footprint = footprint
        self.thermal_domain = thermal_domain or ThermalDomain()
        self.max_batch_size: int = int(max_batch_size)
        self.max_batch_wait_us: float = float(max_batch_wait_us)
        self.max_batch_wait_ticks: int = us_to_ticks(self.max_batch_wait_us)

        self._unit_free_at: list[int] = [0] * num_units
        self._unit_busy: list[bool] = [False] * num_units
        self._ready_q: list[QueueJob] = []
        self._stalled_q: collections.deque[
            tuple[DecodeJob, int, int, Callable[[TierExecutionRecord], None]]
        ] = collections.deque()
        self._async_meta: dict[int, dict[str, Any]] = {}
        self._batch_pending: list[QueueJob] = []
        self._batch_ready_batches: collections.deque[list[QueueJob]] = collections.deque()
        self._batch_timer_gen: int = 0

        self._job_seq: int = 0
        self.jobs_executed: int = 0
        self.batches_executed: int = 0
        self.total_batch_jobs: int = 0
        self.escalations_out: int = 0
        self.timeouts: int = 0
        self.buffer_drops: int = 0
        self.total_busy_ticks: int = 0
        self.service_samples_us: list[float] = []
        self._observed_evidence: EvidenceTag | None = None

    def reset_timing(self) -> None:
        """Reset per-shot server/queue state while preserving cumulative telemetry."""
        self._unit_free_at = [0] * self.num_units
        self._unit_busy = [False] * self.num_units
        self._ready_q.clear()
        self._stalled_q.clear()
        self._async_meta.clear()
        self._batch_pending.clear()
        self._batch_ready_batches.clear()
        self._batch_timer_gen += 1
        if self.buffer is not None and hasattr(self.buffer, "reset_for_shot"):
            self.buffer.reset_for_shot()
        if hasattr(self.decoder, "reset_pipeline"):
            self.decoder.reset_pipeline()

    def reset_run_stats(self) -> None:
        """Reset cumulative run statistics so reusing a `System` starts fresh."""
        self.reset_timing()
        self._job_seq = 0
        self.jobs_executed = 0
        self.batches_executed = 0
        self.total_batch_jobs = 0
        self.escalations_out = 0
        self.timeouts = 0
        self.buffer_drops = 0
        self.total_busy_ticks = 0
        self.service_samples_us.clear()
        self._observed_evidence = None
        if self.buffer is not None and hasattr(self.buffer, "reset_stats"):
            self.buffer.reset_stats()
        if hasattr(self.scheduler, "reset_stats"):
            self.scheduler.reset_stats()

    def _finalize_result(
        self,
        job: DecodeJob,
        res: DecodeResult,
        *,
        enforce_timeout: bool = True,
    ) -> DecodeResult:
        """Attach confidence, timing, and timeout enforcement to a decoded `DecodeResult`."""
        # Compute confidence BEFORE timing so HeliosFpgaCycleModel sees
        # result.confidence.compute_ticks in StageCycles.confidence cleanly!
        conf = res.confidence
        conf_added = False
        if self.confidence is not None and conf is None:
            conf = self.confidence.score(job, res)
            res = dataclasses.replace(res, confidence=conf)
            conf_added = True

        # Attach decoupled timing model if configured; preserve DecoderChip
        # StageCycles intact when self.timing is None!
        service_ticks = res.service_ticks
        stage_cycles = res.stage_cycles
        if self.timing is not None:
            stage_cycles = self.timing.estimate(job, res)
            service_ticks = stage_cycles.total_ticks()
            # If timing model didn't fold confidence ticks into stage_cycles, add them
            if conf_added and conf is not None and stage_cycles.confidence == 0:
                service_ticks += conf.compute_ticks
        elif conf_added and conf is not None:
            service_ticks += conf.compute_ticks
        if stage_cycles is not None:
            self._observed_evidence = stage_cycles.evidence

        # Timeout enforcement (for timeout_fallback contracts):
        # Never return a decoded correction after a timeout (Part K loudness rule).
        timed_out = res.timed_out
        if (
            enforce_timeout
            and self.timeout_ticks is not None
            and service_ticks > self.timeout_ticks
        ):
            service_ticks = self.timeout_ticks
            timed_out = True
            self.timeouts += 1
            res = dataclasses.replace(
                res,
                logical_flips=tuple(0 for _ in res.logical_flips),
                physical_edges=None,
                converged=False,
            )

        return dataclasses.replace(
            res,
            confidence=conf,
            service_ticks=service_ticks,
            stage_cycles=stage_cycles,
            timed_out=timed_out,
            tier_name=self.name,
        )

    def _compute_result(self, job: DecodeJob, *, enforce_timeout: bool = True) -> DecodeResult:
        def _run_decode() -> DecodeResult:
            if self.predecoder is not None:
                pre_res = self.predecoder.predecode(job)
                if not pre_res.escalated and pre_res.converged:
                    return pre_res
            return self.decoder.decode(job)

        # Support MeasuredHostTiming.time_call() automatically!
        if self.timing is not None and hasattr(self.timing, "time_call"):
            res = self.timing.time_call(_run_decode)
        else:
            res = _run_decode()
        return self._finalize_result(job, res, enforce_timeout=enforce_timeout)

    def _compute_batch_results(
        self, jobs: Sequence[DecodeJob], *, enforce_timeout: bool = True
    ) -> list[DecodeResult]:
        """Decode a micro-batch via optional `decoder.decode_batch(jobs)` or per-job fallback."""
        if self.predecoder is None and hasattr(self.decoder, "decode_batch"):
            raw = list(self.decoder.decode_batch(list(jobs)))
            if len(raw) != len(jobs):
                raise RuntimeError(
                    f"{self.name}: decode_batch returned {len(raw)} results for {len(jobs)} jobs"
                )
            return [
                self._finalize_result(j, r, enforce_timeout=enforce_timeout)
                for j, r in zip(jobs, raw, strict=True)
            ]
        return [self._compute_result(j, enforce_timeout=enforce_timeout) for j in jobs]

    def _dropped_record(
        self, job: DecodeJob, jid: int, arrival_ticks: int, link_ticks: int
    ) -> TierExecutionRecord:
        self.buffer_drops += 1
        n_obs = job.window_model.observable_count if job.window_model is not None else 1
        res = DecodeResult(
            logical_flips=tuple(0 for _ in range(n_obs)),
            converged=False,
            service_ticks=0,
            tier_name=self.name,
        )
        return TierExecutionRecord(
            tier_name=self.name,
            job_id=jid,
            arrival_ticks=arrival_ticks,
            start_ticks=arrival_ticks,
            finish_ticks=arrival_ticks,
            queue_wait_ticks=0,
            service_ticks=0,
            link_ticks=link_ticks,
            dropped=True,
            result=res,
            escalated=False,
        )

    # ------------------------------------------------------------------
    # True Continuous-Time Discrete-Event Async Execution (Engine-driven)
    # ------------------------------------------------------------------

    def submit_async(
        self,
        engine: Engine,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        link_ticks: int = 0,
        on_complete: Callable[[TierExecutionRecord], None],
    ) -> None:
        """Enqueue `job` into this pool's live buffer & scheduler on `engine`."""
        self._job_seq += 1
        jid = self._job_seq
        unit_key = (self.name, job.stream_id, job.window_id, jid)
        now = max(engine.now, arrival_ticks)

        effective_ready = now
        if self.buffer is not None:
            size_bits = max(1, int(job.syndrome.size))
            unit = BufferUnit(
                unit_key=unit_key,
                stream_id=job.stream_id,
                size_bits=size_bits,
                arrival_ticks=now,
                deadline_ticks=job.deadline_ticks,
            )
            had_room = _buf_has_room(self.buffer, size_bits)
            admitted, buf_ready = self.buffer.write(unit, now)
            if not admitted:
                # Only stall when physically full; AQM drops while room exists drop cleanly!
                if getattr(self.buffer, "on_full", "drop") == "stall" and not had_room:
                    self._stalled_q.append((job, arrival_ticks, link_ticks, on_complete))
                    return
                on_complete(self._dropped_record(job, jid, arrival_ticks, link_ticks))
                return
            effective_ready = buf_ready

        qjob = QueueJob(
            job_id=jid,
            stream_id=job.stream_id,
            arrival_ticks=arrival_ticks,
            deadline_ticks=job.deadline_ticks,
            defect_weight=job.defect_weight,
            is_critical=job.is_critical,
            is_multi_patch=job.is_multi_patch,
            speculation_depth=job.speculation_depth,
            payload=job,
        )
        self._async_meta[jid] = {
            "job": job,
            "unit_key": unit_key,
            "arrival_ticks": arrival_ticks,
            "link_ticks": link_ticks,
            "on_complete": on_complete,
            "result": None,
            "remaining": None,
            "first_start": None,
            "total_service": 0,
        }

        def _make_ready() -> None:
            if self.max_batch_size > 1:
                self._enqueue_for_batch(engine, qjob)
            elif hasattr(self.scheduler, "enqueue_for_worker"):
                self.scheduler.enqueue_for_worker(jid % self.num_units, qjob)
            else:
                self._ready_q.append(qjob)
            self._dispatch_async(engine)

        if effective_ready > engine.now:
            engine.schedule_at(effective_ready, _make_ready, label=f"{self.name}:ready:{jid}")
        else:
            _make_ready()

    def _pop_batch_via_scheduler(self, now: int, max_n: int) -> list[QueueJob]:
        """Select up to `max_n` jobs from `_batch_pending` using `self.scheduler`."""
        batch: list[QueueJob] = []
        while self._batch_pending and len(batch) < max_n:
            if hasattr(self.scheduler, "pop_next"):
                batch.append(self.scheduler.pop_next(self._batch_pending, now))
            else:
                batch.append(self._batch_pending.pop(0))
        return batch

    def _enqueue_for_batch(self, engine: Engine, qjob: QueueJob) -> None:
        """Hold `qjob` in simulated time until micro-batch fills or `max_batch_wait_us` expires."""
        self._batch_pending.append(qjob)
        if len(self._batch_pending) >= self.max_batch_size:
            batch = self._pop_batch_via_scheduler(engine.now, self.max_batch_size)
            self._batch_timer_gen += 1
            self._batch_ready_batches.append(batch)
            return

        if len(self._batch_pending) == 1:
            gen = self._batch_timer_gen

            def _flush_on_timeout(_gen: int = gen) -> None:
                if _gen != self._batch_timer_gen or not self._batch_pending:
                    return
                batch = self._pop_batch_via_scheduler(engine.now, self.max_batch_size)
                self._batch_timer_gen += 1
                self._batch_ready_batches.append(batch)
                self._dispatch_async(engine)

            engine.schedule_in(
                self.max_batch_wait_ticks,
                _flush_on_timeout,
                label=f"{self.name}:batch_flush:{gen}",
            )

    def _drain_stalled_async(self, engine: Engine) -> None:
        if self.buffer is None:
            return
        while self._stalled_q:
            job, arr_t, link_t, cb = self._stalled_q[0]
            if not _buf_has_room(self.buffer, max(1, int(job.syndrome.size))):
                break
            self._stalled_q.popleft()
            self.submit_async(
                engine,
                job,
                arrival_ticks=arr_t,
                link_ticks=link_t,
                on_complete=cb,
            )

    def _dispatch_batch_async(self, engine: Engine) -> None:
        """Execute formed micro-batches on idle units with deterministic batch timing."""
        for unit_idx in range(self.num_units):
            while not self._unit_busy[unit_idx] and self._batch_ready_batches:
                batch = self._batch_ready_batches.popleft()
                surviving: list[tuple[QueueJob, dict[str, Any]]] = []
                max_read_ready = engine.now
                for qjob in batch:
                    meta = self._async_meta.get(qjob.job_id)
                    if meta is None:
                        continue
                    if self.buffer is not None and _buf_contains(self.buffer, meta["unit_key"]):
                        dropped, read_ready = _buf_dequeue_check(
                            self.buffer, meta["unit_key"], engine.now
                        )
                        if dropped:
                            self._async_meta.pop(qjob.job_id, None)
                            meta["on_complete"](
                                self._dropped_record(
                                    meta["job"],
                                    qjob.job_id,
                                    meta["arrival_ticks"],
                                    meta["link_ticks"],
                                )
                            )
                            self._drain_stalled_async(engine)
                            continue
                        if read_ready > max_read_ready:
                            max_read_ready = read_ready
                    surviving.append((qjob, meta))

                if not surviving:
                    continue

                jobs_in_batch = [m["job"] for _, m in surviving]
                # Enforce timeout against the actual batch service time after estimate_batch
                results = self._compute_batch_results(jobs_in_batch, enforce_timeout=False)
                if self.timing is not None and hasattr(self.timing, "estimate_batch"):
                    batch_sc = self.timing.estimate_batch(jobs_in_batch, results)
                    batch_svc = batch_sc.total_ticks()
                    self._observed_evidence = batch_sc.evidence
                else:
                    batch_svc = sum(r.service_ticks for r in results)

                if self.timeout_ticks is not None and batch_svc > self.timeout_ticks:
                    batch_svc = self.timeout_ticks
                    self.timeouts += len(results)
                    results = [
                        dataclasses.replace(
                            r,
                            logical_flips=tuple(0 for _ in r.logical_flips),
                            physical_edges=None,
                            converged=False,
                            timed_out=True,
                            service_ticks=batch_svc,
                        )
                        for r in results
                    ]

                read_wait = max(0, max_read_ready - engine.now)
                start_t = engine.now + read_wait
                self._unit_busy[unit_idx] = True
                self.total_busy_ticks += batch_svc

                def _on_batch_done(
                    u_idx: int = unit_idx,
                    items: list[tuple[QueueJob, dict[str, Any]]] = surviving,
                    res_list: list[DecodeResult] = results,
                    svc_t: int = batch_svc,
                    st_t: int = start_t,
                ) -> None:
                    self._unit_busy[u_idx] = False
                    finish = engine.now
                    self.batches_executed += 1
                    self.total_batch_jobs += len(items)
                    recs_and_cbs: list[
                        tuple[Callable[[TierExecutionRecord], None], TierExecutionRecord]
                    ] = []
                    for (qj, m), res in zip(items, res_list, strict=True):
                        self._async_meta.pop(qj.job_id, None)
                        if self.buffer is not None and _buf_contains(self.buffer, m["unit_key"]):
                            _buf_release(self.buffer, m["unit_key"], finish, notify_aqm=False)
                        final_res = dataclasses.replace(res, service_ticks=svc_t)
                        self.jobs_executed += 1
                        self.service_samples_us.append(ticks_to_us(svc_t))
                        # Charge batch-formation wait + pool queueing + buffer read-port wait!
                        total_q_wait = max(0, (finish - int(m["arrival_ticks"])) - svc_t)
                        rec = TierExecutionRecord(
                            tier_name=self.name,
                            job_id=qj.job_id,
                            arrival_ticks=int(m["arrival_ticks"]),
                            start_ticks=st_t,
                            finish_ticks=finish,
                            queue_wait_ticks=total_q_wait,
                            service_ticks=svc_t,
                            link_ticks=int(m["link_ticks"]),
                            dropped=False,
                            result=final_res,
                            escalated=False,
                        )
                        recs_and_cbs.append((m["on_complete"], rec))
                    self._drain_stalled_async(engine)
                    for cb, rec in recs_and_cbs:
                        cb(rec)
                    self._dispatch_async(engine)

                engine.schedule_in(
                    max(0, batch_svc + read_wait),
                    _on_batch_done,
                    label=f"{self.name}:u{unit_idx}:batch({len(surviving)})",
                )

    def _dispatch_async(self, engine: Engine) -> None:
        if self.max_batch_size > 1:
            self._dispatch_batch_async(engine)
            return
        is_ws = hasattr(self.scheduler, "pop_for_worker")
        is_preempt = hasattr(self.scheduler, "slice_service")

        def _launch_slice(unit_idx: int, qjob: QueueJob, meta: dict[str, Any]) -> None:
            self._unit_busy[unit_idx] = True
            rem = int(meta["remaining"])
            read_wait = int(meta.get("pending_read_wait", 0))
            meta["pending_read_wait"] = 0
            if is_preempt and rem > 0:
                quantum = int(getattr(self.scheduler, "quantum_ticks", rem))
                if rem > quantum:
                    run_t = quantum
                    left_t = rem - quantum
                else:
                    run_t = rem
                    left_t = 0
            else:
                run_t, left_t = rem, 0

            meta["total_service"] += run_t
            self.total_busy_ticks += run_t

            def _on_slice_done(
                u_idx: int = unit_idx,
                qj: QueueJob = qjob,
                m: dict[str, Any] = meta,
                left: int = left_t,
            ) -> None:
                if is_preempt and left > 0:
                    m["remaining"] = left
                    has_waiting = (
                        any(bool(q) for q in getattr(self.scheduler, "_queues", ()))
                        if is_ws
                        else bool(self._ready_q)
                    )
                    if not has_waiting:
                        # No competing job arrived during this quantum: continue at 0 overhead
                        _launch_slice(u_idx, qj, m)
                        return
                    # Competing job is waiting: perform real Shinjuku context switch & yield
                    ov = int(getattr(self.scheduler, "preempt_overhead_ticks", 0))
                    self.scheduler.preemptions = int(getattr(self.scheduler, "preemptions", 0)) + 1
                    m["total_service"] += ov
                    self.total_busy_ticks += ov

                    def _after_yield() -> None:
                        self._unit_busy[u_idx] = False
                        if is_ws:
                            self.scheduler.enqueue_for_worker(u_idx, qj)
                        else:
                            self._ready_q.append(qj)
                        self._dispatch_async(engine)

                    if ov > 0:
                        engine.schedule_in(
                            ov, _after_yield, label=f"{self.name}:u{u_idx}:preempt:{qj.job_id}"
                        )
                    else:
                        _after_yield()
                    return

                self._unit_busy[u_idx] = False
                finish = engine.now
                self._async_meta.pop(qj.job_id, None)
                if self.buffer is not None and _buf_contains(self.buffer, m["unit_key"]):
                    _buf_release(self.buffer, m["unit_key"], finish, notify_aqm=False)
                self._drain_stalled_async(engine)

                svc_total = int(m["total_service"])
                final_res = dataclasses.replace(m["result"], service_ticks=svc_total)
                self.jobs_executed += 1
                self.service_samples_us.append(ticks_to_us(svc_total))
                # Include initial queue wait, buffer read-port wait, AND inter-slice preemption!
                total_q_wait = max(0, (finish - int(m["arrival_ticks"])) - svc_total)
                rec = TierExecutionRecord(
                    tier_name=self.name,
                    job_id=qj.job_id,
                    arrival_ticks=int(m["arrival_ticks"]),
                    start_ticks=int(m["first_start"]),
                    finish_ticks=finish,
                    queue_wait_ticks=total_q_wait,
                    service_ticks=svc_total,
                    link_ticks=int(m["link_ticks"]),
                    dropped=False,
                    result=final_res,
                    escalated=False,
                )
                m["on_complete"](rec)
                self._dispatch_async(engine)

            engine.schedule_in(
                max(0, run_t + read_wait),
                _on_slice_done,
                label=f"{self.name}:u{unit_idx}:j{qjob.job_id}",
            )

        for unit_idx in range(self.num_units):
            while not self._unit_busy[unit_idx]:
                if is_ws:
                    qjob = self.scheduler.pop_for_worker(unit_idx)
                    if qjob is None:
                        break
                else:
                    if not self._ready_q:
                        break
                    qjob = self.scheduler.pop_next(self._ready_q, engine.now)

                meta = self._async_meta.get(qjob.job_id)
                if meta is None:
                    continue

                if meta["result"] is None:
                    read_ready = engine.now
                    if self.buffer is not None and _buf_contains(self.buffer, meta["unit_key"]):
                        dropped, read_ready = _buf_dequeue_check(
                            self.buffer, meta["unit_key"], engine.now
                        )
                        if dropped:
                            self._async_meta.pop(qjob.job_id, None)
                            meta["on_complete"](
                                self._dropped_record(
                                    meta["job"],
                                    qjob.job_id,
                                    meta["arrival_ticks"],
                                    meta["link_ticks"],
                                )
                            )
                            self._drain_stalled_async(engine)
                            continue
                    res = self._compute_result(meta["job"])
                    read_wait = max(0, read_ready - engine.now)
                    meta["result"] = res
                    meta["remaining"] = res.service_ticks
                    meta["pending_read_wait"] = read_wait
                    meta["first_start"] = engine.now + read_wait

                _launch_slice(unit_idx, qjob, meta)

    # ------------------------------------------------------------------
    # Synchronous Direct Helpers (for unit tests & standalone batch calls)
    # ------------------------------------------------------------------

    def submit_batch(
        self,
        jobs: Sequence[tuple[DecodeJob, int, int]],
    ) -> list[TierExecutionRecord]:
        """Schedule a batch of `(job, arrival_ticks, link_ticks)` using `self.scheduler`."""
        queue: list[QueueJob] = []
        by_id: dict[int, tuple[DecodeJob, int]] = {}
        for job, arrival, link_t in jobs:
            self._job_seq += 1
            jid = self._job_seq
            by_id[jid] = (job, link_t)
            queue.append(
                QueueJob(
                    job_id=jid,
                    stream_id=job.stream_id,
                    arrival_ticks=arrival,
                    deadline_ticks=job.deadline_ticks,
                    defect_weight=job.defect_weight,
                    is_critical=job.is_critical,
                    is_multi_patch=job.is_multi_patch,
                    speculation_depth=job.speculation_depth,
                    payload=job,
                )
            )

        records: list[TierExecutionRecord] = []
        while queue:
            earliest_now = min(j.arrival_ticks for j in queue)
            qjob = self.scheduler.pop_next(queue, earliest_now)
            job, link_t = by_id[qjob.job_id]
            rec = self.execute_one(job, arrival_ticks=qjob.arrival_ticks, link_ticks=link_t)
            records.append(rec)
        return records

    def execute_one(
        self,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        link_ticks: int = 0,
    ) -> TierExecutionRecord:
        """Synchronously admit, claim earliest server, and execute `job`."""
        self._job_seq += 1
        jid = self._job_seq
        effective_arrival = arrival_ticks

        unit_key = (self.name, job.stream_id, job.window_id, jid)
        if self.buffer is not None:
            size_bits = max(1, int(job.syndrome.size))
            unit = BufferUnit(
                unit_key=unit_key,
                stream_id=job.stream_id,
                size_bits=size_bits,
                arrival_ticks=arrival_ticks,
                deadline_ticks=job.deadline_ticks,
            )
            admitted, buf_ready = self.buffer.write(unit, arrival_ticks)
            if not admitted:
                if self.buffer.on_full == "drop":
                    return self._dropped_record(job, jid, arrival_ticks, link_ticks)
                effective_arrival = max(arrival_ticks, min(self._unit_free_at))
            else:
                effective_arrival = buf_ready

        result = self._compute_result(job)
        service = result.service_ticks

        if isinstance(self.scheduler, PreemptiveScheduler) and service > 0:
            rem = service
            total_sliced = 0
            while rem > 0:
                run_t, rem, _ = self.scheduler.slice_service(rem)
                total_sliced += run_t
            service = total_sliced
            result = dataclasses.replace(result, service_ticks=service)

        unit_idx = min(range(self.num_units), key=lambda i: self._unit_free_at[i])
        start = max(effective_arrival, self._unit_free_at[unit_idx])
        queue_wait = max(0, start - arrival_ticks)
        finish = start + service
        self._unit_free_at[unit_idx] = finish

        if self.buffer is not None and self.buffer.contains(unit_key):
            self.buffer.release(unit_key, now=finish)

        self.jobs_executed += 1
        self.total_busy_ticks += service
        self.service_samples_us.append(ticks_to_us(service))

        return TierExecutionRecord(
            tier_name=self.name,
            job_id=jid,
            arrival_ticks=arrival_ticks,
            start_ticks=start,
            finish_ticks=finish,
            queue_wait_ticks=queue_wait,
            service_ticks=service,
            link_ticks=link_ticks,
            dropped=False,
            result=result,
            escalated=False,
        )

    def build_report(self, total_horizon_ticks: int) -> TierReport:
        """Summarize C4 metrics for this tier."""
        mean_us = float(np.mean(self.service_samples_us)) if self.service_samples_us else 0.0
        p99_us = (
            float(np.percentile(self.service_samples_us, 99)) if self.service_samples_us else 0.0
        )
        denom = max(1, total_horizon_ticks * self.num_units)
        util = min(1.0, self.total_busy_ticks / denom)
        mw = self.footprint.total_mw * self.num_units if self.footprint is not None else 0.0
        stage = (
            self.footprint.thermal_stage
            if self.footprint is not None
            else self.thermal_domain.stage
        )
        if self.timing is not None:
            ev = self.timing.evidence
        elif self._observed_evidence is not None:
            ev = self._observed_evidence
        elif isinstance(getattr(self.decoder, "evidence", None), EvidenceTag):
            ev = self.decoder.evidence
        elif self.footprint is not None:
            ev = self.footprint.evidence
        else:
            ev = EvidenceTag.ANALYTICAL
        return TierReport(
            tier_name=self.name,
            jobs_executed=self.jobs_executed,
            escalations_out=self.escalations_out,
            timeouts=self.timeouts,
            buffer_drops=self.buffer_drops,
            mean_service_us=mean_us,
            p99_service_us=p99_us,
            utilization=util,
            thermal_stage=stage,
            total_mw=mw,
            evidence=ev,
        )


@dataclasses.dataclass
class Tier:
    """Declarative specification of one tier (`L1`, `L2`, `L3`, ...) in a hierarchy."""

    name: str
    decoder: Decoder
    num_units: int = 1
    timing: TimingModel | None = None
    confidence: ConfidenceSignal | None = None
    buffer: SyndromeBuffer | None = None
    scheduler: Scheduler | None = None
    predecoder: PreDecoder | None = None
    timeout_ticks: int | None = None
    footprint: HardwareFootprint | None = None
    thermal_domain: ThermalDomain = dataclasses.field(default_factory=ThermalDomain)
    max_batch_size: int = 1
    max_batch_wait_us: float = 0.0

    def make_pool(self) -> DecoderPool:
        """Instantiate a stateful `DecoderPool` for this tier."""
        return DecoderPool(
            name=self.name,
            decoder=self.decoder,
            num_units=self.num_units,
            timing=self.timing,
            confidence=self.confidence,
            buffer=self.buffer,
            scheduler=self.scheduler,
            predecoder=self.predecoder,
            timeout_ticks=self.timeout_ticks,
            footprint=self.footprint,
            thermal_domain=self.thermal_domain,
            max_batch_size=self.max_batch_size,
            max_batch_wait_us=self.max_batch_wait_us,
        )


@dataclasses.dataclass
class TierEdge:
    """Directed escalation/handoff edge between two tiers in `DecodeHierarchy`."""

    src: str
    dst: str
    contract: TierContract = TierContract.ALL_OR_FALLBACK
    policy: EscalationPolicy | None = None
    scope: Any = None  # RedoWindow | DoubleWindow | ClusterHaloScope
    link: LinkModel | None = None
    race_group: str | None = None


@dataclasses.dataclass
class HierarchyOutcome:
    """Final multi-tier outcome for one decoded window."""

    final_result: DecodeResult
    provisional_result: DecodeResult
    records: list[TierExecutionRecord]
    final_tier: str
    final_job: DecodeJob
    total_link_ticks: int
    total_queue_ticks: int
    total_decode_ticks: int
    finish_ticks: int
    escalated_tiers: tuple[str, ...]
    dropped: bool = False


class CommitStage:
    """Applies provisional L1 flips & delayed L2/L3 XOR-delta repairs to PauliFrame."""

    def __init__(
        self,
        pauli_frame: PauliFrame,
        *,
        keep_table: KeepTable | None = None,
    ) -> None:
        self.pauli_frame = pauli_frame
        self.keep_table = keep_table if keep_table is not None else KeepTable()

    def commit_provisional(
        self,
        patch_id: object,
        window_id: int,
        flips: Sequence[int],
        now: int,
        *,
        escalated: bool,
    ) -> int:
        """Write provisional L1 decision to KeepTable & PauliFrame."""
        f_tup = tuple(int(b) & 1 for b in flips)
        self.keep_table.record(patch_id, window_id, f_tup, escalated=escalated)
        return self.pauli_frame.commit(patch_id, window_id, f_tup, now, provisional=escalated)

    def commit_final(
        self,
        patch_id: object,
        window_id: int,
        authoritative_flips: Sequence[int],
        now: int,
    ) -> tuple[int, bool]:
        """Reconcile authoritative L2/L3 flips via XOR delta into PauliFrame."""
        auth = tuple(int(b) & 1 for b in authoritative_flips)
        delta = self.keep_table.reconcile(patch_id, window_id, auth)
        return self.pauli_frame.apply_repair_delta(patch_id, window_id, delta, now)

    def reset_window(self, patch_id: object, window_id: int) -> None:
        """Discard kept provisional state and undo PauliFrame flips for a rolled-back window."""
        self.keep_table.discard(patch_id, window_id)
        self.pauli_frame.reset_window(patch_id, window_id)


class DecodeHierarchy:
    """Validated generic `L1 / L2 / L3 ...` decoding DAG with parallel racing."""

    def __init__(
        self,
        *,
        tiers: Sequence[Tier],
        edges: Sequence[TierEdge] = (),
        entry_tier: str | None = None,
    ) -> None:
        if not tiers:
            raise ValueError("DecodeHierarchy requires at least one Tier")
        self.tiers: dict[str, Tier] = {}
        for t in tiers:
            if t.name in self.tiers:
                raise ValueError(f"duplicate tier name: {t.name!r}")
            self.tiers[t.name] = t
        self.entry_tier: str = entry_tier if entry_tier is not None else tiers[0].name
        if self.entry_tier not in self.tiers:
            raise ValueError(f"unknown entry_tier: {self.entry_tier!r}")

        self.edges: tuple[TierEdge, ...] = tuple(edges)
        self._adj: dict[str, list[TierEdge]] = {name: [] for name in self.tiers}
        for edge in self.edges:
            if edge.src not in self.tiers or edge.dst not in self.tiers:
                raise ValueError(f"TierEdge ({edge.src!r} -> {edge.dst!r}) references unknown tier")
            if isinstance(edge.scope, ClusterHaloScope):
                raise NotImplementedError(
                    "ClusterHaloScope sub-DEM halo slicing and stitching is not wired inside "
                    "DecodeHierarchy / System; use RedoWindow or DoubleWindow for full-circuit "
                    "DEM escalation, or invoke ClusterHaloScope.select_detectors() directly."
                )
            self._adj[edge.src].append(edge)

        self._validate_acyclic()
        self.pools: dict[str, DecoderPool] = {
            name: tier.make_pool() for name, tier in self.tiers.items()
        }

    def _validate_acyclic(self) -> None:
        state: dict[str, int] = {name: 0 for name in self.tiers}

        def _dfs(node: str) -> None:
            state[node] = 1
            for edge in self._adj[node]:
                st = state[edge.dst]
                if st == 1:
                    raise ValueError(
                        f"DecodeHierarchy must be acyclic; cycle at {node!r} -> {edge.dst!r}"
                    )
                if st == 0:
                    _dfs(edge.dst)
            state[node] = 2

        for name in self.tiers:
            if state[name] == 0:
                _dfs(name)

    def reset_shot_timing(self) -> None:
        """Reset per-unit busy timestamps across all tiers between shots."""
        for pool in self.pools.values():
            pool.reset_timing()

    def reset_run_stats(self) -> None:
        """Reset cumulative telemetry across all tier pools, policies & links for a fresh run."""
        for pool in self.pools.values():
            pool.reset_run_stats()
        for edge in self.edges:
            if edge.policy is not None and hasattr(edge.policy, "reset_stats"):
                edge.policy.reset_stats()
            if edge.link is not None and hasattr(edge.link, "reset_stats"):
                edge.link.reset_stats()

    def attach_engine(self, engine: Engine) -> None:
        """Attach all inter-tier links to `engine` and reset per-shot link state."""
        for edge in self.edges:
            if edge.link is not None:
                if hasattr(edge.link, "reset_for_shot"):
                    edge.link.reset_for_shot()
                if hasattr(edge.link, "attach_engine"):
                    edge.link.attach_engine(engine)

    def notify_congestion(self, signal: Any) -> None:
        """Forward an AQM CongestionSignal to any edge policy with `on_congestion`."""
        for edge in self.edges:
            if edge.policy is not None and hasattr(edge.policy, "on_congestion"):
                edge.policy.on_congestion(signal)

    def _triggered_edges_with_probe(
        self, tier_name: str, job: DecodeJob, result: DecodeResult, now: int
    ) -> list[tuple[TierEdge, bool]]:
        out_edges = self._adj.get(tier_name, [])
        if not out_edges:
            return []
        triggered: list[tuple[TierEdge, bool]] = []
        for edge in out_edges:
            if edge.contract == TierContract.TIMEOUT_FALLBACK:
                if result.timed_out or not result.converged:
                    triggered.append((edge, False))
            elif edge.contract == TierContract.CODE_CONCATENATION:
                triggered.append((edge, False))
            else:
                pol = edge.policy if edge.policy is not None else FixedThreshold(threshold=0.0)
                if pol.should_escalate(job, result, now):
                    was_probed = float(getattr(pol, "last_propensity", 1.0)) < 1.0
                    triggered.append((edge, was_probed))
                elif hasattr(pol, "observe_outcome"):
                    pol.observe_outcome(escalated=False, probed=False, disagreed=False)
        return triggered

    def _triggered_edges(
        self, tier_name: str, job: DecodeJob, result: DecodeResult, now: int
    ) -> list[TierEdge]:
        return [e for e, _ in self._triggered_edges_with_probe(tier_name, job, result, now)]

    @staticmethod
    def _transfer_over_link(
        link: LinkModel | None,
        flow_id: Any,
        size_bits: int,
        now: int,
    ) -> tuple[int, bool]:
        if link is None:
            return now, False
        item = TransferItem(
            item_id=0,
            flow_id=flow_id,
            arrival_ticks=now,
            size_bits=max(1, size_bits),
            header_bits=64,
        )
        box = {"tick": now, "dropped": False, "called": False}

        def _cb(_it: TransferItem, t: int, dropped: bool) -> None:
            box["tick"] = t
            box["dropped"] = dropped
            box["called"] = True

        # If link has a previously attached Engine, drive a local mini-engine cleanly
        prev_eng = getattr(link, "engine", None)
        if prev_eng is not None and hasattr(link, "attach_engine"):
            mini = Engine()
            mini.now = now
            link.attach_engine(mini)
            link.send(item, now, _cb)
            mini.run()
            link.attach_engine(prev_eng)
        else:
            link.send(item, now, _cb)
        return int(box["tick"]), bool(box["dropped"])

    @staticmethod
    def _prepare_downstream_job(
        edge: TierEdge,
        upstream_job: DecodeJob,
        upstream_result: DecodeResult,
        *,
        slice_builder: Callable[[EscalationSlice], DecodeJob] | None = None,
        window_bounds: tuple[int, int, int, int, int] | None = None,
        precomputed_slice: EscalationSlice | None = None,
        arrival_override_ticks: int | None = None,
    ) -> DecodeJob:
        """Apply the edge's `TierContract` and `scope` to build the downstream `DecodeJob`."""
        if isinstance(edge.scope, ClusterHaloScope):
            raise NotImplementedError(
                "ClusterHaloScope sub-DEM halo slicing and stitching is not wired inside "
                "DecodeHierarchy / System; use RedoWindow or DoubleWindow for full-circuit "
                "DEM escalation, or invoke ClusterHaloScope.select_detectors() directly."
            )
        next_job = upstream_job

        if (
            edge.contract != TierContract.RESIDUAL_SYNDROME
            and slice_builder is not None
            and (
                precomputed_slice is not None
                or (edge.scope is not None and window_bounds is not None)
            )
        ):
            if precomputed_slice is not None:
                esc_slice = precomputed_slice
            else:
                assert window_bounds is not None and edge.scope is not None
                w_s, w_e, c_s, c_e, total_r = window_bounds
                esc_slice = edge.scope.build_slice(
                    start_round=w_s,
                    end_round=w_e,
                    commit_start=c_s,
                    commit_end=c_e,
                    total_rounds=total_r,
                )
            next_job = slice_builder(esc_slice)

        if arrival_override_ticks is not None and next_job.arrival_ticks < arrival_override_ticks:
            next_job = dataclasses.replace(next_job, arrival_ticks=arrival_override_ticks)

        if edge.contract == TierContract.RESIDUAL_SYNDROME:
            if (
                upstream_result.residual_syndrome is not None
                and upstream_result.residual_syndrome.shape == next_job.syndrome.shape
            ):
                next_job = dataclasses.replace(next_job, syndrome=upstream_result.residual_syndrome)
        elif edge.contract == TierContract.PRIOR_STEERING:
            if upstream_result.updated_weights is not None:
                next_job = dataclasses.replace(
                    next_job, prior_weights=upstream_result.updated_weights
                )
            elif upstream_result.confidence is not None:
                md = dict(next_job.metadata)
                md["upstream_confidence"] = upstream_result.confidence.score
                next_job = dataclasses.replace(next_job, metadata=md)
        elif edge.contract == TierContract.CODE_CONCATENATION:
            inner_bits = np.asarray(upstream_result.logical_flips, dtype=np.uint8)
            md = dict(next_job.metadata)
            md["inner_tier"] = edge.src
            md["inner_confidence"] = (
                upstream_result.confidence.score if upstream_result.confidence is not None else 0.0
            )
            next_job = dataclasses.replace(
                next_job,
                syndrome=inner_bits,
                window_model=None,
                metadata=md,
            )
        return next_job

    @staticmethod
    def _combine_results(
        contract: TierContract,
        upstream: DecodeResult,
        downstream: DecodeResult,
    ) -> DecodeResult:
        """Combine upstream and downstream logical flips & physical edges per `TierContract`."""
        if contract == TierContract.RESIDUAL_SYNDROME:
            merged_flips = downstream.logical_flips
            if len(upstream.logical_flips) == len(downstream.logical_flips):
                merged_flips = tuple(
                    (a ^ b) & 1
                    for a, b in zip(upstream.logical_flips, downstream.logical_flips, strict=True)
                )
            merged_edges = downstream.physical_edges
            if (
                upstream.physical_edges is not None
                and downstream.physical_edges is not None
                and upstream.physical_edges.shape == downstream.physical_edges.shape
            ):
                merged_edges = np.bitwise_xor(upstream.physical_edges, downstream.physical_edges)
            return dataclasses.replace(
                downstream, logical_flips=merged_flips, physical_edges=merged_edges
            )
        return downstream

    @staticmethod
    def _stage_ticks_dict(res: DecodeResult) -> dict[str, int] | None:
        sc = res.stage_cycles
        if sc is None or sc.clock is None:
            return None
        return {
            "fetch": sc.clock.cycles_to_ticks(sc.fetch),
            "compute": sc.clock.cycles_to_ticks(sc.compute),
            "confidence": sc.clock.cycles_to_ticks(sc.confidence),
            "bank_conflict": sc.clock.cycles_to_ticks(sc.bank_conflict_cycles),
            "raw_hazard": sc.clock.cycles_to_ticks(sc.raw_hazard_cycles),
            "writeback": sc.clock.cycles_to_ticks(sc.writeback),
        }

    @staticmethod
    def _notify_observers(
        observers: Sequence[Observer], kind: str, tick: int, data: dict[str, Any]
    ) -> None:
        for obs in observers:
            obs.on_event(kind, tick, data)

    # ------------------------------------------------------------------
    # True Continuous-Time Discrete-Event Async DAG Traversal
    # ------------------------------------------------------------------

    def submit_window_async(
        self,
        engine: Engine,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        shot_idx: int = 0,
        slice_builder: Callable[[EscalationSlice], DecodeJob] | None = None,
        await_slice: Callable[[EscalationSlice | None, int, Callable[[int], None]], None]
        | None = None,
        window_bounds: tuple[int, int, int, int, int] | None = None,
        observers: Sequence[Observer] = (),
        on_provisional: Callable[[TierExecutionRecord, bool], None] | None = None,
        on_final: Callable[[HierarchyOutcome], None],
    ) -> None:
        """Asynchronously route `job` through the L1/L2/L3... DAG on `engine`."""
        records: list[TierExecutionRecord] = []
        escalated_tiers: list[str] = []
        acc = {"link": 0, "queue": 0, "decode": 0, "provisional": None}

        def _finish(
            final_tier: str,
            final_job: DecodeJob,
            final_res: DecodeResult,
            finish_t: int,
            dropped: bool = False,
        ) -> None:
            prov = acc["provisional"] if acc["provisional"] is not None else final_res
            on_final(
                HierarchyOutcome(
                    final_result=final_res,
                    provisional_result=prov,
                    records=records,
                    final_tier=final_tier,
                    final_job=final_job,
                    total_link_ticks=int(acc["link"]),
                    total_queue_ticks=int(acc["queue"]),
                    total_decode_ticks=int(acc["decode"]),
                    finish_ticks=finish_t,
                    escalated_tiers=tuple(escalated_tiers),
                    dropped=dropped,
                )
            )

        def _step_after(
            cur_tier: str,
            cur_job: DecodeJob,
            cur_rec: TierExecutionRecord,
            cur_result: DecodeResult,
            is_entry: bool,
        ) -> None:
            # Consume any NEW tier-buffer congestion signals once; AI when uncongested
            t_buf = self.pools[cur_tier].buffer
            if t_buf is not None and hasattr(t_buf, "consume_signals"):
                new_sigs = t_buf.consume_signals()
                if new_sigs:
                    for sig in new_sigs:
                        self.notify_congestion(sig)
                else:
                    self.notify_congestion(None)

            triggered_pairs = (
                []
                if cur_rec.dropped
                else self._triggered_edges_with_probe(
                    cur_tier, cur_job, cur_result, cur_rec.finish_ticks
                )
            )
            will_escalate = bool(triggered_pairs)
            if is_entry and on_provisional is not None:
                on_provisional(cur_rec, will_escalate)

            if cur_rec.dropped or not triggered_pairs:
                _finish(
                    cur_tier, cur_job, cur_result, cur_rec.finish_ticks, dropped=cur_rec.dropped
                )
                return

            self.pools[cur_tier].escalations_out += 1
            cur_rec.escalated = True

            first_group = triggered_pairs[0][0].race_group
            racers = (
                [(e, pr) for e, pr in triggered_pairs if e.race_group == first_group]
                if first_group is not None
                else [triggered_pairs[0]]
            )

            race_state: dict[str, Any] = {
                "resolved": False,
                "remaining": len(racers),
                "fallback": None,
                "had_drop": False,
            }

            def _accept_racer(
                edge: TierEdge,
                ds_rec: TierExecutionRecord,
                link_lat: int,
                hold_wait: int,
                ds_job: DecodeJob,
                was_probed: bool,
            ) -> None:
                race_state["resolved"] = True
                combined = self._combine_results(edge.contract, cur_result, ds_rec.result)
                # Update IPW online-threshold estimator (Toshio Eq. 4) with captured propensity!
                if edge.policy is not None and hasattr(edge.policy, "observe_outcome"):
                    disagreed = combined.logical_flips != cur_result.logical_flips
                    edge.policy.observe_outcome(
                        escalated=True, probed=was_probed, disagreed=disagreed
                    )
                escalated_tiers.append(edge.dst)
                acc["link"] += link_lat
                acc["queue"] += ds_rec.queue_wait_ticks + hold_wait
                acc["decode"] += ds_rec.service_ticks
                _step_after(edge.dst, ds_job, ds_rec, combined, is_entry=False)

            for edge, was_probed in racers:
                esc_slice: EscalationSlice | None = None
                if (
                    edge.contract != TierContract.RESIDUAL_SYNDROME
                    and edge.scope is not None
                    and window_bounds is not None
                ):
                    if isinstance(edge.scope, ClusterHaloScope):
                        raise NotImplementedError(
                            "ClusterHaloScope sub-DEM halo slicing and stitching is not wired "
                            "inside DecodeHierarchy / System; use RedoWindow or DoubleWindow."
                        )
                    w_s, w_e, c_s, c_e, total_r = window_bounds
                    esc_slice = edge.scope.build_slice(
                        start_round=w_s,
                        end_round=w_e,
                        commit_start=c_s,
                        commit_end=c_e,
                        total_rounds=total_r,
                    )

                t_esc = cur_rec.finish_ticks

                def _dispatch_edge(
                    send_start: int,
                    _edge: TierEdge = edge,
                    _was_probed: bool = was_probed,
                    _esc_slice: EscalationSlice | None = esc_slice,
                    _t_esc: int = t_esc,
                ) -> None:
                    hold_wait = max(0, send_start - _t_esc)
                    ds_job = self._prepare_downstream_job(
                        _edge,
                        cur_job,
                        cur_result,
                        slice_builder=slice_builder,
                        window_bounds=window_bounds,
                        precomputed_slice=_esc_slice,
                        arrival_override_ticks=send_start,
                    )

                    def _after_link(
                        _it: TransferItem,
                        rx_tick: int,
                        link_dropped: bool,
                        _e2: TierEdge = _edge,
                        _wp2: bool = _was_probed,
                        _dj2: DecodeJob = ds_job,
                        _start: int = send_start,
                        _hw: int = hold_wait,
                    ) -> None:
                        link_lat = max(0, rx_tick - _start)
                        if link_dropped:
                            if _e2.link is not None and hasattr(_e2.link, "release_credit"):
                                _e2.link.release_credit(rx_tick, 1)
                            race_state["had_drop"] = True
                            race_state["remaining"] -= 1
                            if race_state["remaining"] == 0 and not race_state["resolved"]:
                                acc["link"] += link_lat
                                acc["queue"] += _hw
                                _finish(
                                    cur_tier,
                                    cur_job,
                                    cur_result,
                                    rx_tick,
                                    dropped=True,
                                )
                            return

                        def _on_ds_done(
                            ds_rec: TierExecutionRecord,
                            _e: TierEdge = _e2,
                            _wp: bool = _wp2,
                            _ll: int = link_lat,
                            _hw2: int = _hw,
                            _dj: DecodeJob = _dj2,
                        ) -> None:
                            if _e.link is not None and hasattr(_e.link, "release_credit"):
                                _e.link.release_credit(ds_rec.finish_ticks, 1)
                            records.append(ds_rec)
                            if observers:
                                payload: dict[str, Any] = {
                                    "shot": shot_idx,
                                    "tier": _e.dst,
                                    "patch": _dj.stream_id,
                                    "window_id": _dj.window_id,
                                    "dur_ticks": ds_rec.service_ticks,
                                    "contract": _e.contract.value,
                                }
                                st_map = self._stage_ticks_dict(ds_rec.result)
                                if st_map is not None:
                                    payload["stage_ticks"] = st_map
                                self._notify_observers(
                                    observers, f"decode:{_e.dst}", ds_rec.start_ticks, payload
                                )
                                fid = f"{_dj.stream_id}:{_dj.window_id}:{_e.src}->{_e.dst}"
                                self._notify_observers(
                                    observers,
                                    "flow_end",
                                    ds_rec.start_ticks,
                                    {
                                        "shot": shot_idx,
                                        "flow_id": fid,
                                        "lane": _e.dst,
                                        "name": f"{_e.src}->{_e.dst}",
                                    },
                                )
                                self._notify_observers(
                                    observers,
                                    "counter:queue_depth",
                                    ds_rec.start_ticks,
                                    {"shot": shot_idx, _e.dst: len(self.pools[_e.dst]._ready_q)},
                                )
                            race_state["remaining"] -= 1
                            if ds_rec.dropped:
                                race_state["had_drop"] = True
                            if race_state["resolved"]:
                                return
                            if (
                                not ds_rec.dropped
                                and ds_rec.result.converged
                                and not ds_rec.result.timed_out
                            ):
                                _accept_racer(_e, ds_rec, _ll, _hw2, _dj, _wp)
                            elif race_state["remaining"] == 0:
                                # Downstream timed out, dropped, or failed to converge:
                                # fall back to upstream `cur_result` while preserving real latency!
                                acc["link"] += _ll
                                acc["queue"] += ds_rec.queue_wait_ticks + _hw2
                                acc["decode"] += ds_rec.service_ticks
                                _finish(
                                    cur_tier,
                                    cur_job,
                                    cur_result,
                                    ds_rec.finish_ticks,
                                    dropped=bool(race_state["had_drop"]),
                                )

                        self.pools[_e2.dst].submit_async(
                            engine,
                            _dj2,
                            arrival_ticks=rx_tick,
                            link_ticks=link_lat,
                            on_complete=_on_ds_done,
                        )

                    if observers:
                        sfid = f"{ds_job.stream_id}:{ds_job.window_id}:{_edge.src}->{_edge.dst}"
                        self._notify_observers(
                            observers,
                            "flow_start",
                            send_start,
                            {
                                "shot": shot_idx,
                                "flow_id": sfid,
                                "lane": _edge.src,
                                "name": f"{_edge.src}->{_edge.dst}",
                            },
                        )
                    if _edge.link is None:
                        _after_link(
                            TransferItem(
                                0, ds_job.stream_id, send_start, max(1, int(ds_job.syndrome.size))
                            ),
                            send_start,
                            False,
                        )
                    else:
                        _edge.link.send(
                            TransferItem(
                                item_id=ds_job.window_id,
                                flow_id=ds_job.stream_id,
                                arrival_ticks=send_start,
                                size_bits=max(1, int(ds_job.syndrome.size)),
                                header_bits=64,
                            ),
                            send_start,
                            _after_link,
                        )

                if (
                    await_slice is not None
                    and edge.contract != TierContract.RESIDUAL_SYNDROME
                    and (esc_slice is not None or slice_builder is not None)
                ):
                    await_slice(esc_slice, t_esc, _dispatch_edge)
                else:
                    _dispatch_edge(t_esc)

        def _on_entry_done(entry_rec: TierExecutionRecord) -> None:
            records.append(entry_rec)
            acc["provisional"] = entry_rec.result
            acc["queue"] += entry_rec.queue_wait_ticks
            acc["decode"] += entry_rec.service_ticks
            if observers:
                payload_e: dict[str, Any] = {
                    "shot": shot_idx,
                    "tier": self.entry_tier,
                    "patch": job.stream_id,
                    "window_id": job.window_id,
                    "dur_ticks": entry_rec.service_ticks,
                    "escalated": False,
                }
                st_map_e = self._stage_ticks_dict(entry_rec.result)
                if st_map_e is not None:
                    payload_e["stage_ticks"] = st_map_e
                self._notify_observers(
                    observers, f"decode:{self.entry_tier}", entry_rec.start_ticks, payload_e
                )
                self._notify_observers(
                    observers,
                    "flow_end",
                    entry_rec.start_ticks,
                    {
                        "shot": shot_idx,
                        "flow_id": f"{job.stream_id}:{job.window_id}:buf->{self.entry_tier}",
                        "lane": self.entry_tier,
                        "name": f"Buffer->{self.entry_tier}",
                    },
                )
                self._notify_observers(
                    observers,
                    "counter:queue_depth",
                    entry_rec.start_ticks,
                    {"shot": shot_idx, self.entry_tier: len(self.pools[self.entry_tier]._ready_q)},
                )
            _step_after(self.entry_tier, job, entry_rec, entry_rec.result, is_entry=True)

        self.pools[self.entry_tier].submit_async(
            engine,
            job,
            arrival_ticks=arrival_ticks,
            link_ticks=0,
            on_complete=_on_entry_done,
        )

    # ------------------------------------------------------------------
    # Synchronous Direct Window Traversal
    # ------------------------------------------------------------------

    def process_window(
        self,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        slice_builder: Callable[[EscalationSlice], DecodeJob] | None = None,
        window_bounds: tuple[int, int, int, int, int] | None = None,
        observer: Any = None,
        observers: Sequence[Observer] = (),
    ) -> HierarchyOutcome:
        """Synchronously execute `job` starting at `entry_tier`, traversing DAG edges."""
        obs_list = list(observers)
        if observer is not None:
            obs_list.append(observer)
        records: list[TierExecutionRecord] = []
        escalated_tiers: list[str] = []

        cur_tier = self.entry_tier
        cur_job = job
        cur_arrival = arrival_ticks
        total_link = 0
        total_queue = 0
        total_decode = 0

        entry_rec = self.pools[cur_tier].execute_one(
            cur_job, arrival_ticks=cur_arrival, link_ticks=0
        )
        records.append(entry_rec)
        total_queue += entry_rec.queue_wait_ticks
        total_decode += entry_rec.service_ticks
        self._notify_observers(
            obs_list,
            f"decode:{cur_tier}",
            entry_rec.start_ticks,
            {
                "tier": cur_tier,
                "window_id": job.window_id,
                "dur_ticks": entry_rec.service_ticks,
                "escalated": False,
            },
        )

        provisional_result = entry_rec.result
        cur_rec = entry_rec
        cur_result = entry_rec.result
        finish_ticks = entry_rec.finish_ticks

        if entry_rec.dropped:
            return HierarchyOutcome(
                final_result=cur_result,
                provisional_result=provisional_result,
                records=records,
                final_tier=cur_tier,
                final_job=cur_job,
                total_link_ticks=0,
                total_queue_ticks=total_queue,
                total_decode_ticks=total_decode,
                finish_ticks=finish_ticks,
                escalated_tiers=(),
                dropped=True,
            )

        while True:
            triggered = self._triggered_edges(cur_tier, cur_job, cur_result, finish_ticks)
            if not triggered:
                break

            self.pools[cur_tier].escalations_out += 1
            cur_rec.escalated = True

            first_group = triggered[0].race_group
            racers = (
                [e for e in triggered if e.race_group == first_group]
                if first_group is not None
                else [triggered[0]]
            )

            candidates: list[tuple[TierEdge, TierExecutionRecord, int, DecodeJob]] = []
            for edge in racers:
                ds_job = self._prepare_downstream_job(
                    edge,
                    cur_job,
                    cur_result,
                    slice_builder=slice_builder,
                    window_bounds=window_bounds,
                )
                rx_tick, link_dropped = self._transfer_over_link(
                    edge.link,
                    ds_job.stream_id,
                    max(1, int(ds_job.syndrome.size)),
                    finish_ticks,
                )
                link_lat = max(0, rx_tick - finish_ticks)
                if link_dropped:
                    continue
                ds_rec = self.pools[edge.dst].execute_one(
                    ds_job, arrival_ticks=rx_tick, link_ticks=link_lat
                )
                records.append(ds_rec)
                self._notify_observers(
                    obs_list,
                    f"decode:{edge.dst}",
                    ds_rec.start_ticks,
                    {
                        "tier": edge.dst,
                        "window_id": ds_job.window_id,
                        "dur_ticks": ds_rec.service_ticks,
                        "contract": edge.contract.value,
                    },
                )
                if not ds_rec.dropped and ds_rec.result.converged and not ds_rec.result.timed_out:
                    candidates.append((edge, ds_rec, link_lat, ds_job))

            if not candidates:
                break

            def _race_key(
                item: tuple[TierEdge, TierExecutionRecord, int, DecodeJob],
            ) -> tuple[int, int, float]:
                _, rec, _, _ = item
                conf = (
                    rec.result.confidence.score
                    if isinstance(rec.result.confidence, SoftConfidence)
                    else 0.0
                )
                return (0 if rec.result.converged else 1, rec.finish_ticks, -conf)

            win_edge, win_rec, win_link, win_job = min(candidates, key=_race_key)
            combined = self._combine_results(win_edge.contract, cur_result, win_rec.result)
            escalated_tiers.append(win_edge.dst)
            total_link += win_link
            total_queue += win_rec.queue_wait_ticks
            total_decode += win_rec.service_ticks
            finish_ticks = win_rec.finish_ticks
            cur_tier = win_edge.dst
            cur_job = win_job
            cur_rec = win_rec
            cur_result = combined

        return HierarchyOutcome(
            final_result=cur_result,
            provisional_result=provisional_result,
            records=records,
            final_tier=cur_tier,
            final_job=cur_job,
            total_link_ticks=total_link,
            total_queue_ticks=total_queue,
            total_decode_ticks=total_decode,
            finish_ticks=finish_ticks,
            escalated_tiers=tuple(escalated_tiers),
            dropped=False,
        )

    def build_tier_reports(self, total_horizon_ticks: int) -> dict[str, TierReport]:
        """Collect C4 `TierReport`s for every tier in topological order."""
        return {name: pool.build_report(total_horizon_ticks) for name, pool in self.pools.items()}
