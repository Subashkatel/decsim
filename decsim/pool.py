"""Multi-unit hardware DecoderPool, Tier specification, and slotted execution records."""

from __future__ import annotations

import collections
import dataclasses
import heapq
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.engine import Engine, Event, ticks_to_us, us_to_ticks
from decsim.interfaces import (
    BufferUnit,
    ConfidenceSignal,
    DecodeJob,
    Decoder,
    DecodeResult,
    EvidenceTag,
    HardwareFootprint,
    PreDecoder,
    QueueJob,
    Scheduler,
    StageCycles,
    SyndromeBufferProtocol,
    ThermalDomain,
    TimingModel,
)
from decsim.observe.metrics import TierReport
from decsim.schedulers.policies import FifoScheduler, PreemptiveScheduler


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


def _with_service_ticks(res: DecodeResult, service_ticks: int) -> DecodeResult:
    """Fast direct constructor avoiding `dataclasses.replace()` reflection overhead."""
    if res.service_ticks == service_ticks:
        return res
    return DecodeResult(
        logical_flips=res.logical_flips,
        physical_edges=res.physical_edges,
        residual_syndrome=res.residual_syndrome,
        updated_weights=res.updated_weights,
        converged=res.converged,
        confidence=res.confidence,
        cluster_evidence=res.cluster_evidence,
        forced_class_weight=res.forced_class_weight,
        service_ticks=service_ticks,
        stage_cycles=res.stage_cycles,
        timed_out=res.timed_out,
        escalated=res.escalated,
        tier_name=res.tier_name,
        energy_pj=res.energy_pj,
        seam_flips=res.seam_flips,
        metadata=res.metadata,
    )


@dataclasses.dataclass(slots=True)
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
    server_id: int = -1


@dataclasses.dataclass(slots=True)
class AsyncJobMeta:
    """Slotted per-job in-flight state inside `DecoderPool`."""

    job: DecodeJob
    unit_key: tuple[Any, ...]
    arrival_ticks: int
    link_ticks: int
    on_complete: Callable[[TierExecutionRecord], None]
    result: DecodeResult | None = None
    remaining: int = 0
    pending_read_wait: int = 0
    first_start: int = 0
    total_service: int = 0
    cancelled: bool = False
    enqueued: bool = False
    in_batch: bool = False
    engine: Engine | None = None
    unit_idx: int = -1
    slice_start_tick: int = 0
    slice_run_ticks: int = 0
    done_event: Event | None = None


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
        buffer: SyndromeBufferProtocol | None = None,
        scheduler: Scheduler | None = None,
        predecoder: PreDecoder | None = None,
        timeout_ticks: int | None = None,
        footprint: HardwareFootprint | None = None,
        thermal_domain: ThermalDomain | None = None,
        max_batch_size: int = 1,
        max_batch_wait_us: float = 0.0,
        max_concurrent_per_stream: int | None = None,
    ) -> None:
        if num_units <= 0:
            raise ValueError(f"num_units must be >= 1, got {num_units!r}")
        if max_concurrent_per_stream is not None and max_concurrent_per_stream <= 0:
            raise ValueError(
                f"max_concurrent_per_stream must be >= 1 or None, got {max_concurrent_per_stream!r}"
            )
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size!r}")
        if max_batch_size > 1 and (
            timing is None or not callable(getattr(timing, "estimate_batch", None))
        ):
            raise ValueError(
                f"Tier {name!r}: max_batch_size={max_batch_size} requires a TimingModel "
                "implementing estimate_batch(jobs, results) -> StageCycles (e.g. "
                "GpuKernelPipeline or a custom batch-aware TimingModel) so batch latency "
                "scaling is explicit."
            )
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
        dec_fp = getattr(decoder, "footprint", None)
        self.footprint = (
            footprint
            if footprint is not None
            else (dec_fp if isinstance(dec_fp, HardwareFootprint) else None)
        )
        dec_td = getattr(decoder, "thermal_domain", None)
        if thermal_domain is not None:
            self.thermal_domain = thermal_domain
        elif isinstance(dec_td, ThermalDomain):
            self.thermal_domain = dec_td
        elif self.footprint is not None:
            self.thermal_domain = ThermalDomain(stage=self.footprint.thermal_stage)
        else:
            self.thermal_domain = ThermalDomain()
        self.max_batch_size: int = int(max_batch_size)
        self.max_batch_wait_us: float = float(max_batch_wait_us)
        self.max_batch_wait_ticks: int = us_to_ticks(self.max_batch_wait_us)
        self.max_concurrent_per_stream: int | None = (
            int(max_concurrent_per_stream) if max_concurrent_per_stream is not None else None
        )

        self._busy_units: set[int] = set()
        self._busy_count: int = 0
        self._next_never_used: int = 0
        self._recycled_free: list[int] = []
        self._sync_free_heap: list[tuple[int, int]] = []
        self._sync_next_never_used: int = 0
        self._stream_inflight: dict[object, int] = {}
        self._ready_q: list[QueueJob] = []
        self._stalled_q: collections.deque[
            tuple[int, DecodeJob, int, int, Callable[[TierExecutionRecord], None]]
        ] = collections.deque()
        self._stalled_active: set[int] = set()
        self._async_meta: dict[int, AsyncJobMeta] = {}
        self._cancelled_jobs: set[int] = set()
        self._queued_count: int = 0
        self._dead_ready_count: int = 0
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
        self.non_converged: int = 0
        self.total_busy_ticks: int = 0
        self.wasted_speculative_jobs: int = 0
        self.wasted_speculative_busy_ticks: int = 0
        self.service_samples_us: list[float] = []
        self._observed_evidence: EvidenceTag | None = None

    def _peek_free_unit(self) -> int | None:
        """Return lowest-indexed idle server unit in O(1) without claiming it."""
        if self._recycled_free:
            return self._recycled_free[0]
        if self._next_never_used < self.num_units:
            return self._next_never_used
        return None

    def _acquire_free_unit(self) -> int | None:
        """Claim and return the lowest-indexed idle server unit in O(log(active))."""
        if self._recycled_free:
            u_idx = heapq.heappop(self._recycled_free)
        elif self._next_never_used < self.num_units:
            u_idx = self._next_never_used
            self._next_never_used += 1
        else:
            return None
        self._busy_units.add(u_idx)
        self._busy_count += 1
        return u_idx

    def _release_unit(self, u_idx: int) -> None:
        """Release server unit `u_idx` back to the min-heap in O(log(active))."""
        if u_idx in self._busy_units:
            self._busy_units.remove(u_idx)
            self._busy_count -= 1
            heapq.heappush(self._recycled_free, u_idx)

    def _sync_earliest_free_ticks(self) -> int:
        """Earliest free tick across all units for synchronous `execute_one` in O(1)."""
        if self._sync_next_never_used < self.num_units:
            return 0
        return self._sync_free_heap[0][0] if self._sync_free_heap else 0

    def _sync_claim_unit(self) -> tuple[int, int]:
        """Claim `(unit_idx, free_at)` with minimum `(free_at, unit_idx)` in O(log(active))."""
        if self._sync_free_heap and self._sync_free_heap[0][0] == 0:
            free_at, u_idx = heapq.heappop(self._sync_free_heap)
            return u_idx, free_at
        if self._sync_next_never_used < self.num_units:
            u_idx = self._sync_next_never_used
            self._sync_next_never_used += 1
            return u_idx, 0
        free_at, u_idx = heapq.heappop(self._sync_free_heap)
        return u_idx, free_at

    @property
    def instantaneous_utilization(self) -> float:
        """Fraction of server units currently busy plus active queued pressure in O(1)."""
        return (self._busy_count + self._queued_count) / self.num_units

    def reset_timing(self) -> None:
        """Reset per-shot server/queue state in O(active) while preserving cumulative telemetry."""
        self._busy_units.clear()
        self._busy_count = 0
        self._next_never_used = 0
        self._recycled_free.clear()
        self._sync_free_heap.clear()
        self._sync_next_never_used = 0
        self._stream_inflight.clear()
        self._ready_q.clear()
        self._stalled_q.clear()
        self._stalled_active.clear()
        self._async_meta.clear()
        self._cancelled_jobs.clear()
        self._queued_count = 0
        self._dead_ready_count = 0
        self._batch_pending.clear()
        self._batch_ready_batches.clear()
        self._batch_timer_gen += 1
        if self.buffer is not None and hasattr(self.buffer, "reset_for_shot"):
            self.buffer.reset_for_shot()
        if hasattr(self.decoder, "reset_pipeline"):
            self.decoder.reset_pipeline()
        if hasattr(self.scheduler, "reset_for_shot"):
            self.scheduler.reset_for_shot()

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
        self.non_converged = 0
        self.total_busy_ticks = 0
        self.wasted_speculative_jobs = 0
        self.wasted_speculative_busy_ticks = 0
        self.service_samples_us.clear()
        self._observed_evidence = None
        if self.buffer is not None and hasattr(self.buffer, "reset_stats"):
            self.buffer.reset_stats()
        if hasattr(self.scheduler, "reset_stats"):
            self.scheduler.reset_stats()
        if self.timing is not None and hasattr(self.timing, "reset_stats"):
            self.timing.reset_stats()
        if hasattr(self.decoder, "reset_stats"):
            self.decoder.reset_stats()
        if self.predecoder is not None and hasattr(self.predecoder, "reset_stats"):
            self.predecoder.reset_stats()

    def _finalize_result(
        self,
        job: DecodeJob,
        res: DecodeResult,
        *,
        enforce_timeout: bool = True,
    ) -> DecodeResult:
        """Attach confidence, timing, and timeout enforcement to a decoded `DecodeResult`."""
        conf = res.confidence
        conf_added = False
        res_for_timing = res
        if self.confidence is not None and conf is None:
            conf = self.confidence.score(job, res)
            conf_added = True
            if self.timing is not None:
                res_for_timing = DecodeResult(
                    logical_flips=res.logical_flips,
                    physical_edges=res.physical_edges,
                    residual_syndrome=res.residual_syndrome,
                    updated_weights=res.updated_weights,
                    converged=res.converged,
                    confidence=conf,
                    cluster_evidence=res.cluster_evidence,
                    forced_class_weight=res.forced_class_weight,
                    service_ticks=res.service_ticks,
                    stage_cycles=res.stage_cycles,
                    timed_out=res.timed_out,
                    escalated=res.escalated,
                    tier_name=res.tier_name,
                    energy_pj=res.energy_pj,
                    seam_flips=res.seam_flips,
                    metadata=res.metadata,
                )

        service_ticks = res.service_ticks
        stage_cycles: StageCycles | None = res.stage_cycles
        if self.timing is not None:
            stage_cycles = self.timing.estimate(job, res_for_timing)
            service_ticks = stage_cycles.total_ticks()
            if conf_added and conf is not None and stage_cycles.confidence == 0:
                service_ticks += conf.compute_ticks
        elif conf_added and conf is not None:
            service_ticks += conf.compute_ticks
        if stage_cycles is not None:
            self._observed_evidence = stage_cycles.evidence

        logical_flips = res.logical_flips
        physical_edges = res.physical_edges
        converged = res.converged
        timed_out = res.timed_out
        if (
            enforce_timeout
            and self.timeout_ticks is not None
            and service_ticks > self.timeout_ticks
        ):
            service_ticks = self.timeout_ticks
            timed_out = True
            self.timeouts += 1
            logical_flips = tuple(0 for _ in logical_flips)
            physical_edges = None
            converged = False

        return DecodeResult(
            logical_flips=logical_flips,
            physical_edges=physical_edges,
            residual_syndrome=res.residual_syndrome,
            updated_weights=res.updated_weights,
            converged=converged,
            confidence=conf,
            cluster_evidence=res.cluster_evidence,
            forced_class_weight=res.forced_class_weight,
            service_ticks=service_ticks,
            stage_cycles=stage_cycles,
            timed_out=timed_out,
            escalated=res.escalated,
            tier_name=self.name,
            energy_pj=res.energy_pj,
            seam_flips=res.seam_flips,
            metadata=res.metadata,
        )

    def _compute_result(self, job: DecodeJob, *, enforce_timeout: bool = True) -> DecodeResult:
        def _run_decode() -> DecodeResult:
            if self.predecoder is not None:
                pre_res = self.predecoder.predecode(job)
                if not pre_res.escalated and pre_res.converged:
                    return pre_res
            return self.decoder.decode(job)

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
        self,
        job: DecodeJob,
        jid: int,
        arrival_ticks: int,
        link_ticks: int,
        *,
        drop_ticks: int | None = None,
    ) -> TierExecutionRecord:
        self.buffer_drops += 1
        finish_t = arrival_ticks if drop_ticks is None else max(arrival_ticks, drop_ticks)
        q_wait = max(0, finish_t - arrival_ticks)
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
            start_ticks=finish_t,
            finish_ticks=finish_t,
            queue_wait_ticks=q_wait,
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
        _existing_job_id: int | None = None,
    ) -> int:
        """Enqueue `job` into this pool's live buffer & scheduler on `engine`; return `job_id`."""
        if _existing_job_id is None:
            self._job_seq += 1
            jid = self._job_seq
        else:
            jid = _existing_job_id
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
                if getattr(self.buffer, "on_full", "drop") == "stall" and not had_room:
                    self._stalled_q.append((jid, job, arrival_ticks, link_ticks, on_complete))
                    self._stalled_active.add(jid)
                    return jid
                on_complete(
                    self._dropped_record(job, jid, arrival_ticks, link_ticks, drop_ticks=now)
                )
                return jid
            effective_ready = buf_ready

        qjob = QueueJob(
            job_id=jid,
            stream_id=job.stream_id,
            arrival_ticks=arrival_ticks,
            deadline_ticks=job.deadline_ticks,
            defect_weight=job.defect_weight,
            state_bytes=int(job.metadata.get("state_bytes", 0)),
            is_critical=job.is_critical,
            is_multi_patch=job.is_multi_patch,
            speculation_depth=job.speculation_depth,
            payload=job,
        )
        meta = AsyncJobMeta(
            job=job,
            unit_key=unit_key,
            arrival_ticks=arrival_ticks,
            link_ticks=link_ticks,
            on_complete=on_complete,
            engine=engine,
        )
        self._async_meta[jid] = meta

        def _make_ready() -> None:
            if jid in self._cancelled_jobs or jid not in self._async_meta:
                return
            meta.enqueued = True
            self._queued_count += 1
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
        return jid

    def _dec_stream_inflight(self, stream_id: object) -> None:
        if self.max_concurrent_per_stream is not None:
            cur = self._stream_inflight.get(stream_id, 0)
            if cur <= 1:
                self._stream_inflight.pop(stream_id, None)
            else:
                self._stream_inflight[stream_id] = cur - 1

    def cancel_async(
        self,
        job_id: int,
        now: int,
        *,
        preempt_running: bool = False,
    ) -> bool:
        """Cancel a queued or running async job in O(1) amortized time.

        - Queued or stalled jobs are tombstoned in O(1), removed lazily on pop
          (with 2x amortized compaction of `_ready_q`), their buffer hold is
          released, `on_complete` is suppressed, and `wasted_speculative_jobs`
          is incremented.
        - Running jobs:
          - `preempt_running=False` (default, conservative non-preemptive drain):
            suppresses `on_complete`, lets the server finish its current slice,
            and accounts all consumed service ticks as wasted speculative work.
          - `preempt_running=True` (preemptive abort at `now`): cancels any
            pending slice or preemption-yield event, charges `[start, now]` to
            both `total_busy_ticks` and `wasted_speculative_busy_ticks`, frees
            the server unit immediately, and dispatches waiting jobs.
        Returns True iff `job_id` was active and newly cancelled.
        """
        meta = self._async_meta.get(job_id)
        if meta is None:
            if job_id in self._stalled_active:
                self._stalled_active.discard(job_id)
                self._cancelled_jobs.add(job_id)
                self.wasted_speculative_jobs += 1
                return True
            return False
        if meta.cancelled:
            return False

        meta.cancelled = True
        self._cancelled_jobs.add(job_id)
        self.wasted_speculative_jobs += 1
        eng = meta.engine

        # Case 1: Job is currently executing on a server unit (or in yield overhead)
        if meta.unit_idx >= 0 and meta.unit_idx in self._busy_units:
            if preempt_running and not meta.in_batch:
                u_idx = meta.unit_idx
                if meta.done_event is not None:
                    meta.done_event.cancel()
                    meta.done_event = None
                elapsed = max(0, min(meta.slice_run_ticks, now - meta.slice_start_tick))
                unspent = max(0, meta.slice_run_ticks - elapsed)
                self.total_busy_ticks = max(0, self.total_busy_ticks - unspent)
                consumed = max(0, (meta.total_service - meta.slice_run_ticks) + elapsed)
                self.wasted_speculative_busy_ticks += consumed
                meta.unit_idx = -1
                self._release_unit(u_idx)
                self._dec_stream_inflight(meta.job.stream_id)
                self._async_meta.pop(job_id, None)
                if self.buffer is not None and _buf_contains(self.buffer, meta.unit_key):
                    _buf_release(self.buffer, meta.unit_key, now, notify_aqm=False)
                if eng is not None:
                    self._drain_stalled_async(eng)
                    self._dispatch_async(eng)
            return True

        # Case 2: Job is queued (or awaiting buffer read-ready) — O(1) lazy tombstone
        self._async_meta.pop(job_id, None)
        if meta.enqueued:
            meta.enqueued = False
            self._queued_count = max(0, self._queued_count - 1)
            self._dead_ready_count += 1
            if self._ready_q and self._dead_ready_count * 2 >= len(self._ready_q):
                self._ready_q = [q for q in self._ready_q if q.job_id in self._async_meta]
                self._dead_ready_count = 0
        if meta.total_service > 0:
            self.wasted_speculative_busy_ticks += meta.total_service
        if self.buffer is not None and _buf_contains(self.buffer, meta.unit_key):
            _buf_release(self.buffer, meta.unit_key, now, notify_aqm=False)
        if eng is not None:
            self._drain_stalled_async(eng)
        return True

    def _pop_batch_via_scheduler(self, now: int, max_n: int) -> list[QueueJob]:
        """Select up to `max_n` live jobs from `_batch_pending` using `self.scheduler`."""
        batch: list[QueueJob] = []
        while self._batch_pending and len(batch) < max_n:
            if hasattr(self.scheduler, "pop_next"):
                qj = self.scheduler.pop_next(self._batch_pending, now)
            else:
                qj = self._batch_pending.pop(0)
            if qj.job_id in self._async_meta:
                batch.append(qj)
        return batch

    def _enqueue_for_batch(self, engine: Engine, qjob: QueueJob) -> None:
        """Hold `qjob` in simulated time until micro-batch fills or `max_batch_wait_us` expires."""
        self._batch_pending.append(qjob)
        if len(self._batch_pending) >= self.max_batch_size:
            batch = self._pop_batch_via_scheduler(engine.now, self.max_batch_size)
            if batch:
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
                if batch:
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
            jid, job, arr_t, link_t, cb = self._stalled_q[0]
            if jid not in self._stalled_active:
                self._stalled_q.popleft()
                continue
            if not _buf_has_room(self.buffer, max(1, int(job.syndrome.size))):
                break
            self._stalled_q.popleft()
            self._stalled_active.discard(jid)
            self.submit_async(
                engine,
                job,
                arrival_ticks=arr_t,
                link_ticks=link_t,
                on_complete=cb,
                _existing_job_id=jid,
            )

    def _dispatch_batch_async(self, engine: Engine) -> None:
        """Execute formed micro-batches on idle units in O(log(active)) per launch."""
        while self._batch_ready_batches and self._busy_count < self.num_units:
            batch = self._batch_ready_batches.popleft()
            surviving: list[tuple[QueueJob, AsyncJobMeta]] = []
            max_read_ready = engine.now
            for qjob in batch:
                meta = self._async_meta.get(qjob.job_id)
                if meta is None or meta.cancelled:
                    continue
                if meta.enqueued:
                    meta.enqueued = False
                    self._queued_count = max(0, self._queued_count - 1)
                if self.buffer is not None and _buf_contains(self.buffer, meta.unit_key):
                    dropped, read_ready = _buf_dequeue_check(self.buffer, meta.unit_key, engine.now)
                    if dropped:
                        self._async_meta.pop(qjob.job_id, None)
                        meta.on_complete(
                            self._dropped_record(
                                meta.job,
                                qjob.job_id,
                                meta.arrival_ticks,
                                meta.link_ticks,
                                drop_ticks=engine.now,
                            )
                        )
                        self._drain_stalled_async(engine)
                        continue
                    if read_ready > max_read_ready:
                        max_read_ready = read_ready
                surviving.append((qjob, meta))

            if not surviving:
                continue

            jobs_in_batch = [m.job for _, m in surviving]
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
                    DecodeResult(
                        logical_flips=tuple(0 for _ in r.logical_flips),
                        physical_edges=None,
                        residual_syndrome=r.residual_syndrome,
                        updated_weights=r.updated_weights,
                        converged=False,
                        confidence=r.confidence,
                        cluster_evidence=r.cluster_evidence,
                        forced_class_weight=r.forced_class_weight,
                        service_ticks=batch_svc,
                        stage_cycles=r.stage_cycles,
                        timed_out=True,
                        escalated=r.escalated,
                        tier_name=r.tier_name,
                        energy_pj=r.energy_pj,
                        seam_flips=r.seam_flips,
                        metadata=r.metadata,
                    )
                    for r in results
                ]

            acquired_idx = self._acquire_free_unit()
            assert acquired_idx is not None
            unit_idx: int = acquired_idx
            read_wait = max(0, max_read_ready - engine.now)
            start_t = engine.now + read_wait
            self.total_busy_ticks += batch_svc
            for _, m in surviving:
                m.unit_idx = unit_idx
                m.in_batch = True

            def _on_batch_done(
                u_idx: int = unit_idx,
                items: list[tuple[QueueJob, AsyncJobMeta]] = surviving,
                res_list: list[DecodeResult] = results,
                svc_t: int = batch_svc,
                st_t: int = start_t,
            ) -> None:
                self._release_unit(u_idx)
                finish = engine.now
                self.batches_executed += 1
                self.total_batch_jobs += len(items)
                recs_and_cbs: list[
                    tuple[Callable[[TierExecutionRecord], None], TierExecutionRecord]
                ] = []
                for (qj, m), res in zip(items, res_list, strict=True):
                    m.unit_idx = -1
                    m.in_batch = False
                    self._async_meta.pop(qj.job_id, None)
                    if self.buffer is not None and _buf_contains(self.buffer, m.unit_key):
                        _buf_release(self.buffer, m.unit_key, finish, notify_aqm=False)
                    if m.cancelled:
                        self.wasted_speculative_busy_ticks += svc_t // max(1, len(items))
                        continue
                    final_res = _with_service_ticks(res, svc_t)
                    self.jobs_executed += 1
                    if not final_res.converged:
                        self.non_converged += 1
                    self.service_samples_us.append(ticks_to_us(svc_t))
                    total_q_wait = max(0, (finish - m.arrival_ticks) - svc_t)
                    rec = TierExecutionRecord(
                        tier_name=self.name,
                        job_id=qj.job_id,
                        arrival_ticks=m.arrival_ticks,
                        start_ticks=st_t,
                        finish_ticks=finish,
                        queue_wait_ticks=total_q_wait,
                        service_ticks=svc_t,
                        link_ticks=m.link_ticks,
                        dropped=False,
                        result=final_res,
                        escalated=False,
                        server_id=u_idx,
                    )
                    recs_and_cbs.append((m.on_complete, rec))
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

        def _launch_slice(
            unit_idx: int, qjob: QueueJob, meta: AsyncJobMeta, *, count_stream: bool = True
        ) -> None:
            if count_stream and self.max_concurrent_per_stream is not None:
                sid = qjob.stream_id
                self._stream_inflight[sid] = self._stream_inflight.get(sid, 0) + 1
            meta.unit_idx = unit_idx
            rem = meta.remaining
            read_wait = meta.pending_read_wait
            meta.pending_read_wait = 0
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

            meta.slice_start_tick = engine.now + read_wait
            meta.slice_run_ticks = run_t
            meta.total_service += run_t
            self.total_busy_ticks += run_t

            def _on_slice_done(
                u_idx: int = unit_idx,
                qj: QueueJob = qjob,
                m: AsyncJobMeta = meta,
                left: int = left_t,
            ) -> None:
                m.done_event = None
                if m.unit_idx != u_idx:
                    return
                if m.cancelled:
                    m.unit_idx = -1
                    self._release_unit(u_idx)
                    self._dec_stream_inflight(qj.stream_id)
                    finish = engine.now
                    self._async_meta.pop(qj.job_id, None)
                    self.wasted_speculative_busy_ticks += m.total_service
                    if self.buffer is not None and _buf_contains(self.buffer, m.unit_key):
                        _buf_release(self.buffer, m.unit_key, finish, notify_aqm=False)
                    self._drain_stalled_async(engine)
                    self._dispatch_async(engine)
                    return
                if is_preempt and left > 0:
                    m.remaining = left
                    if self._queued_count <= 0:
                        _launch_slice(u_idx, qj, m, count_stream=False)
                        return
                    ov = int(getattr(self.scheduler, "preempt_overhead_ticks", 0))
                    sched_any: Any = self.scheduler
                    sched_any.preemptions = int(getattr(sched_any, "preemptions", 0)) + 1
                    m.slice_start_tick = engine.now
                    m.slice_run_ticks = ov
                    m.total_service += ov
                    self.total_busy_ticks += ov

                    def _after_yield() -> None:
                        m.done_event = None
                        if m.unit_idx != u_idx:
                            return
                        m.unit_idx = -1
                        self._release_unit(u_idx)
                        self._dec_stream_inflight(qj.stream_id)
                        if m.cancelled:
                            self._async_meta.pop(qj.job_id, None)
                            self.wasted_speculative_busy_ticks += m.total_service
                            if self.buffer is not None and _buf_contains(self.buffer, m.unit_key):
                                _buf_release(self.buffer, m.unit_key, engine.now, notify_aqm=False)
                            self._drain_stalled_async(engine)
                            self._dispatch_async(engine)
                            return
                        m.enqueued = True
                        self._queued_count += 1
                        if is_ws:
                            sched_any.enqueue_for_worker(u_idx, qj)
                        else:
                            self._ready_q.append(qj)
                        self._dispatch_async(engine)

                    if ov > 0:
                        m.done_event = engine.schedule_in(
                            ov, _after_yield, label=f"{self.name}:u{u_idx}:preempt:{qj.job_id}"
                        )
                    else:
                        _after_yield()
                    return

                m.unit_idx = -1
                self._release_unit(u_idx)
                self._dec_stream_inflight(qj.stream_id)
                finish = engine.now
                self._async_meta.pop(qj.job_id, None)
                if self.buffer is not None and _buf_contains(self.buffer, m.unit_key):
                    _buf_release(self.buffer, m.unit_key, finish, notify_aqm=False)
                self._drain_stalled_async(engine)

                svc_total = m.total_service
                assert m.result is not None
                final_res = _with_service_ticks(m.result, svc_total)
                self.jobs_executed += 1
                if not final_res.converged:
                    self.non_converged += 1
                self.service_samples_us.append(ticks_to_us(svc_total))
                total_q_wait = max(0, (finish - m.arrival_ticks) - svc_total)
                rec = TierExecutionRecord(
                    tier_name=self.name,
                    job_id=qj.job_id,
                    arrival_ticks=m.arrival_ticks,
                    start_ticks=m.first_start,
                    finish_ticks=finish,
                    queue_wait_ticks=total_q_wait,
                    service_ticks=svc_total,
                    link_ticks=m.link_ticks,
                    dropped=False,
                    result=final_res,
                    escalated=False,
                    server_id=u_idx,
                )
                m.on_complete(rec)
                self._dispatch_async(engine)

            meta.done_event = engine.schedule_in(
                max(0, run_t + read_wait),
                _on_slice_done,
                label=f"{self.name}:u{unit_idx}:j{qjob.job_id}",
            )

        ws_sched: Any = self.scheduler
        while self._busy_count < self.num_units:
            if is_ws:
                peek_u = self._peek_free_unit()
                if peek_u is None:
                    break
                qjob = ws_sched.pop_for_worker(peek_u)
                if qjob is None:
                    break
            else:
                if not self._ready_q:
                    break
                if self.max_concurrent_per_stream is not None:
                    lim = self.max_concurrent_per_stream
                    elig = [
                        q
                        for q in self._ready_q
                        if q.job_id in self._async_meta
                        and self._stream_inflight.get(q.stream_id, 0) < lim
                    ]
                    if not elig:
                        break
                    qjob = self.scheduler.pop_next(elig, engine.now)
                    self._ready_q.remove(qjob)
                else:
                    qjob = self.scheduler.pop_next(self._ready_q, engine.now)

            meta = self._async_meta.get(qjob.job_id)
            if meta is None or meta.cancelled:
                self._dead_ready_count = max(0, self._dead_ready_count - 1)
                continue
            if meta.enqueued:
                meta.enqueued = False
                self._queued_count = max(0, self._queued_count - 1)

            if meta.result is None:
                read_ready = engine.now
                if self.buffer is not None and _buf_contains(self.buffer, meta.unit_key):
                    dropped, read_ready = _buf_dequeue_check(self.buffer, meta.unit_key, engine.now)
                    if dropped:
                        self._async_meta.pop(qjob.job_id, None)
                        meta.on_complete(
                            self._dropped_record(
                                meta.job,
                                qjob.job_id,
                                meta.arrival_ticks,
                                meta.link_ticks,
                                drop_ticks=engine.now,
                            )
                        )
                        self._drain_stalled_async(engine)
                        continue
                res = self._compute_result(meta.job)
                read_wait = max(0, read_ready - engine.now)
                meta.result = res
                meta.remaining = res.service_ticks
                meta.pending_read_wait = read_wait
                meta.first_start = engine.now + read_wait

            acquired_idx = self._acquire_free_unit()
            assert acquired_idx is not None
            unit_idx: int = acquired_idx
            _launch_slice(unit_idx, qjob, meta)

    # ------------------------------------------------------------------
    # Synchronous Direct Helpers (for unit tests & standalone calls)
    # ------------------------------------------------------------------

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
                if getattr(self.buffer, "on_full", "drop") == "drop":
                    return self._dropped_record(job, jid, arrival_ticks, link_ticks)
                effective_arrival = max(arrival_ticks, self._sync_earliest_free_ticks())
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
            result = _with_service_ticks(result, service)

        unit_idx, unit_free = self._sync_claim_unit()
        start = max(effective_arrival, unit_free)
        queue_wait = max(0, start - arrival_ticks)
        finish = start + service
        heapq.heappush(self._sync_free_heap, (finish, unit_idx))

        if self.buffer is not None and _buf_contains(self.buffer, unit_key):
            _buf_release(self.buffer, unit_key, finish, notify_aqm=True)

        self.jobs_executed += 1
        if not result.converged:
            self.non_converged += 1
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
            server_id=unit_idx,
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
        dec_ev = getattr(self.decoder, "evidence", None)
        if self.timing is not None:
            ev = self.timing.evidence
        elif self._observed_evidence is not None:
            ev = self._observed_evidence
        elif isinstance(dec_ev, EvidenceTag):
            ev = dec_ev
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
            non_converged=self.non_converged,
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
    buffer: SyndromeBufferProtocol | None = None
    scheduler: Scheduler | None = None
    predecoder: PreDecoder | None = None
    timeout_ticks: int | None = None
    footprint: HardwareFootprint | None = None
    thermal_domain: ThermalDomain = dataclasses.field(default_factory=ThermalDomain)
    max_batch_size: int = 1
    max_batch_wait_us: float = 0.0
    max_concurrent_per_stream: int | None = None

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
            max_concurrent_per_stream=self.max_concurrent_per_stream,
        )


__all__ = ["AsyncJobMeta", "DecoderPool", "Tier", "TierExecutionRecord"]
