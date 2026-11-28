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
from decsim.lifecycle import (
    attach_component_engine,
    reset_component_for_run,
    reset_component_for_shot,
)
from decsim.observe.metrics import StreamingScalarAccumulator, TierReport
from decsim.schedulers.policies import FifoScheduler


def _buffer_has_room(buffer: Any, size_bits: int) -> bool:
    try:
        return bool(buffer.has_room(size_bits=size_bits, units=1))
    except TypeError:
        return bool(buffer.has_room(size_bits))


def _buffer_contains(buffer: Any, key: tuple[Any, ...]) -> bool:
    return bool(buffer.contains(key)) if hasattr(buffer, "contains") else True


def _buffer_dequeue_check(buffer: Any, key: tuple[Any, ...], now: int) -> tuple[bool, int]:
    if hasattr(buffer, "dequeue_check"):
        return buffer.dequeue_check(key, now)
    return False, buffer.read((key,), now)


def _buffer_release(
    buffer: Any, key: tuple[Any, ...], now: int, *, notify_aqm: bool = False
) -> None:
    try:
        buffer.release(key, now=now, notify_aqm=notify_aqm)
    except TypeError:
        try:
            buffer.release(key, now=now)
        except TypeError:
            buffer.release(key)


_UNSET: Any = object()


def _clone_result(
    result: DecodeResult,
    *,
    logical_flips: Any = _UNSET,
    physical_edges: Any = _UNSET,
    converged: Any = _UNSET,
    confidence: Any = _UNSET,
    service_ticks: Any = _UNSET,
    stage_cycles: Any = _UNSET,
    timed_out: Any = _UNSET,
    tier_name: Any = _UNSET,
) -> DecodeResult:
    """Fast direct `DecodeResult` clone avoiding `dataclasses.replace()` reflection overhead."""
    return DecodeResult(
        logical_flips=result.logical_flips if logical_flips is _UNSET else logical_flips,
        physical_edges=result.physical_edges if physical_edges is _UNSET else physical_edges,
        residual_syndrome=result.residual_syndrome,
        updated_weights=result.updated_weights,
        converged=result.converged if converged is _UNSET else converged,
        confidence=result.confidence if confidence is _UNSET else confidence,
        cluster_evidence=result.cluster_evidence,
        forced_class_weight=result.forced_class_weight,
        service_ticks=result.service_ticks if service_ticks is _UNSET else service_ticks,
        stage_cycles=result.stage_cycles if stage_cycles is _UNSET else stage_cycles,
        timed_out=result.timed_out if timed_out is _UNSET else timed_out,
        escalated=result.escalated,
        tier_name=result.tier_name if tier_name is _UNSET else tier_name,
        energy_pj=result.energy_pj,
        seam_flips=result.seam_flips,
        metadata=result.metadata,
    )


def _with_service_ticks(result: DecodeResult, service_ticks: int) -> DecodeResult:
    """Return `result` with updated `service_ticks` (no allocation when unchanged)."""
    return (
        result
        if result.service_ticks == service_ticks
        else _clone_result(result, service_ticks=service_ticks)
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
    unit_index: int = -1
    extra_unit_indices: tuple[int, ...] = ()
    allocated_units: int = 1
    queued_job: QueueJob | None = None
    slice_start_tick: int = 0
    slice_run_ticks: int = 0
    done_event: Event | None = None


def combine_residual_results(
    upstream: DecodeResult,
    downstream: DecodeResult,
) -> DecodeResult:
    """XOR-combine upstream and downstream flips, physical edges, and named seams."""
    merged_flips = downstream.logical_flips
    if len(upstream.logical_flips) == len(downstream.logical_flips):
        merged_flips = tuple(
            (upstream_bit ^ downstream_bit) & 1
            for upstream_bit, downstream_bit in zip(
                upstream.logical_flips, downstream.logical_flips, strict=True
            )
        )
    merged_edges = downstream.physical_edges
    if (
        upstream.physical_edges is not None
        and downstream.physical_edges is not None
        and upstream.physical_edges.shape == downstream.physical_edges.shape
    ):
        merged_edges = np.bitwise_xor(upstream.physical_edges, downstream.physical_edges)
    merged_seams = downstream.seam_flips
    if upstream.seam_flips is not None and downstream.seam_flips is not None:
        faces = set(upstream.seam_flips.keys()) | set(downstream.seam_flips.keys())
        merged_seams = {
            face_name: (
                frozenset(upstream.seam_flips.get(face_name, ()))
                ^ frozenset(downstream.seam_flips.get(face_name, ()))
            )
            for face_name in faces
        }
    elif upstream.seam_flips is not None:
        merged_seams = upstream.seam_flips
    merged_metadata = downstream.metadata if downstream.metadata is not None else upstream.metadata
    return dataclasses.replace(
        downstream,
        logical_flips=merged_flips,
        physical_edges=merged_edges,
        seam_flips=merged_seams,
        metadata=merged_metadata,
    )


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
        predecoder_timing: TimingModel | None = None,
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
        self.predecoder_timing = predecoder_timing
        self.timeout_ticks = timeout_ticks
        decoder_footprint = getattr(decoder, "footprint", None)
        self.footprint = (
            footprint
            if footprint is not None
            else (decoder_footprint if isinstance(decoder_footprint, HardwareFootprint) else None)
        )
        decoder_thermal_domain = getattr(decoder, "thermal_domain", None)
        if thermal_domain is not None:
            self.thermal_domain = thermal_domain
        elif isinstance(decoder_thermal_domain, ThermalDomain):
            self.thermal_domain = decoder_thermal_domain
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
        self._ready_queue: list[QueueJob] = []
        self._stalled_queue: collections.deque[
            tuple[int, DecodeJob, int, int, Callable[[TierExecutionRecord], None]]
        ] = collections.deque()
        self._stalled_active: set[int] = set()
        self._async_meta: dict[int, AsyncJobMeta] = {}
        self._cancelled_jobs: set[int] = set()
        self._queued_count: int = 0
        self._dead_ready_count: int = 0
        self._batch_pending: list[QueueJob] = []
        self._batch_ready_batches: collections.deque[list[QueueJob]] = collections.deque()
        self._batch_timer_generation: int = 0

        self._next_job_id: int = 0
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
        self._service_accumulator = StreamingScalarAccumulator(exact_cap=200_000)
        self.service_samples_us: list[float] = self._service_accumulator.exact_samples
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
            unit_index = heapq.heappop(self._recycled_free)
        elif self._next_never_used < self.num_units:
            unit_index = self._next_never_used
            self._next_never_used += 1
        else:
            return None
        self._busy_units.add(unit_index)
        self._busy_count += 1
        return unit_index

    def _release_unit(self, unit_index: int) -> None:
        """Release server unit `unit_index` back to the min-heap in O(log(active))."""
        if unit_index in self._busy_units:
            self._busy_units.remove(unit_index)
            self._busy_count -= 1
            heapq.heappush(self._recycled_free, unit_index)

    def _sync_earliest_free_ticks(self) -> int:
        """Earliest free tick across all units for synchronous `execute_one` in O(1)."""
        if self._sync_next_never_used < self.num_units:
            return 0
        return self._sync_free_heap[0][0] if self._sync_free_heap else 0

    def _sync_claim_unit(self) -> tuple[int, int]:
        """Claim `(unit_index, free_at)` with minimum `(free_at, unit_index)` in O(log(active))."""
        if self._sync_free_heap and self._sync_free_heap[0][0] == 0:
            free_at_ticks, unit_index = heapq.heappop(self._sync_free_heap)
            return unit_index, free_at_ticks
        if self._sync_next_never_used < self.num_units:
            unit_index = self._sync_next_never_used
            self._sync_next_never_used += 1
            return unit_index, 0
        free_at_ticks, unit_index = heapq.heappop(self._sync_free_heap)
        return unit_index, free_at_ticks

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
        self._ready_queue.clear()
        self._stalled_queue.clear()
        self._stalled_active.clear()
        self._async_meta.clear()
        self._cancelled_jobs.clear()
        self._queued_count = 0
        self._dead_ready_count = 0
        self._batch_pending.clear()
        self._batch_ready_batches.clear()
        self._batch_timer_generation += 1
        reset_component_for_shot(self.buffer)
        reset_component_for_shot(self.decoder)
        reset_component_for_shot(self.timing)
        reset_component_for_shot(self.confidence)
        reset_component_for_shot(self.predecoder)
        reset_component_for_shot(self.predecoder_timing)
        reset_component_for_shot(self.scheduler)

    def attach_engine(self, engine: Engine) -> None:
        """Bind discrete-event `engine` onto any pool subcomponent defining `attach_engine`."""
        attach_component_engine(self.buffer, engine)
        attach_component_engine(self.scheduler, engine)
        attach_component_engine(self.decoder, engine)
        attach_component_engine(self.timing, engine)
        attach_component_engine(self.confidence, engine)
        attach_component_engine(self.predecoder, engine)
        attach_component_engine(self.predecoder_timing, engine)

    def reset_run_stats(self) -> None:
        """Reset cumulative run statistics so reusing a `System` starts fresh."""
        self.reset_timing()
        self._next_job_id = 0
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
        self._service_accumulator.clear()
        self.service_samples_us = self._service_accumulator.exact_samples
        self._observed_evidence = None
        reset_component_for_run(self.buffer)
        reset_component_for_run(self.scheduler)
        reset_component_for_run(self.timing)
        reset_component_for_run(self.decoder)
        reset_component_for_run(self.confidence)
        reset_component_for_run(self.predecoder)
        reset_component_for_run(self.predecoder_timing)

    def _estimate_predecoder_result(
        self, job: DecodeJob, predecode_result: DecodeResult
    ) -> tuple[int, StageCycles | None]:
        """Compute pre-decoder latency ticks and stage cycles."""
        if self.predecoder_timing is not None:
            stage_cycles = self.predecoder_timing.estimate(job, predecode_result)
            return stage_cycles.total_ticks(), stage_cycles
        return predecode_result.service_ticks, predecode_result.stage_cycles

    @staticmethod
    def _build_predecode_downstream_job(
        job: DecodeJob, predecode_result: DecodeResult
    ) -> DecodeJob:
        """Forward residual syndrome and/or updated weights from a pre-decoder miss."""
        next_syndrome = job.syndrome
        if (
            predecode_result.residual_syndrome is not None
            and predecode_result.residual_syndrome.shape == job.syndrome.shape
        ):
            next_syndrome = predecode_result.residual_syndrome
        next_prior_weights = (
            predecode_result.updated_weights
            if predecode_result.updated_weights is not None
            else job.prior_weights
        )
        if next_syndrome is job.syndrome and next_prior_weights is job.prior_weights:
            return job
        return dataclasses.replace(
            job,
            syndrome=next_syndrome,
            prior_weights=next_prior_weights,
        )

    def _finalize_result(
        self,
        job: DecodeJob,
        result: DecodeResult,
        *,
        enforce_timeout: bool = True,
        use_main_timing: bool = True,
        extra_service_ticks: int = 0,
    ) -> DecodeResult:
        """Attach confidence, timing, and timeout enforcement to a decoded `DecodeResult`."""
        confidence = result.confidence
        confidence_added = False
        result_for_timing = result
        if self.confidence is not None and confidence is None:
            confidence = self.confidence.score(job, result)
            confidence_added = True
            if use_main_timing and self.timing is not None:
                result_for_timing = _clone_result(result, confidence=confidence)

        service_ticks = result.service_ticks
        stage_cycles: StageCycles | None = result.stage_cycles
        if use_main_timing and self.timing is not None:
            stage_cycles = self.timing.estimate(job, result_for_timing)
            service_ticks = stage_cycles.total_ticks()
            if confidence_added and confidence is not None and stage_cycles.confidence == 0:
                service_ticks += confidence.compute_ticks
        elif confidence_added and confidence is not None:
            service_ticks += confidence.compute_ticks
        service_ticks += extra_service_ticks
        if stage_cycles is not None:
            self._observed_evidence = stage_cycles.evidence

        logical_flips = result.logical_flips
        physical_edges = result.physical_edges
        converged = result.converged
        timed_out = result.timed_out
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

        return _clone_result(
            result,
            logical_flips=logical_flips,
            physical_edges=physical_edges,
            converged=converged,
            confidence=confidence,
            service_ticks=service_ticks,
            stage_cycles=stage_cycles,
            timed_out=timed_out,
            tier_name=self.name,
        )

    def _compute_result(self, job: DecodeJob, *, enforce_timeout: bool = True) -> DecodeResult:
        if self.predecoder is not None:
            predecode_result = self.predecoder.predecode(job)
            predecode_ticks, predecode_stages = self._estimate_predecoder_result(
                job, predecode_result
            )
            if not predecode_result.escalated and predecode_result.converged:
                timed_predecode = _clone_result(
                    predecode_result,
                    service_ticks=predecode_ticks,
                    stage_cycles=predecode_stages,
                )
                return self._finalize_result(
                    job,
                    timed_predecode,
                    enforce_timeout=enforce_timeout,
                    use_main_timing=False,
                )
            downstream_job = self._build_predecode_downstream_job(job, predecode_result)
            if self.timing is not None and hasattr(self.timing, "time_call"):
                main_result = self.timing.time_call(lambda: self.decoder.decode(downstream_job))
            else:
                main_result = self.decoder.decode(downstream_job)
            combined_result = (
                combine_residual_results(predecode_result, main_result)
                if predecode_result.residual_syndrome is not None
                else main_result
            )
            return self._finalize_result(
                downstream_job,
                combined_result,
                enforce_timeout=enforce_timeout,
                extra_service_ticks=predecode_ticks,
            )

        if self.timing is not None and hasattr(self.timing, "time_call"):
            result = self.timing.time_call(lambda: self.decoder.decode(job))
        else:
            result = self.decoder.decode(job)
        return self._finalize_result(job, result, enforce_timeout=enforce_timeout)

    def _compute_batch_results(
        self, jobs: Sequence[DecodeJob], *, enforce_timeout: bool = True
    ) -> list[DecodeResult]:
        """Decode a micro-batch via optional `predecode_batch`/`decode_batch` or fallback."""
        job_list = list(jobs)
        if self.predecoder is not None:
            if hasattr(self.predecoder, "predecode_batch"):
                predecode_results = list(self.predecoder.predecode_batch(job_list))
                if len(predecode_results) != len(job_list):
                    raise RuntimeError(
                        f"{self.name}: predecode_batch returned {len(predecode_results)} "
                        f"results for {len(job_list)} jobs"
                    )
            else:
                predecode_results = [self.predecoder.predecode(job) for job in job_list]

            output_results: list[DecodeResult | None] = [None] * len(job_list)
            miss_entries: list[tuple[int, DecodeJob, DecodeResult, int]] = []
            for index, (job, predecode_result) in enumerate(
                zip(job_list, predecode_results, strict=True)
            ):
                predecode_ticks, predecode_stages = self._estimate_predecoder_result(
                    job, predecode_result
                )
                if not predecode_result.escalated and predecode_result.converged:
                    timed_predecode = _clone_result(
                        predecode_result,
                        service_ticks=predecode_ticks,
                        stage_cycles=predecode_stages,
                    )
                    output_results[index] = self._finalize_result(
                        job,
                        timed_predecode,
                        enforce_timeout=enforce_timeout,
                        use_main_timing=False,
                    )
                else:
                    downstream_job = self._build_predecode_downstream_job(job, predecode_result)
                    miss_entries.append((index, downstream_job, predecode_result, predecode_ticks))

            if miss_entries:
                miss_jobs = [entry[1] for entry in miss_entries]
                if hasattr(self.decoder, "decode_batch"):
                    raw_miss_results = list(self.decoder.decode_batch(miss_jobs))
                    if len(raw_miss_results) != len(miss_jobs):
                        raise RuntimeError(
                            f"{self.name}: decode_batch returned {len(raw_miss_results)} "
                            f"results for {len(miss_jobs)} jobs"
                        )
                else:
                    raw_miss_results = [self.decoder.decode(miss_job) for miss_job in miss_jobs]
                for (index, downstream_job, predecode_result, predecode_ticks), main_result in zip(
                    miss_entries, raw_miss_results, strict=True
                ):
                    combined_result = (
                        combine_residual_results(predecode_result, main_result)
                        if predecode_result.residual_syndrome is not None
                        else main_result
                    )
                    output_results[index] = self._finalize_result(
                        downstream_job,
                        combined_result,
                        enforce_timeout=enforce_timeout,
                        extra_service_ticks=predecode_ticks,
                    )
            return [item for item in output_results if item is not None]

        if hasattr(self.decoder, "decode_batch"):
            raw_results = list(self.decoder.decode_batch(job_list))
            if len(raw_results) != len(job_list):
                raise RuntimeError(
                    f"{self.name}: decode_batch returned {len(raw_results)} results "
                    f"for {len(job_list)} jobs"
                )
            return [
                self._finalize_result(job, raw_result, enforce_timeout=enforce_timeout)
                for job, raw_result in zip(job_list, raw_results, strict=True)
            ]
        return [self._compute_result(job, enforce_timeout=enforce_timeout) for job in job_list]

    def _dropped_record(
        self,
        job: DecodeJob,
        job_id: int,
        arrival_ticks: int,
        link_ticks: int,
        *,
        drop_ticks: int | None = None,
    ) -> TierExecutionRecord:
        self.buffer_drops += 1
        finish_ticks = arrival_ticks if drop_ticks is None else max(arrival_ticks, drop_ticks)
        queue_wait_ticks = max(0, finish_ticks - arrival_ticks)
        observable_count = job.window_model.observable_count if job.window_model is not None else 1
        result = DecodeResult(
            logical_flips=tuple(0 for _ in range(observable_count)),
            converged=False,
            service_ticks=0,
            tier_name=self.name,
        )
        return TierExecutionRecord(
            tier_name=self.name,
            job_id=job_id,
            arrival_ticks=arrival_ticks,
            start_ticks=finish_ticks,
            finish_ticks=finish_ticks,
            queue_wait_ticks=queue_wait_ticks,
            service_ticks=0,
            link_ticks=link_ticks,
            dropped=True,
            result=result,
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
            self._next_job_id += 1
            job_id = self._next_job_id
        else:
            job_id = _existing_job_id
        unit_key = (self.name, job.stream_id, job.window_id, job_id)
        now = max(engine.now, arrival_ticks)

        effective_ready_ticks = now
        if self.buffer is not None:
            size_bits = max(1, int(job.syndrome.size))
            unit = BufferUnit(
                unit_key=unit_key,
                stream_id=job.stream_id,
                size_bits=size_bits,
                arrival_ticks=now,
                deadline_ticks=job.deadline_ticks,
            )
            had_room = _buffer_has_room(self.buffer, size_bits)
            admitted, buffer_ready_ticks = self.buffer.write(unit, now)
            if not admitted:
                if getattr(self.buffer, "on_full", "drop") == "stall" and not had_room:
                    self._stalled_queue.append(
                        (job_id, job, arrival_ticks, link_ticks, on_complete)
                    )
                    self._stalled_active.add(job_id)
                    return job_id
                on_complete(
                    self._dropped_record(job, job_id, arrival_ticks, link_ticks, drop_ticks=now)
                )
                return job_id
            effective_ready_ticks = buffer_ready_ticks

        requested_units = max(1, int(job.metadata.get("units_requested", 1)))
        minimum_units = max(1, min(requested_units, int(job.metadata.get("min_units", 1))))
        queued_job = QueueJob(
            job_id=job_id,
            stream_id=job.stream_id,
            arrival_ticks=arrival_ticks,
            deadline_ticks=job.deadline_ticks,
            defect_weight=job.defect_weight,
            state_bytes=int(job.metadata.get("state_bytes", 0)),
            is_critical=job.is_critical,
            is_multi_patch=job.is_multi_patch,
            speculation_depth=job.speculation_depth,
            units_requested=requested_units,
            min_units=minimum_units,
            payload=job,
        )
        metadata = AsyncJobMeta(
            job=job,
            unit_key=unit_key,
            arrival_ticks=arrival_ticks,
            link_ticks=link_ticks,
            on_complete=on_complete,
            engine=engine,
            queued_job=queued_job,
        )
        self._async_meta[job_id] = metadata

        def _make_ready() -> None:
            if job_id in self._cancelled_jobs or job_id not in self._async_meta:
                return
            metadata.enqueued = True
            self._queued_count += 1
            if self.max_batch_size > 1:
                self._enqueue_for_batch(engine, queued_job)
            elif hasattr(self.scheduler, "enqueue_for_worker"):
                self.scheduler.enqueue_for_worker(job_id % self.num_units, queued_job)
            else:
                self._ready_queue.append(queued_job)
            self._dispatch_async(engine)

        if effective_ready_ticks > engine.now:
            engine.schedule_at(
                effective_ready_ticks, _make_ready, label=f"{self.name}:ready:{job_id}"
            )
        else:
            _make_ready()
        return job_id

    def _decrement_stream_inflight(self, stream_id: object) -> None:
        if self.max_concurrent_per_stream is not None:
            current_count = self._stream_inflight.get(stream_id, 0)
            if current_count <= 1:
                self._stream_inflight.pop(stream_id, None)
            else:
                self._stream_inflight[stream_id] = current_count - 1

    def cancel_async(
        self,
        job_id: int,
        now: int,
        *,
        preempt_running: bool = False,
    ) -> bool:
        """Cancel a queued or running async job in O(1) amortized time.

        - Queued or stalled jobs are tombstoned in O(1), removed lazily on pop
          (with 2x amortized compaction of `_ready_queue`), their buffer hold is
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
        metadata = self._async_meta.get(job_id)
        if metadata is None:
            if job_id in self._stalled_active:
                self._stalled_active.discard(job_id)
                self._cancelled_jobs.add(job_id)
                self.wasted_speculative_jobs += 1
                return True
            return False
        if metadata.cancelled:
            return False

        metadata.cancelled = True
        self._cancelled_jobs.add(job_id)
        self.wasted_speculative_jobs += 1
        engine = metadata.engine

        # Case 1: Job is currently executing on a server unit (or in yield overhead)
        if metadata.unit_index >= 0 and metadata.unit_index in self._busy_units:
            if preempt_running and not metadata.in_batch:
                unit_index = metadata.unit_index
                if metadata.done_event is not None:
                    metadata.done_event.cancel()
                    metadata.done_event = None
                elapsed_ticks = max(
                    0, min(metadata.slice_run_ticks, now - metadata.slice_start_tick)
                )
                unspent_ticks = max(0, metadata.slice_run_ticks - elapsed_ticks)
                self.total_busy_ticks = max(0, self.total_busy_ticks - unspent_ticks)
                consumed_ticks = max(
                    0, (metadata.total_service - metadata.slice_run_ticks) + elapsed_ticks
                )
                self._finish_cancelled_running(
                    metadata, job_id, unit_index, now, add_wasted_ticks=consumed_ticks
                )
            return True

        # Case 2: Job is queued (or awaiting buffer read-ready) — O(1) lazy tombstone
        self._async_meta.pop(job_id, None)
        if metadata.enqueued:
            metadata.enqueued = False
            self._queued_count = max(0, self._queued_count - 1)
            self._dead_ready_count += 1
            if self._ready_queue and self._dead_ready_count * 2 >= len(self._ready_queue):
                self._ready_queue = [
                    queued_job
                    for queued_job in self._ready_queue
                    if queued_job.job_id in self._async_meta
                ]
                self._dead_ready_count = 0
        if metadata.total_service > 0:
            self.wasted_speculative_busy_ticks += metadata.total_service
        if self.buffer is not None and _buffer_contains(self.buffer, metadata.unit_key):
            _buffer_release(self.buffer, metadata.unit_key, now, notify_aqm=False)
        if engine is not None:
            self._drain_stalled_async(engine)
        return True

    def _pop_batch_via_scheduler(self, now: int, max_batch_count: int) -> list[QueueJob]:
        """Select up to `max_batch_count` live jobs from `_batch_pending` using `self.scheduler`."""
        batch: list[QueueJob] = []
        while self._batch_pending and len(batch) < max_batch_count:
            if hasattr(self.scheduler, "pop_next"):
                queued_job = self.scheduler.pop_next(self._batch_pending, now)
            else:
                queued_job = self._batch_pending.pop(0)
            if queued_job.job_id in self._async_meta:
                batch.append(queued_job)
        return batch

    def _record_completed_job(
        self,
        *,
        job_id: int,
        arrival_ticks: int,
        start_ticks: int,
        finish_ticks: int,
        queue_wait_ticks: int,
        service_ticks: int,
        link_ticks: int,
        result: DecodeResult,
        server_id: int,
    ) -> TierExecutionRecord:
        """Update execution counters and construct a completed `TierExecutionRecord`."""
        final_result = _with_service_ticks(result, service_ticks)
        self.jobs_executed += 1
        if not final_result.converged:
            self.non_converged += 1
        self._service_accumulator.add(ticks_to_us(service_ticks))
        return TierExecutionRecord(
            tier_name=self.name,
            job_id=job_id,
            arrival_ticks=arrival_ticks,
            start_ticks=start_ticks,
            finish_ticks=finish_ticks,
            queue_wait_ticks=queue_wait_ticks,
            service_ticks=service_ticks,
            link_ticks=link_ticks,
            dropped=False,
            result=final_result,
            escalated=False,
            server_id=server_id,
        )

    def _finish_cancelled_running(
        self,
        metadata: AsyncJobMeta,
        job_id: int,
        unit_index: int,
        now: int,
        *,
        add_wasted_ticks: int,
    ) -> None:
        """Release server unit, stream slot, metadata, and buffer for a cancelled running job."""
        metadata.unit_index = -1
        self._release_unit(unit_index)
        self._decrement_stream_inflight(metadata.job.stream_id)
        self._async_meta.pop(job_id, None)
        self.wasted_speculative_busy_ticks += add_wasted_ticks
        if self.buffer is not None and _buffer_contains(self.buffer, metadata.unit_key):
            _buffer_release(self.buffer, metadata.unit_key, now, notify_aqm=False)
        if metadata.engine is not None:
            self._drain_stalled_async(metadata.engine)
            self._dispatch_async(metadata.engine)

    def _has_eligible_queued(self) -> bool:
        """Return True iff at least one live queued job can run under stream concurrency limits."""
        if self._queued_count <= 0:
            return False
        if self.max_concurrent_per_stream is None or hasattr(self.scheduler, "pop_for_worker"):
            return True
        concurrency_limit = self.max_concurrent_per_stream
        return any(
            queued_job.job_id in self._async_meta
            and self._stream_inflight.get(queued_job.stream_id, 0) < concurrency_limit
            for queued_job in self._ready_queue
        )

    def _enqueue_for_batch(self, engine: Engine, queued_job: QueueJob) -> None:
        """Hold `queued_job` in simulated time until micro-batch fills or timeout expires."""
        if len(self._batch_pending) > self.max_batch_size:
            self._batch_pending = [
                pending_job
                for pending_job in self._batch_pending
                if pending_job.job_id in self._async_meta
            ]
        self._batch_pending.append(queued_job)
        live_count = sum(
            1 for pending_job in self._batch_pending if pending_job.job_id in self._async_meta
        )
        if live_count >= self.max_batch_size:
            batch = self._pop_batch_via_scheduler(engine.now, self.max_batch_size)
            if batch:
                self._batch_timer_generation += 1
                self._batch_ready_batches.append(batch)
            return

        if live_count == 1:
            self._batch_timer_generation += 1
            timer_generation = self._batch_timer_generation

            def _flush_on_timeout(expected_generation: int = timer_generation) -> None:
                if expected_generation != self._batch_timer_generation or not self._batch_pending:
                    return
                batch = self._pop_batch_via_scheduler(engine.now, self.max_batch_size)
                self._batch_timer_generation += 1
                if batch:
                    self._batch_ready_batches.append(batch)
                    self._dispatch_async(engine)

            engine.schedule_in(
                self.max_batch_wait_ticks,
                _flush_on_timeout,
                label=f"{self.name}:batch_flush:{timer_generation}",
            )

    def _drain_stalled_async(self, engine: Engine) -> None:
        if self.buffer is None:
            return
        while self._stalled_queue:
            job_id, job, arrival_ticks, link_ticks, on_complete = self._stalled_queue[0]
            if job_id not in self._stalled_active:
                self._stalled_queue.popleft()
                continue
            if not _buffer_has_room(self.buffer, max(1, int(job.syndrome.size))):
                break
            self._stalled_queue.popleft()
            self._stalled_active.discard(job_id)
            self.submit_async(
                engine,
                job,
                arrival_ticks=arrival_ticks,
                link_ticks=link_ticks,
                on_complete=on_complete,
                _existing_job_id=job_id,
            )

    def _dispatch_batch_async(self, engine: Engine) -> None:
        """Execute formed micro-batches on idle units in O(log(active)) per launch."""
        while self._batch_ready_batches and self._busy_count < self.num_units:
            batch = self._batch_ready_batches.popleft()
            surviving: list[tuple[QueueJob, AsyncJobMeta]] = []
            max_read_ready_ticks = engine.now
            for queued_job in batch:
                metadata = self._async_meta.get(queued_job.job_id)
                if metadata is None or metadata.cancelled:
                    continue
                if metadata.enqueued:
                    metadata.enqueued = False
                    self._queued_count = max(0, self._queued_count - 1)
                if self.buffer is not None and _buffer_contains(self.buffer, metadata.unit_key):
                    dropped, read_ready_ticks = _buffer_dequeue_check(
                        self.buffer, metadata.unit_key, engine.now
                    )
                    if dropped:
                        self._async_meta.pop(queued_job.job_id, None)
                        metadata.on_complete(
                            self._dropped_record(
                                metadata.job,
                                queued_job.job_id,
                                metadata.arrival_ticks,
                                metadata.link_ticks,
                                drop_ticks=engine.now,
                            )
                        )
                        self._drain_stalled_async(engine)
                        continue
                    if read_ready_ticks > max_read_ready_ticks:
                        max_read_ready_ticks = read_ready_ticks
                surviving.append((queued_job, metadata))

            if not surviving:
                continue

            jobs_in_batch = [item_metadata.job for _, item_metadata in surviving]
            results = self._compute_batch_results(jobs_in_batch, enforce_timeout=False)
            if self.timing is not None and hasattr(self.timing, "estimate_batch"):
                batch_stage_cycles = self.timing.estimate_batch(jobs_in_batch, results)
                batch_service_ticks = batch_stage_cycles.total_ticks()
                self._observed_evidence = batch_stage_cycles.evidence
            else:
                batch_service_ticks = sum(result.service_ticks for result in results)

            if self.timeout_ticks is not None and batch_service_ticks > self.timeout_ticks:
                batch_service_ticks = self.timeout_ticks
                self.timeouts += len(results)
                results = [
                    _clone_result(
                        result,
                        logical_flips=tuple(0 for _ in result.logical_flips),
                        physical_edges=None,
                        converged=False,
                        service_ticks=batch_service_ticks,
                        timed_out=True,
                    )
                    for result in results
                ]

            acquired_unit_index = self._acquire_free_unit()
            assert acquired_unit_index is not None
            unit_index: int = acquired_unit_index
            read_wait_ticks = max(0, max_read_ready_ticks - engine.now)
            start_ticks = engine.now + read_wait_ticks
            self.total_busy_ticks += batch_service_ticks
            for _, item_metadata in surviving:
                item_metadata.unit_index = unit_index
                item_metadata.in_batch = True

            def _on_batch_done(
                bound_unit_index: int = unit_index,
                items: list[tuple[QueueJob, AsyncJobMeta]] = surviving,
                result_list: list[DecodeResult] = results,
                service_ticks: int = batch_service_ticks,
                bound_start_ticks: int = start_ticks,
            ) -> None:
                self._release_unit(bound_unit_index)
                finish_ticks = engine.now
                self.batches_executed += 1
                self.total_batch_jobs += len(items)
                records_and_callbacks: list[
                    tuple[Callable[[TierExecutionRecord], None], TierExecutionRecord]
                ] = []
                for (queued_item, item_metadata), result in zip(items, result_list, strict=True):
                    item_metadata.unit_index = -1
                    item_metadata.in_batch = False
                    self._async_meta.pop(queued_item.job_id, None)
                    if self.buffer is not None and _buffer_contains(
                        self.buffer, item_metadata.unit_key
                    ):
                        _buffer_release(
                            self.buffer, item_metadata.unit_key, finish_ticks, notify_aqm=False
                        )
                    if item_metadata.cancelled:
                        self.wasted_speculative_busy_ticks += service_ticks // max(1, len(items))
                        continue
                    execution_record = self._record_completed_job(
                        job_id=queued_item.job_id,
                        arrival_ticks=item_metadata.arrival_ticks,
                        start_ticks=bound_start_ticks,
                        finish_ticks=finish_ticks,
                        queue_wait_ticks=max(
                            0, (finish_ticks - item_metadata.arrival_ticks) - service_ticks
                        ),
                        service_ticks=service_ticks,
                        link_ticks=item_metadata.link_ticks,
                        result=result,
                        server_id=bound_unit_index,
                    )
                    records_and_callbacks.append((item_metadata.on_complete, execution_record))
                self._drain_stalled_async(engine)
                for on_complete_callback, execution_record in records_and_callbacks:
                    on_complete_callback(execution_record)
                self._dispatch_async(engine)

            engine.schedule_in(
                max(0, batch_service_ticks + read_wait_ticks),
                _on_batch_done,
                label=f"{self.name}:u{unit_index}:batch({len(surviving)})",
            )

    def _dispatch_async(self, engine: Engine) -> None:
        if self.max_batch_size > 1:
            self._dispatch_batch_async(engine)
            return
        is_work_stealing = hasattr(self.scheduler, "pop_for_worker")
        is_preemptive = hasattr(self.scheduler, "slice_service")

        def _launch_slice(
            unit_index: int,
            queued_job: QueueJob,
            metadata: AsyncJobMeta,
            *,
            count_stream: bool = True,
        ) -> None:
            if count_stream and self.max_concurrent_per_stream is not None:
                stream_id = queued_job.stream_id
                self._stream_inflight[stream_id] = self._stream_inflight.get(stream_id, 0) + 1
            metadata.unit_index = unit_index
            remaining_ticks = metadata.remaining
            read_wait_ticks = metadata.pending_read_wait
            metadata.pending_read_wait = 0
            if is_preemptive and remaining_ticks > 0:
                scheduler_any_slice: Any = self.scheduler
                if hasattr(scheduler_any_slice, "next_quantum_ticks"):
                    quantum_ticks = int(
                        scheduler_any_slice.next_quantum_ticks(remaining_ticks, queued_job)
                    )
                elif hasattr(scheduler_any_slice, "quantum_ticks"):
                    quantum_ticks = int(scheduler_any_slice.quantum_ticks)
                else:
                    slice_run_ticks, slice_left_ticks, _ = scheduler_any_slice.slice_service(
                        remaining_ticks
                    )
                    quantum_ticks = max(1, remaining_ticks - int(slice_left_ticks))
                    del slice_run_ticks
                if remaining_ticks > quantum_ticks:
                    run_ticks = quantum_ticks
                    remaining_after_slice_ticks = remaining_ticks - quantum_ticks
                else:
                    run_ticks = remaining_ticks
                    remaining_after_slice_ticks = 0
            else:
                run_ticks, remaining_after_slice_ticks = remaining_ticks, 0

            metadata.slice_start_tick = engine.now + read_wait_ticks
            metadata.slice_run_ticks = run_ticks
            metadata.total_service += run_ticks
            self.total_busy_ticks += run_ticks * metadata.allocated_units

            def _release_metadata_units(bound_meta: AsyncJobMeta, primary_unit: int) -> None:
                bound_meta.unit_index = -1
                self._release_unit(primary_unit)
                for extra_unit in bound_meta.extra_unit_indices:
                    self._release_unit(extra_unit)
                bound_meta.extra_unit_indices = ()

            def _on_slice_done(
                bound_unit_index: int = unit_index,
                bound_queued_job: QueueJob = queued_job,
                bound_metadata: AsyncJobMeta = metadata,
                remaining_after_ticks: int = remaining_after_slice_ticks,
            ) -> None:
                bound_metadata.done_event = None
                if bound_metadata.unit_index != bound_unit_index:
                    return
                if bound_metadata.cancelled:
                    for extra_unit in bound_metadata.extra_unit_indices:
                        self._release_unit(extra_unit)
                    bound_metadata.extra_unit_indices = ()
                    self._finish_cancelled_running(
                        bound_metadata,
                        bound_queued_job.job_id,
                        bound_unit_index,
                        engine.now,
                        add_wasted_ticks=bound_metadata.total_service
                        * bound_metadata.allocated_units,
                    )
                    if hasattr(self.scheduler, "on_job_complete"):
                        self.scheduler.on_job_complete(bound_queued_job, engine.now)
                    return
                if is_preemptive and remaining_after_ticks > 0:
                    bound_metadata.remaining = remaining_after_ticks
                    if not self._has_eligible_queued():
                        _launch_slice(
                            bound_unit_index, bound_queued_job, bound_metadata, count_stream=False
                        )
                        return
                    scheduler_any: Any = self.scheduler
                    if hasattr(scheduler_any, "on_preempt"):
                        preempt_overhead_ticks = int(scheduler_any.on_preempt(bound_queued_job))
                    else:
                        preempt_overhead_ticks = int(
                            getattr(scheduler_any, "preempt_overhead_ticks", 0)
                        )
                        try:
                            scheduler_any.preemptions = (
                                int(getattr(scheduler_any, "preemptions", 0)) + 1
                            )
                        except AttributeError:
                            pass
                    bound_metadata.slice_start_tick = engine.now
                    bound_metadata.slice_run_ticks = preempt_overhead_ticks
                    bound_metadata.total_service += preempt_overhead_ticks
                    self.total_busy_ticks += preempt_overhead_ticks * bound_metadata.allocated_units

                    def _after_yield() -> None:
                        bound_metadata.done_event = None
                        if bound_metadata.unit_index != bound_unit_index:
                            return
                        if bound_metadata.cancelled:
                            for extra_unit in bound_metadata.extra_unit_indices:
                                self._release_unit(extra_unit)
                            bound_metadata.extra_unit_indices = ()
                            self._finish_cancelled_running(
                                bound_metadata,
                                bound_queued_job.job_id,
                                bound_unit_index,
                                engine.now,
                                add_wasted_ticks=(
                                    bound_metadata.total_service * bound_metadata.allocated_units
                                ),
                            )
                            return
                        _release_metadata_units(bound_metadata, bound_unit_index)
                        self._decrement_stream_inflight(bound_queued_job.stream_id)
                        bound_metadata.enqueued = True
                        self._queued_count += 1
                        if is_work_stealing:
                            scheduler_any.enqueue_for_worker(bound_unit_index, bound_queued_job)
                        else:
                            self._ready_queue.append(bound_queued_job)
                        self._dispatch_async(engine)

                    if preempt_overhead_ticks > 0:
                        bound_metadata.done_event = engine.schedule_in(
                            preempt_overhead_ticks,
                            _after_yield,
                            label=f"{self.name}:u{bound_unit_index}:preempt:{bound_queued_job.job_id}",
                        )
                    else:
                        _after_yield()
                    return

                _release_metadata_units(bound_metadata, bound_unit_index)
                self._decrement_stream_inflight(bound_queued_job.stream_id)
                finish_ticks = engine.now
                self._async_meta.pop(bound_queued_job.job_id, None)
                if self.buffer is not None and _buffer_contains(
                    self.buffer, bound_metadata.unit_key
                ):
                    _buffer_release(
                        self.buffer, bound_metadata.unit_key, finish_ticks, notify_aqm=False
                    )
                self._drain_stalled_async(engine)

                total_service_ticks = bound_metadata.total_service
                assert bound_metadata.result is not None
                execution_record = self._record_completed_job(
                    job_id=bound_queued_job.job_id,
                    arrival_ticks=bound_metadata.arrival_ticks,
                    start_ticks=bound_metadata.first_start,
                    finish_ticks=finish_ticks,
                    queue_wait_ticks=max(
                        0, (finish_ticks - bound_metadata.arrival_ticks) - total_service_ticks
                    ),
                    service_ticks=total_service_ticks,
                    link_ticks=bound_metadata.link_ticks,
                    result=bound_metadata.result,
                    server_id=bound_unit_index,
                )
                if hasattr(self.scheduler, "on_job_complete"):
                    self.scheduler.on_job_complete(bound_queued_job, finish_ticks)
                bound_metadata.on_complete(execution_record)
                self._dispatch_async(engine)

            metadata.done_event = engine.schedule_in(
                max(0, run_ticks + read_wait_ticks),
                _on_slice_done,
                label=f"{self.name}:u{unit_index}:j{queued_job.job_id}",
            )

        work_stealing_scheduler: Any = self.scheduler
        has_context_scheduler = hasattr(self.scheduler, "pop_next_with_context")
        while self._busy_count < self.num_units:
            free_units = self.num_units - self._busy_count
            dispatch_delay_ticks = 0
            if is_work_stealing:
                idle_unit_index = self._peek_free_unit()
                if idle_unit_index is None:
                    break
                queued_job = work_stealing_scheduler.pop_for_worker(idle_unit_index)
                if queued_job is None:
                    break
            else:
                if not self._ready_queue:
                    break
                needs_filtering = self.max_concurrent_per_stream is not None or any(
                    candidate.min_units > free_units for candidate in self._ready_queue
                )
                if needs_filtering:
                    concurrency_limit = self.max_concurrent_per_stream
                    eligible_jobs = [
                        candidate_job
                        for candidate_job in self._ready_queue
                        if candidate_job.job_id in self._async_meta
                        and candidate_job.min_units <= free_units
                        and (
                            concurrency_limit is None
                            or self._stream_inflight.get(candidate_job.stream_id, 0)
                            < concurrency_limit
                        )
                    ]
                    if not eligible_jobs:
                        break
                    if has_context_scheduler:
                        running_jobs = [
                            meta.queued_job
                            for meta in self._async_meta.values()
                            if meta.unit_index >= 0 and meta.queued_job is not None
                        ]
                        queued_job, dispatch_delay_ticks = (
                            work_stealing_scheduler.pop_next_with_context(
                                eligible_jobs,
                                engine.now,
                                running_jobs=running_jobs,
                                free_units=free_units,
                                total_units=self.num_units,
                            )
                        )
                    else:
                        queued_job = self.scheduler.pop_next(eligible_jobs, engine.now)
                    if queued_job is None:
                        break
                    self._ready_queue.remove(queued_job)
                else:
                    if has_context_scheduler:
                        running_jobs = [
                            meta.queued_job
                            for meta in self._async_meta.values()
                            if meta.unit_index >= 0 and meta.queued_job is not None
                        ]
                        queued_job, dispatch_delay_ticks = (
                            work_stealing_scheduler.pop_next_with_context(
                                self._ready_queue,
                                engine.now,
                                running_jobs=running_jobs,
                                free_units=free_units,
                                total_units=self.num_units,
                            )
                        )
                    else:
                        queued_job = self.scheduler.pop_next(self._ready_queue, engine.now)
                    if queued_job is None:
                        break

            metadata = self._async_meta.get(queued_job.job_id)
            if metadata is None or metadata.cancelled:
                self._dead_ready_count = max(0, self._dead_ready_count - 1)
                continue
            if metadata.enqueued:
                metadata.enqueued = False
                self._queued_count = max(0, self._queued_count - 1)

            allocated_units = max(1, min(queued_job.units_requested, free_units))
            metadata.allocated_units = allocated_units
            if allocated_units > 1 or has_context_scheduler:
                metadata.job.metadata["allocated_units"] = allocated_units
                metadata.job.metadata["dispatch_ticks"] = engine.now + max(
                    0, int(dispatch_delay_ticks)
                )

            if metadata.result is None:
                read_ready_ticks = engine.now
                if self.buffer is not None and _buffer_contains(self.buffer, metadata.unit_key):
                    dropped, read_ready_ticks = _buffer_dequeue_check(
                        self.buffer, metadata.unit_key, engine.now
                    )
                    if dropped:
                        self._async_meta.pop(queued_job.job_id, None)
                        metadata.on_complete(
                            self._dropped_record(
                                metadata.job,
                                queued_job.job_id,
                                metadata.arrival_ticks,
                                metadata.link_ticks,
                                drop_ticks=engine.now,
                            )
                        )
                        self._drain_stalled_async(engine)
                        continue
                result = self._compute_result(metadata.job)
                read_wait_ticks = max(0, read_ready_ticks - engine.now) + max(
                    0, int(dispatch_delay_ticks)
                )
                metadata.result = result
                metadata.remaining = result.service_ticks
                metadata.pending_read_wait = read_wait_ticks
                metadata.first_start = engine.now + read_wait_ticks

            acquired_unit_index = self._acquire_free_unit()
            assert acquired_unit_index is not None
            unit_index: int = acquired_unit_index
            if allocated_units > 1:
                extra_units: list[int] = []
                for _ in range(allocated_units - 1):
                    extra_unit = self._acquire_free_unit()
                    assert extra_unit is not None
                    extra_units.append(extra_unit)
                metadata.extra_unit_indices = tuple(extra_units)
            _launch_slice(unit_index, queued_job, metadata)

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
        self._next_job_id += 1
        job_id = self._next_job_id
        effective_arrival_ticks = arrival_ticks

        unit_key = (self.name, job.stream_id, job.window_id, job_id)
        if self.buffer is not None:
            size_bits = max(1, int(job.syndrome.size))
            unit = BufferUnit(
                unit_key=unit_key,
                stream_id=job.stream_id,
                size_bits=size_bits,
                arrival_ticks=arrival_ticks,
                deadline_ticks=job.deadline_ticks,
            )
            admitted, buffer_ready_ticks = self.buffer.write(unit, arrival_ticks)
            if not admitted:
                if getattr(self.buffer, "on_full", "drop") == "drop":
                    return self._dropped_record(job, job_id, arrival_ticks, link_ticks)
                effective_arrival_ticks = max(arrival_ticks, self._sync_earliest_free_ticks())
            else:
                effective_arrival_ticks = buffer_ready_ticks

        result = self._compute_result(job)
        service_ticks = result.service_ticks

        unit_index, unit_free_ticks = self._sync_claim_unit()
        start_ticks = max(effective_arrival_ticks, unit_free_ticks)
        queue_wait_ticks = max(0, start_ticks - arrival_ticks)
        finish_ticks = start_ticks + service_ticks
        heapq.heappush(self._sync_free_heap, (finish_ticks, unit_index))

        if self.buffer is not None and _buffer_contains(self.buffer, unit_key):
            _buffer_release(self.buffer, unit_key, finish_ticks, notify_aqm=True)

        self.total_busy_ticks += service_ticks
        return self._record_completed_job(
            job_id=job_id,
            arrival_ticks=arrival_ticks,
            start_ticks=start_ticks,
            finish_ticks=finish_ticks,
            queue_wait_ticks=queue_wait_ticks,
            service_ticks=service_ticks,
            link_ticks=link_ticks,
            result=result,
            server_id=unit_index,
        )

    def build_report(self, total_horizon_ticks: int) -> TierReport:
        """Summarize C4 metrics for this tier."""
        mean_microseconds, p99_microseconds = self._service_accumulator.mean_and_p99()
        denominator = max(1, total_horizon_ticks * self.num_units)
        utilization = min(1.0, self.total_busy_ticks / denominator)
        total_mw = self.footprint.total_mw * self.num_units if self.footprint is not None else 0.0
        thermal_stage = (
            self.footprint.thermal_stage
            if self.footprint is not None
            else self.thermal_domain.stage
        )
        decoder_evidence = getattr(self.decoder, "evidence", None)
        timing_evidence = (
            getattr(self.timing, "evidence", None) if self.timing is not None else None
        )
        if isinstance(timing_evidence, EvidenceTag):
            evidence = timing_evidence
        elif self._observed_evidence is not None:
            evidence = self._observed_evidence
        elif isinstance(decoder_evidence, EvidenceTag):
            evidence = decoder_evidence
        elif self.footprint is not None:
            evidence = self.footprint.evidence
        else:
            evidence = EvidenceTag.ANALYTICAL
        return TierReport(
            tier_name=self.name,
            jobs_executed=self.jobs_executed,
            escalations_out=self.escalations_out,
            timeouts=self.timeouts,
            buffer_drops=self.buffer_drops,
            non_converged=self.non_converged,
            mean_service_us=mean_microseconds,
            p99_service_us=p99_microseconds,
            utilization=utilization,
            thermal_stage=thermal_stage,
            total_mw=total_mw,
            evidence=evidence,
        )


@dataclasses.dataclass
class Tier:
    """Declarative specification of one tier in a decode hierarchy."""

    name: str
    decoder: Decoder
    num_units: int = 1
    timing: TimingModel | None = None
    confidence: ConfidenceSignal | None = None
    buffer: SyndromeBufferProtocol | None = None
    scheduler: Scheduler | None = None
    predecoder: PreDecoder | None = None
    predecoder_timing: TimingModel | None = None
    timeout_ticks: int | None = None
    footprint: HardwareFootprint | None = None
    thermal_domain: ThermalDomain = dataclasses.field(default_factory=ThermalDomain)
    max_batch_size: int = 1
    max_batch_wait_us: float = 0.0
    max_concurrent_per_stream: int | None = None

    def make_pool(self) -> DecoderPool:
        """Instantiate a stateful `DecoderPool` for this tier."""
        return DecoderPool(
            **{field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        )


__all__ = [
    "AsyncJobMeta",
    "DecoderPool",
    "Tier",
    "TierExecutionRecord",
    "combine_residual_results",
]
