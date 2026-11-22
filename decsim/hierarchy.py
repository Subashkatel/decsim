"""Generic L1/L2/L3... DecodeHierarchy DAG, DecoderPool, TierEdge, and CommitStage.

Replaces hardcoded two-tier weak/strong pipelines with a validated directed
acyclic graph of arbitrary named tiers (`L1`, `L2`, `L3`, ...), supporting:
- 1-tier baselines (`L1` only)
- 2-tier (`L1 -> L2`), 3-tier (`L1 -> L2 -> L3`), or N-tier cascades
- Parallel racing / branching tiers via `race_group`
- All 5 typed inter-tier contracts (`TierContract`):
  1. `all_or_fallback`: full/widened window re-decode replacing upstream flips
  2. `residual_syndrome`: downstream decodes residual syndrome & XORs flips
  3. `prior_steering`: upstream emits updated LLR/weights steering downstream
  4. `timeout_fallback`: upstream aborts at `timeout_ticks` and hands off
  5. `code_concatenation`: inner-code logical outputs feed outer-code syndrome
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.buffers.buffers import SyndromeBuffer
from decsim.engine import ticks_to_us
from decsim.escalation.policies import FixedThreshold, KeepTable
from decsim.escalation.scopes import EscalationSlice, RedoWindow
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
from decsim.schedulers.policies import FifoScheduler, PreemptiveScheduler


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
    ) -> None:
        if num_units <= 0:
            raise ValueError(f"num_units must be >= 1, got {num_units!r}")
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

        self._unit_free_at: list[int] = [0] * num_units
        self._job_seq: int = 0
        self.jobs_executed: int = 0
        self.escalations_out: int = 0
        self.timeouts: int = 0
        self.buffer_drops: int = 0
        self.total_busy_ticks: int = 0
        self.service_samples_us: list[float] = []
        self._pending_batch: list[QueueJob] = []

    def reset_timing(self) -> None:
        """Reset server free timestamps between independent shots."""
        self._unit_free_at = [0] * self.num_units

    def _compute_result(self, job: DecodeJob) -> DecodeResult:
        # Optional pre-decoder fast path
        if self.predecoder is not None:
            pre_res = self.predecoder.predecode(job)
            if not pre_res.escalated and pre_res.converged:
                res = pre_res
            else:
                res = self.decoder.decode(job)
        else:
            res = self.decoder.decode(job)

        # Attach decoupled timing model if configured
        service_ticks = res.service_ticks
        stage_cycles = res.stage_cycles
        if self.timing is not None:
            stage_cycles = self.timing.estimate(job, res)
            service_ticks = stage_cycles.total_ticks()

        # Attach confidence signal if configured and not already computed
        conf = res.confidence
        if self.confidence is not None and conf is None:
            conf = self.confidence.score(job, res)
            service_ticks += conf.compute_ticks

        # Timeout enforcement (for timeout_fallback contracts)
        timed_out = res.timed_out
        if self.timeout_ticks is not None and service_ticks > self.timeout_ticks:
            service_ticks = self.timeout_ticks
            timed_out = True
            self.timeouts += 1

        return dataclasses.replace(
            res,
            confidence=conf,
            service_ticks=service_ticks,
            stage_cycles=stage_cycles,
            timed_out=timed_out,
            tier_name=self.name,
        )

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
        """Admit to optional input buffer, claim earliest server, and execute `job`."""
        self._job_seq += 1
        jid = self._job_seq
        effective_arrival = arrival_ticks

        # Bounded tier input buffer check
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
                    self.buffer_drops += 1
                    empty_flips = (
                        tuple(0 for _ in range(job.window_model.num_observables))
                        if job.window_model is not None
                        else (0,)
                    )
                    res = DecodeResult(
                        logical_flips=empty_flips,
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
                # Stall until earliest server frees a slot
                effective_arrival = max(arrival_ticks, min(self._unit_free_at))
            else:
                effective_arrival = buf_ready

        result = self._compute_result(job)
        service = result.service_ticks

        # Shinjuku preemptive time-slicing overhead if configured
        if isinstance(self.scheduler, PreemptiveScheduler) and service > 0:
            rem = service
            total_sliced = 0
            while rem > 0:
                run_t, rem, _ = self.scheduler.slice_service(rem)
                total_sliced += run_t
            service = total_sliced
            result = dataclasses.replace(result, service_ticks=service)

        # Claim earliest-free server unit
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
        ev = (
            self.timing.evidence
            if self.timing is not None
            else (self.footprint.evidence if self.footprint is not None else EvidenceTag.ANALYTICAL)
        )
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


class DecodeHierarchy:
    """Validated generic `L1 / L2 / L3 ...` decoding DAG with parallel racing.

    Supports any acyclic topology of `Tier` nodes connected by typed `TierEdge`s.
    """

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
        box = {"tick": now, "dropped": False}

        def _cb(_it: TransferItem, t: int, dropped: bool) -> None:
            box["tick"] = t
            box["dropped"] = dropped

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
    ) -> DecodeJob:
        """Apply the edge's `TierContract` and `scope` to build the downstream `DecodeJob`."""
        next_job = upstream_job

        # Scope widening (RedoWindow, DoubleWindow, ClusterHaloScope)
        if edge.scope is not None and slice_builder is not None and window_bounds is not None:
            w_s, w_e, c_s, c_e, total_r = window_bounds
            esc_slice = edge.scope.build_slice(
                start_round=w_s,
                end_round=w_e,
                commit_start=c_s,
                commit_end=c_e,
                total_rounds=total_r,
            )
            next_job = slice_builder(esc_slice)
        elif edge.scope is None and isinstance(edge.scope, RedoWindow):
            next_job = upstream_job

        if edge.contract == TierContract.RESIDUAL_SYNDROME:
            if upstream_result.residual_syndrome is not None:
                next_job = dataclasses.replace(next_job, syndrome=upstream_result.residual_syndrome)
        elif edge.contract == TierContract.PRIOR_STEERING:
            if upstream_result.updated_weights is not None:
                next_job = dataclasses.replace(
                    next_job, prior_weights=upstream_result.updated_weights
                )
            elif upstream_result.confidence is not None:
                # Propagate confidence score in metadata for downstream reweighting
                md = dict(next_job.metadata)
                md["upstream_confidence"] = upstream_result.confidence.score
                next_job = dataclasses.replace(next_job, metadata=md)
        elif edge.contract == TierContract.CODE_CONCATENATION:
            # Inner code's logical flips become outer code's detection syndrome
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
        """Combine upstream and downstream logical flips according to `TierContract`."""
        if contract == TierContract.RESIDUAL_SYNDROME:
            if len(upstream.logical_flips) == len(downstream.logical_flips):
                merged = tuple(
                    (a ^ b) & 1
                    for a, b in zip(
                        upstream.logical_flips,
                        downstream.logical_flips,
                        strict=True,
                    )
                )
                return dataclasses.replace(downstream, logical_flips=merged)
        return downstream

    def process_window(
        self,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        slice_builder: Callable[[EscalationSlice], DecodeJob] | None = None,
        window_bounds: tuple[int, int, int, int, int] | None = None,
        observer: Any = None,
    ) -> HierarchyOutcome:
        """Execute `job` starting at `entry_tier`, traversing escalation/race edges."""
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
        if observer is not None:
            observer.on_event(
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
                total_link_ticks=0,
                total_queue_ticks=total_queue,
                total_decode_ticks=total_decode,
                finish_ticks=finish_ticks,
                escalated_tiers=(),
                dropped=True,
            )

        # Traverse DAG edges until no outgoing edge triggers
        while True:
            out_edges = self._adj.get(cur_tier, [])
            if not out_edges:
                break

            triggered: list[TierEdge] = []
            for edge in out_edges:
                if edge.contract == TierContract.TIMEOUT_FALLBACK:
                    if cur_result.timed_out or not cur_result.converged:
                        triggered.append(edge)
                elif edge.contract == TierContract.CODE_CONCATENATION:
                    triggered.append(edge)
                else:
                    pol = edge.policy if edge.policy is not None else FixedThreshold(threshold=0.0)
                    if pol.should_escalate(cur_job, cur_result, finish_ticks):
                        triggered.append(edge)

            if not triggered:
                break

            self.pools[cur_tier].escalations_out += 1
            cur_rec.escalated = True

            # Check for parallel racing group
            first_group = triggered[0].race_group
            if first_group is not None:
                racers = [e for e in triggered if e.race_group == first_group]
            else:
                racers = [triggered[0]]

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
                if observer is not None:
                    observer.on_event(
                        f"decode:{edge.dst}",
                        ds_rec.start_ticks,
                        {
                            "tier": edge.dst,
                            "window_id": ds_job.window_id,
                            "dur_ticks": ds_rec.service_ticks,
                            "contract": edge.contract.value,
                        },
                    )
                if not ds_rec.dropped:
                    candidates.append((edge, ds_rec, link_lat, ds_job))

            if not candidates:
                break

            # Racing winner: earliest converged finish_ticks (tie-break highest confidence)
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
