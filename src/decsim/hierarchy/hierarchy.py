"""Generic multi-tier DecodeHierarchy DAG, TierEdge, and CommitStage.

Supports both synchronous single-window calls (`process_window`) and full
continuous-time discrete-event `Engine`-driven concurrent multi-patch execution
(`submit_window_async`), with:
- 1-tier baselines, 2-tier, 3-tier, or arbitrary acyclic N-tier DAGs
- Parallel racing tiers via `race_group`
- All 5 typed inter-tier contracts (`TierContract`)
- Real per-tier bounded input buffer occupancy, AQM congestion signals, and
  pluggable `Scheduler` competition across concurrent patches

`DecoderPool`, `Tier`, and `TierExecutionRecord` live in `decsim.hierarchy.pool` and are
re-exported here for backward compatibility.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from decsim.core.engine import Engine
from decsim.core.interfaces import (
    DecodeJob,
    DecodeResult,
    EscalationPolicy,
    LinkModel,
    Observer,
    PauliFrameProtocol,
    SoftConfidence,
    TierContract,
    TransferItem,
)
from decsim.core.lifecycle import (
    attach_component_engine,
    reset_component_for_run,
    reset_component_for_shot,
)
from decsim.hierarchy.escalation import FixedThreshold, KeepTable
from decsim.hierarchy.pool import (
    AsyncJobMeta,
    DecoderPool,
    Tier,
    TierExecutionRecord,
    combine_residual_results,
)
from decsim.hierarchy.scopes import ClusterHaloScope, EscalationSlice, invoke_build_slice
from decsim.observe.metrics import TierReport

__all__ = [
    "AsyncJobMeta",
    "CommitStage",
    "DecodeHierarchy",
    "DecoderPool",
    "HierarchyOutcome",
    "Tier",
    "TierEdge",
    "TierExecutionRecord",
]


@dataclasses.dataclass
class TierEdge:
    """Directed escalation/handoff edge between two tiers in `DecodeHierarchy`."""

    src: str
    dst: str
    contract: TierContract = TierContract.ALL_OR_FALLBACK
    policy: EscalationPolicy | None = None
    scope: Any = None  # RedoWindow | DoubleWindow | ClusterHaloScope | custom EscalationScope
    link: LinkModel | None = None
    race_group: str | None = None
    max_retries: int = 0
    race_policy: Literal["first", "min_weight"] = "first"
    race_combiner: Callable[[Sequence[Any]], Any] | None = None
    compare_ticks: int = 0


def _result_solution_weight(result: DecodeResult, job: DecodeJob) -> float:
    """Return comparable solution weight for `race_policy='min_weight'` selection."""
    if result.confidence is not None and result.confidence.decoded_weight is not None:
        return float(result.confidence.decoded_weight)
    if (
        result.physical_edges is not None
        and job.window_model is not None
        and hasattr(job.window_model, "weights")
        and result.physical_edges.shape == job.window_model.weights.shape
    ):
        return float(np.dot(result.physical_edges.astype(np.float64), job.window_model.weights))
    if result.physical_edges is not None:
        return float(np.count_nonzero(result.physical_edges))
    return float(result.service_ticks)


@dataclasses.dataclass(slots=True)
class _RaceState:
    """Per-hop race coordination state for parallel `race_group` edges."""

    remaining: int
    resolved: bool = False
    had_drop: bool = False
    submitted: list[tuple[TierEdge, int]] = dataclasses.field(default_factory=list)
    wait_for_all: bool = False
    compare_ticks: int = 0
    race_combiner: Callable[[Sequence[Any]], Any] | None = None
    candidates: list[tuple[TierEdge, bool, TierExecutionRecord, int, int, DecodeJob]] = (
        dataclasses.field(default_factory=list)
    )


class _AsyncWindowTraversal:
    """Flattened state machine driving one window asynchronously through `DecodeHierarchy`."""

    __slots__ = (
        "arrival_ticks",
        "await_slice",
        "decode_ticks",
        "edge_retry_counts",
        "engine",
        "escalated_tiers",
        "hierarchy",
        "job",
        "link_ticks",
        "observers",
        "on_final",
        "on_provisional",
        "provisional_result",
        "queue_ticks",
        "records",
        "shot_index",
        "slice_builder",
        "window_bounds",
    )

    def __init__(
        self,
        hierarchy: DecodeHierarchy,
        engine: Engine,
        job: DecodeJob,
        *,
        arrival_ticks: int,
        shot_index: int,
        slice_builder: Callable[[EscalationSlice], DecodeJob] | None,
        await_slice: Callable[[EscalationSlice | None, int, Callable[[int], None]], None] | None,
        window_bounds: tuple[int, int, int, int, int] | None,
        observers: Sequence[Observer],
        on_provisional: Callable[[TierExecutionRecord, bool], None] | None,
        on_final: Callable[[HierarchyOutcome], None],
    ) -> None:
        self.hierarchy = hierarchy
        self.engine = engine
        self.job = job
        self.arrival_ticks = arrival_ticks
        self.shot_index = shot_index
        self.slice_builder = slice_builder
        self.await_slice = await_slice
        self.window_bounds = window_bounds
        self.observers = observers
        self.on_provisional = on_provisional
        self.on_final = on_final
        self.records: list[TierExecutionRecord] = []
        self.escalated_tiers: list[str] = []
        self.link_ticks = 0
        self.queue_ticks = 0
        self.decode_ticks = 0
        self.provisional_result: DecodeResult | None = None
        self.edge_retry_counts: dict[int, int] = {}

    def start(self) -> None:
        """Submit the entry-tier decode job to begin asynchronous DAG traversal."""
        self.hierarchy.pools[self.hierarchy.entry_tier].submit_async(
            self.engine,
            self.job,
            arrival_ticks=self.arrival_ticks,
            link_ticks=0,
            on_complete=self._handle_entry_done,
        )

    def _finish(
        self,
        final_tier: str,
        final_job: DecodeJob,
        final_result: DecodeResult,
        finish_ticks: int,
        *,
        dropped: bool = False,
    ) -> None:
        provisional_result = (
            self.provisional_result if self.provisional_result is not None else final_result
        )
        self.on_final(
            HierarchyOutcome(
                final_result=final_result,
                provisional_result=provisional_result,
                records=self.records,
                final_tier=final_tier,
                final_job=final_job,
                total_link_ticks=self.link_ticks,
                total_queue_ticks=self.queue_ticks,
                total_decode_ticks=self.decode_ticks,
                finish_ticks=finish_ticks,
                escalated_tiers=tuple(self.escalated_tiers),
                dropped=dropped,
            )
        )

    def _handle_entry_done(self, entry_record: TierExecutionRecord) -> None:
        self.records.append(entry_record)
        self.provisional_result = entry_record.result
        self.queue_ticks += entry_record.queue_wait_ticks
        self.decode_ticks += entry_record.service_ticks
        entry_tier = self.hierarchy.entry_tier
        self.hierarchy._emit_tier_done_events(
            self.observers,
            shot_index=self.shot_index,
            tier_name=entry_tier,
            job=self.job,
            execution_record=entry_record,
            flow_id=f"{self.job.stream_id}:{self.job.window_id}:buf->{entry_tier}",
            flow_name=f"Buffer->{entry_tier}",
            extra_payload={"escalated": False},
        )
        self._evaluate_and_escalate(
            entry_tier, self.job, entry_record, entry_record.result, is_entry=True
        )

    def _evaluate_and_escalate(
        self,
        current_tier: str,
        current_job: DecodeJob,
        current_record: TierExecutionRecord,
        current_result: DecodeResult,
        *,
        is_entry: bool,
    ) -> None:
        tier_buffer = self.hierarchy.pools[current_tier].buffer
        if tier_buffer is not None and hasattr(tier_buffer, "consume_signals"):
            new_signals = tier_buffer.consume_signals()
            if new_signals:
                for signal in new_signals:
                    self.hierarchy.notify_congestion(signal)
            else:
                self.hierarchy.notify_congestion(None)

        triggered_pairs = (
            []
            if current_record.dropped
            else self.hierarchy._triggered_edges_with_probe(
                current_tier,
                current_job,
                current_result,
                current_record.finish_ticks,
                edge_retry_counts=self.edge_retry_counts,
            )
        )
        will_escalate = bool(triggered_pairs)
        if is_entry and self.on_provisional is not None:
            self.on_provisional(current_record, will_escalate)

        if current_record.dropped or not triggered_pairs:
            self._finish(
                current_tier,
                current_job,
                current_result,
                current_record.finish_ticks,
                dropped=current_record.dropped,
            )
            return

        self.hierarchy.pools[current_tier].escalations_out += 1
        current_record.escalated = True

        first_group = triggered_pairs[0][0].race_group
        racers = (
            [
                (edge_item, was_probed_item)
                for edge_item, was_probed_item in triggered_pairs
                if edge_item.race_group == first_group
            ]
            if first_group is not None
            else [triggered_pairs[0]]
        )
        for edge_item, _ in racers:
            if edge_item.src == edge_item.dst:
                self.edge_retry_counts[id(edge_item)] = (
                    self.edge_retry_counts.get(id(edge_item), 0) + 1
                )
        wait_for_all = len(racers) > 1 and any(
            edge_item.race_policy == "min_weight" or edge_item.race_combiner is not None
            for edge_item, _ in racers
        )
        race_combiner = next(
            (
                edge_item.race_combiner
                for edge_item, _ in racers
                if edge_item.race_combiner is not None
            ),
            None,
        )
        compare_ticks = max((int(edge_item.compare_ticks) for edge_item, _ in racers), default=0)
        race_state = _RaceState(
            remaining=len(racers),
            wait_for_all=wait_for_all,
            compare_ticks=compare_ticks,
            race_combiner=race_combiner,
        )

        for edge, was_probed in racers:
            escalation_slice: EscalationSlice | None = None
            if (
                edge.contract != TierContract.RESIDUAL_SYNDROME
                and edge.scope is not None
                and self.window_bounds is not None
            ):
                window_start, window_end, commit_start, commit_end, total_rounds = (
                    self.window_bounds
                )
                escalation_slice = invoke_build_slice(
                    edge.scope,
                    start_round=window_start,
                    end_round=window_end,
                    commit_start=commit_start,
                    commit_end=commit_end,
                    total_rounds=total_rounds,
                    job=current_job,
                    result=current_result,
                )

            escalation_ticks = current_record.finish_ticks
            if (
                self.await_slice is not None
                and edge.contract != TierContract.RESIDUAL_SYNDROME
                and (escalation_slice is not None or self.slice_builder is not None)
            ):

                def _resume_racer(
                    send_start_ticks: int,
                    bound_edge: TierEdge = edge,
                    bound_probed: bool = was_probed,
                    bound_slice: EscalationSlice | None = escalation_slice,
                    bound_escalation_ticks: int = escalation_ticks,
                ) -> None:
                    self._dispatch_racer_edge(
                        current_tier=current_tier,
                        current_job=current_job,
                        current_result=current_result,
                        edge=bound_edge,
                        was_probed=bound_probed,
                        escalation_slice=bound_slice,
                        escalation_ticks=bound_escalation_ticks,
                        send_start_ticks=send_start_ticks,
                        race_state=race_state,
                    )

                self.await_slice(escalation_slice, escalation_ticks, _resume_racer)
            else:
                self._dispatch_racer_edge(
                    current_tier=current_tier,
                    current_job=current_job,
                    current_result=current_result,
                    edge=edge,
                    was_probed=was_probed,
                    escalation_slice=escalation_slice,
                    escalation_ticks=escalation_ticks,
                    send_start_ticks=escalation_ticks,
                    race_state=race_state,
                )

    def _dispatch_racer_edge(
        self,
        *,
        current_tier: str,
        current_job: DecodeJob,
        current_result: DecodeResult,
        edge: TierEdge,
        was_probed: bool,
        escalation_slice: EscalationSlice | None,
        escalation_ticks: int,
        send_start_ticks: int,
        race_state: _RaceState,
    ) -> None:
        if race_state.resolved:
            race_state.remaining -= 1
            return
        hold_wait_ticks = max(0, send_start_ticks - escalation_ticks)
        downstream_job = self.hierarchy._prepare_downstream_job(
            edge,
            current_job,
            current_result,
            slice_builder=self.slice_builder,
            window_bounds=self.window_bounds,
            precomputed_slice=escalation_slice,
            arrival_override_ticks=send_start_ticks,
        )
        if self.observers:
            flow_id = (
                f"{downstream_job.stream_id}:{downstream_job.window_id}:{edge.src}->{edge.dst}"
            )
            self.hierarchy._notify_observers(
                self.observers,
                "flow_start",
                send_start_ticks,
                {
                    "shot": self.shot_index,
                    "flow_id": flow_id,
                    "lane": edge.src,
                    "name": f"{edge.src}->{edge.dst}",
                },
            )
        downstream_size_bits = (
            int(downstream_job.syndrome.size)
            if downstream_job.syndrome.size > 0
            else max(1, int(downstream_job.metadata.get("size_bits", 1)))
        )

        def _after_link(_item: TransferItem, receive_ticks: int, link_dropped: bool) -> None:
            self._handle_link_delivered(
                current_tier=current_tier,
                current_job=current_job,
                current_result=current_result,
                edge=edge,
                was_probed=was_probed,
                downstream_job=downstream_job,
                send_start_ticks=send_start_ticks,
                hold_wait_ticks=hold_wait_ticks,
                receive_ticks=receive_ticks,
                link_dropped=link_dropped,
                race_state=race_state,
            )

        if edge.link is None:
            _after_link(
                TransferItem(0, downstream_job.stream_id, send_start_ticks, downstream_size_bits),
                send_start_ticks,
                False,
            )
        else:
            edge.link.send(
                TransferItem(
                    item_id=downstream_job.window_id,
                    flow_id=downstream_job.stream_id,
                    arrival_ticks=send_start_ticks,
                    size_bits=downstream_size_bits,
                    header_bits=64,
                ),
                send_start_ticks,
                _after_link,
            )

    def _handle_link_delivered(
        self,
        *,
        current_tier: str,
        current_job: DecodeJob,
        current_result: DecodeResult,
        edge: TierEdge,
        was_probed: bool,
        downstream_job: DecodeJob,
        send_start_ticks: int,
        hold_wait_ticks: int,
        receive_ticks: int,
        link_dropped: bool,
        race_state: _RaceState,
    ) -> None:
        link_latency_ticks = max(0, receive_ticks - send_start_ticks)
        if race_state.resolved:
            if edge.link is not None and hasattr(edge.link, "release_credit"):
                edge.link.release_credit(receive_ticks, 1)
            race_state.remaining -= 1
            return
        if link_dropped:
            if edge.link is not None and hasattr(edge.link, "release_credit"):
                edge.link.release_credit(receive_ticks, 1)
            race_state.had_drop = True
            race_state.remaining -= 1
            if race_state.remaining == 0 and not race_state.resolved:
                self.link_ticks += link_latency_ticks
                self.queue_ticks += hold_wait_ticks
                self._finish(
                    current_tier,
                    current_job,
                    current_result,
                    receive_ticks,
                    dropped=True,
                )
            return

        downstream_job_id = self.hierarchy.pools[edge.dst].submit_async(
            self.engine,
            downstream_job,
            arrival_ticks=receive_ticks,
            link_ticks=link_latency_ticks,
            on_complete=lambda downstream_record: self._handle_downstream_done(
                current_tier=current_tier,
                current_job=current_job,
                current_result=current_result,
                edge=edge,
                was_probed=was_probed,
                downstream_job=downstream_job,
                downstream_record=downstream_record,
                link_latency_ticks=link_latency_ticks,
                hold_wait_ticks=hold_wait_ticks,
                race_state=race_state,
            ),
        )
        race_state.submitted.append((edge, downstream_job_id))

    def _handle_downstream_done(
        self,
        *,
        current_tier: str,
        current_job: DecodeJob,
        current_result: DecodeResult,
        edge: TierEdge,
        was_probed: bool,
        downstream_job: DecodeJob,
        downstream_record: TierExecutionRecord,
        link_latency_ticks: int,
        hold_wait_ticks: int,
        race_state: _RaceState,
    ) -> None:
        if edge.link is not None and hasattr(edge.link, "release_credit"):
            edge.link.release_credit(downstream_record.finish_ticks, 1)
        race_state.remaining -= 1
        if downstream_record.dropped:
            race_state.had_drop = True
        if race_state.resolved:
            return
        self.records.append(downstream_record)
        self.hierarchy._emit_tier_done_events(
            self.observers,
            shot_index=self.shot_index,
            tier_name=edge.dst,
            job=downstream_job,
            execution_record=downstream_record,
            flow_id=f"{downstream_job.stream_id}:{downstream_job.window_id}:{edge.src}->{edge.dst}",
            flow_name=f"{edge.src}->{edge.dst}",
            extra_payload={"contract": edge.contract.value},
        )
        converged_candidate = (
            not downstream_record.dropped
            and downstream_record.result.converged
            and not downstream_record.result.timed_out
        )
        if race_state.wait_for_all:
            if converged_candidate:
                race_state.candidates.append(
                    (
                        edge,
                        was_probed,
                        downstream_record,
                        link_latency_ticks,
                        hold_wait_ticks,
                        downstream_job,
                    )
                )
            if race_state.remaining > 0:
                return
            if not race_state.candidates:
                self.link_ticks += link_latency_ticks
                self.queue_ticks += downstream_record.queue_wait_ticks + hold_wait_ticks
                self.decode_ticks += downstream_record.service_ticks
                self._finish(
                    current_tier,
                    current_job,
                    current_result,
                    downstream_record.finish_ticks,
                    dropped=race_state.had_drop,
                )
                return
            if race_state.race_combiner is not None:
                winner_tuple = race_state.race_combiner(race_state.candidates)
            else:
                winner_tuple = min(
                    race_state.candidates,
                    key=lambda item: (
                        _result_solution_weight(item[2].result, item[5]),
                        item[2].finish_ticks,
                    ),
                )
            win_edge, win_probed, win_record, win_link, win_hold, win_job = winner_tuple
            compare_delay = max(0, race_state.compare_ticks)
            if compare_delay > 0:
                compared_record = dataclasses.replace(
                    win_record,
                    finish_ticks=max(downstream_record.finish_ticks, win_record.finish_ticks)
                    + compare_delay,
                    service_ticks=win_record.service_ticks + compare_delay,
                )
                self.engine.schedule_in(
                    compare_delay,
                    lambda: self._accept_winning_racer(
                        current_result=current_result,
                        edge=win_edge,
                        downstream_record=compared_record,
                        link_latency_ticks=win_link,
                        hold_wait_ticks=win_hold,
                        downstream_job=win_job,
                        was_probed=win_probed,
                        race_state=race_state,
                    ),
                    label=f"race_compare:{win_edge.dst}:{win_job.window_id}",
                )
            else:
                self._accept_winning_racer(
                    current_result=current_result,
                    edge=win_edge,
                    downstream_record=win_record,
                    link_latency_ticks=win_link,
                    hold_wait_ticks=win_hold,
                    downstream_job=win_job,
                    was_probed=win_probed,
                    race_state=race_state,
                )
            return

        if converged_candidate:
            self._accept_winning_racer(
                current_result=current_result,
                edge=edge,
                downstream_record=downstream_record,
                link_latency_ticks=link_latency_ticks,
                hold_wait_ticks=hold_wait_ticks,
                downstream_job=downstream_job,
                was_probed=was_probed,
                race_state=race_state,
            )
        elif race_state.remaining == 0:
            self.link_ticks += link_latency_ticks
            self.queue_ticks += downstream_record.queue_wait_ticks + hold_wait_ticks
            self.decode_ticks += downstream_record.service_ticks
            self._finish(
                current_tier,
                current_job,
                current_result,
                downstream_record.finish_ticks,
                dropped=race_state.had_drop,
            )

    def _accept_winning_racer(
        self,
        *,
        current_result: DecodeResult,
        edge: TierEdge,
        downstream_record: TierExecutionRecord,
        link_latency_ticks: int,
        hold_wait_ticks: int,
        downstream_job: DecodeJob,
        was_probed: bool,
        race_state: _RaceState,
    ) -> None:
        race_state.resolved = True
        for racer_edge, racer_job_id in race_state.submitted:
            if (racer_edge.dst, racer_job_id) != (edge.dst, downstream_record.job_id):
                cancelled = self.hierarchy.pools[racer_edge.dst].cancel_async(
                    racer_job_id, downstream_record.finish_ticks, preempt_running=False
                )
                if (
                    cancelled
                    and racer_edge.link is not None
                    and hasattr(racer_edge.link, "release_credit")
                ):
                    racer_edge.link.release_credit(downstream_record.finish_ticks, 1)
        combined_result = self.hierarchy._combine_results(
            edge.contract, current_result, downstream_record.result
        )
        if edge.policy is not None and hasattr(edge.policy, "observe_outcome"):
            disagreed = combined_result.logical_flips != current_result.logical_flips
            edge.policy.observe_outcome(escalated=True, probed=was_probed, disagreed=disagreed)
        self.escalated_tiers.append(edge.dst)
        self.link_ticks += link_latency_ticks
        self.queue_ticks += downstream_record.queue_wait_ticks + hold_wait_ticks
        self.decode_ticks += downstream_record.service_ticks
        self._evaluate_and_escalate(
            edge.dst, downstream_job, downstream_record, combined_result, is_entry=False
        )


@dataclasses.dataclass(slots=True)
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
    """Applies provisional entry flips & delayed downstream XOR-delta repairs to PauliFrame."""

    def __init__(
        self,
        pauli_frame: PauliFrameProtocol,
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
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Write provisional entry decision to KeepTable & PauliFrame."""
        flip_bits = tuple(int(bit) & 1 for bit in flips)
        self.keep_table.record(patch_id, window_id, flip_bits, escalated=escalated)
        if confidence is not None or metadata is not None:
            pf_ext: Any = self.pauli_frame
            try:
                return int(
                    pf_ext.commit(
                        patch_id,
                        window_id,
                        flip_bits,
                        now,
                        provisional=escalated,
                        confidence=confidence,
                        metadata=metadata,
                    )
                )
            except TypeError:
                pass
        return self.pauli_frame.commit(patch_id, window_id, flip_bits, now, provisional=escalated)

    def commit_final(
        self,
        patch_id: object,
        window_id: int,
        authoritative_flips: Sequence[int],
        now: int,
        *,
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[int, bool]:
        """Reconcile authoritative downstream flips via XOR delta into PauliFrame."""
        authoritative_bits = tuple(int(bit) & 1 for bit in authoritative_flips)
        delta_bits = self.keep_table.reconcile(patch_id, window_id, authoritative_bits)
        if confidence is not None or metadata is not None:
            pf_ext: Any = self.pauli_frame
            try:
                res_landed, res_changed = pf_ext.apply_repair_delta(
                    patch_id,
                    window_id,
                    delta_bits,
                    now,
                    confidence=confidence,
                    metadata=metadata,
                )
                return int(res_landed), bool(res_changed)
            except TypeError:
                pass
        return self.pauli_frame.apply_repair_delta(patch_id, window_id, delta_bits, now)

    def reset_window(self, patch_id: object, window_id: int) -> None:
        """Discard kept provisional state and undo PauliFrame flips for a rolled-back window."""
        self.keep_table.discard(patch_id, window_id)
        self.pauli_frame.reset_window(patch_id, window_id)


class DecodeHierarchy:
    """Validated generic multi-tier decoding DAG with parallel racing."""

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
        for tier in tiers:
            if tier.name in self.tiers:
                raise ValueError(f"duplicate tier name: {tier.name!r}")
            self.tiers[tier.name] = tier
        self.entry_tier: str = entry_tier if entry_tier is not None else tiers[0].name
        if self.entry_tier not in self.tiers:
            raise ValueError(f"unknown entry_tier: {self.entry_tier!r}")

        self.edges: tuple[TierEdge, ...] = tuple(edges)
        self._outgoing_edges_by_tier: dict[str, list[TierEdge]] = {name: [] for name in self.tiers}
        for edge in self.edges:
            if edge.src not in self.tiers or edge.dst not in self.tiers:
                raise ValueError(f"TierEdge ({edge.src!r} -> {edge.dst!r}) references unknown tier")
            if isinstance(edge.scope, ClusterHaloScope):
                raise NotImplementedError(
                    "ClusterHaloScope sub-DEM halo slicing and stitching is not wired inside "
                    "DecodeHierarchy / System; use RedoWindow or DoubleWindow for full-circuit "
                    "DEM escalation, or invoke ClusterHaloScope.select_detectors() directly."
                )
            self._outgoing_edges_by_tier[edge.src].append(edge)

        self._validate_acyclic()
        self.pools: dict[str, DecoderPool] = {
            name: tier.make_pool() for name, tier in self.tiers.items()
        }

    def _validate_acyclic(self) -> None:
        visit_state_by_tier: dict[str, int] = {name: 0 for name in self.tiers}

        def _depth_first_search(node: str) -> None:
            visit_state_by_tier[node] = 1
            for edge in self._outgoing_edges_by_tier[node]:
                if edge.src == edge.dst and edge.max_retries > 0:
                    continue
                visit_state = visit_state_by_tier[edge.dst]
                if visit_state == 1:
                    raise ValueError(
                        f"DecodeHierarchy must be acyclic; cycle at {node!r} -> {edge.dst!r}"
                    )
                if visit_state == 0:
                    _depth_first_search(edge.dst)
            visit_state_by_tier[node] = 2

        for name in self.tiers:
            if visit_state_by_tier[name] == 0:
                _depth_first_search(name)

    def reset_shot_timing(self) -> None:
        """Reset per-shot state across all tier pools, policies, scopes, and links."""
        for pool in self.pools.values():
            pool.reset_timing()
        for edge in self.edges:
            reset_component_for_shot(edge.policy)
            reset_component_for_shot(edge.scope)
            reset_component_for_shot(edge.link)

    def reset_run_stats(self) -> None:
        """Reset cumulative run stats across all tier pools, policies, scopes, and links."""
        for pool in self.pools.values():
            pool.reset_run_stats()
        for edge in self.edges:
            reset_component_for_run(edge.policy)
            reset_component_for_run(edge.scope)
            reset_component_for_run(edge.link)

    def attach_engine(self, engine: Engine) -> None:
        """Attach all pools, inter-tier links, policies & scopes to `engine`."""
        for pool in self.pools.values():
            pool.attach_engine(engine)
        for edge in self.edges:
            if edge.link is not None:
                reset_component_for_shot(edge.link)
                attach_component_engine(edge.link, engine)
            attach_component_engine(edge.policy, engine)
            attach_component_engine(edge.scope, engine)

    def notify_congestion(self, signal: Any) -> None:
        """Forward an AQM CongestionSignal to any edge policy with `on_congestion`."""
        for edge in self.edges:
            if edge.policy is not None and hasattr(edge.policy, "on_congestion"):
                edge.policy.on_congestion(signal)

    @staticmethod
    def evaluate_edge_trigger(
        edge: TierEdge,
        job: DecodeJob,
        result: DecodeResult,
        now: int,
        *,
        dropped: bool = False,
    ) -> tuple[bool, bool]:
        """Single source of truth for escalation triggering (enforces `not dropped`).

        Returns `(should_escalate, was_probed)` and updates IPW `observe_outcome`
        for non-escalated executions.
        """
        if dropped:
            return False, False
        if edge.contract == TierContract.TIMEOUT_FALLBACK:
            return (result.timed_out or not result.converged), False
        if edge.contract == TierContract.CODE_CONCATENATION:
            return True, False
        policy = edge.policy if edge.policy is not None else FixedThreshold(threshold=0.0)
        if policy.should_escalate(job, result, now):
            was_probed = float(getattr(policy, "last_propensity", 1.0)) < 1.0
            return True, was_probed
        if hasattr(policy, "observe_outcome"):
            policy.observe_outcome(escalated=False, probed=False, disagreed=False)
        return False, False

    def _triggered_edges_with_probe(
        self,
        tier_name: str,
        job: DecodeJob,
        result: DecodeResult,
        now: int,
        *,
        edge_retry_counts: dict[int, int] | None = None,
    ) -> list[tuple[TierEdge, bool]]:
        outgoing_edges = self._outgoing_edges_by_tier.get(tier_name, [])
        if not outgoing_edges:
            return []
        triggered: list[tuple[TierEdge, bool]] = []
        for edge in outgoing_edges:
            if (
                edge.src == edge.dst
                and edge_retry_counts is not None
                and edge_retry_counts.get(id(edge), 0) >= edge.max_retries
            ):
                continue
            should_escalate, was_probed = self.evaluate_edge_trigger(
                edge, job, result, now, dropped=False
            )
            if should_escalate:
                triggered.append((edge, was_probed))
        return triggered

    def _triggered_edges(
        self,
        tier_name: str,
        job: DecodeJob,
        result: DecodeResult,
        now: int,
        *,
        edge_retry_counts: dict[int, int] | None = None,
    ) -> list[TierEdge]:
        return [
            edge
            for edge, _ in self._triggered_edges_with_probe(
                tier_name,
                job,
                result,
                now,
                edge_retry_counts=edge_retry_counts,
            )
        ]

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
        delivery_box = {"tick": now, "dropped": False, "called": False}

        def _on_transfer_done(_item: TransferItem, delivery_ticks: int, dropped: bool) -> None:
            delivery_box["tick"] = delivery_ticks
            delivery_box["dropped"] = dropped
            delivery_box["called"] = True

        # If link has a previously attached Engine, drive a local mini-engine cleanly
        previous_engine = getattr(link, "engine", None)
        if previous_engine is not None and hasattr(link, "attach_engine"):
            mini_engine = Engine()
            mini_engine.now = now
            link.attach_engine(mini_engine)
            link.send(item, now, _on_transfer_done)
            mini_engine.run()
            link.attach_engine(previous_engine)
        else:
            link.send(item, now, _on_transfer_done)
        return int(delivery_box["tick"]), bool(delivery_box["dropped"])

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
                escalation_slice = precomputed_slice
            else:
                assert window_bounds is not None and edge.scope is not None
                window_start, window_end, commit_start, commit_end, total_rounds = window_bounds
                escalation_slice = invoke_build_slice(
                    edge.scope,
                    start_round=window_start,
                    end_round=window_end,
                    commit_start=commit_start,
                    commit_end=commit_end,
                    total_rounds=total_rounds,
                    job=upstream_job,
                    result=upstream_result,
                )
            next_job = slice_builder(escalation_slice)

        if arrival_override_ticks is not None and next_job.arrival_ticks < arrival_override_ticks:
            next_job = dataclasses.replace(next_job, arrival_ticks=arrival_override_ticks)

        if edge.contract == TierContract.RESIDUAL_SYNDROME:
            if (
                upstream_result.residual_syndrome is not None
                and upstream_result.residual_syndrome.shape == next_job.syndrome.shape
            ):
                next_job = dataclasses.replace(next_job, syndrome=upstream_result.residual_syndrome)
            if upstream_result.updated_weights is not None:
                next_job = dataclasses.replace(
                    next_job, prior_weights=upstream_result.updated_weights
                )
        elif edge.contract == TierContract.PRIOR_STEERING:
            if upstream_result.updated_weights is not None:
                next_job = dataclasses.replace(
                    next_job, prior_weights=upstream_result.updated_weights
                )
            elif upstream_result.confidence is not None:
                metadata = dict(next_job.metadata)
                metadata["upstream_confidence"] = upstream_result.confidence.score
                next_job = dataclasses.replace(next_job, metadata=metadata)
        elif edge.contract == TierContract.CODE_CONCATENATION:
            inner_bits = np.asarray(upstream_result.logical_flips, dtype=np.uint8)
            metadata = dict(next_job.metadata)
            metadata["inner_tier"] = edge.src
            metadata["inner_confidence"] = (
                upstream_result.confidence.score if upstream_result.confidence is not None else 0.0
            )
            next_job = dataclasses.replace(
                next_job,
                syndrome=inner_bits,
                window_model=None,
                metadata=metadata,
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
            return combine_residual_results(upstream, downstream)
        return downstream

    @staticmethod
    def _stage_ticks_dict(result: DecodeResult) -> dict[str, int] | None:
        stage_cycles = result.stage_cycles
        if stage_cycles is None or stage_cycles.clock is None:
            return None
        return {
            "fetch": stage_cycles.clock.cycles_to_ticks(stage_cycles.fetch),
            "compute": stage_cycles.clock.cycles_to_ticks(stage_cycles.compute),
            "confidence": stage_cycles.clock.cycles_to_ticks(stage_cycles.confidence),
            "bank_conflict": stage_cycles.clock.cycles_to_ticks(stage_cycles.bank_conflict_cycles),
            "raw_hazard": stage_cycles.clock.cycles_to_ticks(stage_cycles.raw_hazard_cycles),
            "writeback": stage_cycles.clock.cycles_to_ticks(stage_cycles.writeback),
        }

    @staticmethod
    def _notify_observers(
        observers: Sequence[Observer], kind: str, tick: int, data: dict[str, Any]
    ) -> None:
        for observer in observers:
            observer.on_event(kind, tick, data)

    # ------------------------------------------------------------------
    # True Continuous-Time Discrete-Event Async DAG Traversal
    # ------------------------------------------------------------------

    def _emit_tier_done_events(
        self,
        observers: Sequence[Observer],
        *,
        shot_index: int,
        tier_name: str,
        job: DecodeJob,
        execution_record: TierExecutionRecord,
        flow_id: str,
        flow_name: str,
        extra_payload: dict[str, Any] | None = None,
    ) -> None:
        """Emit decode span, stage sub-spans, flow_end, and queue_depth counter."""
        if not observers:
            return
        payload: dict[str, Any] = {
            "shot": shot_index,
            "tier": tier_name,
            "patch": job.stream_id,
            "stream_id": job.stream_id,
            "window_id": job.window_id,
            "job_id": execution_record.job_id,
            "server_id": execution_record.server_id,
            "arrival_ticks": execution_record.arrival_ticks,
            "start_ticks": execution_record.start_ticks,
            "finish_ticks": execution_record.finish_ticks,
            "dur_ticks": execution_record.service_ticks,
            "dropped": execution_record.dropped,
            "converged": execution_record.result.converged,
        }
        if extra_payload:
            payload.update(extra_payload)
        stage_ticks_by_name = self._stage_ticks_dict(execution_record.result)
        if stage_ticks_by_name is not None:
            payload["stage_ticks"] = stage_ticks_by_name
        self._notify_observers(
            observers, f"decode:{tier_name}", execution_record.start_ticks, payload
        )
        self._notify_observers(
            observers,
            "flow_end",
            execution_record.start_ticks,
            {
                "shot": shot_index,
                "flow_id": flow_id,
                "lane": tier_name,
                "name": flow_name,
            },
        )
        self._notify_observers(
            observers,
            "counter:queue_depth",
            execution_record.start_ticks,
            {"shot": shot_index, tier_name: self.pools[tier_name]._queued_count},
        )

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
        """Asynchronously route `job` through the multi-tier DAG on `engine`."""
        traversal = _AsyncWindowTraversal(
            self,
            engine,
            job,
            arrival_ticks=arrival_ticks,
            shot_index=shot_idx,
            slice_builder=slice_builder,
            await_slice=await_slice,
            window_bounds=window_bounds,
            observers=observers,
            on_provisional=on_provisional,
            on_final=on_final,
        )
        traversal.start()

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
        observer_list = list(observers)
        if observer is not None:
            observer_list.append(observer)
        records: list[TierExecutionRecord] = []
        escalated_tiers: list[str] = []

        current_tier = self.entry_tier
        current_job = job
        current_arrival_ticks = arrival_ticks
        total_link_ticks = 0
        total_queue_ticks = 0
        total_decode_ticks = 0

        entry_record = self.pools[current_tier].execute_one(
            current_job, arrival_ticks=current_arrival_ticks, link_ticks=0
        )
        records.append(entry_record)
        total_queue_ticks += entry_record.queue_wait_ticks
        total_decode_ticks += entry_record.service_ticks
        self._notify_observers(
            observer_list,
            f"decode:{current_tier}",
            entry_record.start_ticks,
            {
                "tier": current_tier,
                "window_id": job.window_id,
                "dur_ticks": entry_record.service_ticks,
                "escalated": False,
            },
        )

        provisional_result = entry_record.result
        current_record = entry_record
        current_result = entry_record.result
        finish_ticks = entry_record.finish_ticks

        if entry_record.dropped:
            return HierarchyOutcome(
                final_result=current_result,
                provisional_result=provisional_result,
                records=records,
                final_tier=current_tier,
                final_job=current_job,
                total_link_ticks=0,
                total_queue_ticks=total_queue_ticks,
                total_decode_ticks=total_decode_ticks,
                finish_ticks=finish_ticks,
                escalated_tiers=(),
                dropped=True,
            )

        edge_retry_counts: dict[int, int] = {}
        while True:
            triggered = self._triggered_edges(
                current_tier,
                current_job,
                current_result,
                finish_ticks,
                edge_retry_counts=edge_retry_counts,
            )
            if not triggered:
                break

            self.pools[current_tier].escalations_out += 1
            current_record.escalated = True

            first_group = triggered[0].race_group
            racers = (
                [edge_item for edge_item in triggered if edge_item.race_group == first_group]
                if first_group is not None
                else [triggered[0]]
            )
            for edge_item in racers:
                if edge_item.src == edge_item.dst:
                    edge_retry_counts[id(edge_item)] = edge_retry_counts.get(id(edge_item), 0) + 1

            candidates: list[tuple[TierEdge, TierExecutionRecord, int, DecodeJob]] = []
            for edge in racers:
                downstream_job = self._prepare_downstream_job(
                    edge,
                    current_job,
                    current_result,
                    slice_builder=slice_builder,
                    window_bounds=window_bounds,
                )
                receive_ticks, link_dropped = self._transfer_over_link(
                    edge.link,
                    downstream_job.stream_id,
                    max(1, int(downstream_job.syndrome.size)),
                    finish_ticks,
                )
                link_latency_ticks = max(0, receive_ticks - finish_ticks)
                if link_dropped:
                    continue
                downstream_record = self.pools[edge.dst].execute_one(
                    downstream_job, arrival_ticks=receive_ticks, link_ticks=link_latency_ticks
                )
                records.append(downstream_record)
                self._notify_observers(
                    observer_list,
                    f"decode:{edge.dst}",
                    downstream_record.start_ticks,
                    {
                        "tier": edge.dst,
                        "window_id": downstream_job.window_id,
                        "dur_ticks": downstream_record.service_ticks,
                        "contract": edge.contract.value,
                    },
                )
                if (
                    not downstream_record.dropped
                    and downstream_record.result.converged
                    and not downstream_record.result.timed_out
                ):
                    candidates.append((edge, downstream_record, link_latency_ticks, downstream_job))

            if not candidates:
                break

            use_min_weight = len(racers) > 1 and any(
                edge_item.race_policy == "min_weight" for edge_item in racers
            )
            race_combiner = next(
                (
                    edge_item.race_combiner
                    for edge_item in racers
                    if edge_item.race_combiner is not None
                ),
                None,
            )
            compare_delay = max((int(edge_item.compare_ticks) for edge_item in racers), default=0)

            def _race_key(
                item: tuple[TierEdge, TierExecutionRecord, int, DecodeJob],
                *,
                include_weight: bool = use_min_weight,
            ) -> tuple[int, float, int, float]:
                _, candidate_record, _, candidate_job = item
                confidence_score = (
                    candidate_record.result.confidence.score
                    if isinstance(candidate_record.result.confidence, SoftConfidence)
                    else 0.0
                )
                weight_term = (
                    _result_solution_weight(candidate_record.result, candidate_job)
                    if include_weight
                    else 0.0
                )
                return (
                    0 if candidate_record.result.converged else 1,
                    weight_term,
                    candidate_record.finish_ticks,
                    -confidence_score,
                )

            if race_combiner is not None and len(candidates) > 1:
                chosen_result = race_combiner([item[1].result for item in candidates])
                winning_edge, winning_record, winning_link_ticks, winning_job = min(
                    candidates, key=_race_key
                )
                if chosen_result is not winning_record.result:
                    winning_record = dataclasses.replace(winning_record, result=chosen_result)
            else:
                winning_edge, winning_record, winning_link_ticks, winning_job = min(
                    candidates, key=_race_key
                )
            if (use_min_weight or race_combiner is not None) and compare_delay > 0:
                max_finish = max(item[1].finish_ticks for item in candidates)
                winning_record = dataclasses.replace(
                    winning_record,
                    finish_ticks=max_finish + compare_delay,
                    service_ticks=winning_record.service_ticks + compare_delay,
                )
            combined_result = self._combine_results(
                winning_edge.contract, current_result, winning_record.result
            )
            escalated_tiers.append(winning_edge.dst)
            total_link_ticks += winning_link_ticks
            total_queue_ticks += winning_record.queue_wait_ticks
            total_decode_ticks += winning_record.service_ticks
            finish_ticks = winning_record.finish_ticks
            current_tier = winning_edge.dst
            current_job = winning_job
            current_record = winning_record
            current_result = combined_result

        return HierarchyOutcome(
            final_result=current_result,
            provisional_result=provisional_result,
            records=records,
            final_tier=current_tier,
            final_job=current_job,
            total_link_ticks=total_link_ticks,
            total_queue_ticks=total_queue_ticks,
            total_decode_ticks=total_decode_ticks,
            finish_ticks=finish_ticks,
            escalated_tiers=tuple(escalated_tiers),
            dropped=False,
        )

    def build_tier_reports(self, total_horizon_ticks: int) -> dict[str, TierReport]:
        """Collect C4 `TierReport`s for every tier in topological order."""
        return {name: pool.build_report(total_horizon_ticks) for name, pool in self.pools.items()}
