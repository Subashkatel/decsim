"""Non-blocking sliding-window executor with ordered asynchronous reconciliation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from decsim.core.interfaces import DecodeJob
from decsim.execution.executors.base import (
    WindowExecutor,
    _detectors_with_seam,
    _extract_right_seam,
    _release_link_credit,
    _send_via_edge_link,
)
from decsim.execution.shot_state import NonBlockingSlidingPatchState, PatchRunState
from decsim.hierarchy import DecodeHierarchy, TierEdge
from decsim.hierarchy.pool import TierExecutionRecord
from decsim.hierarchy.scopes import invoke_build_slice
from decsim.hierarchy.windows import NonBlockingSlidingWindow, WindowSpec
from decsim.workloads.dem import WindowErrorModel

if TYPE_CHECKING:
    from decsim.execution.shot_runner import ShotRunner

__all__ = ["NonBlockingSlidingExecutor"]

BufferedEscalationStatus = Literal["none", "consumed", "discarded_stale"]


class NonBlockingSlidingExecutor(WindowExecutor):
    """Non-blocking sliding window with ordered asynchronous escalation reconciliation.

    Supports 1- or 2-tier non-racing hierarchies (validated in `System.__init__`: at most
    one escalation edge leaving `entry_tier` and zero downstream edges leaving `edge.dst`).
    Each window's seam (`frozenset[int]`) holds the set of global detector IDs whose parity
    flipped across that window's right commit boundary.

    - Runs the sequential entry tier without stalling behind soft-confidence
      escalations while gating window `k + 1` on non-converged or timed-out
      entry decodes so speculation never advances past an empty abort seam.
    - Reconciles escalation completions strictly in per-patch window order
      `finalized_window_cursor = 0, 1, ...`, clamping out-of-order completion
      timestamps to `>= engine.now` so Pauli-frame write clocks stay monotone.
    - Supports three repair modes when a finalized window changes the incoming seam:
      - `"causal_ripple"`: replays downstream windows on `replay_tier` (default `entry_tier`)
        using the true seam, escalating only if the replayed decode escalates (bit-for-bit
        equivalent to synchronous `SlidingWindow`).
      - `"strong_ripple"`: repairs seam-mismatched downstream windows directly on `edge.dst`.
      - `"none"`: applies escalated logical flips without downstream seam repair.
    """

    def __init__(self, runner: ShotRunner) -> None:
        super().__init__(runner)
        hierarchy = runner.system.hierarchy
        entry_edges = [edge for edge in hierarchy.edges if edge.src == hierarchy.entry_tier]
        assert len(entry_edges) <= 1, (
            "NonBlockingSlidingExecutor requires at most one escalation edge from entry_tier"
        )
        self.edge: TierEdge | None = entry_edges[0] if entry_edges else None
        if self.edge is not None:
            assert self.edge.race_group is None and not hierarchy._outgoing_edges_by_tier.get(
                self.edge.dst
            ), "NonBlockingSlidingExecutor supports 1- or 2-tier non-racing hierarchies only"
        window_manager = runner.system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)
        if (
            window_manager.replay_tier is not None
            and window_manager.replay_tier not in hierarchy.pools
        ):
            raise ValueError(
                f"NonBlockingSlidingWindow.replay_tier={window_manager.replay_tier!r} is not in "
                f"hierarchy tiers {sorted(hierarchy.pools)}"
            )

    def init_patch_extras(self, patch_state: PatchRunState) -> None:
        """Attach non-blocking sliding-window reconciliation state onto `patch_state`."""
        patch_state.non_blocking = NonBlockingSlidingPatchState()

    def is_dependency_ready(self, patch_state: PatchRunState, dependency_window_id: int) -> bool:
        """Return True once `dependency_window_id` is committed or produced a valid entry seam."""
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        return (
            dependency_window_id in patch_state.committed_windows
            or dependency_window_id in nonblocking_state.entry_speculatable_windows
        )

    def _window_model_for(
        self, patch_state: PatchRunState, window_spec: WindowSpec
    ) -> WindowErrorModel:
        pin_past = (
            window_spec.start_round > 0 and window_spec.start_round == window_spec.commit_start
        )
        return self.runner.system._get_window_model(
            patch_state.patch,
            window_spec.start_round,
            window_spec.end_round,
            window_spec.commit_start,
            window_spec.commit_end,
            pin_past_face=pin_past,
        )

    def _cancel_speculative_escalations_from(
        self, patch_state: PatchRunState, start_window_id: int
    ) -> None:
        """Cancel all speculative parallel escalation jobs for windows `>= start_window_id`."""
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        if self.edge is None:
            return
        window_manager = self.runner.system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)
        escalation_pool = self.runner.system.hierarchy.pools[self.edge.dst]
        now_ticks = self.runner.engine.now

        for candidate_window_id in sorted(list(nonblocking_state.speculative_escalation_windows)):
            if candidate_window_id < start_window_id:
                continue
            nonblocking_state.speculative_escalation_windows.discard(candidate_window_id)
            nonblocking_state.escalation_input_seam_by_window.pop(candidate_window_id, None)
            # Increment generation so any in-flight link delivery callback becomes a no-op.
            nonblocking_state.escalation_generation_by_window[candidate_window_id] = (
                nonblocking_state.escalation_generation_by_window.get(candidate_window_id, 0) + 1
            )
            cancelled_job_id: int | None = None
            did_cancel = False
            if candidate_window_id in nonblocking_state.windows_in_escalation_transit:
                # Link credit will be released once the stale in-transit callback fires.
                nonblocking_state.windows_in_escalation_transit.discard(candidate_window_id)
                escalation_pool.wasted_speculative_jobs += 1
                did_cancel = True
            elif (
                job_id := nonblocking_state.escalation_job_id_by_window.pop(
                    candidate_window_id, None
                )
            ) is not None:
                cancelled_job_id = job_id
                did_cancel = escalation_pool.cancel_async(
                    job_id, now_ticks, preempt_running=window_manager.preempt_cancelled_speculation
                )
                if did_cancel:
                    # `cancel_async` suppresses `on_complete` (even when draining non-preempted
                    # slices), so release the link credit once here to avoid leaking or doubling.
                    _release_link_credit(self.edge.link, now_ticks)
            elif candidate_window_id in nonblocking_state.completed_escalation_by_window:
                popped_record, _, _ = nonblocking_state.completed_escalation_by_window.pop(
                    candidate_window_id
                )
                escalation_pool.wasted_speculative_jobs += 1
                escalation_pool.wasted_speculative_busy_ticks += popped_record.service_ticks
                did_cancel = True
            if did_cancel:
                nonblocking_state.speculative_escalations_cancelled += 1
                if self.runner.system.observers:
                    self.runner.system._emit(
                        "speculative_cancel",
                        now_ticks,
                        {
                            "shot": self.runner.shot_index,
                            "patch": patch_state.patch.patch_id,
                            "stream_id": patch_state.patch.patch_id,
                            "window_id": candidate_window_id,
                            "tier": self.edge.dst,
                            "job_id": cancelled_job_id,
                        },
                    )

    def _finish_and_step(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        *,
        flips: tuple[int, ...],
        final_seam: frozenset[int],
        finished_at_ticks: int,
        link_latency_ticks: int,
        queue_wait_ticks: int,
        decode_service_ticks: int,
        final_tier: str,
        dropped: bool,
        needs_xor_reconciliation: bool,
        check_seam_delta: bool = True,
    ) -> None:
        """Finalize `window_spec` at a monotone timestamp, record its seam, and advance cursor."""
        runner = self.runner
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        patch_id = patch_state.patch.patch_id
        window_id = window_spec.window_id
        reconciled_at_ticks = max(runner.engine.now, finished_at_ticks)

        if needs_xor_reconciliation:
            final_ready_ticks, violated = runner.commit_stage.commit_final(
                patch_id, window_id, flips, reconciled_at_ticks
            )
            previous_ready = patch_state.frame_ready_ticks_by_window.get(window_id, 0)
            patch_state.frame_ready_ticks_by_window[window_id] = max(
                previous_ready, final_ready_ticks
            )
            if violated:
                # Shifts QPU rounds past this window's committed span (`commit_end` boundary).
                runner.handle_barrier_violation(patch_state, window_spec.commit_end)

        nonblocking_state.final_right_seam_by_window[window_id] = final_seam
        patch_state.committed_windows.add(window_id)
        nonblocking_state.provisional_windows.discard(window_id)
        last_round, dependency_wait_ticks, round_keys, deadline_ticks = (
            nonblocking_state.timing_context_by_window[window_id]
        )
        holder_tier = nonblocking_state.offloaded_holder_tier_by_window.pop(
            window_id, runner.system.hierarchy.entry_tier
        )
        runner.finish_window_feedback(
            patch_state=patch_state,
            window_spec=window_spec,
            flips=flips,
            finish_ticks=reconciled_at_ticks,
            frame_ready_ticks=patch_state.frame_ready_ticks_by_window.get(
                window_id, reconciled_at_ticks
            ),
            total_link_ticks=link_latency_ticks,
            total_queue_ticks=queue_wait_ticks,
            total_decode_ticks=decode_service_ticks,
            dependency_wait_ticks=dependency_wait_ticks,
            round_keys=round_keys,
            last_round=last_round,
            deadline_ticks=deadline_ticks,
            final_tier=final_tier,
            dropped=dropped,
            release_retention=True,
            retention_holder_tier=holder_tier,
        )
        if check_seam_delta and (
            final_seam ^ nonblocking_state.provisional_right_seam_by_window[window_id]
        ):
            nonblocking_state.seam_mismatches += 1
            self._cancel_speculative_escalations_from(patch_state, window_id + 1)
        else:
            nonblocking_state.active_ripple_depth = 0
        nonblocking_state.finalized_window_cursor += 1
        nonblocking_state.entry_job_by_window.pop(window_id, None)
        # Unblock window + 1 if it waited behind a non-converged entry decode.
        runner.notify_dependency_ready(patch_state, window_id)
        runner.try_launch_ready_windows(patch_state)

    def _handle_escalation_done(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        escalation_job: DecodeJob,
        escalation_window_model: WindowErrorModel,
        escalation_record: TierExecutionRecord,
        *,
        speculative: bool,
        link_dropped: bool = False,
    ) -> None:
        assert self.edge is not None
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        edge = self.edge
        window_id = window_spec.window_id
        _release_link_credit(edge.link, escalation_record.finish_ticks)
        if nonblocking_state.escalation_job_id_by_window.get(window_id) == escalation_record.job_id:
            nonblocking_state.escalation_job_id_by_window.pop(window_id, None)
        if not link_dropped:
            self.emit_tier_done(
                edge.dst,
                escalation_job,
                escalation_record,
                flow_id=f"{patch_state.patch.patch_id}:{window_id}:{edge.src}->{edge.dst}",
                flow_name=f"{edge.src}->{edge.dst}",
                extra_payload={"contract": edge.contract.value},
            )
        link_latency_ticks = escalation_record.link_ticks
        if speculative:
            if window_id not in nonblocking_state.speculative_escalation_windows:
                return
            nonblocking_state.completed_escalation_by_window[window_id] = (
                escalation_record,
                escalation_window_model,
                link_latency_ticks,
            )
            if window_id > nonblocking_state.finalized_window_cursor:
                nonblocking_state.out_of_order_completions += 1
                return
            self._advance_reconciliation(patch_state)
            return

        nonblocking_state.is_head_reconciliation_inflight = False
        self._complete_head_escalation(
            patch_state, window_spec, escalation_record, escalation_window_model, link_latency_ticks
        )
        self._advance_reconciliation(patch_state)

    def _submit_escalation_after_link(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        escalation_job: DecodeJob,
        escalation_window_model: WindowErrorModel,
        *,
        sent_at_ticks: int,
        arrived_at_ticks: int,
        link_dropped: bool,
        speculative: bool,
        generation: int,
    ) -> None:
        assert self.edge is not None
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        edge = self.edge
        window_id = window_spec.window_id
        link_latency_ticks = max(0, arrived_at_ticks - sent_at_ticks)
        if speculative:
            if (
                window_id not in nonblocking_state.speculative_escalation_windows
                or nonblocking_state.escalation_generation_by_window.get(window_id) != generation
            ):
                _release_link_credit(edge.link, arrived_at_ticks)
                return
            nonblocking_state.windows_in_escalation_transit.discard(window_id)
        if link_dropped:
            dropped_record = TierExecutionRecord(
                tier_name=edge.dst,
                job_id=0,
                arrival_ticks=arrived_at_ticks,
                start_ticks=arrived_at_ticks,
                finish_ticks=arrived_at_ticks,
                queue_wait_ticks=0,
                service_ticks=0,
                link_ticks=link_latency_ticks,
                dropped=True,
                result=nonblocking_state.entry_record_by_window[window_id].result,
                escalated=False,
            )
            self._handle_escalation_done(
                patch_state,
                window_spec,
                escalation_job,
                escalation_window_model,
                dropped_record,
                speculative=speculative,
                link_dropped=True,
            )
            return

        escalation_pool = self.runner.system.hierarchy.pools[edge.dst]
        nonblocking_state.escalation_job_id_by_window[window_id] = escalation_pool.submit_async(
            self.runner.engine,
            escalation_job,
            arrival_ticks=arrived_at_ticks,
            link_ticks=link_latency_ticks,
            on_complete=lambda escalation_record: self._handle_escalation_done(
                patch_state,
                window_spec,
                escalation_job,
                escalation_window_model,
                escalation_record,
                speculative=speculative,
            ),
        )

    def _dispatch_escalation(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        input_seam: frozenset[int],
        *,
        speculative: bool,
    ) -> None:
        assert self.edge is not None
        runner = self.runner
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        edge = self.edge
        window_id = window_spec.window_id
        _, _, _, deadline_ticks = nonblocking_state.timing_context_by_window[window_id]
        sent_at_ticks = runner.engine.now
        patch = patch_state.patch
        escalation_start = window_spec.start_round
        escalation_end = window_spec.end_round
        escalation_commit_start = window_spec.commit_start
        escalation_commit_end = window_spec.commit_end
        if edge.scope is not None:
            entry_record = nonblocking_state.entry_record_by_window.get(window_id)
            entry_job = nonblocking_state.entry_job_by_window.get(window_id)
            escalation_slice = invoke_build_slice(
                edge.scope,
                start_round=window_spec.start_round,
                end_round=window_spec.end_round,
                commit_start=window_spec.commit_start,
                commit_end=window_spec.commit_end,
                total_rounds=patch.total_rounds,
                job=entry_job,
                result=entry_record.result if entry_record is not None else None,
            )
            if escalation_slice.detector_indices is not None:
                raise NotImplementedError(
                    "NonBlockingSlidingExecutor does not slice arbitrary spatial "
                    "EscalationSlice.detector_indices; use a custom WindowManager.make_executor."
                )
            escalation_start = max(0, escalation_slice.start_round)
            escalation_end = min(patch.total_rounds, escalation_slice.end_round)
            if window_spec.start_round == window_spec.commit_start > 0:
                escalation_start = max(escalation_start, window_spec.commit_start)
            escalation_commit_start = max(escalation_start, escalation_slice.commit_start)
            escalation_commit_end = min(escalation_end, escalation_slice.commit_end)

        def _launch_escalation_with_rounds(dispatch_at_ticks: int) -> None:
            if (
                escalation_start == window_spec.start_round
                and escalation_end == window_spec.end_round
                and escalation_commit_start == window_spec.commit_start
                and escalation_commit_end == window_spec.commit_end
            ):
                escalation_window_model = self._window_model_for(patch_state, window_spec)
            else:
                pin_past = escalation_start > 0 and escalation_start == escalation_commit_start
                escalation_window_model = runner.system._get_window_model(
                    patch,
                    escalation_start,
                    escalation_end,
                    escalation_commit_start,
                    escalation_commit_end,
                    pin_past_face=pin_past,
                )
            escalation_job = runner.build_escalation_job(
                patch_state,
                window_id,
                escalation_window_model,
                _detectors_with_seam(patch_state.raw_detectors, input_seam),
                start_round=escalation_start,
                end_round=escalation_end,
                arrival_ticks=dispatch_at_ticks,
                deadline_ticks=deadline_ticks,
            )

            generation = 0
            if speculative:
                generation = nonblocking_state.escalation_generation_by_window.get(window_id, 0) + 1
                nonblocking_state.escalation_generation_by_window[window_id] = generation
                nonblocking_state.speculative_escalations_launched += 1
                nonblocking_state.speculative_escalation_windows.add(window_id)
                nonblocking_state.escalation_input_seam_by_window[window_id] = input_seam
                if edge.link is not None:
                    nonblocking_state.windows_in_escalation_transit.add(window_id)
            else:
                nonblocking_state.is_head_reconciliation_inflight = True

            _send_via_edge_link(
                runner,
                edge,
                patch.patch_id,
                window_id,
                escalation_job,
                dispatch_at_ticks,
                lambda arrived_at_ticks, link_dropped: self._submit_escalation_after_link(
                    patch_state,
                    window_spec,
                    escalation_job,
                    escalation_window_model,
                    sent_at_ticks=dispatch_at_ticks,
                    arrived_at_ticks=arrived_at_ticks,
                    link_dropped=link_dropped,
                    speculative=speculative,
                    generation=generation,
                ),
            )

        if not runner.rounds_ready(patch_state, escalation_start, escalation_end):
            if not speculative:
                nonblocking_state.is_head_reconciliation_inflight = True
            patch_state.held_escalations.append(
                (
                    escalation_start,
                    escalation_end,
                    sent_at_ticks,
                    _launch_escalation_with_rounds,
                    window_id,
                )
            )
            return
        _launch_escalation_with_rounds(sent_at_ticks)

    def _complete_head_escalation(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        escalation_record: TierExecutionRecord,
        escalation_window_model: WindowErrorModel,
        link_latency_ticks: int,
    ) -> None:
        assert self.edge is not None
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_id = window_spec.window_id
        entry_record = nonblocking_state.entry_record_by_window[window_id]
        dropped = escalation_record.dropped
        if dropped:
            self.runner.metrics.window_drop_count += 1
        if dropped or escalation_record.result.timed_out or not escalation_record.result.converged:
            final_flips, final_seam, final_tier = (
                nonblocking_state.provisional_flips_by_window[window_id],
                nonblocking_state.provisional_right_seam_by_window[window_id],
                self.edge.src,
            )
        else:
            final_flips = escalation_record.result.logical_flips
            final_seam = _extract_right_seam(
                self.edge.dst,
                window_spec,
                patch_state.patch.total_rounds,
                escalation_window_model,
                escalation_record.result,
                dropped=False,
            )
            final_tier = self.edge.dst
            # Forward inverse-propensity exploration probe flag (`was_probed`) to adaptive policies.
            if self.edge.policy is not None and hasattr(self.edge.policy, "observe_outcome"):
                self.edge.policy.observe_outcome(
                    escalated=True,
                    probed=nonblocking_state.was_probed_by_window.get(window_id, False),
                    disagreed=final_flips != entry_record.result.logical_flips,
                )

        reconciled_at_ticks = max(self.runner.engine.now, escalation_record.finish_ticks)
        reorder_wait_ticks = max(0, reconciled_at_ticks - escalation_record.finish_ticks)
        replay_queue_ticks = nonblocking_state.replay_queue_ticks_by_window.pop(window_id, 0)
        replay_decode_ticks = nonblocking_state.replay_decode_ticks_by_window.pop(window_id, 0)
        self._finish_and_step(
            patch_state,
            window_spec,
            flips=final_flips,
            final_seam=final_seam,
            finished_at_ticks=reconciled_at_ticks,
            link_latency_ticks=entry_record.link_ticks + link_latency_ticks,
            queue_wait_ticks=(
                entry_record.queue_wait_ticks
                + replay_queue_ticks
                + escalation_record.queue_wait_ticks
                + reorder_wait_ticks
            ),
            decode_service_ticks=(
                entry_record.service_ticks + replay_decode_ticks + escalation_record.service_ticks
            ),
            final_tier=final_tier,
            dropped=dropped,
            needs_xor_reconciliation=True,
        )

    def _handle_seam_replay_done(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        replay_job: DecodeJob,
        replay_record: TierExecutionRecord,
        *,
        replay_tier: str,
        final_input_seam: frozenset[int],
    ) -> None:
        system = self.runner.system
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_id = window_spec.window_id
        self.emit_tier_done(
            replay_tier,
            replay_job,
            replay_record,
            flow_id=f"{patch_state.patch.patch_id}:{window_id}:ripple->{replay_tier}",
            flow_name=f"Ripple->{replay_tier}",
            extra_payload={"replay": True},
        )
        nonblocking_state.is_head_reconciliation_inflight = False
        if replay_record.dropped:
            self.runner.metrics.window_drop_count += 1
        will_escalate = False
        was_probed = False
        # Do not escalate again when replay already ran on the escalation destination tier.
        if self.edge is not None and not replay_record.dropped and replay_tier != self.edge.dst:
            will_escalate, was_probed = DecodeHierarchy.evaluate_edge_trigger(
                self.edge,
                replay_job,
                replay_record.result,
                replay_record.finish_ticks,
                dropped=False,
            )
            if not replay_record.result.converged or replay_record.result.timed_out:
                will_escalate = True
        if will_escalate and self.edge is not None:
            # Attribute the escalation out of `edge.src` (`entry_tier`), matching the DAG edge.
            system.hierarchy.pools[system.hierarchy.entry_tier].escalations_out += 1
            nonblocking_state.escalations += 1
            nonblocking_state.was_probed_by_window[window_id] = was_probed
            nonblocking_state.replay_queue_ticks_by_window[window_id] = (
                replay_record.queue_wait_ticks
            )
            nonblocking_state.replay_decode_ticks_by_window[window_id] = replay_record.service_ticks
            self._dispatch_escalation(patch_state, window_spec, final_input_seam, speculative=False)
            return

        replay_seam = _extract_right_seam(
            replay_tier,
            window_spec,
            patch_state.patch.total_rounds,
            window_model,
            replay_record.result,
            dropped=replay_record.dropped,
        )
        entry_record = nonblocking_state.entry_record_by_window[window_id]
        self._finish_and_step(
            patch_state,
            window_spec,
            flips=replay_record.result.logical_flips,
            final_seam=replay_seam,
            finished_at_ticks=replay_record.finish_ticks,
            link_latency_ticks=entry_record.link_ticks + replay_record.link_ticks,
            queue_wait_ticks=entry_record.queue_wait_ticks + replay_record.queue_wait_ticks,
            decode_service_ticks=entry_record.service_ticks + replay_record.service_ticks,
            final_tier=replay_tier,
            dropped=replay_record.dropped,
            needs_xor_reconciliation=True,
        )
        self._advance_reconciliation(patch_state)

    def _dispatch_entry_seam_replay(
        self, patch_state: PatchRunState, window_spec: WindowSpec, final_input_seam: frozenset[int]
    ) -> None:
        """Re-run `window_spec` on `replay_tier` using the finalized incoming seam."""
        runner = self.runner
        system = runner.system
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_manager = system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)
        replay_tier = window_manager.replay_tier or system.hierarchy.entry_tier
        replay_pool = system.hierarchy.pools[replay_tier]
        window_id = window_spec.window_id
        _, _, _, deadline_ticks = nonblocking_state.timing_context_by_window[window_id]
        window_model = self._window_model_for(patch_state, window_spec)
        replay_job = runner.build_decode_job(
            patch_state,
            window_spec,
            window_model,
            _detectors_with_seam(patch_state.raw_detectors, final_input_seam),
            arrival_ticks=runner.engine.now,
            deadline_ticks=deadline_ticks,
            speculation_depth=0,
        )
        nonblocking_state.is_head_reconciliation_inflight = True
        nonblocking_state.ripple_replays += 1
        replay_pool.submit_async(
            runner.engine,
            replay_job,
            arrival_ticks=runner.engine.now,
            on_complete=lambda replay_record: self._handle_seam_replay_done(
                patch_state,
                window_spec,
                window_model,
                replay_job,
                replay_record,
                replay_tier=replay_tier,
                final_input_seam=final_input_seam,
            ),
        )

    def _consume_buffered_escalation(
        self, patch_state: PatchRunState, window_spec: WindowSpec, final_input_seam: frozenset[int]
    ) -> BufferedEscalationStatus:
        """Apply or discard a completed out-of-order speculative escalation for `window_spec`.

        Returns:
        - `"none"`: no buffered speculative escalation exists for `window_spec`.
        - `"consumed"`: input seam matched; finalized `window_spec` and advanced the cursor.
        - `"discarded_stale"`: input seam changed; discarded stale result (cursor unchanged).

        """
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_id = window_spec.window_id
        if window_id not in nonblocking_state.completed_escalation_by_window:
            return "none"
        escalation_record, escalation_window_model, link_latency_ticks = (
            nonblocking_state.completed_escalation_by_window.pop(window_id)
        )
        nonblocking_state.speculative_escalation_windows.discard(window_id)
        speculated_input_seam = nonblocking_state.escalation_input_seam_by_window.pop(
            window_id, frozenset()
        )
        if speculated_input_seam != final_input_seam:
            if self.edge is not None:
                escalation_pool = self.runner.system.hierarchy.pools[self.edge.dst]
                escalation_pool.wasted_speculative_jobs += 1
                escalation_pool.wasted_speculative_busy_ticks += escalation_record.service_ticks
            nonblocking_state.speculative_escalations_cancelled += 1
            return "discarded_stale"
        nonblocking_state.speculative_escalation_hits += 1
        self._complete_head_escalation(
            patch_state, window_spec, escalation_record, escalation_window_model, link_latency_ticks
        )
        return "consumed"

    def _finalize_entry_without_escalation(
        self, patch_state: PatchRunState, window_spec: WindowSpec
    ) -> None:
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_id = window_spec.window_id
        entry_record = nonblocking_state.entry_record_by_window[window_id]
        reconciled_at_ticks = max(self.runner.engine.now, entry_record.finish_ticks)
        head_of_line_wait_ticks = max(0, reconciled_at_ticks - entry_record.finish_ticks)
        self._finish_and_step(
            patch_state,
            window_spec,
            flips=nonblocking_state.provisional_flips_by_window[window_id],
            final_seam=nonblocking_state.provisional_right_seam_by_window[window_id],
            finished_at_ticks=reconciled_at_ticks,
            link_latency_ticks=entry_record.link_ticks,
            queue_wait_ticks=entry_record.queue_wait_ticks + head_of_line_wait_ticks,
            decode_service_ticks=entry_record.service_ticks,
            final_tier=self.runner.system.hierarchy.entry_tier,
            dropped=nonblocking_state.was_dropped_by_window[window_id],
            needs_xor_reconciliation=(window_id in nonblocking_state.provisional_windows),
            check_seam_delta=False,
        )

    def _advance_reconciliation(self, patch_state: PatchRunState) -> None:
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        if nonblocking_state.is_head_reconciliation_inflight:
            return
        window_manager = self.runner.system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)

        while nonblocking_state.finalized_window_cursor < len(patch_state.plans):
            window_id = nonblocking_state.finalized_window_cursor
            if window_id not in nonblocking_state.entry_completed_windows:
                break
            window_spec = patch_state.plans_by_window_id[window_id]
            final_input_seam = (
                nonblocking_state.final_right_seam_by_window.get(window_id - 1, frozenset())
                if window_id > 0
                else frozenset()
            )
            used_input_seam = nonblocking_state.entry_input_seam_by_window.get(
                window_id, frozenset()
            )
            has_seam_mismatch = (
                bool(final_input_seam ^ used_input_seam) and window_manager.repair_mode != "none"
            )

            buffered_status = self._consume_buffered_escalation(
                patch_state, window_spec, final_input_seam
            )
            if buffered_status == "consumed":
                continue  # Cursor already advanced to `window_id + 1`.
            if buffered_status == "discarded_stale":
                continue  # Re-evaluate `window_id` for replay or fresh escalation below.

            if (
                window_id in nonblocking_state.escalation_job_id_by_window
                or window_id in nonblocking_state.windows_in_escalation_transit
            ):
                speculated_seam = nonblocking_state.escalation_input_seam_by_window.get(
                    window_id, frozenset()
                )
                if (
                    window_id in nonblocking_state.speculative_escalation_windows
                    and speculated_seam != final_input_seam
                ):
                    self._cancel_speculative_escalations_from(patch_state, window_id)
                    continue
                break

            # On a seam mismatch, both the prior entry output and its escalation decision used a
            # stale input seam; causal_ripple replays the entry tier on `final_input_seam` first.
            if has_seam_mismatch:
                nonblocking_state.active_ripple_depth += 1
                if nonblocking_state.active_ripple_depth > nonblocking_state.max_ripple_depth:
                    nonblocking_state.max_ripple_depth = nonblocking_state.active_ripple_depth
                if window_manager.repair_mode == "strong_ripple" and self.edge is not None:
                    nonblocking_state.ripple_replays += 1
                    self._dispatch_escalation(
                        patch_state, window_spec, final_input_seam, speculative=False
                    )
                else:
                    self._dispatch_entry_seam_replay(patch_state, window_spec, final_input_seam)
                break

            if nonblocking_state.was_escalated_by_window[window_id] and self.edge is not None:
                self._dispatch_escalation(
                    patch_state, window_spec, final_input_seam, speculative=False
                )
                break

            self._finalize_entry_without_escalation(patch_state, window_spec)

    def _maybe_launch_speculative_escalation(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        input_seam: frozenset[int],
        *,
        will_escalate: bool,
    ) -> None:
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_manager = self.runner.system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)
        if (
            will_escalate
            and window_spec.window_id > nonblocking_state.finalized_window_cursor
            and self.edge is not None
            and window_manager.parallel_escalation_max_utilization is not None
        ):
            escalation_pool = self.runner.system.hierarchy.pools[self.edge.dst]
            if (
                escalation_pool.instantaneous_utilization
                < window_manager.parallel_escalation_max_utilization
            ):
                self._dispatch_escalation(patch_state, window_spec, input_seam, speculative=True)

    def _commit_provisional_entry(
        self,
        patch_state: PatchRunState,
        window_id: int,
        entry_record: TierExecutionRecord,
        provisional_flips: tuple[int, ...],
        *,
        will_escalate: bool,
    ) -> None:
        """Write entry flips to PauliFrame (final if unescalated head, else provisional)."""
        runner = self.runner
        system = runner.system
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_manager = system.window_manager
        assert isinstance(window_manager, NonBlockingSlidingWindow)
        entry_tier = system.hierarchy.entry_tier

        has_input_mismatch = (
            window_id > 0
            and (window_id - 1) < nonblocking_state.finalized_window_cursor
            and nonblocking_state.entry_input_seam_by_window[window_id]
            != nonblocking_state.final_right_seam_by_window.get(window_id - 1, frozenset())
            and window_manager.repair_mode != "none"
        )
        is_provisional = (
            will_escalate
            or (window_id > nonblocking_state.finalized_window_cursor)
            or has_input_mismatch
        )
        if is_provisional:
            nonblocking_state.provisional_windows.add(window_id)
        # Passing `escalated=False` records an immediately final (non-provisional) commit in
        # `PauliFrame`; `needs_xor_reconciliation` skips `commit_final` for those head windows.
        provisional_ready_ticks = runner.commit_stage.commit_provisional(
            patch_state.patch.patch_id,
            window_id,
            provisional_flips,
            entry_record.finish_ticks,
            escalated=is_provisional,
        )
        previous_ready = patch_state.frame_ready_ticks_by_window.get(window_id, 0)
        patch_state.frame_ready_ticks_by_window[window_id] = max(
            previous_ready, provisional_ready_ticks
        )
        if will_escalate:
            system.hierarchy.pools[entry_tier].escalations_out += 1
            nonblocking_state.escalations += 1

        if window_manager.eager_primary_release and is_provisional and self.edge is not None:
            _, _, round_keys, _ = nonblocking_state.timing_context_by_window[window_id]
            offloaded_tier = self.offload_primary_pins_if_shadow(
                patch_state,
                window_id,
                round_keys,
                entry_record.finish_ticks,
                target_tier=self.edge.dst,
            )
            if offloaded_tier is not None:
                nonblocking_state.offloaded_holder_tier_by_window[window_id] = offloaded_tier

    def _record_entry_completion(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        entry_record: TierExecutionRecord,
        input_seam: frozenset[int],
        will_escalate: bool,
        was_probed: bool,
    ) -> None:
        """Record entry-tier provisional outcome, unblock next window if valid, and reconcile."""
        runner = self.runner
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        window_id = window_spec.window_id
        entry_tier = runner.system.hierarchy.entry_tier

        is_entry_seam_valid = (
            not entry_record.dropped
            and not entry_record.result.timed_out
            and entry_record.result.converged
        )
        provisional_right_seam = _extract_right_seam(
            entry_tier,
            window_spec,
            patch_state.patch.total_rounds,
            window_model,
            entry_record.result,
            dropped=entry_record.dropped,
        )
        provisional_flips = (
            entry_record.result.logical_flips
            if is_entry_seam_valid
            else tuple(0 for _ in entry_record.result.logical_flips)
        )

        nonblocking_state.provisional_right_seam_by_window[window_id] = provisional_right_seam
        nonblocking_state.provisional_flips_by_window[window_id] = provisional_flips
        nonblocking_state.was_escalated_by_window[window_id] = will_escalate
        nonblocking_state.was_probed_by_window[window_id] = was_probed
        nonblocking_state.was_dropped_by_window[window_id] = bool(entry_record.dropped)
        nonblocking_state.entry_record_by_window[window_id] = entry_record
        nonblocking_state.entry_completed_windows.add(window_id)
        nonblocking_state.speculative_window_cursor = max(
            nonblocking_state.speculative_window_cursor, window_id + 1
        )
        unreconciled_gap = (
            nonblocking_state.speculative_window_cursor - nonblocking_state.finalized_window_cursor
        )
        nonblocking_state.max_unreconciled_gap = max(
            nonblocking_state.max_unreconciled_gap, unreconciled_gap
        )

        self._commit_provisional_entry(
            patch_state,
            window_id,
            entry_record,
            provisional_flips,
            will_escalate=will_escalate,
        )

        # Unblock window + 1 immediately only when the entry decode produced a converged seam.
        if is_entry_seam_valid or self.edge is None:
            nonblocking_state.entry_speculatable_windows.add(window_id)
            runner.notify_dependency_ready(patch_state, window_id)
            runner.try_launch_ready_windows(patch_state)

        self._maybe_launch_speculative_escalation(
            patch_state, window_spec, input_seam, will_escalate=will_escalate
        )
        self._advance_reconciliation(patch_state)

    def _handle_entry_tier_done(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        job: DecodeJob,
        input_seam: frozenset[int],
        entry_record: TierExecutionRecord,
    ) -> None:
        """Emit entry telemetry, evaluate escalation trigger, and record provisional outcome."""
        runner = self.runner
        entry_tier = runner.system.hierarchy.entry_tier
        patch_id = patch_state.patch.patch_id
        window_id = window_spec.window_id
        # `escalated: False` tags this trace span as an entry-tier decode (not a downstream hop).
        self.emit_tier_done(
            entry_tier,
            job,
            entry_record,
            flow_id=f"{patch_id}:{window_id}:buf->{entry_tier}",
            flow_name=f"Buffer->{entry_tier}",
            extra_payload={"escalated": False},
        )
        will_escalate = False
        was_probed = False
        if entry_record.dropped:
            runner.metrics.window_drop_count += 1
        elif self.edge is not None:
            will_escalate, was_probed = DecodeHierarchy.evaluate_edge_trigger(
                self.edge, job, entry_record.result, entry_record.finish_ticks, dropped=False
            )
            if not entry_record.result.converged or entry_record.result.timed_out:
                will_escalate = True
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        nonblocking_state.entry_job_by_window[window_id] = job
        self._record_entry_completion(
            patch_state,
            window_spec,
            window_model,
            entry_record,
            input_seam,
            will_escalate,
            was_probed,
        )

    def launch_window(
        self, patch_state: PatchRunState, window_spec: WindowSpec, *, is_rollback: bool
    ) -> None:
        """Launch sequential entry-tier window immediately using provisional or finalized seam."""
        del is_rollback
        runner = self.runner
        system = runner.system
        nonblocking_state = patch_state.non_blocking
        assert nonblocking_state is not None
        patch_id = patch_state.patch.patch_id
        window_id = window_spec.window_id
        runner.metrics.window_count += 1

        timing_context = runner.prepare_window_timing(patch_state, window_spec, is_rollback=False)
        nonblocking_state.timing_context_by_window[window_id] = (
            timing_context.last_round,
            timing_context.dependency_wait_ticks,
            timing_context.round_keys,
            timing_context.deadline_ticks,
        )

        if window_id == 0:
            input_seam: frozenset[int] = frozenset()
        elif (window_id - 1) < nonblocking_state.finalized_window_cursor:
            input_seam = nonblocking_state.final_right_seam_by_window.get(
                window_id - 1, frozenset()
            )
        else:
            input_seam = nonblocking_state.provisional_right_seam_by_window.get(
                window_id - 1, frozenset()
            )
        nonblocking_state.entry_input_seam_by_window[window_id] = input_seam

        window_model = self._window_model_for(patch_state, window_spec)
        job = runner.build_decode_job(
            patch_state,
            window_spec,
            window_model,
            _detectors_with_seam(patch_state.raw_detectors, input_seam),
            arrival_ticks=timing_context.arrival_ticks,
            deadline_ticks=timing_context.deadline_ticks,
            speculation_depth=max(0, window_id - nonblocking_state.finalized_window_cursor),
        )
        runner.emit_window_flow_start(patch_id, window_id, timing_context.arrival_ticks)
        entry_pool = system.hierarchy.pools[system.hierarchy.entry_tier]
        entry_pool.submit_async(
            runner.engine,
            job,
            arrival_ticks=timing_context.arrival_ticks,
            on_complete=lambda entry_record: self._handle_entry_tier_done(
                patch_state, window_spec, window_model, job, input_seam, entry_record
            ),
        )
