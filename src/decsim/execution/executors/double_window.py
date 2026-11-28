"""Forward-absorbing DoubleWindow strategy executor (Toshio et al. 2510.25222 Sec. III-C)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.core.interfaces import DecodeJob
from decsim.execution.executors.base import (
    WindowExecutor,
    WindowTimingContext,
    _apply_result_seam,
    _release_link_credit,
    _require_physical_edges,
    _send_via_edge_link,
)
from decsim.execution.shot_state import AbsorbingPatchState, HeldDoubleWindow, PatchRunState
from decsim.hierarchy import DecodeHierarchy, TierEdge
from decsim.hierarchy.pool import TierExecutionRecord
from decsim.hierarchy.scopes import DoubleWindow
from decsim.hierarchy.windows import WindowSpec
from decsim.workloads.dem import WindowErrorModel

if TYPE_CHECKING:
    from decsim.execution.shot_runner import ShotRunner

__all__ = ["AbsorbingDoubleWindowExecutor"]


class AbsorbingDoubleWindowExecutor(WindowExecutor):
    """Toshio et al. (2510.25222 Sec. III-C) forward-absorbing DoubleWindow strategy."""

    def __init__(self, runner: ShotRunner, absorbing_edge: TierEdge) -> None:
        super().__init__(runner)
        self.edge = absorbing_edge

    def init_patch_extras(self, patch_state: PatchRunState) -> None:
        """Attach absorbing double-window tracking state onto `patch_state`."""
        patch_state.absorbing = AbsorbingPatchState()

    def is_absorbed(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Return True if `window_id` has been absorbed into an escalated strong region."""
        return (
            patch_state.absorbing is not None
            and window_id in patch_state.absorbing.absorbed_windows
        )

    def on_patch_progress(self, patch_state: PatchRunState) -> None:
        """Release held escalations and held absorbing double windows."""
        super().on_patch_progress(patch_state)
        self._try_release_held_double_windows(patch_state)

    def _try_release_held_double_windows(self, patch_state: PatchRunState) -> None:
        absorbing_state = patch_state.absorbing
        if absorbing_state is None or not absorbing_state.held_double_windows:
            return
        runner = self.runner
        system = runner.system
        strong_pool = system.hierarchy.pools[self.edge.dst]

        for held_window in absorbing_state.held_double_windows:
            if held_window.is_launched:
                continue
            strong_start = held_window.strong_start_round
            strong_end = held_window.strong_end_round
            if not runner.rounds_ready(patch_state, strong_start, strong_end):
                continue
            if (
                held_window.restart_window_id is not None
                and held_window.restart_window_id not in absorbing_state.weak_committed_windows
            ):
                continue
            held_window.is_launched = True
            ready_ticks = (
                patch_state.round_ready_ticks_by_round.get(strong_end - 1, 0)
                if strong_end > strong_start
                else 0
            )
            release_ticks = max(runner.engine.now, held_window.escalated_ticks, ready_ticks)
            existing_held_keys = set(held_window.round_keys)
            absorbed_keys = [
                patch_state.buffer_key_by_round[round_index]
                for round_index in range(strong_start, strong_end)
                if round_index in patch_state.buffer_key_by_round
                and patch_state.buffer_key_by_round[round_index] not in existing_held_keys
            ]
            if absorbed_keys:
                holder_tier = held_window.retention_holder_tier or system.hierarchy.entry_tier
                runner.pin_retention(
                    patch_state,
                    held_window.owner_window_id,
                    absorbed_keys,
                    holder_tier=holder_tier,
                    now_ticks=release_ticks,
                )
                held_window.round_keys.extend(absorbed_keys)
            strong_window_model = system._get_window_model(
                patch_state.patch,
                strong_start,
                strong_end,
                strong_start,
                strong_end,
                pin_past_face=(strong_start > 0),
                pin_future_face=(held_window.restart_window_id is not None),
            )
            hold_wait_ticks = max(0, release_ticks - held_window.escalated_ticks)
            strong_job = runner.build_escalation_job(
                patch_state,
                held_window.owner_window_id,
                strong_window_model,
                patch_state.residual_detectors,
                start_round=strong_start,
                end_round=strong_end,
                arrival_ticks=release_ticks,
                deadline_ticks=held_window.deadline_ticks,
            )
            self._dispatch_strong_region(
                patch_state,
                held_window,
                strong_job,
                release_ticks,
                hold_wait_ticks,
                strong_pool,
            )

    def _commit_strong_window(
        self,
        *,
        patch_state: PatchRunState,
        held_window: HeldDoubleWindow,
        flips: tuple[int, ...],
        finish_ticks: int,
        link_ticks: int,
        queue_ticks: int,
        decode_ticks: int,
        final_tier: str,
        dropped: bool,
    ) -> None:
        runner = self.runner
        final_ready_ticks, violated = runner.commit_stage.commit_final(
            patch_state.patch.patch_id, held_window.owner_window_id, flips, finish_ticks
        )
        previous_ready = patch_state.frame_ready_ticks_by_window.get(held_window.owner_window_id, 0)
        patch_state.frame_ready_ticks_by_window[held_window.owner_window_id] = max(
            previous_ready, final_ready_ticks
        )
        if violated:
            runner.handle_barrier_violation(patch_state, held_window.strong_end_round)
        patch_state.committed_windows.add(held_window.owner_window_id)
        runner.notify_dependency_ready(patch_state, held_window.owner_window_id)
        holder_tier = held_window.retention_holder_tier or runner.system.hierarchy.entry_tier
        runner.finish_window_feedback(
            patch_state=patch_state,
            window_spec=held_window.window_spec,
            flips=flips,
            finish_ticks=finish_ticks,
            frame_ready_ticks=patch_state.frame_ready_ticks_by_window[held_window.owner_window_id],
            total_link_ticks=link_ticks,
            total_queue_ticks=queue_ticks + held_window.merged_entry_queue_ticks,
            total_decode_ticks=decode_ticks + held_window.merged_entry_decode_ticks,
            dependency_wait_ticks=held_window.dependency_wait_ticks,
            round_keys=held_window.round_keys,
            last_round=held_window.last_round,
            deadline_ticks=held_window.deadline_ticks,
            final_tier=final_tier,
            dropped=dropped,
            retention_holder_tier=holder_tier,
            barrier_span=(held_window.strong_start_round, held_window.strong_end_round),
        )

    def _commit_weak_window(
        self,
        *,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
        timing_context: WindowTimingContext,
        dropped: bool,
    ) -> None:
        runner = self.runner
        provisional_ready_ticks = runner.commit_stage.commit_provisional(
            patch_state.patch.patch_id,
            window_spec.window_id,
            entry_record.result.logical_flips,
            entry_record.finish_ticks,
            escalated=False,
        )
        previous_ready = patch_state.frame_ready_ticks_by_window.get(window_spec.window_id, 0)
        patch_state.frame_ready_ticks_by_window[window_spec.window_id] = max(
            previous_ready, provisional_ready_ticks
        )
        absorbing_state.weak_committed_windows.add(window_spec.window_id)
        patch_state.committed_windows.add(window_spec.window_id)
        runner.notify_dependency_ready(patch_state, window_spec.window_id)
        self._try_release_held_double_windows(patch_state)
        runner.try_launch_ready_windows(patch_state)
        runner.finish_window_feedback(
            patch_state=patch_state,
            window_spec=window_spec,
            flips=entry_record.result.logical_flips,
            finish_ticks=entry_record.finish_ticks,
            frame_ready_ticks=patch_state.frame_ready_ticks_by_window[window_spec.window_id],
            total_link_ticks=entry_record.link_ticks,
            total_queue_ticks=entry_record.queue_wait_ticks,
            total_decode_ticks=entry_record.service_ticks,
            dependency_wait_ticks=timing_context.dependency_wait_ticks,
            round_keys=timing_context.round_keys,
            last_round=timing_context.last_round,
            deadline_ticks=timing_context.deadline_ticks,
            final_tier=runner.system.hierarchy.entry_tier,
            dropped=dropped,
        )

    def _handle_strong_window_done(
        self,
        patch_state: PatchRunState,
        held_window: HeldDoubleWindow,
        strong_job: DecodeJob,
        strong_record: TierExecutionRecord,
        *,
        inter_tier_link_ticks: int,
        hold_wait_ticks: int,
    ) -> None:
        system = self.runner.system
        edge = self.edge
        _release_link_credit(edge.link, strong_record.finish_ticks)
        self.emit_tier_done(
            edge.dst,
            strong_job,
            strong_record,
            flow_id=f"{patch_state.patch.patch_id}:{held_window.owner_window_id}:{edge.src}->{edge.dst}",
            flow_name=f"{edge.src}->{edge.dst}",
            extra_payload={"contract": edge.contract.value},
        )
        if strong_record.dropped:
            self.runner.metrics.window_drop_count += 1
        if (
            strong_record.dropped
            or strong_record.result.timed_out
            or not strong_record.result.converged
        ):
            fallback_result = system.hierarchy.pools[edge.src].decoder.decode(strong_job)
            final_flips = fallback_result.logical_flips
            final_tier_name = edge.src
        else:
            final_flips = strong_record.result.logical_flips
            final_tier_name = edge.dst
            if edge.policy is not None and hasattr(edge.policy, "observe_outcome"):
                edge.policy.observe_outcome(
                    escalated=True,
                    probed=held_window.was_probed,
                    disagreed=final_flips != held_window.entry_record.result.logical_flips,
                )
        self._commit_strong_window(
            patch_state=patch_state,
            held_window=held_window,
            flips=final_flips,
            finish_ticks=strong_record.finish_ticks,
            link_ticks=inter_tier_link_ticks,
            queue_ticks=(
                held_window.entry_record.queue_wait_ticks
                + strong_record.queue_wait_ticks
                + hold_wait_ticks
            ),
            decode_ticks=held_window.entry_record.service_ticks + strong_record.service_ticks,
            final_tier=final_tier_name,
            dropped=strong_record.dropped,
        )

    def _dispatch_strong_region(
        self,
        patch_state: PatchRunState,
        held_window: HeldDoubleWindow,
        strong_job: DecodeJob,
        release_ticks: int,
        hold_wait_ticks: int,
        strong_pool: Any,
    ) -> None:
        runner = self.runner
        system = runner.system
        edge = self.edge

        def _submit_after_link(strong_arrival_ticks: int, link_dropped: bool) -> None:
            inter_tier_link_ticks = max(0, strong_arrival_ticks - release_ticks)
            if link_dropped:
                _release_link_credit(edge.link, strong_arrival_ticks)
                runner.metrics.window_drop_count += 1
                fallback_result = system.hierarchy.pools[edge.src].decoder.decode(strong_job)
                self._commit_strong_window(
                    patch_state=patch_state,
                    held_window=held_window,
                    flips=fallback_result.logical_flips,
                    finish_ticks=strong_arrival_ticks,
                    link_ticks=inter_tier_link_ticks,
                    queue_ticks=held_window.entry_record.queue_wait_ticks + hold_wait_ticks,
                    decode_ticks=held_window.entry_record.service_ticks,
                    final_tier=edge.src,
                    dropped=True,
                )
                return

            strong_pool.submit_async(
                runner.engine,
                strong_job,
                arrival_ticks=strong_arrival_ticks,
                link_ticks=inter_tier_link_ticks,
                on_complete=lambda strong_record: self._handle_strong_window_done(
                    patch_state,
                    held_window,
                    strong_job,
                    strong_record,
                    inter_tier_link_ticks=inter_tier_link_ticks,
                    hold_wait_ticks=hold_wait_ticks,
                ),
            )

        _send_via_edge_link(
            runner,
            edge,
            patch_state.patch.patch_id,
            held_window.owner_window_id,
            strong_job,
            release_ticks,
            _submit_after_link,
        )

    def _absorb_and_reslice_restart(
        self,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        *,
        after_window_id: int,
        strong_start_round: int,
        strong_end_round: int,
        buffer_rounds: int,
        reread_regions: int,
    ) -> tuple[int, WindowSpec | None]:
        """Absorb later windows overlapping the strong region and re-slice the restart window."""
        later_windows = [
            planned_window
            for planned_window in patch_state.plans
            if planned_window.window_id > after_window_id
        ]
        for planned_window in later_windows:
            if planned_window.commit_start < strong_end_round:
                absorbing_state.absorbed_windows.add(planned_window.window_id)
                strong_end_round = max(strong_end_round, planned_window.commit_end)
        restart_window: WindowSpec | None = None
        if strong_end_round < patch_state.patch.total_rounds:
            for planned_window in later_windows:
                if (
                    planned_window.window_id not in absorbing_state.absorbed_windows
                    and planned_window.commit_start == strong_end_round
                ):
                    restart_window = planned_window
                    break
        if restart_window is not None:
            reread_rounds = reread_regions * buffer_rounds
            resliced_restart = WindowSpec(
                window_id=restart_window.window_id,
                start_round=max(strong_start_round, strong_end_round - reread_rounds),
                end_round=restart_window.end_round,
                commit_start=restart_window.commit_start,
                commit_end=restart_window.commit_end,
                kind="restart",
                depends_on=(),
                is_final=restart_window.is_final,
            )
            patch_state.plans = [
                resliced_restart
                if planned_window.window_id == restart_window.window_id
                else planned_window
                for planned_window in patch_state.plans
            ]
            patch_state.plans_by_window_id[restart_window.window_id] = resliced_restart
            absorbing_state.restart_own_past_seam_windows.add(restart_window.window_id)
            self.runner.enqueue_candidate(patch_state, restart_window.window_id)
            return strong_end_round, resliced_restart
        return strong_end_round, None

    def _try_merge_into_held(
        self,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
        timing_context: WindowTimingContext,
        commit_rounds: int,
        buffer_rounds: int,
        reread_regions: int,
    ) -> bool:
        """Merge an escalated restart window into its preceding unlaunched held double window."""
        previous_held = next(
            (
                held_window
                for held_window in absorbing_state.held_double_windows
                if not held_window.is_launched
                and held_window.restart_window_id == window_spec.window_id
            ),
            None,
        )
        if previous_held is None:
            return False
        runner = self.runner
        entry_tier = runner.system.hierarchy.entry_tier
        absorbing_state.absorbed_windows.add(window_spec.window_id)
        runner.metrics.window_count = max(0, runner.metrics.window_count - 1)
        extended_end = min(
            patch_state.patch.total_rounds,
            window_spec.commit_start + commit_rounds + buffer_rounds,
        )
        previous_held.strong_end_round, next_restart = self._absorb_and_reslice_restart(
            patch_state,
            absorbing_state,
            after_window_id=window_spec.window_id,
            strong_start_round=previous_held.strong_start_round,
            strong_end_round=max(previous_held.strong_end_round, extended_end),
            buffer_rounds=buffer_rounds,
            reread_regions=reread_regions,
        )
        previous_held.restart_window_id = (
            next_restart.window_id if next_restart is not None else None
        )
        previous_held.escalated_ticks = max(
            previous_held.escalated_ticks, entry_record.finish_ticks
        )
        previous_held.last_round = max(previous_held.last_round, timing_context.last_round)
        if timing_context.deadline_ticks is not None:
            previous_held.deadline_ticks = (
                max(previous_held.deadline_ticks, timing_context.deadline_ticks)
                if previous_held.deadline_ticks is not None
                else timing_context.deadline_ticks
            )
        previous_held.merged_entry_queue_ticks += entry_record.queue_wait_ticks
        previous_held.merged_entry_decode_ticks += entry_record.service_ticks
        existing_keys = set(previous_held.round_keys)
        new_keys = [
            round_key for round_key in timing_context.round_keys if round_key not in existing_keys
        ]
        if new_keys:
            holder_tier = previous_held.retention_holder_tier or entry_tier
            runner.pin_retention(
                patch_state,
                previous_held.owner_window_id,
                new_keys,
                holder_tier=holder_tier,
                now_ticks=entry_record.finish_ticks,
            )
            previous_held.round_keys.extend(new_keys)
        runner.release_retention(
            patch_state,
            window_spec.window_id,
            timing_context.round_keys,
            holder_tier=entry_tier,
            now_ticks=entry_record.finish_ticks,
        )
        self._try_release_held_double_windows(patch_state)
        runner.try_launch_ready_windows(patch_state)
        return True

    def _commit_restart_past_seam(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        entry_record: TierExecutionRecord,
    ) -> None:
        """Commit only past-seam faults of a split restart escalation so prior hole stays pinned."""
        assert entry_record.result.physical_edges is not None
        assert window_model.past_seam_fault_mask is not None
        past_selected = (
            np.asarray(entry_record.result.physical_edges, dtype=np.uint8)
            & window_model.past_seam_fault_mask
        ).astype(np.uint8)
        if past_selected.any():
            local_flips = (window_model.check_matrix @ past_selected) % 2
            for local_detector in np.flatnonzero(local_flips):
                global_detector_id = int(window_model.global_detector_ids[int(local_detector)])
                patch_state.residual_detectors[global_detector_id] ^= 1
        past_flips = tuple(
            int(bit) for bit in ((window_model.owned_observable_matrix @ past_selected) % 2)
        )
        self.runner.shot_frame.commit(
            patch_state.patch.patch_id,
            (window_spec.window_id, "past_seam"),
            past_flips,
            entry_record.finish_ticks,
            provisional=False,
        )

    def _hold_new_double_window(
        self,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
        timing_context: WindowTimingContext,
        *,
        was_probed: bool,
        commit_rounds: int,
        buffer_rounds: int,
        reread_regions: int,
    ) -> None:
        runner = self.runner
        entry_tier = runner.system.hierarchy.entry_tier
        strong_start_round = window_spec.commit_start
        strong_end_round, restart_window = self._absorb_and_reslice_restart(
            patch_state,
            absorbing_state,
            after_window_id=window_spec.window_id,
            strong_start_round=strong_start_round,
            strong_end_round=min(
                patch_state.patch.total_rounds,
                strong_start_round + commit_rounds + 2 * buffer_rounds,
            ),
            buffer_rounds=buffer_rounds,
            reread_regions=reread_regions,
        )
        zeros = tuple(0 for _ in entry_record.result.logical_flips)
        provisional_ready_ticks = runner.commit_stage.commit_provisional(
            patch_state.patch.patch_id,
            window_spec.window_id,
            zeros,
            entry_record.finish_ticks,
            escalated=True,
        )
        previous_ready = patch_state.frame_ready_ticks_by_window.get(window_spec.window_id, 0)
        patch_state.frame_ready_ticks_by_window[window_spec.window_id] = max(
            previous_ready, provisional_ready_ticks
        )
        offloaded_tier = self.offload_primary_pins_if_shadow(
            patch_state,
            window_spec.window_id,
            timing_context.round_keys,
            entry_record.finish_ticks,
            target_tier=self.edge.dst,
        )
        holder_tier = offloaded_tier or (
            self.edge.dst if runner.system.retention.mode == "shadow_stream" else entry_tier
        )
        absorbing_state.held_double_windows.append(
            HeldDoubleWindow(
                owner_window_id=window_spec.window_id,
                window_spec=window_spec,
                strong_start_round=strong_start_round,
                strong_end_round=strong_end_round,
                restart_window_id=restart_window.window_id if restart_window is not None else None,
                escalated_ticks=entry_record.finish_ticks,
                entry_record=entry_record,
                deadline_ticks=timing_context.deadline_ticks,
                dependency_wait_ticks=timing_context.dependency_wait_ticks,
                round_keys=timing_context.round_keys,
                last_round=timing_context.last_round,
                was_probed=was_probed,
                retention_holder_tier=holder_tier,
            )
        )
        self._try_release_held_double_windows(patch_state)
        runner.try_launch_ready_windows(patch_state)

    def _handle_entry_escalation(
        self,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        entry_record: TierExecutionRecord,
        timing_context: WindowTimingContext,
        *,
        is_restart_window: bool,
        was_probed: bool,
    ) -> None:
        edge = self.edge
        assert isinstance(edge.scope, DoubleWindow)
        commit_rounds = max(1, window_spec.commit_end - window_spec.commit_start)
        buffer_rounds = edge.scope.buffer_rounds
        self.runner.system.hierarchy.pools[
            self.runner.system.hierarchy.entry_tier
        ].escalations_out += 1
        can_split_restart = (
            is_restart_window
            and not edge.scope.merge_consecutive_holes
            and entry_record.result.converged
            and entry_record.result.physical_edges is not None
            and window_model.past_seam_fault_mask is not None
        )
        if is_restart_window and not can_split_restart:
            if self._try_merge_into_held(
                patch_state,
                absorbing_state,
                window_spec,
                entry_record,
                timing_context,
                commit_rounds,
                buffer_rounds,
                edge.scope.restart_reread_buffer_regions,
            ):
                return
        if can_split_restart:
            self._commit_restart_past_seam(patch_state, window_spec, window_model, entry_record)
        absorbing_state.weak_committed_windows.add(window_spec.window_id)
        self._hold_new_double_window(
            patch_state,
            absorbing_state,
            window_spec,
            entry_record,
            timing_context,
            was_probed=was_probed,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
            reread_regions=edge.scope.restart_reread_buffer_regions,
        )

    def _handle_entry_done(
        self,
        patch_state: PatchRunState,
        absorbing_state: AbsorbingPatchState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        job: DecodeJob,
        entry_record: TierExecutionRecord,
        timing_context: WindowTimingContext,
        *,
        is_restart_window: bool,
    ) -> None:
        entry_tier = self.runner.system.hierarchy.entry_tier
        self.emit_tier_done(
            entry_tier,
            job,
            entry_record,
            flow_id=f"{patch_state.patch.patch_id}:{window_spec.window_id}:buf->{entry_tier}",
            flow_name=f"Buffer->{entry_tier}",
            extra_payload={"escalated": False},
        )
        if entry_record.dropped:
            self.runner.metrics.window_drop_count += 1
            self._commit_weak_window(
                patch_state=patch_state,
                absorbing_state=absorbing_state,
                window_spec=window_spec,
                entry_record=entry_record,
                timing_context=timing_context,
                dropped=True,
            )
            return

        will_escalate, was_probed = DecodeHierarchy.evaluate_edge_trigger(
            self.edge, job, entry_record.result, entry_record.finish_ticks, dropped=False
        )
        if not will_escalate:
            if is_restart_window or window_spec.commit_end < patch_state.patch.total_rounds:
                _require_physical_edges(entry_tier, window_spec.window_id, entry_record.result)
                _apply_result_seam(
                    window_model, entry_record.result, patch_state.residual_detectors, dropped=False
                )
            self._commit_weak_window(
                patch_state=patch_state,
                absorbing_state=absorbing_state,
                window_spec=window_spec,
                entry_record=entry_record,
                timing_context=timing_context,
                dropped=False,
            )
            return

        self._handle_entry_escalation(
            patch_state,
            absorbing_state,
            window_spec,
            window_model,
            entry_record,
            timing_context,
            is_restart_window=is_restart_window,
            was_probed=was_probed,
        )

    def launch_window(
        self, patch_state: PatchRunState, window_spec: WindowSpec, *, is_rollback: bool
    ) -> None:
        """Run an entry-tier window and escalate into an absorbing strong double window."""
        del is_rollback
        runner = self.runner
        system = runner.system
        absorbing_state = patch_state.absorbing
        assert absorbing_state is not None
        runner.metrics.window_count += 1

        timing_context = runner.prepare_window_timing(patch_state, window_spec, is_rollback=False)
        is_restart_window = window_spec.window_id in absorbing_state.restart_own_past_seam_windows
        pin_past = (
            not is_restart_window
            and window_spec.start_round > 0
            and window_spec.start_round == window_spec.commit_start
            and bool(window_spec.depends_on)
        )
        window_model = system._get_window_model(
            patch_state.patch,
            window_spec.start_round,
            window_spec.end_round,
            window_spec.commit_start,
            window_spec.commit_end,
            pin_past_face=pin_past,
            own_past_seam=is_restart_window,
        )
        job = runner.build_decode_job(
            patch_state,
            window_spec,
            window_model,
            patch_state.residual_detectors,
            arrival_ticks=timing_context.arrival_ticks,
            deadline_ticks=timing_context.deadline_ticks,
            speculation_depth=0,
        )
        runner.emit_window_flow_start(
            patch_state.patch.patch_id, window_spec.window_id, timing_context.arrival_ticks
        )
        entry_pool = system.hierarchy.pools[system.hierarchy.entry_tier]
        entry_pool.submit_async(
            runner.engine,
            job,
            arrival_ticks=timing_context.arrival_ticks,
            on_complete=lambda entry_record: self._handle_entry_done(
                patch_state,
                absorbing_state,
                window_spec,
                window_model,
                job,
                entry_record,
                timing_context,
                is_restart_window=is_restart_window,
            ),
        )
