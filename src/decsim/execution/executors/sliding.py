"""Sequential sliding-window and adaptive-window strategy executors."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from decsim.core.interfaces import DecodeJob
from decsim.execution.executors.base import (
    WindowExecutor,
    WindowTimingContext,
    _apply_result_seam,
    _require_physical_edges,
)
from decsim.execution.shot_state import PatchRunState
from decsim.hierarchy import HierarchyOutcome
from decsim.hierarchy.pool import TierExecutionRecord
from decsim.hierarchy.scopes import EscalationSlice
from decsim.hierarchy.windows import AdaptiveWindow, WindowSpec
from decsim.workloads.dem import WindowErrorModel
from decsim.workloads.workloads import PatchStream

__all__ = [
    "AdaptiveSlidingExecutor",
    "SlidingExecutor",
]


class SlidingExecutor(WindowExecutor):
    """Standard sequential sliding-window strategy with past-face seam propagation."""

    def _resolve_slice_bounds(
        self,
        patch: PatchStream,
        window_spec: WindowSpec,
        escalation_slice: EscalationSlice | None,
        *,
        count_redecode: bool = False,
    ) -> tuple[int, int, int, int]:
        del count_redecode
        if escalation_slice is not None:
            start_round, end_round = escalation_slice.start_round, escalation_slice.end_round
            commit_start, commit_end = escalation_slice.commit_start, escalation_slice.commit_end
            if window_spec.start_round == window_spec.commit_start > 0:
                start_round = max(start_round, commit_start)
        else:
            start_round, end_round = window_spec.start_round, window_spec.end_round
            commit_start, commit_end = window_spec.commit_start, window_spec.commit_end
        end_round = min(end_round, patch.total_rounds)
        return start_round, end_round, commit_start, min(commit_end, end_round)

    def _build_window_model_and_detectors(
        self, patch_state: PatchRunState, window_spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        if window_spec.window_model is not None:
            return window_spec.window_model, patch_state.residual_detectors
        pin_past = (
            window_spec.start_round > 0
            and window_spec.start_round == window_spec.commit_start
            and bool(window_spec.depends_on)
        )
        window_model = self.runner.system._get_window_model(
            patch_state.patch,
            window_spec.start_round,
            window_spec.end_round,
            window_spec.commit_start,
            window_spec.commit_end,
            pin_past_face=pin_past,
        )
        return window_model, patch_state.residual_detectors

    def _build_escalation_model_and_detectors(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
    ) -> tuple[WindowErrorModel, np.ndarray]:
        del window_spec
        pin_past = start_round > 0 and start_round == commit_start
        escalation_model = self.runner.system._get_window_model(
            patch_state.patch,
            start_round,
            end_round,
            commit_start,
            commit_end,
            pin_past_face=pin_past,
        )
        source_detectors = patch_state.residual_detectors if pin_past else patch_state.raw_detectors
        return escalation_model, source_detectors

    def _count_window_on_launch(self) -> bool:
        return True

    def _speculation_depth_for(self, window_spec: WindowSpec) -> int:
        del window_spec
        return 0

    def _current_generation(self, patch_state: PatchRunState, window_id: int) -> int | None:
        del patch_state, window_id
        return None

    def _is_stale_generation(
        self, patch_state: PatchRunState, window_id: int, generation: int | None
    ) -> bool:
        del patch_state, window_id, generation
        return False

    def _after_job_built(
        self, patch_state: PatchRunState, window_spec: WindowSpec, job: DecodeJob
    ) -> None:
        del patch_state, window_spec, job

    def _on_provisional_hook(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
    ) -> None:
        del patch_state, window_spec, entry_record

    def _record_pin_holder(self, patch_state: PatchRunState, window_id: int, holder: str) -> None:
        del patch_state, window_id, holder

    def _resolve_release_holder(
        self,
        patch_state: PatchRunState,
        window_id: int,
        offloaded_tier: str | None,
        *,
        is_rollback: bool,
    ) -> tuple[bool, str]:
        del patch_state, window_id
        return (not is_rollback, offloaded_tier or self.runner.system.hierarchy.entry_tier)

    def _on_final_seam_and_plan_hook(
        self, patch_state: PatchRunState, window_spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_window_model = outcome.final_job.window_model
        if (
            final_window_model is not None
            and window_spec.commit_end < patch_state.patch.total_rounds
        ):
            _require_physical_edges(
                outcome.final_tier,
                window_spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
                context=(
                    f"non-final window (commit_end={window_spec.commit_end} "
                    f"< total_rounds={patch_state.patch.total_rounds})"
                ),
            )
            _apply_result_seam(
                final_window_model,
                outcome.final_result,
                patch_state.residual_detectors,
                dropped=outcome.dropped,
            )
        patch_state.committed_windows.add(window_spec.window_id)
        self.runner.notify_dependency_ready(patch_state, window_spec.window_id)

    def _make_slice_builder(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        timing_context: WindowTimingContext,
    ) -> Callable[[EscalationSlice], DecodeJob]:
        runner = self.runner
        patch = patch_state.patch

        def _slice_builder(escalation_slice: EscalationSlice) -> DecodeJob:
            if escalation_slice.detector_indices is not None:
                raise NotImplementedError(
                    "Default 1D SlidingExecutor does not slice arbitrary spatial "
                    "EscalationSlice.detector_indices; supply a custom WindowManager.make_executor "
                    "or custom WindowErrorModel per WindowSpec for spatial sub-volumes."
                )
            start_round, end_round, commit_start, commit_end = self._resolve_slice_bounds(
                patch, window_spec, escalation_slice, count_redecode=True
            )
            if not runner.rounds_ready(patch_state, start_round, end_round):
                raise RuntimeError(
                    f"Causality violation on patch {patch.patch_id!r} window "
                    f"{window_spec.window_id}: requested rounds [{start_round}, {end_round}) "
                    "before all rounds landed from QPU."
                )
            escalation_model, source_detectors = self._build_escalation_model_and_detectors(
                patch_state, window_spec, start_round, end_round, commit_start, commit_end
            )
            return runner.build_escalation_job(
                patch_state,
                window_spec.window_id,
                escalation_model,
                source_detectors,
                start_round=start_round,
                end_round=end_round,
                arrival_ticks=max(timing_context.arrival_ticks, runner.engine.now),
                deadline_ticks=timing_context.deadline_ticks,
            )

        return _slice_builder

    def _handle_provisional_outcome(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
        will_escalate: bool,
        timing_context: WindowTimingContext,
        *,
        generation: int | None,
        is_rollback: bool,
    ) -> str | None:
        if self._is_stale_generation(patch_state, window_spec.window_id, generation):
            return None
        provisional_ready_ticks = self.runner.commit_stage.commit_provisional(
            patch_state.patch.patch_id,
            window_spec.window_id,
            entry_record.result.logical_flips,
            entry_record.finish_ticks,
            escalated=will_escalate,
        )
        previous_ready = patch_state.frame_ready_ticks_by_window.get(window_spec.window_id, 0)
        patch_state.frame_ready_ticks_by_window[window_spec.window_id] = max(
            previous_ready, provisional_ready_ticks
        )
        offloaded_tier: str | None = None
        if not is_rollback and will_escalate:
            offloaded_tier = self.offload_primary_pins_if_shadow(
                patch_state,
                window_spec.window_id,
                timing_context.round_keys,
                entry_record.finish_ticks,
            )
            if offloaded_tier is not None:
                self._record_pin_holder(patch_state, window_spec.window_id, offloaded_tier)
        self._on_provisional_hook(patch_state, window_spec, entry_record)
        return offloaded_tier

    def _finalize_window_outcome(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        outcome: HierarchyOutcome,
        timing_context: WindowTimingContext,
        *,
        generation: int | None,
        is_rollback: bool,
        offloaded_tier: str | None,
    ) -> None:
        runner = self.runner
        if self._is_stale_generation(patch_state, window_spec.window_id, generation):
            return
        if outcome.dropped:
            runner.metrics.window_drop_count += 1
        if outcome.escalated_tiers:
            final_ready_ticks, violated = runner.commit_stage.commit_final(
                patch_state.patch.patch_id,
                window_spec.window_id,
                outcome.final_result.logical_flips,
                outcome.finish_ticks,
            )
            previous_ready = patch_state.frame_ready_ticks_by_window.get(window_spec.window_id, 0)
            patch_state.frame_ready_ticks_by_window[window_spec.window_id] = max(
                previous_ready, final_ready_ticks
            )
            if violated:
                runner.handle_barrier_violation(patch_state, window_spec.commit_end)
        self._on_final_seam_and_plan_hook(patch_state, window_spec, outcome)
        runner.try_launch_ready_windows(patch_state)
        should_release, holder_tier = self._resolve_release_holder(
            patch_state, window_spec.window_id, offloaded_tier, is_rollback=is_rollback
        )
        runner.finish_window_feedback(
            patch_state=patch_state,
            window_spec=window_spec,
            flips=outcome.final_result.logical_flips,
            finish_ticks=outcome.finish_ticks,
            frame_ready_ticks=patch_state.frame_ready_ticks_by_window.get(
                window_spec.window_id, outcome.finish_ticks
            ),
            total_link_ticks=outcome.total_link_ticks,
            total_queue_ticks=outcome.total_queue_ticks,
            total_decode_ticks=outcome.total_decode_ticks,
            dependency_wait_ticks=timing_context.dependency_wait_ticks,
            round_keys=timing_context.round_keys,
            last_round=timing_context.last_round,
            deadline_ticks=timing_context.deadline_ticks,
            final_tier=outcome.final_tier,
            dropped=outcome.dropped,
            release_retention=should_release,
            retention_holder_tier=holder_tier,
            generation=generation,
        )

    def _await_escalation_slice(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        escalation_slice: EscalationSlice | None,
        escalated_ticks: int,
        resume_callback: Callable[[int], None],
    ) -> None:
        """Resume immediately if escalation slice rounds have arrived, else hold until ready."""
        start_round, end_round, _, _ = self._resolve_slice_bounds(
            patch_state.patch, window_spec, escalation_slice, count_redecode=False
        )
        if self.runner.rounds_ready(patch_state, start_round, end_round):
            ready_ticks = patch_state.round_ready_ticks_by_round.get(end_round - 1, 0)
            resume_callback(max(escalated_ticks, ready_ticks))
        else:
            patch_state.held_escalations.append(
                (start_round, end_round, escalated_ticks, resume_callback, window_spec.window_id)
            )

    def launch_window(
        self, patch_state: PatchRunState, window_spec: WindowSpec, *, is_rollback: bool
    ) -> None:
        """Build a sliding, parallel, or speculative window job and dispatch it to the hierarchy."""
        runner = self.runner
        system = runner.system
        patch = patch_state.patch
        if self._count_window_on_launch():
            runner.metrics.window_count += 1

        timing_context = runner.prepare_window_timing(
            patch_state, window_spec, is_rollback=is_rollback
        )
        if not is_rollback and timing_context.round_keys:
            self._record_pin_holder(patch_state, window_spec.window_id, system.hierarchy.entry_tier)
        generation = self._current_generation(patch_state, window_spec.window_id)
        window_model, source_detectors = self._build_window_model_and_detectors(
            patch_state, window_spec
        )
        job = runner.build_decode_job(
            patch_state,
            window_spec,
            window_model,
            source_detectors,
            arrival_ticks=timing_context.arrival_ticks,
            deadline_ticks=timing_context.deadline_ticks,
            speculation_depth=self._speculation_depth_for(window_spec),
        )
        self._after_job_built(patch_state, window_spec, job)
        offloaded_tier: str | None = None

        def _on_provisional(entry_record: TierExecutionRecord, will_escalate: bool) -> None:
            nonlocal offloaded_tier
            offloaded_tier = self._handle_provisional_outcome(
                patch_state,
                window_spec,
                entry_record,
                will_escalate,
                timing_context,
                generation=generation,
                is_rollback=is_rollback,
            )

        runner.emit_window_flow_start(
            patch.patch_id, window_spec.window_id, timing_context.arrival_ticks
        )
        system.hierarchy.submit_window_async(
            runner.engine,
            job,
            arrival_ticks=timing_context.arrival_ticks,
            shot_idx=runner.shot_index,
            slice_builder=self._make_slice_builder(patch_state, window_spec, timing_context),
            await_slice=lambda escalation_slice, escalated_ticks, resume_callback: (
                self._await_escalation_slice(
                    patch_state, window_spec, escalation_slice, escalated_ticks, resume_callback
                )
            ),
            window_bounds=(
                window_spec.start_round,
                window_spec.end_round,
                window_spec.commit_start,
                window_spec.commit_end,
                patch.total_rounds,
            ),
            observers=system.observers,
            on_provisional=_on_provisional,
            on_final=lambda outcome: self._finalize_window_outcome(
                patch_state,
                window_spec,
                outcome,
                timing_context,
                generation=generation,
                is_rollback=is_rollback,
                offloaded_tier=offloaded_tier,
            ),
        )


class AdaptiveSlidingExecutor(SlidingExecutor):
    """Dynamic confidence-driven window sizing extending `SlidingExecutor`."""

    def init_patch_plans(self, patch: PatchStream) -> list[WindowSpec]:
        """Plan initial adaptive window covering the opening commit and buffer span."""
        window_manager = self.runner.system.window_manager
        assert isinstance(window_manager, AdaptiveWindow)
        return [
            window_manager.next_window(
                window_id=0,
                commit_start=0,
                total_rounds=patch.total_rounds,
                patch_id=patch.patch_id,
            )
        ]

    def _on_provisional_hook(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        entry_record: TierExecutionRecord,
    ) -> None:
        del window_spec
        if entry_record.result.confidence is not None:
            window_manager = self.runner.system.window_manager
            assert isinstance(window_manager, AdaptiveWindow)
            window_manager.observe_confidence(
                entry_record.result.confidence.score, patch_id=patch_state.patch.patch_id
            )

    def _on_final_seam_and_plan_hook(
        self, patch_state: PatchRunState, window_spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        super()._on_final_seam_and_plan_hook(patch_state, window_spec, outcome)
        if not window_spec.is_final:
            window_manager = self.runner.system.window_manager
            assert isinstance(window_manager, AdaptiveWindow)
            next_window_spec = window_manager.next_window(
                window_id=window_spec.window_id + 1,
                commit_start=window_spec.commit_end,
                total_rounds=patch_state.patch.total_rounds,
                patch_id=patch_state.patch.patch_id,
            )
            patch_state.plans.append(next_window_spec)
            patch_state.plans_by_window_id[next_window_spec.window_id] = next_window_spec
