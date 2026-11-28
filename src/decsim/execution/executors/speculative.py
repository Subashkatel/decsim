"""Speculative lookahead windowing strategy executor with causal-cone verification and rollback."""

from __future__ import annotations

import numpy as np

from decsim.core.interfaces import DecodeJob
from decsim.execution.executors.base import _require_physical_edges
from decsim.execution.executors.sliding import SlidingExecutor
from decsim.execution.shot_state import PatchRunState, SpeculativePatchState
from decsim.hierarchy import HierarchyOutcome
from decsim.hierarchy.windows import SpeculativeVerifier, SpeculativeWindow, WindowSpec
from decsim.observe.metrics import LatencyBreakdown
from decsim.workloads.dem import WindowErrorModel

__all__ = ["SpeculativeExecutor"]


class SpeculativeExecutor(SlidingExecutor):
    """Speculative lookahead windowing with causal-cone verification and rollback."""

    def init_patch_extras(self, patch_state: PatchRunState) -> None:
        """Attach speculative verifier and rollback state onto `patch_state`."""
        patch_state.speculative = SpeculativePatchState(verifier=SpeculativeVerifier())

    def can_launch_more(self, patch_state: PatchRunState) -> bool:
        """Return False during rollback cooldown or at `max_speculation_depth`."""
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        if self.runner.engine.now < speculative_state.cooldown_until_ticks:
            return False
        window_manager = self.runner.system.window_manager
        assert isinstance(window_manager, SpeculativeWindow)
        max_depth = int(window_manager.max_speculation_depth)
        if max_depth > 0:
            in_flight_count = len(patch_state.launched_windows - patch_state.committed_windows)
            if in_flight_count >= max_depth:
                return False
        return True

    def is_rollback_launch(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Return True if `window_id` has been squashed and is being re-launched."""
        speculative_state = patch_state.speculative
        return (
            speculative_state is not None
            and speculative_state.generation_by_window.get(window_id, 0) > 0
        )

    def is_stale_feedback(
        self, patch_state: PatchRunState, window_id: int, generation: int | None
    ) -> bool:
        """Return True if `generation` no longer matches the active generation of `window_id`."""
        speculative_state = patch_state.speculative
        return (
            speculative_state is not None
            and generation is not None
            and generation != speculative_state.generation_by_window.get(window_id, 0)
        )

    def record_window_metrics(
        self,
        patch_state: PatchRunState,
        window_id: int,
        breakdown: LatencyBreakdown,
        is_deadline_miss: bool,
    ) -> None:
        """Overwrite latest generation's metrics for `window_id` until shot finalization."""
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        speculative_state.metrics_by_window[window_id] = (
            breakdown,
            breakdown.total_us,
            is_deadline_miss,
        )

    def finalize_patch(self, patch_state: PatchRunState) -> None:
        """Flush final surviving speculative window metrics into shot aggregates."""
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        for window_id in sorted(speculative_state.metrics_by_window):
            window_breakdown, window_latency_us, is_window_deadline_miss = (
                speculative_state.metrics_by_window[window_id]
            )
            self.runner.metrics.window_count += 1
            self.runner.breakdowns.append(window_breakdown)
            self.runner.latencies_us.append(window_latency_us)
            if is_window_deadline_miss:
                self.runner.metrics.deadline_miss_count += 1

    def _count_window_on_launch(self) -> bool:
        return False

    def _record_pin_holder(self, patch_state: PatchRunState, window_id: int, holder: str) -> None:
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        speculative_state.pin_holder_tier_by_window[window_id] = holder

    def _resolve_release_holder(
        self,
        patch_state: PatchRunState,
        window_id: int,
        offloaded_tier: str | None,
        *,
        is_rollback: bool,
    ) -> tuple[bool, str]:
        del is_rollback
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        holder = speculative_state.pin_holder_tier_by_window.get(window_id)
        if holder is None:
            return False, offloaded_tier or self.runner.system.hierarchy.entry_tier
        return True, offloaded_tier or holder

    def consume_pin_holder(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Pop the recorded pin holder only after feedback passes `is_stale_feedback`."""
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        return speculative_state.pin_holder_tier_by_window.pop(window_id, None) is not None

    def _speculation_depth_for(self, window_spec: WindowSpec) -> int:
        return window_spec.window_id

    def _current_generation(self, patch_state: PatchRunState, window_id: int) -> int | None:
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        return speculative_state.generation_by_window.get(window_id, 0)

    def _is_stale_generation(
        self, patch_state: PatchRunState, window_id: int, generation: int | None
    ) -> bool:
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        return generation != speculative_state.generation_by_window.get(window_id, 0)

    @staticmethod
    def _causal_detectors(patch_state: PatchRunState, up_to_window_id: int) -> np.ndarray:
        """Return `raw_detectors` XORed strictly with seams from windows `< up_to_window_id`."""
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        detectors = patch_state.raw_detectors.copy()
        for prior_window_id in sorted(speculative_state.applied_seam_by_window):
            if prior_window_id < up_to_window_id:
                seam_window_model, seam_payload = speculative_state.applied_seam_by_window[
                    prior_window_id
                ]
                if isinstance(seam_payload, dict):
                    seam_window_model.apply_seam_flips(seam_payload, detectors)
                else:
                    seam_window_model.apply_commit_seam(seam_payload, detectors)
        return detectors

    def _build_window_model_and_detectors(
        self, patch_state: PatchRunState, window_spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        pin_past = (
            window_spec.start_round > 0 and window_spec.start_round == window_spec.commit_start
        )
        window_model = self.runner.system._get_window_model(
            patch_state.patch,
            window_spec.start_round,
            window_spec.end_round,
            window_spec.commit_start,
            window_spec.commit_end,
            pin_past_face=pin_past,
        )
        return window_model, self._causal_detectors(patch_state, window_spec.window_id)

    def _build_escalation_model_and_detectors(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
    ) -> tuple[WindowErrorModel, np.ndarray]:
        pin_past = start_round > 0 and start_round == commit_start
        escalation_model = self.runner.system._get_window_model(
            patch_state.patch,
            start_round,
            end_round,
            commit_start,
            commit_end,
            pin_past_face=pin_past,
        )
        source_detectors = (
            self._causal_detectors(patch_state, window_spec.window_id)
            if pin_past
            else patch_state.raw_detectors
        )
        return escalation_model, source_detectors

    def _after_job_built(
        self, patch_state: PatchRunState, window_spec: WindowSpec, job: DecodeJob
    ) -> None:
        speculative_state = patch_state.speculative
        assert speculative_state is not None
        speculated_syndrome = tuple(int(bit) & 1 for bit in job.syndrome)
        speculative_state.verifier.register(
            window_spec.window_id,
            patch_state.patch.patch_id,
            predicted_boundary=speculated_syndrome,
            speculation_depth=window_spec.window_id,
            entangled_patches=patch_state.patch.entangled_with,
            unconfirmed_input=(
                window_spec.window_id > 0
                and (window_spec.window_id - 1) not in patch_state.committed_windows
            ),
        )

    def _squash_from(
        self,
        patch_state: PatchRunState,
        speculative_state: SpeculativePatchState,
        later_launched_windows: list[int],
        mismatch_window_id: int,
    ) -> None:
        runner = self.runner
        patch_id = patch_state.patch.patch_id
        rollback_penalty_ticks = int(getattr(runner.shot_frame, "rollback_penalty_ticks", 0))
        if rollback_penalty_ticks > 0:
            runner.metrics.stall_ticks += rollback_penalty_ticks
            runner.metrics.patch_stall_ticks_by_patch[patch_id] = (
                runner.metrics.patch_stall_ticks_by_patch.get(patch_id, 0) + rollback_penalty_ticks
            )
            speculative_state.rollback_ticks += rollback_penalty_ticks
        squashed_windows = {
            window_id for window_id in later_launched_windows if window_id >= mismatch_window_id
        }
        if patch_state.held_escalations:
            patch_state.held_escalations = [
                held_entry
                for held_entry in patch_state.held_escalations
                if held_entry[4] not in squashed_windows
            ]
        for squashed_window_id in sorted(squashed_windows):
            speculative_state.applied_seam_by_window.pop(squashed_window_id, None)
            runner.commit_stage.reset_window(patch_id, squashed_window_id)
            speculative_state.generation_by_window[squashed_window_id] = (
                speculative_state.generation_by_window.get(squashed_window_id, 0) + 1
            )
            patch_state.launched_windows.discard(squashed_window_id)
            patch_state.committed_windows.discard(squashed_window_id)
            patch_state.window_landed_ticks_by_window.pop(squashed_window_id, None)
            patch_state.frame_ready_ticks_by_window.pop(squashed_window_id, None)
            speculative_state.metrics_by_window.pop(squashed_window_id, None)
            runner.enqueue_candidate(patch_state, squashed_window_id)
        if rollback_penalty_ticks > 0:
            resume_ticks = runner.engine.now + rollback_penalty_ticks
            speculative_state.cooldown_until_ticks = max(
                speculative_state.cooldown_until_ticks, resume_ticks
            )

            def _resume_after_rollback(target_state: PatchRunState = patch_state) -> None:
                runner.try_launch_ready_windows(target_state)

            runner.engine.schedule_at(
                resume_ticks,
                _resume_after_rollback,
                label=f"spec_rb:{patch_id}:from_w{mismatch_window_id}",
            )

    def _on_final_seam_and_plan_hook(
        self, patch_state: PatchRunState, window_spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        runner = self.runner
        system = runner.system
        patch = patch_state.patch
        speculative_state = patch_state.speculative
        assert speculative_state is not None

        final_window_model = outcome.final_job.window_model
        if final_window_model is not None and window_spec.commit_end < patch.total_rounds:
            _require_physical_edges(
                outcome.final_tier,
                window_spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
            )
            if (
                not outcome.dropped
                and not outcome.final_result.timed_out
                and outcome.final_result.converged
            ):
                if outcome.final_result.seam_flips is not None:
                    speculative_state.applied_seam_by_window[window_spec.window_id] = (
                        final_window_model,
                        outcome.final_result.seam_flips,
                    )
                elif outcome.final_result.physical_edges is not None:
                    speculative_state.applied_seam_by_window[window_spec.window_id] = (
                        final_window_model,
                        outcome.final_result.physical_edges.copy(),
                    )
                else:
                    speculative_state.applied_seam_by_window.pop(window_spec.window_id, None)
            else:
                speculative_state.applied_seam_by_window.pop(window_spec.window_id, None)
        patch_state.committed_windows.add(window_spec.window_id)
        runner.notify_dependency_ready(patch_state, window_spec.window_id)

        later_launched_windows = sorted(
            window_id
            for window_id in patch_state.launched_windows
            if window_id > window_spec.window_id
        )
        for check_window_id in later_launched_windows:
            check_window_spec = patch_state.plans_by_window_id.get(check_window_id)
            if check_window_spec is None:
                continue
            pin_past = (
                check_window_spec.start_round > 0
                and check_window_spec.start_round == check_window_spec.commit_start
            )
            check_window_model = system._get_window_model(
                patch,
                check_window_spec.start_round,
                check_window_spec.end_round,
                check_window_spec.commit_start,
                check_window_spec.commit_end,
                pin_past_face=pin_past,
            )
            actual_syndrome = tuple(
                int(bit) & 1
                for bit in check_window_model.extract_syndrome(
                    self._causal_detectors(patch_state, check_window_id)
                )
            )
            verification = speculative_state.verifier.verify(
                check_window_id, actual_syndrome, propagates=True
            )
            if verification.restarted:
                self._squash_from(
                    patch_state, speculative_state, later_launched_windows, check_window_id
                )
                break
