"""Two-layer parallel window strategy executor (Skoric et al. 2209.08552)."""

from __future__ import annotations

import numpy as np

from decsim.execution.executors.base import _apply_result_seam, _require_physical_edges
from decsim.execution.executors.sliding import SlidingExecutor
from decsim.execution.shot_state import PatchRunState
from decsim.hierarchy import HierarchyOutcome
from decsim.hierarchy.scopes import EscalationSlice
from decsim.hierarchy.windows import ParallelWindow, WindowSpec
from decsim.workloads.dem import WindowErrorModel
from decsim.workloads.workloads import PatchStream

__all__ = ["ParallelExecutor"]


class ParallelExecutor(SlidingExecutor):
    """Skoric two-layer parallel window strategy (Layer A on raw detectors, Layer B pinned)."""

    def _resolve_slice_bounds(
        self,
        patch: PatchStream,
        window_spec: WindowSpec,
        escalation_slice: EscalationSlice | None,
        *,
        count_redecode: bool = False,
    ) -> tuple[int, int, int, int]:
        parallel_window = self.runner.system.window_manager
        assert isinstance(parallel_window, ParallelWindow)
        if window_spec.kind != "parallel_a":
            # Layer B is closed on both ends `[commit_start, commit_end)` over residual detectors
            # bounded by already-committed flanking Layer-A windows.
            start_round, end_round = window_spec.commit_start, window_spec.commit_end
            commit_start, commit_end = window_spec.commit_start, window_spec.commit_end
        elif escalation_slice is not None and escalation_slice.scope_name not in ("double_window",):
            start_round = max(0, escalation_slice.start_round)
            end_round = min(patch.total_rounds, escalation_slice.end_round)
            commit_start = max(start_round, escalation_slice.commit_start)
            commit_end = min(end_round, escalation_slice.commit_end)
        elif count_redecode:
            seam_spec = parallel_window.build_seam_redecode(
                window_spec, patch.total_rounds, new_window_id=window_spec.window_id
            )
            start_round, end_round = seam_spec.start_round, seam_spec.end_round
            commit_start, commit_end = seam_spec.commit_start, seam_spec.commit_end
        else:
            buffer_pad = parallel_window.buffer_rounds
            start_round = max(0, window_spec.start_round - buffer_pad)
            end_round = min(patch.total_rounds, window_spec.end_round + buffer_pad)
            commit_start, commit_end = window_spec.commit_start, window_spec.commit_end
        end_round = min(end_round, patch.total_rounds)
        commit_end = min(commit_end, end_round)
        return start_round, end_round, commit_start, commit_end

    def _build_window_model_and_detectors(
        self, patch_state: PatchRunState, window_spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        if window_spec.kind == "parallel_a":
            window_model = self.runner.system._get_window_model(
                patch_state.patch,
                window_spec.start_round,
                window_spec.end_round,
                window_spec.commit_start,
                window_spec.commit_end,
                pin_past_face=False,
                pin_future_face=False,
                own_past_seam=(window_spec.commit_start > 0),
            )
            return window_model, patch_state.raw_detectors
        pin_past = window_spec.commit_start > 0
        pin_future = window_spec.commit_end < patch_state.patch.total_rounds
        window_model = self.runner.system._get_window_model(
            patch_state.patch,
            window_spec.commit_start,
            window_spec.commit_end,
            window_spec.commit_start,
            window_spec.commit_end,
            pin_past_face=pin_past,
            pin_future_face=pin_future,
            own_past_seam=False,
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
        if window_spec.kind == "parallel_a":
            escalation_model = self.runner.system._get_window_model(
                patch_state.patch,
                start_round,
                end_round,
                commit_start,
                commit_end,
                pin_past_face=False,
                pin_future_face=False,
                own_past_seam=(commit_start > 0),
            )
            return escalation_model, patch_state.raw_detectors
        escalation_model = self.runner.system._get_window_model(
            patch_state.patch,
            start_round,
            end_round,
            commit_start,
            commit_end,
            pin_past_face=(commit_start > 0),
            pin_future_face=(commit_end < patch_state.patch.total_rounds),
            own_past_seam=False,
        )
        return escalation_model, patch_state.residual_detectors

    def _on_final_seam_and_plan_hook(
        self, patch_state: PatchRunState, window_spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_window_model = outcome.final_job.window_model
        if window_spec.kind == "parallel_a" and final_window_model is not None:
            _require_physical_edges(
                outcome.final_tier,
                window_spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
                context="ParallelWindow Layer A window",
            )
            _apply_result_seam(
                final_window_model,
                outcome.final_result,
                patch_state.residual_detectors,
                dropped=outcome.dropped,
            )
        patch_state.committed_windows.add(window_spec.window_id)
        self.runner.notify_dependency_ready(patch_state, window_spec.window_id)
