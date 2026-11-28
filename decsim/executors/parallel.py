"""Two-layer parallel window strategy executor (Skoric et al. 2209.08552)."""

from __future__ import annotations

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.escalation.scopes import EscalationSlice
from decsim.executors.base import _apply_result_seam, _require_physical_edges
from decsim.executors.sliding import SlidingExecutor
from decsim.hierarchy import HierarchyOutcome
from decsim.shot_state import PatchRunState
from decsim.windows.schemes import ParallelWindow, WindowSpec
from decsim.workloads.workloads import PatchStream

__all__ = ["ParallelExecutor"]


class ParallelExecutor(SlidingExecutor):
    """Skoric 2-layer parallel window strategy (Layer A on raw_dets -> Layer B pinned)."""

    use_seam_prop: bool = False

    def _resolve_slice_bounds(
        self,
        patch: PatchStream,
        spec: WindowSpec,
        esc: EscalationSlice | None,
        *,
        count_redecode: bool = False,
    ) -> tuple[int, int, int, int]:
        pw = self.runner.system.window_manager
        assert isinstance(pw, ParallelWindow)
        if spec.kind != "parallel_a":
            # Layer B is always a closed-both-ends `[commit_start, commit_end)` window on
            # `st.residual_dets` bounded by the already-committed flanking Layer-A windows,
            # regardless of escalation scope (e.g. `RedoWindow` must NOT expand into Layer A).
            s_r, e_r = spec.commit_start, spec.commit_end
            cs_r, ce_r = spec.commit_start, spec.commit_end
        elif esc is not None and esc.scope_name == "redo_window":
            s_r, e_r = esc.start_round, esc.end_round
            cs_r, ce_r = esc.commit_start, esc.commit_end
        elif count_redecode:
            seam_spec = pw.build_seam_redecode(
                spec, patch.total_rounds, new_window_id=spec.window_id
            )
            s_r, e_r = seam_spec.start_round, seam_spec.end_round
            cs_r, ce_r = seam_spec.commit_start, seam_spec.commit_end
        else:
            pad = pw.buffer_rounds
            s_r = max(0, spec.start_round - pad)
            e_r = min(patch.total_rounds, spec.end_round + pad)
            cs_r, ce_r = spec.commit_start, spec.commit_end
        e_r = min(e_r, patch.total_rounds)
        ce_r = min(ce_r, e_r)
        return s_r, e_r, cs_r, ce_r

    def _build_window_model_and_dets(
        self, st: PatchRunState, spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        if spec.kind == "parallel_a":
            wm = self.runner.system._get_window_model(
                st.patch,
                spec.start_round,
                spec.end_round,
                spec.commit_start,
                spec.commit_end,
                pin_past_face=False,
                pin_future_face=False,
                own_past_seam=(spec.commit_start > 0),
            )
            return wm, st.raw_dets
        pin_past = spec.commit_start > 0
        pin_future = spec.commit_end < st.patch.total_rounds
        wm = self.runner.system._get_window_model(
            st.patch,
            spec.commit_start,
            spec.commit_end,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
            pin_future_face=pin_future,
            own_past_seam=False,
        )
        return wm, st.residual_dets

    def _build_esc_model_and_dets(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        s_r: int,
        e_r: int,
        cs_r: int,
        ce_r: int,
    ) -> tuple[WindowErrorModel, np.ndarray]:
        if spec.kind == "parallel_a":
            ewm = self.runner.system._get_window_model(
                st.patch,
                s_r,
                e_r,
                cs_r,
                ce_r,
                pin_past_face=False,
                pin_future_face=False,
                own_past_seam=(cs_r > 0),
            )
            return ewm, st.raw_dets
        ewm = self.runner.system._get_window_model(
            st.patch,
            s_r,
            e_r,
            cs_r,
            ce_r,
            pin_past_face=(cs_r > 0),
            pin_future_face=(ce_r < st.patch.total_rounds),
            own_past_seam=False,
        )
        return ewm, st.residual_dets

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_wm = outcome.final_job.window_model
        if spec.kind == "parallel_a" and final_wm is not None:
            _require_physical_edges(
                outcome.final_tier,
                spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
                context="ParallelWindow Layer A window",
            )
            _apply_result_seam(
                final_wm,
                outcome.final_result,
                st.residual_dets,
                dropped=outcome.dropped,
            )
        st.committed_windows.add(spec.window_id)
        self.runner.notify_dep_ready(st, spec.window_id)
