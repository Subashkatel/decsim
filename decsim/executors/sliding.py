"""Sequential sliding-window and adaptive-window strategy executors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.escalation.scopes import EscalationSlice
from decsim.executors.base import WindowExecutor, _apply_result_seam, _require_physical_edges
from decsim.hierarchy import HierarchyOutcome
from decsim.interfaces import DecodeJob
from decsim.pool import TierExecutionRecord
from decsim.shot_state import PatchRunState
from decsim.windows.schemes import AdaptiveWindow, WindowSpec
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
        spec: WindowSpec,
        esc: EscalationSlice | None,
        *,
        count_redecode: bool = False,
    ) -> tuple[int, int, int, int]:
        del count_redecode
        if esc is not None:
            s_r, e_r = esc.start_round, esc.end_round
            cs_r, ce_r = esc.commit_start, esc.commit_end
            if self.use_seam_prop and spec.start_round == spec.commit_start > 0:
                s_r = max(s_r, cs_r)
        else:
            s_r, e_r = spec.start_round, spec.end_round
            cs_r, ce_r = spec.commit_start, spec.commit_end
        e_r = min(e_r, patch.total_rounds)
        ce_r = min(ce_r, e_r)
        return s_r, e_r, cs_r, ce_r

    def _build_window_model_and_dets(
        self, st: PatchRunState, spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        pin_past = (
            self.use_seam_prop
            and spec.start_round > 0
            and spec.start_round == spec.commit_start
            and bool(spec.depends_on)
        )
        wm = self.runner.system._get_window_model(
            st.patch,
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
        )
        src_dets = st.residual_dets if self.use_seam_prop else st.raw_dets
        return wm, src_dets

    def _build_esc_model_and_dets(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        s_r: int,
        e_r: int,
        cs_r: int,
        ce_r: int,
    ) -> tuple[WindowErrorModel, np.ndarray]:
        del spec
        esc_pin = self.use_seam_prop and s_r > 0 and s_r == cs_r
        ewm = self.runner.system._get_window_model(
            st.patch,
            s_r,
            e_r,
            cs_r,
            ce_r,
            pin_past_face=esc_pin,
        )
        esrc = st.residual_dets if esc_pin else st.raw_dets
        return ewm, esrc

    def _count_window_on_launch(self) -> bool:
        return True

    def _count_esc_redecode(self) -> bool:
        return True

    def _speculation_depth_for(self, spec: WindowSpec) -> int:
        del spec
        return 0

    def _current_spec_gen(self, st: PatchRunState, wid: int) -> int | None:
        del st, wid
        return None

    def _is_stale_gen(self, st: PatchRunState, wid: int, my_gen: int | None) -> bool:
        del st, wid, my_gen
        return False

    def _after_job_built(self, st: PatchRunState, spec: WindowSpec, job: DecodeJob) -> None:
        del st, spec, job

    def _on_provisional_hook(
        self, st: PatchRunState, spec: WindowSpec, l1_rec: TierExecutionRecord
    ) -> None:
        del st, spec, l1_rec

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_wm = outcome.final_job.window_model
        if self.use_seam_prop and final_wm is not None and spec.commit_end < st.patch.total_rounds:
            _require_physical_edges(
                outcome.final_tier,
                spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
                context=(
                    f"non-final window (commit_end={spec.commit_end} "
                    f"< total_rounds={st.patch.total_rounds})"
                ),
            )
            _apply_result_seam(
                final_wm,
                outcome.final_result,
                st.residual_dets,
                dropped=outcome.dropped,
            )
        st.committed_windows.add(spec.window_id)
        self.runner.notify_dep_ready(st, spec.window_id)

    def _offload_primary_pins_if_shadow(
        self,
        st: PatchRunState,
        wid: int,
        r_keys: list[Any],
        now: int,
    ) -> str | None:
        """Under `shadow_stream`, hand off escalated pins from primary to downstream tier."""
        sys_inst = self.runner.system
        if sys_inst.retention.mode != "shadow_stream" or not r_keys:
            return None
        entry_tier = sys_inst.hierarchy.entry_tier
        dst_tier = next(
            (e.dst for e in sys_inst.hierarchy.edges if e.src == entry_tier),
            "shadow",
        )
        self.runner.pin_retention(st, wid, r_keys, holder_tier=dst_tier, now=now)
        self.runner.release_retention(st, wid, r_keys, holder_tier=entry_tier, now=now)
        return dst_tier

    def _make_slice_builder(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        t_window_arr: int,
        deadline: int | None,
    ) -> Callable[[EscalationSlice], DecodeJob]:
        runner = self.runner
        patch = st.patch
        pid = patch.patch_id

        def _slice_builder(esc: EscalationSlice) -> DecodeJob:
            s_r, e_r, cs_r, ce_r = self._resolve_slice_bounds(
                patch, spec, esc, count_redecode=self._count_esc_redecode()
            )
            if not runner.rounds_ready(st, s_r, e_r):
                raise RuntimeError(
                    f"Causality violation on patch {pid!r} window "
                    f"{spec.window_id}: requested rounds [{s_r}, {e_r}) before all "
                    "rounds landed from QPU."
                )
            ewm, esrc = self._build_esc_model_and_dets(st, spec, s_r, e_r, cs_r, ce_r)
            return runner.build_escalation_job(
                st,
                spec.window_id,
                ewm,
                esrc,
                s_r=s_r,
                e_r=e_r,
                arrival_ticks=max(t_window_arr, runner.eng.now),
                deadline=deadline,
            )

        return _slice_builder

    def _finalize_window_outcome(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        outcome: HierarchyOutcome,
        *,
        my_spec_gen: int | None,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
        is_rollback: bool,
        offloaded_tier: str | None,
    ) -> None:
        runner = self.runner
        entry_tier = runner.system.hierarchy.entry_tier
        if self._is_stale_gen(st, spec.window_id, my_spec_gen):
            return
        if outcome.dropped:
            runner.metrics.window_drops += 1
        if outcome.escalated_tiers:
            f_ready, violated = runner.commit_stage.commit_final(
                st.patch.patch_id,
                spec.window_id,
                outcome.final_result.logical_flips,
                outcome.finish_ticks,
            )
            st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), f_ready)
            if violated:
                runner.handle_barrier_violation(st, spec.commit_end)
        self._on_final_seam_and_plan_hook(st, spec, outcome)
        runner.try_launch_ready_windows(st)
        runner.finish_window_feedback(
            st=st,
            spec=spec,
            flips=outcome.final_result.logical_flips,
            finish_ticks=outcome.finish_ticks,
            frame_ready_ticks=st.frame_ready.get(spec.window_id, outcome.finish_ticks),
            total_link_ticks=outcome.total_link_ticks,
            total_queue_ticks=outcome.total_queue_ticks,
            total_decode_ticks=outcome.total_decode_ticks,
            dep_wait_ticks=dep_wait_ticks,
            r_keys=r_keys,
            last_r=last_r,
            deadline=deadline,
            final_tier=outcome.final_tier,
            dropped=outcome.dropped,
            release_retention=not is_rollback,
            retention_holder_tier=offloaded_tier or entry_tier,
            spec_gen=my_spec_gen,
        )

    def _handle_provisional_outcome(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        l1_rec: TierExecutionRecord,
        will_escalate: bool,
        *,
        my_spec_gen: int | None,
        is_rollback: bool,
        r_keys: list[Any],
    ) -> str | None:
        if self._is_stale_gen(st, spec.window_id, my_spec_gen):
            return None
        runner = self.runner
        p_ready = runner.commit_stage.commit_provisional(
            st.patch.patch_id,
            spec.window_id,
            l1_rec.result.logical_flips,
            l1_rec.finish_ticks,
            escalated=will_escalate,
        )
        st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)
        offloaded_tier: str | None = None
        if not is_rollback and will_escalate:
            offloaded_tier = self._offload_primary_pins_if_shadow(
                st, spec.window_id, r_keys, l1_rec.finish_ticks
            )
        self._on_provisional_hook(st, spec, l1_rec)
        return offloaded_tier

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Build a sliding/parallel/speculative window job and dispatch it to the hierarchy."""
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        if self._count_window_on_launch():
            runner.metrics.windows += 1

        last_r, t_window_arr, dep_wait_ticks, r_keys, deadline = runner.prepare_window_timing(
            st, spec, is_rollback=is_rollback
        )
        my_spec_gen = self._current_spec_gen(st, spec.window_id)
        wm, src_dets = self._build_window_model_and_dets(st, spec)
        job = runner.build_decode_job(
            st,
            spec,
            wm,
            src_dets,
            arrival_ticks=t_window_arr,
            deadline=deadline,
            speculation_depth=self._speculation_depth_for(spec),
        )
        self._after_job_built(st, spec, job)
        offloaded_tier: str | None = None

        def _await_slice(
            esc: EscalationSlice | None, t_esc: int, resume_fn: Callable[[int], None]
        ) -> None:
            s_r, e_r, _, _ = self._resolve_slice_bounds(patch, spec, esc, count_redecode=False)
            if runner.rounds_ready(st, s_r, e_r):
                resume_fn(t_esc)
            else:
                st.held_escalations.append((s_r, e_r, t_esc, resume_fn))

        def _on_provisional(l1_rec: TierExecutionRecord, will_escalate: bool) -> None:
            nonlocal offloaded_tier
            offloaded_tier = self._handle_provisional_outcome(
                st,
                spec,
                l1_rec,
                will_escalate,
                my_spec_gen=my_spec_gen,
                is_rollback=is_rollback,
                r_keys=r_keys,
            )

        def _on_final(outcome: HierarchyOutcome) -> None:
            self._finalize_window_outcome(
                st,
                spec,
                outcome,
                my_spec_gen=my_spec_gen,
                dep_wait_ticks=dep_wait_ticks,
                r_keys=r_keys,
                last_r=last_r,
                deadline=deadline,
                is_rollback=is_rollback,
                offloaded_tier=offloaded_tier,
            )

        runner.emit_window_flow_start(patch.patch_id, spec.window_id, t_window_arr)
        sys_inst.hierarchy.submit_window_async(
            runner.eng,
            job,
            arrival_ticks=t_window_arr,
            shot_idx=runner.shot_idx,
            slice_builder=self._make_slice_builder(st, spec, t_window_arr, deadline),
            await_slice=_await_slice,
            window_bounds=(
                spec.start_round,
                spec.end_round,
                spec.commit_start,
                spec.commit_end,
                patch.total_rounds,
            ),
            observers=sys_inst.observers,
            on_provisional=_on_provisional,
            on_final=_on_final,
        )


class AdaptiveSlidingExecutor(SlidingExecutor):
    """Dynamic confidence-driven window sizing extending `SlidingExecutor`."""

    def init_patch_plans(self, patch: PatchStream) -> list[WindowSpec]:
        """Plan initial adaptive window covering the opening commit+buffer span."""
        wm = self.runner.system.window_manager
        assert isinstance(wm, AdaptiveWindow)
        return [
            wm.next_window(
                window_id=0,
                commit_start=0,
                total_rounds=patch.total_rounds,
                patch_id=patch.patch_id,
            )
        ]

    def _on_provisional_hook(
        self, st: PatchRunState, spec: WindowSpec, l1_rec: TierExecutionRecord
    ) -> None:
        del spec
        if l1_rec.result.confidence is not None:
            wm = self.runner.system.window_manager
            assert isinstance(wm, AdaptiveWindow)
            wm.observe_confidence(l1_rec.result.confidence.score, patch_id=st.patch.patch_id)

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        super()._on_final_seam_and_plan_hook(st, spec, outcome)
        if not spec.is_final:
            wm = self.runner.system.window_manager
            assert isinstance(wm, AdaptiveWindow)
            nxt = wm.next_window(
                window_id=spec.window_id + 1,
                commit_start=spec.commit_end,
                total_rounds=st.patch.total_rounds,
                patch_id=st.patch.patch_id,
            )
            st.plans.append(nxt)
            st.plans_by_id[nxt.window_id] = nxt
