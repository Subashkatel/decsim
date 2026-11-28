"""Speculative lookahead windowing strategy executor with causal-cone verification & rollback."""

from __future__ import annotations

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.executors.base import _require_physical_edges
from decsim.executors.sliding import SlidingExecutor
from decsim.hierarchy import HierarchyOutcome
from decsim.interfaces import DecodeJob
from decsim.observe.metrics import LatencyBreakdown
from decsim.shot_state import PatchRunState, SpeculativePatchState
from decsim.windows.schemes import SpeculativeVerifier, SpeculativeWindow, WindowSpec

__all__ = ["SpeculativeExecutor"]


class SpeculativeExecutor(SlidingExecutor):
    """Speculative lookahead windowing with causal-cone verification & rollback."""

    def init_patch_extras(self, st: PatchRunState) -> None:
        """Attach speculative verifier and rollback state onto `st`."""
        st.speculative = SpeculativePatchState(verifier=SpeculativeVerifier())

    def can_launch_more(self, st: PatchRunState) -> bool:
        """Return False during rollback cooldown or at `max_speculation_depth`."""
        sp = st.speculative
        assert sp is not None
        if self.runner.eng.now < sp.cooldown_until:
            return False
        wm = self.runner.system.window_manager
        assert isinstance(wm, SpeculativeWindow)
        max_depth = int(wm.max_speculation_depth)
        if max_depth > 0:
            in_flight = len(st.launched_windows - st.committed_windows)
            if in_flight >= max_depth:
                return False
        return True

    def is_rollback_launch(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` has been squashed and is being re-launched."""
        sp = st.speculative
        return sp is not None and sp.spec_gen.get(wid, 0) > 0

    def is_stale_feedback(self, st: PatchRunState, wid: int, spec_gen: int | None) -> bool:
        """Return True if `spec_gen` no longer matches the active generation of `wid`."""
        sp = st.speculative
        return sp is not None and spec_gen is not None and spec_gen != sp.spec_gen.get(wid, 0)

    def record_window_metrics(
        self, st: PatchRunState, wid: int, bd: LatencyBreakdown, is_dl_miss: bool
    ) -> None:
        """Overwrite latest generation's metrics for `wid` until shot finalization."""
        sp = st.speculative
        assert sp is not None
        sp.spec_window_metrics[wid] = (bd, bd.total_us, is_dl_miss)

    def finalize_patch(self, st: PatchRunState) -> None:
        """Flush final surviving speculative window metrics into shot aggregates."""
        sp = st.speculative
        assert sp is not None
        for wid in sorted(sp.spec_window_metrics):
            bd_w, lat_w, is_dl_w = sp.spec_window_metrics[wid]
            self.runner.metrics.windows += 1
            self.runner.breakdowns.append(bd_w)
            self.runner.latencies_us.append(lat_w)
            if is_dl_w:
                self.runner.metrics.dl_misses += 1

    def _count_window_on_launch(self) -> bool:
        return False

    def _record_pin_holder(self, st: PatchRunState, wid: int, holder: str) -> None:
        sp = st.speculative
        assert sp is not None
        sp.window_pin_holder[wid] = holder

    def _resolve_release_holder(
        self, st: PatchRunState, wid: int, offloaded: str | None, *, is_rollback: bool
    ) -> tuple[bool, str]:
        del is_rollback
        sp = st.speculative
        assert sp is not None
        holder = sp.window_pin_holder.get(wid)
        if holder is None:
            return False, offloaded or self.runner.system.hierarchy.entry_tier
        return True, offloaded or holder

    def consume_pin_holder(self, st: PatchRunState, wid: int) -> bool:
        """Pop the recorded pin holder only after feedback passes `is_stale_feedback`."""
        sp = st.speculative
        assert sp is not None
        return sp.window_pin_holder.pop(wid, None) is not None

    def _speculation_depth_for(self, spec: WindowSpec) -> int:
        return spec.window_id

    def _current_spec_gen(self, st: PatchRunState, wid: int) -> int | None:
        sp = st.speculative
        assert sp is not None
        return sp.spec_gen.get(wid, 0)

    def _is_stale_gen(self, st: PatchRunState, wid: int, my_gen: int | None) -> bool:
        sp = st.speculative
        assert sp is not None
        return my_gen != sp.spec_gen.get(wid, 0)

    @staticmethod
    def _causal_dets(st: PatchRunState, up_to_wid: int) -> np.ndarray:
        """Return `raw_dets` XORed strictly with applied seams of windows `< up_to_wid`."""
        sp = st.speculative
        assert sp is not None
        dets = st.raw_dets.copy()
        for j in sorted(sp.spec_applied_seam):
            if j < up_to_wid:
                s_wm, s_payload = sp.spec_applied_seam[j]
                if isinstance(s_payload, dict):
                    s_wm.apply_seam_flips(s_payload, dets)
                else:
                    s_wm.apply_commit_seam(s_payload, dets)
        return dets

    def _build_window_model_and_dets(
        self, st: PatchRunState, spec: WindowSpec
    ) -> tuple[WindowErrorModel, np.ndarray]:
        pin_past = spec.start_round > 0 and spec.start_round == spec.commit_start
        wm = self.runner.system._get_window_model(
            st.patch,
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
        )
        return wm, self._causal_dets(st, spec.window_id)

    def _build_esc_model_and_dets(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        s_r: int,
        e_r: int,
        cs_r: int,
        ce_r: int,
    ) -> tuple[WindowErrorModel, np.ndarray]:
        esc_pin = s_r > 0 and s_r == cs_r
        ewm = self.runner.system._get_window_model(
            st.patch, s_r, e_r, cs_r, ce_r, pin_past_face=esc_pin
        )
        esrc = self._causal_dets(st, spec.window_id) if esc_pin else st.raw_dets
        return ewm, esrc

    def _after_job_built(self, st: PatchRunState, spec: WindowSpec, job: DecodeJob) -> None:
        sp = st.speculative
        assert sp is not None
        speculated_syn = tuple(int(b) & 1 for b in job.syndrome)
        sp.verifier.register(
            spec.window_id,
            st.patch.patch_id,
            predicted_boundary=speculated_syn,
            speculation_depth=spec.window_id,
            entangled_patches=st.patch.entangled_with,
            unconfirmed_input=(
                spec.window_id > 0 and (spec.window_id - 1) not in st.committed_windows
            ),
        )

    def _squash_from(
        self, st: PatchRunState, sp: SpeculativePatchState, later_launched: list[int], w_chk: int
    ) -> None:
        runner = self.runner
        pid = st.patch.patch_id
        rb_pen = runner.shot_frame.rollback_penalty_ticks
        if rb_pen > 0:
            runner.metrics.stall_ticks += rb_pen
            runner.metrics.patch_stall_ticks[pid] = (
                runner.metrics.patch_stall_ticks.get(pid, 0) + rb_pen
            )
            sp.rollback_ticks += rb_pen
        squashed_set = {w for w in later_launched if w >= w_chk}
        if st.held_escalations:
            st.held_escalations = [e for e in st.held_escalations if e[4] not in squashed_set]
        for w_sq in sorted(squashed_set):
            sp.spec_applied_seam.pop(w_sq, None)
            runner.commit_stage.reset_window(pid, w_sq)
            sp.spec_gen[w_sq] = sp.spec_gen.get(w_sq, 0) + 1
            st.launched_windows.discard(w_sq)
            st.committed_windows.discard(w_sq)
            st.window_landed_at.pop(w_sq, None)
            st.frame_ready.pop(w_sq, None)
            sp.spec_window_metrics.pop(w_sq, None)
            runner.enqueue_candidate(st, w_sq)
        if rb_pen > 0:
            resume_at = runner.eng.now + rb_pen
            sp.cooldown_until = max(sp.cooldown_until, resume_at)

            def _resume_rb(_st: PatchRunState = st) -> None:
                runner.try_launch_ready_windows(_st)

            runner.eng.schedule_at(
                resume_at,
                _resume_rb,
                label=f"spec_rb:{pid}:from_w{w_chk}",
            )

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        sp = st.speculative
        assert sp is not None

        final_wm = outcome.final_job.window_model
        if final_wm is not None and spec.commit_end < patch.total_rounds:
            _require_physical_edges(
                outcome.final_tier,
                spec.window_id,
                outcome.final_result,
                dropped=outcome.dropped,
            )
            if (
                not outcome.dropped
                and not outcome.final_result.timed_out
                and outcome.final_result.converged
            ):
                if outcome.final_result.seam_flips is not None:
                    sp.spec_applied_seam[spec.window_id] = (
                        final_wm,
                        outcome.final_result.seam_flips,
                    )
                elif outcome.final_result.physical_edges is not None:
                    sp.spec_applied_seam[spec.window_id] = (
                        final_wm,
                        outcome.final_result.physical_edges.copy(),
                    )
                else:
                    sp.spec_applied_seam.pop(spec.window_id, None)
            else:
                sp.spec_applied_seam.pop(spec.window_id, None)
        st.committed_windows.add(spec.window_id)
        runner.notify_dep_ready(st, spec.window_id)

        later_launched = sorted(w for w in st.launched_windows if w > spec.window_id)
        for w_chk in later_launched:
            sp_chk = st.plans_by_id.get(w_chk)
            if sp_chk is None:
                continue
            chk_pin = sp_chk.start_round > 0 and sp_chk.start_round == sp_chk.commit_start
            wm_chk = sys_inst._get_window_model(
                patch,
                sp_chk.start_round,
                sp_chk.end_round,
                sp_chk.commit_start,
                sp_chk.commit_end,
                pin_past_face=chk_pin,
            )
            actual_syn = tuple(
                int(b) & 1 for b in wm_chk.extract_syndrome(self._causal_dets(st, w_chk))
            )
            v_out = sp.verifier.verify(w_chk, actual_syn, propagates=True)
            if v_out.restarted:
                self._squash_from(st, sp, later_launched, w_chk)
                break
