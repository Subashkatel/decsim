"""Forward-absorbing DoubleWindow strategy executor (Toshio et al. 2510.25222 Sec. III-C)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.escalation.scopes import DoubleWindow
from decsim.executors.base import (
    WindowExecutor,
    _apply_result_seam,
    _require_physical_edges,
    _send_via_edge_link,
)
from decsim.hierarchy import DecodeHierarchy, TierEdge
from decsim.interfaces import DecodeJob
from decsim.pool import TierExecutionRecord
from decsim.shot_state import AbsorbingPatchState, HeldDoubleWindow, PatchRunState
from decsim.windows.schemes import WindowSpec

if TYPE_CHECKING:
    from decsim.shot_runner import ShotRunner

__all__ = ["AbsorbingDoubleWindowExecutor"]


class AbsorbingDoubleWindowExecutor(WindowExecutor):
    """Toshio et al. (2510.25222 Sec. III-C) forward-absorbing DoubleWindow strategy."""

    def __init__(self, runner: ShotRunner, absorbing_edge: TierEdge) -> None:
        super().__init__(runner)
        self.edge = absorbing_edge

    def init_patch_extras(self, st: PatchRunState) -> None:
        """Attach absorbing double-window tracking state onto `st`."""
        st.absorbing = AbsorbingPatchState()

    def is_absorbed(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` has been absorbed into an escalated strong region."""
        return st.absorbing is not None and wid in st.absorbing.absorbed_windows

    def on_patch_progress(self, st: PatchRunState) -> None:
        """Release held escalations and held absorbing double-windows."""
        super().on_patch_progress(st)
        self._try_release_held_double_windows(st)

    def _try_release_held_double_windows(self, st: PatchRunState) -> None:
        abs_st = st.absorbing
        if abs_st is None or not abs_st.held_double_windows:
            return
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        dst_rt = sys_inst.hierarchy.pools[self.edge.dst]

        for h in abs_st.held_double_windows:
            if h.launched:
                continue
            s0, s1 = h.strong_start, h.strong_end
            if not runner.rounds_ready(st, s0, s1):
                continue
            if h.restart_wid is not None and h.restart_wid not in abs_st.weak_committed:
                continue
            h.launched = True
            t_rel = max(runner.eng.now, h.t_esc)
            existing_h_keys = set(h.r_keys)
            absorbed_keys = [
                st.round_keys[r]
                for r in range(s0, s1)
                if r in st.round_keys and st.round_keys[r] not in existing_h_keys
            ]
            if absorbed_keys:
                holder = h.retention_holder_tier or sys_inst.hierarchy.entry_tier
                runner.pin_retention(st, h.owner_wid, absorbed_keys, holder_tier=holder, now=t_rel)
                h.r_keys.extend(absorbed_keys)
            swm = sys_inst._get_window_model(
                patch,
                s0,
                s1,
                s0,
                s1,
                pin_past_face=(s0 > 0),
                pin_future_face=(h.restart_wid is not None),
            )
            hold_wait = max(0, t_rel - h.t_esc)
            sjob = runner.build_escalation_job(
                st,
                h.owner_wid,
                swm,
                st.residual_dets,
                s_r=s0,
                e_r=s1,
                arrival_ticks=t_rel,
                deadline=h.deadline,
            )
            self._dispatch_strong_region(st, h, sjob, t_rel, hold_wait, dst_rt)

    def _commit_strong_l2(
        self,
        *,
        st: PatchRunState,
        h: HeldDoubleWindow,
        flips: tuple[int, ...],
        finish_ticks: int,
        link_ticks: int,
        queue_ticks: int,
        decode_ticks: int,
        final_tier: str,
        dropped: bool,
    ) -> None:
        runner = self.runner
        pid = st.patch.patch_id
        f_ready, violated = runner.commit_stage.commit_final(pid, h.owner_wid, flips, finish_ticks)
        st.frame_ready[h.owner_wid] = max(st.frame_ready.get(h.owner_wid, 0), f_ready)
        if violated:
            runner.handle_barrier_violation(st, h.strong_end)
        st.committed_windows.add(h.owner_wid)
        holder = h.retention_holder_tier or runner.system.hierarchy.entry_tier
        runner.finish_window_feedback(
            st=st,
            spec=h.spec,
            flips=flips,
            finish_ticks=finish_ticks,
            frame_ready_ticks=st.frame_ready[h.owner_wid],
            total_link_ticks=link_ticks,
            total_queue_ticks=queue_ticks,
            total_decode_ticks=decode_ticks,
            dep_wait_ticks=h.dep_wait_ticks,
            r_keys=h.r_keys,
            last_r=h.last_r,
            deadline=h.deadline,
            final_tier=final_tier,
            dropped=dropped,
            retention_holder_tier=holder,
            barrier_span=(h.strong_start, h.strong_end),
        )

    def _commit_weak_l1(
        self,
        *,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        spec: WindowSpec,
        l1_rec: TierExecutionRecord,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
        dropped: bool,
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        pid = st.patch.patch_id
        p_ready = runner.commit_stage.commit_provisional(
            pid,
            spec.window_id,
            l1_rec.result.logical_flips,
            l1_rec.finish_ticks,
            escalated=False,
        )
        st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)
        abs_st.weak_committed.add(spec.window_id)
        st.committed_windows.add(spec.window_id)
        runner.notify_dep_ready(st, spec.window_id)
        self._try_release_held_double_windows(st)
        runner.try_launch_ready_windows(st)
        runner.finish_window_feedback(
            st=st,
            spec=spec,
            flips=l1_rec.result.logical_flips,
            finish_ticks=l1_rec.finish_ticks,
            frame_ready_ticks=st.frame_ready[spec.window_id],
            total_link_ticks=l1_rec.link_ticks,
            total_queue_ticks=l1_rec.queue_wait_ticks,
            total_decode_ticks=l1_rec.service_ticks,
            dep_wait_ticks=dep_wait_ticks,
            r_keys=r_keys,
            last_r=last_r,
            deadline=deadline,
            final_tier=sys_inst.hierarchy.entry_tier,
            dropped=dropped,
        )

    def _handle_strong_l2_done(
        self,
        st: PatchRunState,
        h: HeldDoubleWindow,
        sjob: DecodeJob,
        l2_rec: TierExecutionRecord,
        *,
        link_t_inter: int,
        hold_wait: int,
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        edge = self.edge
        if edge.link is not None and hasattr(edge.link, "release_credit"):
            edge.link.release_credit(l2_rec.finish_ticks, 1)
        sys_inst.hierarchy._emit_tier_done_events(
            sys_inst.observers,
            shot_idx=runner.shot_idx,
            tier_name=edge.dst,
            job=sjob,
            rec=l2_rec,
            flow_id=f"{st.patch.patch_id}:{h.owner_wid}:{edge.src}->{edge.dst}",
            flow_name=f"{edge.src}->{edge.dst}",
            extra_payload={"contract": edge.contract.value},
        )
        if l2_rec.dropped:
            runner.metrics.window_drops += 1
        if l2_rec.dropped or l2_rec.result.timed_out or not l2_rec.result.converged:
            fb_res = sys_inst.hierarchy.pools[edge.src].decoder.decode(sjob)
            final_flips = fb_res.logical_flips
            final_tier_name = edge.src
        else:
            final_flips = l2_rec.result.logical_flips
            final_tier_name = edge.dst
            if edge.policy is not None and hasattr(edge.policy, "observe_outcome"):
                edge.policy.observe_outcome(
                    escalated=True,
                    probed=h.was_probed,
                    disagreed=final_flips != h.l1_rec.result.logical_flips,
                )
        self._commit_strong_l2(
            st=st,
            h=h,
            flips=final_flips,
            finish_ticks=l2_rec.finish_ticks,
            link_ticks=link_t_inter,
            queue_ticks=h.l1_rec.queue_wait_ticks + l2_rec.queue_wait_ticks + hold_wait,
            decode_ticks=h.l1_rec.service_ticks + l2_rec.service_ticks,
            final_tier=final_tier_name,
            dropped=l2_rec.dropped,
        )

    def _dispatch_strong_region(
        self,
        st: PatchRunState,
        h: HeldDoubleWindow,
        sjob: DecodeJob,
        t_rel: int,
        hold_wait: int,
        dst_rt: Any,
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        pid = st.patch.patch_id
        edge = self.edge

        def _dispatch_l2(_t_arr_l2: int, _drop_link: bool) -> None:
            link_t_inter = max(0, _t_arr_l2 - t_rel)
            if _drop_link:
                if edge.link is not None and hasattr(edge.link, "release_credit"):
                    edge.link.release_credit(_t_arr_l2, 1)
                runner.metrics.window_drops += 1
                fb_res = sys_inst.hierarchy.pools[edge.src].decoder.decode(sjob)
                self._commit_strong_l2(
                    st=st,
                    h=h,
                    flips=fb_res.logical_flips,
                    finish_ticks=_t_arr_l2,
                    link_ticks=link_t_inter,
                    queue_ticks=h.l1_rec.queue_wait_ticks + hold_wait,
                    decode_ticks=h.l1_rec.service_ticks,
                    final_tier=edge.src,
                    dropped=True,
                )
                return

            dst_rt.submit_async(
                runner.eng,
                sjob,
                arrival_ticks=_t_arr_l2,
                link_ticks=link_t_inter,
                on_complete=lambda l2_rec: self._handle_strong_l2_done(
                    st,
                    h,
                    sjob,
                    l2_rec,
                    link_t_inter=link_t_inter,
                    hold_wait=hold_wait,
                ),
            )

        _send_via_edge_link(runner, edge, pid, h.owner_wid, sjob, t_rel, _dispatch_l2)

    def _absorb_and_reslice_restart(
        self,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        *,
        after_wid: int,
        strong_start: int,
        strong_end: int,
        r_buf: int,
        reread_regions: int,
    ) -> tuple[int, WindowSpec | None]:
        """Absorb later windows overlapping `[strong_start, strong_end)` and re-slice restart."""
        later = [w for w in st.plans if w.window_id > after_wid]
        for w in later:
            if w.commit_start < strong_end:
                abs_st.absorbed_windows.add(w.window_id)
                strong_end = max(strong_end, w.commit_end)
        rw: WindowSpec | None = None
        if strong_end < st.patch.total_rounds:
            for w in later:
                if w.window_id not in abs_st.absorbed_windows and w.commit_start == strong_end:
                    rw = w
                    break
        if rw is not None:
            reread = reread_regions * r_buf
            new_rw = WindowSpec(
                window_id=rw.window_id,
                start_round=max(strong_start, strong_end - reread),
                end_round=rw.end_round,
                commit_start=rw.commit_start,
                commit_end=rw.commit_end,
                kind="restart",
                depends_on=(),
                is_final=rw.is_final,
            )
            st.plans = [new_rw if w.window_id == rw.window_id else w for w in st.plans]
            st.plans_by_id[rw.window_id] = new_rw
            abs_st.restart_own_past_seam.add(rw.window_id)
            self.runner.enqueue_candidate(st, rw.window_id)
            return strong_end, new_rw
        return strong_end, None

    def _try_merge_into_held(
        self,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        spec: WindowSpec,
        l1_rec: TierExecutionRecord,
        r_keys: list[Any],
        last_r: int,
        r_com: int,
        r_buf: int,
        reread_regions: int,
    ) -> bool:
        """Merge an escalated restart window into its preceding unlaunched held double window."""
        prev_held: HeldDoubleWindow | None = None
        for h_cand in abs_st.held_double_windows:
            if not h_cand.launched and h_cand.restart_wid == spec.window_id:
                prev_held = h_cand
                break
        if prev_held is None:
            return False
        runner = self.runner
        entry_tier = runner.system.hierarchy.entry_tier
        abs_st.absorbed_windows.add(spec.window_id)
        new_end = min(st.patch.total_rounds, spec.commit_start + r_com + r_buf)
        prev_held.strong_end, next_rw = self._absorb_and_reslice_restart(
            st,
            abs_st,
            after_wid=spec.window_id,
            strong_start=prev_held.strong_start,
            strong_end=max(prev_held.strong_end, new_end),
            r_buf=r_buf,
            reread_regions=reread_regions,
        )
        prev_held.restart_wid = next_rw.window_id if next_rw is not None else None
        prev_held.t_esc = max(prev_held.t_esc, l1_rec.finish_ticks)
        prev_held.last_r = max(prev_held.last_r, last_r)
        existing_keys = set(prev_held.r_keys)
        new_keys = [rk for rk in r_keys if rk not in existing_keys]
        if new_keys:
            holder = prev_held.retention_holder_tier or entry_tier
            runner.pin_retention(
                st, prev_held.owner_wid, new_keys, holder_tier=holder, now=l1_rec.finish_ticks
            )
            prev_held.r_keys.extend(new_keys)
        runner.release_retention(
            st, spec.window_id, r_keys, holder_tier=entry_tier, now=l1_rec.finish_ticks
        )
        self._try_release_held_double_windows(st)
        runner.try_launch_ready_windows(st)
        return True

    def _commit_restart_past_seam(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        l1_rec: TierExecutionRecord,
    ) -> None:
        """Commit only past-seam faults of a split restart escalation so prior hole stays pinned."""
        assert l1_rec.result.physical_edges is not None
        assert wm.past_seam_fault_mask is not None
        past_sel = (
            np.asarray(l1_rec.result.physical_edges, dtype=np.uint8) & wm.past_seam_fault_mask
        ).astype(np.uint8)
        if past_sel.any():
            local_flips = (wm.check_matrix @ past_sel) % 2
            for ld in np.flatnonzero(local_flips):
                st.residual_dets[int(wm.global_detector_ids[int(ld)])] ^= 1
        past_flips = tuple(int(x) for x in ((wm.owned_observable_matrix @ past_sel) % 2))
        self.runner.shot_frame.commit(
            st.patch.patch_id,
            (spec.window_id, "past_seam"),
            past_flips,
            l1_rec.finish_ticks,
            provisional=False,
        )

    def _hold_new_double_window(
        self,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        spec: WindowSpec,
        l1_rec: TierExecutionRecord,
        *,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
        was_probed: bool,
        r_com: int,
        r_buf: int,
        reread_regions: int,
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        entry_tier = sys_inst.hierarchy.entry_tier
        strong_start = spec.commit_start
        strong_end, rw = self._absorb_and_reslice_restart(
            st,
            abs_st,
            after_wid=spec.window_id,
            strong_start=strong_start,
            strong_end=min(st.patch.total_rounds, strong_start + r_com + 2 * r_buf),
            r_buf=r_buf,
            reread_regions=reread_regions,
        )
        zeros = tuple(0 for _ in l1_rec.result.logical_flips)
        p_ready = runner.commit_stage.commit_provisional(
            st.patch.patch_id, spec.window_id, zeros, l1_rec.finish_ticks, escalated=True
        )
        st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)
        holder = entry_tier
        if sys_inst.retention.mode == "shadow_stream" and r_keys:
            runner.pin_retention(
                st, spec.window_id, r_keys, holder_tier=self.edge.dst, now=l1_rec.finish_ticks
            )
            runner.release_retention(
                st, spec.window_id, r_keys, holder_tier=entry_tier, now=l1_rec.finish_ticks
            )
            holder = self.edge.dst
        abs_st.held_double_windows.append(
            HeldDoubleWindow(
                owner_wid=spec.window_id,
                spec=spec,
                strong_start=strong_start,
                strong_end=strong_end,
                restart_wid=rw.window_id if rw is not None else None,
                t_esc=l1_rec.finish_ticks,
                l1_rec=l1_rec,
                deadline=deadline,
                dep_wait_ticks=dep_wait_ticks,
                r_keys=r_keys,
                last_r=last_r,
                was_probed=was_probed,
                retention_holder_tier=holder,
            )
        )
        self._try_release_held_double_windows(st)
        runner.try_launch_ready_windows(st)

    def _handle_l1_escalation(
        self,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        l1_rec: TierExecutionRecord,
        *,
        is_restart_win: bool,
        was_probed: bool,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
    ) -> None:
        edge = self.edge
        assert isinstance(edge.scope, DoubleWindow)
        r_com = max(1, spec.commit_end - spec.commit_start)
        r_buf = edge.scope.buffer_rounds
        entry_rt = self.runner.system.hierarchy.pools[self.runner.system.hierarchy.entry_tier]
        entry_rt.escalations_out += 1
        can_split_restart = (
            is_restart_win
            and not edge.scope.merge_consecutive_holes
            and l1_rec.result.converged
            and l1_rec.result.physical_edges is not None
            and wm.past_seam_fault_mask is not None
        )
        if is_restart_win and not can_split_restart:
            if self._try_merge_into_held(
                st,
                abs_st,
                spec,
                l1_rec,
                r_keys,
                last_r,
                r_com,
                r_buf,
                edge.scope.restart_reread_buffer_regions,
            ):
                return
        if can_split_restart:
            self._commit_restart_past_seam(st, spec, wm, l1_rec)
        abs_st.weak_committed.add(spec.window_id)
        self._hold_new_double_window(
            st,
            abs_st,
            spec,
            l1_rec,
            dep_wait_ticks=dep_wait_ticks,
            r_keys=r_keys,
            last_r=last_r,
            deadline=deadline,
            was_probed=was_probed,
            r_com=r_com,
            r_buf=r_buf,
            reread_regions=edge.scope.restart_reread_buffer_regions,
        )

    def _handle_l1_done(
        self,
        st: PatchRunState,
        abs_st: AbsorbingPatchState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        job: DecodeJob,
        l1_rec: TierExecutionRecord,
        *,
        is_restart_win: bool,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        entry_tier = sys_inst.hierarchy.entry_tier
        sys_inst.hierarchy._emit_tier_done_events(
            sys_inst.observers,
            shot_idx=runner.shot_idx,
            tier_name=entry_tier,
            job=job,
            rec=l1_rec,
            flow_id=f"{st.patch.patch_id}:{spec.window_id}:buf->{entry_tier}",
            flow_name=f"Buffer->{entry_tier}",
            extra_payload={"escalated": False},
        )
        if l1_rec.dropped:
            runner.metrics.window_drops += 1
            self._commit_weak_l1(
                st=st,
                abs_st=abs_st,
                spec=spec,
                l1_rec=l1_rec,
                dep_wait_ticks=dep_wait_ticks,
                r_keys=r_keys,
                last_r=last_r,
                deadline=deadline,
                dropped=True,
            )
            return

        will_esc, was_probed = DecodeHierarchy.evaluate_edge_trigger(
            self.edge, job, l1_rec.result, l1_rec.finish_ticks, dropped=False
        )
        if not will_esc:
            if is_restart_win or spec.commit_end < st.patch.total_rounds:
                _require_physical_edges(entry_tier, spec.window_id, l1_rec.result)
                _apply_result_seam(wm, l1_rec.result, st.residual_dets, dropped=False)
            self._commit_weak_l1(
                st=st,
                abs_st=abs_st,
                spec=spec,
                l1_rec=l1_rec,
                dep_wait_ticks=dep_wait_ticks,
                r_keys=r_keys,
                last_r=last_r,
                deadline=deadline,
                dropped=False,
            )
            return

        self._handle_l1_escalation(
            st,
            abs_st,
            spec,
            wm,
            l1_rec,
            is_restart_win=is_restart_win,
            was_probed=was_probed,
            dep_wait_ticks=dep_wait_ticks,
            r_keys=r_keys,
            last_r=last_r,
            deadline=deadline,
        )

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Run L1 window and escalate into an absorbing strong double-window on trigger."""
        del is_rollback
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        abs_st = st.absorbing
        assert abs_st is not None
        runner.metrics.windows += 1

        last_r, t_window_arr, dep_wait_ticks, r_keys, deadline = runner.prepare_window_timing(
            st, spec, is_rollback=False
        )
        is_restart_win = spec.window_id in abs_st.restart_own_past_seam
        pin_past = (
            not is_restart_win
            and spec.start_round > 0
            and spec.start_round == spec.commit_start
            and bool(spec.depends_on)
        )
        wm = sys_inst._get_window_model(
            patch,
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
            own_past_seam=is_restart_win,
        )
        job = runner.build_decode_job(
            st,
            spec,
            wm,
            st.residual_dets,
            arrival_ticks=t_window_arr,
            deadline=deadline,
            speculation_depth=0,
        )
        runner.emit_window_flow_start(patch.patch_id, spec.window_id, t_window_arr)
        entry_rt = sys_inst.hierarchy.pools[sys_inst.hierarchy.entry_tier]
        entry_rt.submit_async(
            runner.eng,
            job,
            arrival_ticks=t_window_arr,
            on_complete=lambda l1_rec: self._handle_l1_done(
                st,
                abs_st,
                spec,
                wm,
                job,
                l1_rec,
                is_restart_win=is_restart_win,
                dep_wait_ticks=dep_wait_ticks,
                r_keys=r_keys,
                last_r=last_r,
                deadline=deadline,
            ),
        )
