"""Non-blocking sliding-window executor with ordered asynchronous reconciliation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from decsim.dem.model import WindowErrorModel
from decsim.executors.base import (
    WindowExecutor,
    _dets_with_seam,
    _extract_right_seam,
    _release_link_credit,
    _send_via_edge_link,
)
from decsim.hierarchy import DecodeHierarchy, TierEdge
from decsim.interfaces import DecodeJob
from decsim.pool import TierExecutionRecord
from decsim.shot_state import NonBlockingSlidingPatchState, PatchRunState
from decsim.windows.schemes import NonBlockingSlidingWindow, WindowSpec

if TYPE_CHECKING:
    from decsim.shot_runner import ShotRunner

__all__ = ["NonBlockingSlidingExecutor"]


class NonBlockingSlidingExecutor(WindowExecutor):
    """Non-blocking sliding window with ordered asynchronous strong-tier reconciliation.

    - Runs the sequential entry tier (L1) without stalling behind Class I soft
      escalations while gating window `k + 1` on Class II hard aborts
      (`converged=False` / timeout) so speculation never runs past an empty abort seam.
    - Reconciles strong-tier (L2) completions strictly in per-patch window order
      `k_final = 0, 1, ...`, clamping out-of-order completion timestamps to
      `>= eng.now` so PauliFrame write-port clocks remain strictly monotone.
    - Supports three clean repair modes: `"causal_ripple"` (exact bit-for-bit
      equivalence with synchronous `SlidingWindow`, replaying L1 on the true seam
      whenever `seam_mismatch` holds), `"strong_ripple"`, and `"none"`.
    """

    def __init__(self, runner: ShotRunner) -> None:
        super().__init__(runner)
        hier = runner.system.hierarchy
        self.edge: TierEdge | None = next((e for e in hier.edges if e.src == hier.entry_tier), None)
        wm = runner.system.window_manager
        assert isinstance(wm, NonBlockingSlidingWindow)
        if wm.replay_tier is not None and wm.replay_tier not in hier.pools:
            raise ValueError(
                f"NonBlockingSlidingWindow.replay_tier={wm.replay_tier!r} is not in "
                f"hierarchy tiers {sorted(hier.pools)}"
            )

    def init_patch_extras(self, st: PatchRunState) -> None:
        """Attach non-blocking sliding-window reconciliation state onto `st`."""
        st.non_blocking = NonBlockingSlidingPatchState()

    def is_dep_ready(self, st: PatchRunState, dep_wid: int) -> bool:
        """Window `k` may launch once `k - 1` is committed or produced a valid L1 seam."""
        nb = st.non_blocking
        assert nb is not None
        return dep_wid in st.committed_windows or dep_wid in nb.l1_speculatable_windows

    def _window_model_for(self, st: PatchRunState, spec: WindowSpec) -> WindowErrorModel:
        pin_past = spec.start_round > 0 and spec.start_round == spec.commit_start
        return self.runner.system._get_window_model(
            st.patch,
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
        )

    def _cancel_speculative_l2s_from(self, st: PatchRunState, start_wid: int) -> None:
        """Cancel all speculative parallel L2 jobs for windows `>= start_wid`."""
        nb = st.non_blocking
        assert nb is not None
        if self.edge is None:
            return
        nb_wm = self.runner.system.window_manager
        assert isinstance(nb_wm, NonBlockingSlidingWindow)
        strong_rt = self.runner.system.hierarchy.pools[self.edge.dst]
        now = self.runner.eng.now

        for j in sorted(list(nb.l2_speculative)):
            if j < start_wid:
                continue
            nb.l2_speculative.discard(j)
            nb.l2_spec_seam_in.pop(j, None)
            nb.l2_spec_gen[j] = nb.l2_spec_gen.get(j, 0) + 1
            cancelled_jid: int | None = None
            did_cancel = False
            if j in nb.l2_on_link:
                nb.l2_on_link.discard(j)
                strong_rt.wasted_speculative_jobs += 1
                did_cancel = True
            elif (jid := nb.l2_inflight_jid.pop(j, None)) is not None:
                cancelled_jid = jid
                did_cancel = strong_rt.cancel_async(
                    jid, now, preempt_running=nb_wm.preempt_cancelled_speculation
                )
                if did_cancel:
                    # `on_complete` will never fire after cancel_async -> release link credit now.
                    _release_link_credit(self.edge.link, now)
            elif j in nb.pending_l2_results:
                popped_rec, _, _ = nb.pending_l2_results.pop(j)
                strong_rt.wasted_speculative_jobs += 1
                strong_rt.wasted_speculative_busy_ticks += popped_rec.service_ticks
                did_cancel = True
            if did_cancel:
                nb.speculative_escalations_cancelled += 1
                if self.runner.system.observers:
                    self.runner.system._emit(
                        "speculative_cancel",
                        now,
                        {
                            "shot": self.runner.shot_idx,
                            "patch": st.patch.patch_id,
                            "stream_id": st.patch.patch_id,
                            "window_id": j,
                            "tier": self.edge.dst,
                            "job_id": cancelled_jid,
                        },
                    )

    def _finish_and_step(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        *,
        flips: tuple[int, ...],
        final_seam: frozenset[int],
        finish_ticks: int,
        link_ticks: int,
        queue_ticks: int,
        decode_ticks: int,
        final_tier: str,
        dropped: bool,
        needs_commit_final: bool,
        check_seam_delta: bool = True,
    ) -> None:
        """Finalize `spec` at a monotone timestamp, update seam state, and advance `k_final`."""
        runner = self.runner
        nb = st.non_blocking
        assert nb is not None
        pid = st.patch.patch_id
        wid = spec.window_id
        reconcile_ticks = max(runner.eng.now, finish_ticks)

        if needs_commit_final:
            f_ready, violated = runner.commit_stage.commit_final(pid, wid, flips, reconcile_ticks)
            st.frame_ready[wid] = max(st.frame_ready.get(wid, 0), f_ready)
            if violated:
                runner.handle_barrier_violation(st, spec.commit_end)

        nb.final_seam_out[wid] = final_seam
        st.committed_windows.add(wid)
        nb.spec_provisional.discard(wid)
        last_r, dep_wait_ticks, r_keys, deadline = nb.spec_timing[wid]
        holder_tier = nb.offloaded_holder_tier.pop(wid, runner.system.hierarchy.entry_tier)
        runner.finish_window_feedback(
            st=st,
            spec=spec,
            flips=flips,
            finish_ticks=reconcile_ticks,
            frame_ready_ticks=st.frame_ready.get(wid, reconcile_ticks),
            total_link_ticks=link_ticks,
            total_queue_ticks=queue_ticks,
            total_decode_ticks=decode_ticks,
            dep_wait_ticks=dep_wait_ticks,
            r_keys=r_keys,
            last_r=last_r,
            deadline=deadline,
            final_tier=final_tier,
            dropped=dropped,
            release_retention=True,
            retention_holder_tier=holder_tier,
        )
        if check_seam_delta and (final_seam ^ nb.spec_seam_out[wid]):
            nb.seam_mismatches += 1
            self._cancel_speculative_l2s_from(st, wid + 1)
        else:
            nb.active_ripple_depth = 0
        nb.k_final += 1
        # Unblock k + 1 if it waited behind a Class II hard abort (now reads final_seam_out[k]).
        runner.notify_dep_ready(st, wid)
        runner.try_launch_ready_windows(st)

    def _handle_l2_done(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        sjob: DecodeJob,
        l2_wm: WindowErrorModel,
        l2_rec: TierExecutionRecord,
        *,
        speculative: bool,
        link_dropped: bool = False,
    ) -> None:
        assert self.edge is not None
        nb = st.non_blocking
        assert nb is not None
        edge = self.edge
        wid = spec.window_id
        _release_link_credit(edge.link, l2_rec.finish_ticks)
        if nb.l2_inflight_jid.get(wid) == l2_rec.job_id:
            nb.l2_inflight_jid.pop(wid, None)
        if not link_dropped:
            self.emit_tier_done(
                edge.dst,
                sjob,
                l2_rec,
                flow_id=f"{st.patch.patch_id}:{wid}:{edge.src}->{edge.dst}",
                flow_name=f"{edge.src}->{edge.dst}",
                extra_payload={"contract": edge.contract.value},
            )
        link_t = l2_rec.link_ticks
        if speculative:
            if wid not in nb.l2_speculative:
                return
            nb.pending_l2_results[wid] = (l2_rec, l2_wm, link_t)
            if wid > nb.k_final:
                nb.out_of_order_completions += 1
                return
            self._advance_reconciliation(st)
            return

        nb.repair_inflight = False
        self._complete_head_l2(st, spec, l2_rec, l2_wm, link_t)
        self._advance_reconciliation(st)

    def _submit_l2_after_link(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        sjob: DecodeJob,
        l2_wm: WindowErrorModel,
        *,
        t_rel: int,
        t_arr: int,
        drop_link: bool,
        speculative: bool,
        spec_gen: int,
    ) -> None:
        assert self.edge is not None
        nb = st.non_blocking
        assert nb is not None
        edge = self.edge
        wid = spec.window_id
        link_t = max(0, t_arr - t_rel)
        if speculative:
            if wid not in nb.l2_speculative or nb.l2_spec_gen.get(wid) != spec_gen:
                _release_link_credit(edge.link, t_arr)
                return
            nb.l2_on_link.discard(wid)
        if drop_link:
            fake_rec = TierExecutionRecord(
                tier_name=edge.dst,
                job_id=0,
                arrival_ticks=t_arr,
                start_ticks=t_arr,
                finish_ticks=t_arr,
                queue_wait_ticks=0,
                service_ticks=0,
                link_ticks=link_t,
                dropped=True,
                result=nb.spec_l1_rec[wid].result,
                escalated=False,
            )
            self._handle_l2_done(
                st, spec, sjob, l2_wm, fake_rec, speculative=speculative, link_dropped=True
            )
            return

        strong_rt = self.runner.system.hierarchy.pools[edge.dst]
        nb.l2_inflight_jid[wid] = strong_rt.submit_async(
            self.runner.eng,
            sjob,
            arrival_ticks=t_arr,
            link_ticks=link_t,
            on_complete=lambda l2_rec: self._handle_l2_done(
                st, spec, sjob, l2_wm, l2_rec, speculative=speculative
            ),
        )

    def _dispatch_l2(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        a_in: frozenset[int],
        *,
        speculative: bool,
    ) -> None:
        assert self.edge is not None
        runner = self.runner
        nb = st.non_blocking
        assert nb is not None
        edge = self.edge
        wid = spec.window_id
        _, _, _, deadline = nb.spec_timing[wid]
        t_rel = runner.eng.now

        l2_wm = self._window_model_for(st, spec)
        sjob = runner.build_escalation_job(
            st,
            wid,
            l2_wm,
            _dets_with_seam(st.raw_dets, a_in),
            s_r=spec.start_round,
            e_r=spec.end_round,
            arrival_ticks=t_rel,
            deadline=deadline,
        )

        spec_gen = 0
        if speculative:
            spec_gen = nb.l2_spec_gen.get(wid, 0) + 1
            nb.l2_spec_gen[wid] = spec_gen
            nb.speculative_escalations_launched += 1
            nb.l2_speculative.add(wid)
            nb.l2_spec_seam_in[wid] = a_in
            if edge.link is not None:
                nb.l2_on_link.add(wid)
        else:
            nb.repair_inflight = True

        _send_via_edge_link(
            runner,
            edge,
            st.patch.patch_id,
            wid,
            sjob,
            t_rel,
            lambda t_arr, drop_link: self._submit_l2_after_link(
                st,
                spec,
                sjob,
                l2_wm,
                t_rel=t_rel,
                t_arr=t_arr,
                drop_link=drop_link,
                speculative=speculative,
                spec_gen=spec_gen,
            ),
        )

    def _complete_head_l2(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        l2_rec: TierExecutionRecord,
        l2_wm: WindowErrorModel,
        link_t: int,
    ) -> None:
        assert self.edge is not None
        nb = st.non_blocking
        assert nb is not None
        wid = spec.window_id
        l1_rec = nb.spec_l1_rec[wid]
        dropped = l2_rec.dropped
        if dropped:
            self.runner.metrics.window_drops += 1
        if dropped or l2_rec.result.timed_out or not l2_rec.result.converged:
            final_flips, final_seam, final_tier = (
                nb.spec_flips[wid],
                nb.spec_seam_out[wid],
                self.edge.src,
            )
        else:
            final_flips = l2_rec.result.logical_flips
            final_seam = _extract_right_seam(
                self.edge.dst, spec, st.patch.total_rounds, l2_wm, l2_rec.result, dropped=False
            )
            final_tier = self.edge.dst
            if self.edge.policy is not None and hasattr(self.edge.policy, "observe_outcome"):
                self.edge.policy.observe_outcome(
                    escalated=True,
                    probed=nb.spec_was_probed.get(wid, False),
                    disagreed=final_flips != l1_rec.result.logical_flips,
                )

        reconcile_ticks = max(self.runner.eng.now, l2_rec.finish_ticks)
        ooo_wait_ticks = max(0, reconcile_ticks - l2_rec.finish_ticks)
        rep_q = nb.spec_replay_queue_ticks.pop(wid, 0)
        rep_d = nb.spec_replay_decode_ticks.pop(wid, 0)
        self._finish_and_step(
            st,
            spec,
            flips=final_flips,
            final_seam=final_seam,
            finish_ticks=reconcile_ticks,
            link_ticks=l1_rec.link_ticks + link_t,
            queue_ticks=l1_rec.queue_wait_ticks + rep_q + l2_rec.queue_wait_ticks + ooo_wait_ticks,
            decode_ticks=l1_rec.service_ticks + rep_d + l2_rec.service_ticks,
            final_tier=final_tier,
            dropped=dropped,
            needs_commit_final=True,
        )

    def _handle_replay_done(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        rjob: DecodeJob,
        rep_rec: TierExecutionRecord,
        *,
        replay_tier: str,
        a_in_final: frozenset[int],
    ) -> None:
        sys_inst = self.runner.system
        nb = st.non_blocking
        assert nb is not None
        wid = spec.window_id
        self.emit_tier_done(
            replay_tier,
            rjob,
            rep_rec,
            flow_id=f"{st.patch.patch_id}:{wid}:ripple->{replay_tier}",
            flow_name=f"Ripple->{replay_tier}",
            extra_payload={"replay": True},
        )
        nb.repair_inflight = False
        if rep_rec.dropped:
            self.runner.metrics.window_drops += 1
        will_esc = False
        was_probed = False
        # Never re-escalate L2 -> L2 if replay_tier is already the strong destination tier.
        if self.edge is not None and not rep_rec.dropped and replay_tier != self.edge.dst:
            will_esc, was_probed = DecodeHierarchy.evaluate_edge_trigger(
                self.edge, rjob, rep_rec.result, rep_rec.finish_ticks, dropped=False
            )
            if not rep_rec.result.converged or rep_rec.result.timed_out:
                will_esc = True
        if will_esc and self.edge is not None:
            sys_inst.hierarchy.pools[sys_inst.hierarchy.entry_tier].escalations_out += 1
            nb.escalations += 1
            nb.spec_was_probed[wid] = was_probed
            nb.spec_replay_queue_ticks[wid] = rep_rec.queue_wait_ticks
            nb.spec_replay_decode_ticks[wid] = rep_rec.service_ticks
            self._dispatch_l2(st, spec, a_in_final, speculative=False)
            return

        rep_seam = _extract_right_seam(
            replay_tier, spec, st.patch.total_rounds, wm, rep_rec.result, dropped=rep_rec.dropped
        )
        l1_rec = nb.spec_l1_rec[wid]
        self._finish_and_step(
            st,
            spec,
            flips=rep_rec.result.logical_flips,
            final_seam=rep_seam,
            finish_ticks=rep_rec.finish_ticks,
            link_ticks=l1_rec.link_ticks + rep_rec.link_ticks,
            queue_ticks=l1_rec.queue_wait_ticks + rep_rec.queue_wait_ticks,
            decode_ticks=l1_rec.service_ticks + rep_rec.service_ticks,
            final_tier=replay_tier,
            dropped=rep_rec.dropped,
            needs_commit_final=True,
        )
        self._advance_reconciliation(st)

    def _dispatch_shadow_replay(
        self, st: PatchRunState, spec: WindowSpec, a_in_final: frozenset[int]
    ) -> None:
        runner = self.runner
        sys_inst = runner.system
        nb = st.non_blocking
        assert nb is not None
        nb_wm = sys_inst.window_manager
        assert isinstance(nb_wm, NonBlockingSlidingWindow)
        replay_tier = nb_wm.replay_tier or sys_inst.hierarchy.entry_tier
        replay_rt = sys_inst.hierarchy.pools[replay_tier]
        wid = spec.window_id
        _, _, _, deadline = nb.spec_timing[wid]
        wm = self._window_model_for(st, spec)
        rjob = runner.build_decode_job(
            st,
            spec,
            wm,
            _dets_with_seam(st.raw_dets, a_in_final),
            arrival_ticks=runner.eng.now,
            deadline=deadline,
            speculation_depth=0,
        )
        nb.repair_inflight = True
        nb.ripple_replays += 1
        replay_rt.submit_async(
            runner.eng,
            rjob,
            arrival_ticks=runner.eng.now,
            on_complete=lambda rep_rec: self._handle_replay_done(
                st,
                spec,
                wm,
                rjob,
                rep_rec,
                replay_tier=replay_tier,
                a_in_final=a_in_final,
            ),
        )

    def _consume_pending_l2(
        self, st: PatchRunState, spec: WindowSpec, a_in_final: frozenset[int]
    ) -> bool:
        """Consume a completed out-of-order speculative L2 result for `spec` if present."""
        nb = st.non_blocking
        assert nb is not None
        k = spec.window_id
        if k not in nb.pending_l2_results:
            return False
        l2_rec, l2_wm, link_t = nb.pending_l2_results.pop(k)
        nb.l2_speculative.discard(k)
        spec_in = nb.l2_spec_seam_in.pop(k, frozenset())
        if spec_in != a_in_final:
            if self.edge is not None:
                s_pool = self.runner.system.hierarchy.pools[self.edge.dst]
                s_pool.wasted_speculative_jobs += 1
                s_pool.wasted_speculative_busy_ticks += l2_rec.service_ticks
            nb.speculative_escalations_cancelled += 1
            return True
        nb.speculative_escalation_hits += 1
        self._complete_head_l2(st, spec, l2_rec, l2_wm, link_t)
        return True

    def _advance_reconciliation(self, st: PatchRunState) -> None:
        nb = st.non_blocking
        assert nb is not None
        if nb.repair_inflight:
            return
        nb_wm = self.runner.system.window_manager
        assert isinstance(nb_wm, NonBlockingSlidingWindow)

        while nb.k_final < len(st.plans):
            k = nb.k_final
            if k not in nb.l1_done_windows:
                break
            spec = st.plans_by_id[k]
            a_in_final = nb.final_seam_out.get(k - 1, frozenset()) if k > 0 else frozenset()
            used_in = nb.l1_used_seam_in.get(k, frozenset())
            seam_mismatch = bool(a_in_final ^ used_in) and nb_wm.repair_mode != "none"

            if self._consume_pending_l2(st, spec, a_in_final):
                continue

            if k in nb.l2_inflight_jid or k in nb.l2_on_link:
                if k in nb.l2_speculative and nb.l2_spec_seam_in.get(k, frozenset()) != a_in_final:
                    self._cancel_speculative_l2s_from(st, k)
                    continue
                break

            # On a seam mismatch, L1's prior output AND escalation decision were computed
            # on a stale input seam: causal_ripple MUST replay L1 on `a_in_final` first!
            if seam_mismatch:
                nb.active_ripple_depth += 1
                if nb.active_ripple_depth > nb.max_ripple_depth:
                    nb.max_ripple_depth = nb.active_ripple_depth
                if nb_wm.repair_mode == "strong_ripple" and self.edge is not None:
                    nb.ripple_replays += 1
                    self._dispatch_l2(st, spec, a_in_final, speculative=False)
                else:
                    self._dispatch_shadow_replay(st, spec, a_in_final)
                break

            if nb.spec_escalated[k] and self.edge is not None:
                self._dispatch_l2(st, spec, a_in_final, speculative=False)
                break

            l1_rec = nb.spec_l1_rec[k]
            reconcile_ticks = max(self.runner.eng.now, l1_rec.finish_ticks)
            hol_wait = max(0, reconcile_ticks - l1_rec.finish_ticks)
            self._finish_and_step(
                st,
                spec,
                flips=nb.spec_flips[k],
                final_seam=nb.spec_seam_out[k],
                finish_ticks=reconcile_ticks,
                link_ticks=l1_rec.link_ticks,
                queue_ticks=l1_rec.queue_wait_ticks + hol_wait,
                decode_ticks=l1_rec.service_ticks,
                final_tier=self.runner.system.hierarchy.entry_tier,
                dropped=nb.spec_dropped[k],
                needs_commit_final=(k in nb.spec_provisional),
                check_seam_delta=False,
            )

    def _maybe_launch_speculative_l2(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        a_in: frozenset[int],
        *,
        will_esc: bool,
    ) -> None:
        nb = st.non_blocking
        assert nb is not None
        nb_wm = self.runner.system.window_manager
        assert isinstance(nb_wm, NonBlockingSlidingWindow)
        if (
            will_esc
            and spec.window_id > nb.k_final
            and self.edge is not None
            and nb_wm.parallel_escalation_max_utilization is not None
        ):
            strong_rt = self.runner.system.hierarchy.pools[self.edge.dst]
            if strong_rt.instantaneous_utilization < nb_wm.parallel_escalation_max_utilization:
                self._dispatch_l2(st, spec, a_in, speculative=True)

    def _record_l1_completion(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        l1_rec: TierExecutionRecord,
        a_in: frozenset[int],
        will_esc: bool,
        was_probed: bool,
    ) -> None:
        """Record L1 provisional outcome, offload primary pins if enabled, and trigger next step."""
        runner = self.runner
        sys_inst = runner.system
        nb = st.non_blocking
        assert nb is not None
        nb_wm = sys_inst.window_manager
        assert isinstance(nb_wm, NonBlockingSlidingWindow)
        wid = spec.window_id
        entry_tier = sys_inst.hierarchy.entry_tier

        l1_seam_valid = (
            not l1_rec.dropped and not l1_rec.result.timed_out and l1_rec.result.converged
        )
        a_spec = _extract_right_seam(
            entry_tier, spec, st.patch.total_rounds, wm, l1_rec.result, dropped=l1_rec.dropped
        )
        prov_flips = (
            l1_rec.result.logical_flips
            if l1_seam_valid
            else tuple(0 for _ in l1_rec.result.logical_flips)
        )

        nb.spec_seam_out[wid] = a_spec
        nb.spec_flips[wid] = prov_flips
        nb.spec_escalated[wid] = will_esc
        nb.spec_was_probed[wid] = was_probed
        nb.spec_dropped[wid] = bool(l1_rec.dropped)
        nb.spec_l1_rec[wid] = l1_rec
        nb.l1_done_windows.add(wid)
        nb.k_spec = max(nb.k_spec, wid + 1)
        nb.max_unreconciled_gap = max(nb.max_unreconciled_gap, nb.k_spec - nb.k_final)

        in_mismatch = (
            wid > 0
            and (wid - 1) < nb.k_final
            and nb.l1_used_seam_in[wid] != nb.final_seam_out.get(wid - 1, frozenset())
            and nb_wm.repair_mode != "none"
        )
        is_prov = will_esc or (wid > nb.k_final) or in_mismatch
        if is_prov:
            nb.spec_provisional.add(wid)
        p_ready = runner.commit_stage.commit_provisional(
            st.patch.patch_id, wid, prov_flips, l1_rec.finish_ticks, escalated=is_prov
        )
        st.frame_ready[wid] = max(st.frame_ready.get(wid, 0), p_ready)
        if will_esc:
            sys_inst.hierarchy.pools[entry_tier].escalations_out += 1
            nb.escalations += 1

        if nb_wm.eager_primary_release and is_prov and self.edge is not None:
            _, _, r_keys, _ = nb.spec_timing[wid]
            offloaded = self.offload_primary_pins_if_shadow(
                st, wid, r_keys, l1_rec.finish_ticks, dst_tier=self.edge.dst
            )
            if offloaded is not None:
                nb.offloaded_holder_tier[wid] = offloaded

        # Only unblock L1(k + 1) immediately when L1(k) produced a converged seam
        # (never speculate past a Class II hard-abort empty seam!).
        if l1_seam_valid or self.edge is None:
            nb.l1_speculatable_windows.add(wid)
            runner.notify_dep_ready(st, wid)
            runner.try_launch_ready_windows(st)

        self._maybe_launch_speculative_l2(st, spec, a_in, will_esc=will_esc)
        self._advance_reconciliation(st)

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Launch sequential L1 window immediately using provisional or finalized seam."""
        del is_rollback
        runner = self.runner
        sys_inst = runner.system
        nb = st.non_blocking
        assert nb is not None
        pid = st.patch.patch_id
        wid = spec.window_id
        runner.metrics.windows += 1

        ctx = runner.prepare_window_timing(st, spec, is_rollback=False)
        nb.spec_timing[wid] = (ctx.last_r, ctx.dep_wait_ticks, ctx.r_keys, ctx.deadline)

        a_in: frozenset[int]
        if wid == 0:
            a_in = frozenset()
        elif (wid - 1) < nb.k_final:
            a_in = nb.final_seam_out.get(wid - 1, frozenset())
        else:
            a_in = nb.spec_seam_out.get(wid - 1, frozenset())
        nb.l1_used_seam_in[wid] = a_in

        wm = self._window_model_for(st, spec)
        job = runner.build_decode_job(
            st,
            spec,
            wm,
            _dets_with_seam(st.raw_dets, a_in),
            arrival_ticks=ctx.t_window_arr,
            deadline=ctx.deadline,
            speculation_depth=max(0, wid - nb.k_final),
        )
        runner.emit_window_flow_start(pid, wid, ctx.t_window_arr)
        entry_tier = sys_inst.hierarchy.entry_tier
        entry_rt = sys_inst.hierarchy.pools[entry_tier]

        def _on_l1_done(l1_rec: TierExecutionRecord) -> None:
            self.emit_tier_done(
                entry_tier,
                job,
                l1_rec,
                flow_id=f"{pid}:{wid}:buf->{entry_tier}",
                flow_name=f"Buffer->{entry_tier}",
                extra_payload={"escalated": False},
            )
            will_esc = False
            was_probed = False
            if l1_rec.dropped:
                runner.metrics.window_drops += 1
            elif self.edge is not None:
                will_esc, was_probed = DecodeHierarchy.evaluate_edge_trigger(
                    self.edge, job, l1_rec.result, l1_rec.finish_ticks, dropped=False
                )
                if not l1_rec.result.converged or l1_rec.result.timed_out:
                    will_esc = True
            self._record_l1_completion(st, spec, wm, l1_rec, a_in, will_esc, was_probed)

        entry_rt.submit_async(
            runner.eng,
            job,
            arrival_ticks=ctx.t_window_arr,
            on_complete=_on_l1_done,
        )
