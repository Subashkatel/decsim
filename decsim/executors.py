"""Strategy executors for `ShotRunner` (Sliding, Adaptive, Parallel, Absorbing, Speculative)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.escalation.scopes import DoubleWindow, EscalationSlice
from decsim.hierarchy import DecodeHierarchy, HierarchyOutcome, TierEdge
from decsim.interfaces import DecodeJob, TransferItem
from decsim.observe.metrics import LatencyBreakdown
from decsim.pool import TierExecutionRecord
from decsim.shot_state import (
    AbsorbingPatchState,
    HeldDoubleWindow,
    PatchRunState,
    SpeculativePatchState,
)
from decsim.windows.schemes import (
    AdaptiveWindow,
    ParallelWindow,
    SpeculativeVerifier,
    SpeculativeWindow,
    WindowSpec,
)
from decsim.workloads.workloads import PatchStream

if TYPE_CHECKING:
    from decsim.shot_runner import ShotRunner


# ---------------------------------------------------------------------------
# Strategy Executors (`WindowExecutor` ABC + 5 Concrete Strategies)
# ---------------------------------------------------------------------------


class WindowExecutor(ABC):
    """Strategy interface encapsulating windowing/seam/escalation semantics."""

    use_seam_prop: bool = True

    def __init__(self, runner: ShotRunner) -> None:
        self.runner = runner

    def init_patch_plans(self, patch: PatchStream) -> list[WindowSpec]:
        """Build initial `WindowSpec` list for `patch`."""
        return self.runner.system.window_manager.plan_windows(patch.total_rounds)

    def init_patch_extras(self, st: PatchRunState) -> None:
        """Attach optional mode-specific state onto `st`."""
        del st

    def on_patch_progress(self, st: PatchRunState) -> None:
        """Release any held escalations/windows before trying new launches."""
        self.runner.try_release_held_escalations(st)

    def can_launch_more(self, st: PatchRunState) -> bool:
        """Return False if strategy-specific concurrency/cooldown blocks launching."""
        del st
        return True

    def is_absorbed(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` was absorbed by an earlier strong region."""
        del st, wid
        return False

    def is_rollback_launch(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` is being re-launched after a speculative squash."""
        del st, wid
        return False

    def is_stale_feedback(self, st: PatchRunState, wid: int, spec_gen: int | None) -> bool:
        """Return True if an async feedback callback belongs to a squashed generation."""
        del st, wid, spec_gen
        return False

    def record_window_metrics(
        self, st: PatchRunState, wid: int, bd: LatencyBreakdown, is_dl_miss: bool
    ) -> None:
        """Record completed window metrics (overridden by SpeculativeExecutor)."""
        del st, wid
        self.runner.breakdowns.append(bd)
        self.runner.latencies_us.append(bd.total_us)
        if is_dl_miss:
            self.runner.metrics.dl_misses += 1

    def finalize_patch(self, st: PatchRunState) -> None:
        """Post-`eng.run()` strategy finalization (e.g., speculative metric flush)."""
        del st

    @abstractmethod
    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Build `WindowErrorModel` & `DecodeJob` and submit `spec` to the hierarchy."""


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
            # Preserve already-committed past seam on forward sliding windows:
            # window k-1 already pinned commit_start in `residual_dets`.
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

    def _on_provisional_hook(
        self, st: PatchRunState, spec: WindowSpec, l1_rec: TierExecutionRecord
    ) -> None:
        del st, spec, l1_rec

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_wm = outcome.final_job.window_model
        if self.use_seam_prop and final_wm is not None and spec.commit_end < st.patch.total_rounds:
            if (
                not outcome.dropped
                and not outcome.final_result.timed_out
                and outcome.final_result.physical_edges is None
            ):
                raise ValueError(
                    f"Decoder on tier {outcome.final_tier!r} returned physical_edges=None "
                    f"on non-final window {spec.window_id} (commit_end={spec.commit_end} < "
                    f"total_rounds={st.patch.total_rounds}). Window seam propagation requires "
                    "physical fault selections (`physical_edges`) to propagate boundary "
                    "defects cleanly. Either return `physical_edges` from your decoder "
                    "or run whole-shot decoding (`SlidingWindow("
                    "commit_rounds=total_rounds, buffer_rounds=0)`)."
                )
            if outcome.final_result.physical_edges is not None:
                final_wm.apply_commit_seam(outcome.final_result.physical_edges, st.residual_dets)
        st.committed_windows.add(spec.window_id)

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Build a sliding/parallel window job and dispatch it to the hierarchy."""
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        pid = patch.patch_id
        runner.metrics.windows += 1

        last_r, t_window_arr, dep_wait_ticks, r_keys, deadline = runner.prepare_window_timing(
            st, spec, is_rollback=is_rollback
        )
        wm, src_dets = self._build_window_model_and_dets(st, spec)
        job = runner.build_decode_job(
            st,
            spec,
            wm,
            src_dets,
            arrival_ticks=t_window_arr,
            deadline=deadline,
            speculation_depth=0,
        )

        def _await_slice(
            esc: EscalationSlice | None, t_esc: int, resume_fn: Callable[[int], None]
        ) -> None:
            s_r, e_r, _, _ = self._resolve_slice_bounds(patch, spec, esc, count_redecode=False)
            if all(r in st.landed_rounds for r in range(s_r, e_r)):
                resume_fn(t_esc)
            else:
                st.held_escalations.append((s_r, e_r, t_esc, resume_fn))

        def _slice_builder(esc: EscalationSlice) -> DecodeJob:
            s_r, e_r, cs_r, ce_r = self._resolve_slice_bounds(patch, spec, esc, count_redecode=True)
            if not all(r in st.landed_rounds for r in range(s_r, e_r)):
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

        def _on_provisional(l1_rec: TierExecutionRecord, will_escalate: bool) -> None:
            p_ready = runner.commit_stage.commit_provisional(
                pid,
                spec.window_id,
                l1_rec.result.logical_flips,
                l1_rec.finish_ticks,
                escalated=will_escalate,
            )
            st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)
            self._on_provisional_hook(st, spec, l1_rec)

        def _on_final(outcome: HierarchyOutcome) -> None:
            if outcome.dropped:
                runner.metrics.window_drops += 1
            if outcome.escalated_tiers:
                f_ready, _ = runner.commit_stage.commit_final(
                    pid,
                    spec.window_id,
                    outcome.final_result.logical_flips,
                    outcome.finish_ticks,
                )
                st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), f_ready)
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
            )

        runner.emit_window_flow_start(pid, spec.window_id, t_window_arr)
        sys_inst.hierarchy.submit_window_async(
            runner.eng,
            job,
            arrival_ticks=t_window_arr,
            shot_idx=runner.shot_idx,
            slice_builder=_slice_builder,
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
        del esc
        pw = self.runner.system.window_manager
        assert isinstance(pw, ParallelWindow)
        if spec.kind == "parallel_a":
            if count_redecode:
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
        else:
            s_r, e_r = spec.commit_start, spec.commit_end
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
        has_right_a = len(spec.depends_on) == 2
        wm = self.runner.system._get_window_model(
            st.patch,
            spec.commit_start,
            spec.commit_end,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=True,
            pin_future_face=has_right_a,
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
            pin_past_face=True,
            pin_future_face=(len(spec.depends_on) == 2),
            own_past_seam=False,
        )
        return ewm, st.residual_dets

    def _on_final_seam_and_plan_hook(
        self, st: PatchRunState, spec: WindowSpec, outcome: HierarchyOutcome
    ) -> None:
        final_wm = outcome.final_job.window_model
        if spec.kind == "parallel_a" and final_wm is not None:
            if (
                not outcome.dropped
                and not outcome.final_result.timed_out
                and outcome.final_result.physical_edges is None
            ):
                raise ValueError(
                    f"Decoder on tier {outcome.final_tier!r} returned physical_edges=None "
                    f"on ParallelWindow Layer A window {spec.window_id}. Skoric seam "
                    "propagation requires `physical_edges`."
                )
            if outcome.final_result.physical_edges is not None:
                final_wm.apply_commit_seam(outcome.final_result.physical_edges, st.residual_dets)
        st.committed_windows.add(spec.window_id)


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
        edge = self.edge
        dst_rt = sys_inst.hierarchy.pools[edge.dst]

        for h in abs_st.held_double_windows:
            if h.launched:
                continue
            s0, s1 = h.strong_start, h.strong_end
            if not all(r in st.landed_rounds for r in range(s0, s1)):
                continue
            if h.restart_wid is not None and h.restart_wid not in abs_st.weak_committed:
                continue
            h.launched = True
            pin_past = s0 > 0
            pin_future = h.restart_wid is not None
            swm = sys_inst._get_window_model(
                patch,
                s0,
                s1,
                s0,
                s1,
                pin_past_face=pin_past,
                pin_future_face=pin_future,
            )
            t_rel = max(runner.eng.now, h.t_esc)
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
                f_ready, _ = runner.commit_stage.commit_final(
                    pid, h.owner_wid, fb_res.logical_flips, _t_arr_l2
                )
                st.frame_ready[h.owner_wid] = max(st.frame_ready.get(h.owner_wid, 0), f_ready)
                st.committed_windows.add(h.owner_wid)
                runner.finish_window_feedback(
                    st=st,
                    spec=h.spec,
                    flips=fb_res.logical_flips,
                    finish_ticks=_t_arr_l2,
                    frame_ready_ticks=st.frame_ready[h.owner_wid],
                    total_link_ticks=link_t_inter,
                    total_queue_ticks=h.l1_rec.queue_wait_ticks + hold_wait,
                    total_decode_ticks=h.l1_rec.service_ticks,
                    dep_wait_ticks=h.dep_wait_ticks,
                    r_keys=h.r_keys,
                    last_r=h.last_r,
                    deadline=h.deadline,
                    final_tier=edge.src,
                    dropped=True,
                    barrier_span=(h.strong_start, h.strong_end),
                )
                return

            def _on_l2_done(l2_rec: TierExecutionRecord) -> None:
                if edge.link is not None and hasattr(edge.link, "release_credit"):
                    edge.link.release_credit(l2_rec.finish_ticks, 1)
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
                        disagreed = final_flips != h.l1_rec.result.logical_flips
                        edge.policy.observe_outcome(
                            escalated=True,
                            probed=h.was_probed,
                            disagreed=disagreed,
                        )
                f_ready, _ = runner.commit_stage.commit_final(
                    pid, h.owner_wid, final_flips, l2_rec.finish_ticks
                )
                st.frame_ready[h.owner_wid] = max(st.frame_ready.get(h.owner_wid, 0), f_ready)
                st.committed_windows.add(h.owner_wid)
                runner.finish_window_feedback(
                    st=st,
                    spec=h.spec,
                    flips=final_flips,
                    finish_ticks=l2_rec.finish_ticks,
                    frame_ready_ticks=st.frame_ready[h.owner_wid],
                    total_link_ticks=link_t_inter,
                    total_queue_ticks=(
                        h.l1_rec.queue_wait_ticks + l2_rec.queue_wait_ticks + hold_wait
                    ),
                    total_decode_ticks=h.l1_rec.service_ticks + l2_rec.service_ticks,
                    dep_wait_ticks=h.dep_wait_ticks,
                    r_keys=h.r_keys,
                    last_r=h.last_r,
                    deadline=h.deadline,
                    final_tier=final_tier_name,
                    dropped=l2_rec.dropped,
                    barrier_span=(h.strong_start, h.strong_end),
                )

            dst_rt.submit_async(
                runner.eng,
                sjob,
                arrival_ticks=_t_arr_l2,
                link_ticks=link_t_inter,
                on_complete=_on_l2_done,
            )

        if edge.link is None:
            _dispatch_l2(t_rel, False)
        else:
            l_item = TransferItem(
                item_id=h.owner_wid,
                flow_id=f"{pid}:{edge.src}->{edge.dst}",
                arrival_ticks=t_rel,
                size_bits=max(1, int(sjob.syndrome.size)),
                header_bits=64,
            )
            edge.link.send(l_item, t_rel, lambda _it, _ta, _dr: _dispatch_l2(_ta, _dr))

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Run L1 window and escalate into an absorbing strong double-window on trigger."""
        del is_rollback
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        pid = patch.patch_id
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
        runner.emit_window_flow_start(pid, spec.window_id, t_window_arr)
        entry_rt = sys_inst.hierarchy.pools[sys_inst.hierarchy.entry_tier]
        edge = self.edge

        def _on_l1_done(l1_rec: TierExecutionRecord) -> None:
            assert isinstance(edge.scope, DoubleWindow)
            if l1_rec.dropped:
                # Structural BUG-2 fix: dropped L1 jobs NEVER escalate or inflate escalations_out!
                runner.metrics.window_drops += 1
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
                    dropped=True,
                )
                return

            will_esc, was_probed = DecodeHierarchy.evaluate_edge_trigger(
                edge, job, l1_rec.result, l1_rec.finish_ticks, dropped=False
            )
            if not will_esc:
                if is_restart_win or spec.commit_end < patch.total_rounds:
                    if not l1_rec.result.timed_out and l1_rec.result.physical_edges is None:
                        raise ValueError(
                            f"Decoder on tier {sys_inst.hierarchy.entry_tier!r} returned "
                            f"physical_edges=None on non-final window {spec.window_id}."
                        )
                    wm.apply_commit_seam(l1_rec.result.physical_edges, st.residual_dets)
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
                    dropped=False,
                )
                return

            # Back-to-back restart escalation: commit ONLY past-seam faults cleanly
            if (
                is_restart_win
                and l1_rec.result.physical_edges is not None
                and wm.past_seam_fault_mask is not None
            ):
                past_sel = (
                    np.asarray(l1_rec.result.physical_edges, dtype=np.uint8)
                    & wm.past_seam_fault_mask
                ).astype(np.uint8)
                if past_sel.any():
                    local_flips = (wm.check_matrix @ past_sel) % 2
                    for ld in np.flatnonzero(local_flips):
                        st.residual_dets[int(wm.global_detector_ids[int(ld)])] ^= 1
                past_flips = tuple(int(x) for x in ((wm.owned_observable_matrix @ past_sel) % 2))
                runner.shot_frame.commit(
                    pid,
                    (spec.window_id, "past_seam"),
                    past_flips,
                    l1_rec.finish_ticks,
                    provisional=False,
                )
            abs_st.weak_committed.add(spec.window_id)
            entry_rt.escalations_out += 1

            r_com = max(1, spec.commit_end - spec.commit_start)
            r_buf = edge.scope.buffer_rounds
            strong_start = spec.commit_start
            strong_end = min(patch.total_rounds, strong_start + r_com + 2 * r_buf)
            later = [w for w in st.plans if w.window_id > spec.window_id]
            for w in later:
                if w.commit_start < strong_end:
                    abs_st.absorbed_windows.add(w.window_id)
                    strong_end = max(strong_end, w.commit_end)
            rw: WindowSpec | None = None
            if strong_end < patch.total_rounds:
                for w in later:
                    if w.window_id not in abs_st.absorbed_windows and w.commit_start == strong_end:
                        rw = w
                        break
            if rw is not None:
                reread = edge.scope.restart_reread_buffer_regions * r_buf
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

            zeros = tuple(0 for _ in l1_rec.result.logical_flips)
            p_ready = runner.commit_stage.commit_provisional(
                pid,
                spec.window_id,
                zeros,
                l1_rec.finish_ticks,
                escalated=True,
            )
            st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)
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
                )
            )
            self._try_release_held_double_windows(st)
            runner.try_launch_ready_windows(st)

        entry_rt.submit_async(
            runner.eng,
            job,
            arrival_ticks=t_window_arr,
            on_complete=_on_l1_done,
        )


class SpeculativeExecutor(WindowExecutor):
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

    @staticmethod
    def _causal_dets(st: PatchRunState, up_to_wid: int) -> np.ndarray:
        """Return `raw_dets` XORed strictly with applied seams of windows `< up_to_wid`."""
        sp = st.speculative
        assert sp is not None
        dets = st.raw_dets.copy()
        for j in sorted(sp.spec_applied_seam):
            if j < up_to_wid:
                s_wm, s_edges = sp.spec_applied_seam[j]
                s_wm.apply_commit_seam(s_edges, dets)
        return dets

    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Dispatch speculative window `spec`, verify causal seams, and squash on mismatch."""
        runner = self.runner
        sys_inst = runner.system
        patch = st.patch
        pid = patch.patch_id
        sp = st.speculative
        assert sp is not None

        last_r, t_window_arr, dep_wait_ticks, r_keys, deadline = runner.prepare_window_timing(
            st, spec, is_rollback=is_rollback
        )
        my_spec_gen = sp.spec_gen.get(spec.window_id, 0)
        pin_past = spec.start_round > 0 and spec.start_round == spec.commit_start
        wm = sys_inst._get_window_model(
            patch,
            spec.start_round,
            spec.end_round,
            spec.commit_start,
            spec.commit_end,
            pin_past_face=pin_past,
        )
        src_dets = self._causal_dets(st, spec.window_id)
        job = runner.build_decode_job(
            st,
            spec,
            wm,
            src_dets,
            arrival_ticks=t_window_arr,
            deadline=deadline,
            speculation_depth=spec.window_id,
        )

        speculated_syn = tuple(int(b) & 1 for b in job.syndrome)
        sp.verifier.register(
            spec.window_id,
            pid,
            predicted_boundary=speculated_syn,
            speculation_depth=spec.window_id,
            entangled_patches=patch.entangled_with,
            unconfirmed_input=(
                spec.window_id > 0 and (spec.window_id - 1) not in st.committed_windows
            ),
        )

        def _resolve_bounds(esc: EscalationSlice | None) -> tuple[int, int, int, int]:
            if esc is not None:
                s_r, e_r = esc.start_round, esc.end_round
                cs_r, ce_r = esc.commit_start, esc.commit_end
                if spec.start_round == spec.commit_start > 0:
                    s_r = max(s_r, cs_r)
            else:
                s_r, e_r = spec.start_round, spec.end_round
                cs_r, ce_r = spec.commit_start, spec.commit_end
            e_r = min(e_r, patch.total_rounds)
            ce_r = min(ce_r, e_r)
            return s_r, e_r, cs_r, ce_r

        def _await_slice(
            esc: EscalationSlice | None, t_esc: int, resume_fn: Callable[[int], None]
        ) -> None:
            s_r, e_r, _, _ = _resolve_bounds(esc)
            if all(r in st.landed_rounds for r in range(s_r, e_r)):
                resume_fn(t_esc)
            else:
                st.held_escalations.append((s_r, e_r, t_esc, resume_fn))

        def _slice_builder(esc: EscalationSlice) -> DecodeJob:
            s_r, e_r, cs_r, ce_r = _resolve_bounds(esc)
            if not all(r in st.landed_rounds for r in range(s_r, e_r)):
                raise RuntimeError(
                    f"Causality violation on patch {pid!r} window "
                    f"{spec.window_id}: requested rounds [{s_r}, {e_r}) before all "
                    "rounds landed from QPU."
                )
            esc_pin = s_r > 0 and s_r == cs_r
            ewm = sys_inst._get_window_model(patch, s_r, e_r, cs_r, ce_r, pin_past_face=esc_pin)
            esrc = self._causal_dets(st, spec.window_id) if esc_pin else st.raw_dets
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

        def _on_provisional(l1_rec: TierExecutionRecord, will_escalate: bool) -> None:
            if my_spec_gen != sp.spec_gen.get(spec.window_id, 0):
                return
            p_ready = runner.commit_stage.commit_provisional(
                pid,
                spec.window_id,
                l1_rec.result.logical_flips,
                l1_rec.finish_ticks,
                escalated=will_escalate,
            )
            st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), p_ready)

        def _on_final(outcome: HierarchyOutcome) -> None:
            if my_spec_gen != sp.spec_gen.get(spec.window_id, 0):
                return
            if outcome.dropped:
                runner.metrics.window_drops += 1
            if outcome.escalated_tiers:
                f_ready, _ = runner.commit_stage.commit_final(
                    pid,
                    spec.window_id,
                    outcome.final_result.logical_flips,
                    outcome.finish_ticks,
                )
                st.frame_ready[spec.window_id] = max(st.frame_ready.get(spec.window_id, 0), f_ready)
            final_wm = outcome.final_job.window_model
            if final_wm is not None and spec.commit_end < patch.total_rounds:
                if (
                    not outcome.dropped
                    and not outcome.final_result.timed_out
                    and outcome.final_result.physical_edges is None
                ):
                    raise ValueError(
                        f"Decoder on tier {outcome.final_tier!r} returned physical_edges=None "
                        f"on non-final window {spec.window_id}."
                    )
                if outcome.final_result.physical_edges is not None:
                    sp.spec_applied_seam[spec.window_id] = (
                        final_wm,
                        outcome.final_result.physical_edges.copy(),
                    )
                else:
                    sp.spec_applied_seam.pop(spec.window_id, None)
            st.committed_windows.add(spec.window_id)

            # Causal-cone verification & full rollback of all later launched windows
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
                    rb_pen = runner.shot_frame.rollback_penalty_ticks
                    if rb_pen > 0:
                        runner.metrics.stall_ticks += rb_pen
                        sp.rollback_ticks += rb_pen
                    for w_sq in [w for w in later_launched if w >= w_chk]:
                        sp.spec_applied_seam.pop(w_sq, None)
                        runner.commit_stage.reset_window(pid, w_sq)
                        sp.spec_gen[w_sq] = sp.spec_gen.get(w_sq, 0) + 1
                        st.launched_windows.discard(w_sq)
                        st.committed_windows.discard(w_sq)
                        st.frame_ready.pop(w_sq, None)
                        sp.spec_window_metrics.pop(w_sq, None)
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
                    break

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
                spec_gen=my_spec_gen,
            )

        runner.emit_window_flow_start(pid, spec.window_id, t_window_arr)
        sys_inst.hierarchy.submit_window_async(
            runner.eng,
            job,
            arrival_ticks=t_window_arr,
            shot_idx=runner.shot_idx,
            slice_builder=_slice_builder,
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
