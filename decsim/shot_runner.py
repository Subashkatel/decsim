"""Shared continuous-time discrete-event `ShotRunner` for `System._run_single_shot()`.

Separates the shared discrete-event QPU/link/buffer/barrier/feedback lifecycle
(`ShotRunner`) from typed runtime state (`shot_state.py`) and windowing strategy
executors (`executors.py`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.buffers.aqm import NoAQM
from decsim.buffers.buffers import SyndromeBuffer
from decsim.controller.controller import Controller
from decsim.dem.model import TimingCatalog, WindowErrorModel
from decsim.engine import Engine, ticks_to_us, us_to_ticks
from decsim.escalation.scopes import DoubleWindow
from decsim.executors import (
    AbsorbingDoubleWindowExecutor,
    AdaptiveSlidingExecutor,
    NonBlockingSlidingExecutor,
    ParallelExecutor,
    SlidingExecutor,
    SpeculativeExecutor,
    WindowExecutor,
)
from decsim.hierarchy import CommitStage
from decsim.interfaces import BufferUnit, DecodeJob, TransferItem
from decsim.observe.metrics import LatencyBreakdown
from decsim.pauli_frame.frame import PauliFrame
from decsim.pool import _buf_has_room
from decsim.shot_state import (
    NonBlockingSlidingTotals,
    PatchRunState,
    ShotMetrics,
    SpeculationTotals,
    StalledRound,
    _erased_detectors_to_edges,
    _sys_buf_occupancy,
)
from decsim.windows.schemes import (
    AdaptiveWindow,
    NonBlockingSlidingWindow,
    ParallelWindow,
    SpeculativeWindow,
    WindowSpec,
)
from decsim.workloads.workloads import Workload

if TYPE_CHECKING:
    from decsim.system import System


# ---------------------------------------------------------------------------
# Shared Discrete-Event ShotRunner
# ---------------------------------------------------------------------------


class ShotRunner:
    """Executes one complete continuous-time discrete-event QEC shot."""

    def __init__(
        self,
        *,
        system: System,
        workload: Workload,
        patch_samples: dict[str, tuple[np.ndarray, np.ndarray]],
        shot_idx: int,
        global_shot_idx: int,
        latencies_us: list[float],
        breakdowns: list[LatencyBreakdown],
    ) -> None:
        self.system = system
        self.workload = workload
        self.patch_samples = patch_samples
        self.shot_idx = shot_idx
        self.global_shot_idx = global_shot_idx
        self.latencies_us = latencies_us
        self.breakdowns = breakdowns

        self.eng = Engine()
        self.metrics = ShotMetrics(patch_stall_ticks={p.patch_id: 0 for p in workload.patches})
        self.stalled_rounds: list[StalledRound] = []
        self.shot_frame = PauliFrame(
            num_observables=max(1, max(p.catalog.num_observables for p in workload.patches)),
            write_ports=len(system.pauli_frame._port_free),
            clock=system.pauli_frame.clock,
            write_cycles=system.pauli_frame.write_cycles,
            rollback_penalty_ticks=system.pauli_frame.rollback_penalty_ticks,
        )
        self.commit_stage = CommitStage(self.shot_frame)
        self.executor: WindowExecutor = self._select_executor()
        self.patch_states: dict[str, PatchRunState] = {}

    def _select_executor(self) -> WindowExecutor:
        wm = self.system.window_manager
        if hasattr(wm, "make_executor"):
            return wm.make_executor(self)
        if isinstance(wm, ParallelWindow):
            return ParallelExecutor(self)
        if isinstance(wm, NonBlockingSlidingWindow):
            return NonBlockingSlidingExecutor(self)
        if isinstance(wm, SpeculativeWindow):
            return SpeculativeExecutor(self)
        if isinstance(wm, AdaptiveWindow):
            return AdaptiveSlidingExecutor(self)
        for edge in self.system.hierarchy.edges:
            if (
                edge.src == self.system.hierarchy.entry_tier
                and isinstance(edge.scope, DoubleWindow)
                and edge.scope.absorbing
            ):
                return AbsorbingDoubleWindowExecutor(self, edge)
        return SlidingExecutor(self)

    def run(self) -> ShotMetrics:
        """Reset per-shot hardware state, drive `Engine`, verify invariants, return metrics."""
        sys_inst = self.system
        sys_inst.controller.reset()
        sys_inst.retention.reset_for_shot()
        sys_inst.hierarchy.reset_shot_timing()
        sys_inst.hierarchy.attach_engine(self.eng)
        sys_inst._bind_link(sys_inst.uplink, self.eng)
        sys_inst._bind_link(sys_inst.feedback_link, self.eng)
        if hasattr(sys_inst.qpu.magic_factory, "reset_for_shot"):
            sys_inst.qpu.magic_factory.reset_for_shot()
        if hasattr(sys_inst.window_manager, "reset_for_shot"):
            sys_inst.window_manager.reset_for_shot()

        for patch in self.workload.patches:
            dets_shot = self.patch_samples[patch.patch_id][0][self.shot_idx]
            raw_round_ts = sys_inst.qpu.round_timestamps(
                patch.total_rounds, zone_name=patch.zone_name
            )
            off = int(patch.start_offset_ticks)
            round_ts = [t + off for t in raw_round_ts] if off else list(raw_round_ts)
            plans = self.executor.init_patch_plans(patch)
            st = PatchRunState(
                patch=patch,
                raw_dets=dets_shot.copy(),
                residual_dets=dets_shot.copy(),
                round_ts=round_ts,
                plans=plans,
                plans_by_id={sp.window_id: sp for sp in plans},
                obs_burst_mask=np.zeros(max(1, patch.catalog.num_observables), dtype=np.uint8),
                obs_stall_mask=np.zeros(max(1, patch.catalog.num_observables), dtype=np.uint8),
            )
            self.executor.init_patch_extras(st)
            self._sync_plan_index(st)
            self.patch_states[patch.patch_id] = st

        for st in self.patch_states.values():
            if self._can_batch_timing_rounds(st):
                ms = {max(0, sp.end_round - 1) for sp in st.plans}
                ms.update(max(0, sp.commit_end - 1) for sp in st.plans)
                ms.add(max(0, st.patch.total_rounds - 1))
                st.milestone_rounds = tuple(sorted(r for r in ms if 0 <= r < st.patch.total_rounds))
                self._schedule_next_milestone_batch(st)
            else:
                self._schedule_next_qpu_round(st)

        self.eng.run()
        self._verify_completeness_and_score()
        return self.metrics

    def _can_batch_timing_rounds(self, st: PatchRunState) -> bool:
        """Return True iff `st` can safely batch QPU rounds to window milestones (0-ps diff)."""
        sys_inst = self.system
        cat = st.patch.catalog
        if not (isinstance(cat, TimingCatalog) and cat.batch_timing_rounds):
            return False
        if sys_inst.uplink is not None or sys_inst.observers:
            return False
        if sys_inst.barrier_mode != "observe":
            return False
        if sys_inst.qpu.get_zone(st.patch.zone_name).burst_prob > 0.0:
            return False
        if type(sys_inst.controller) is not Controller:
            return False
        buf = sys_inst.syndrome_buffer
        if type(buf) is not SyndromeBuffer or getattr(buf, "on_full", "drop") == "stall":
            return False
        if not isinstance(getattr(buf, "aqm", None), NoAQM):
            return False
        return not isinstance(sys_inst.window_manager, AdaptiveWindow)

    def _index_plan_spec(self, st: PatchRunState, spec: WindowSpec) -> None:
        end_key = max(0, spec.end_round - 1)
        st.pending_by_end.setdefault(end_key, []).append(spec.window_id)
        for dep in spec.depends_on:
            st.pending_by_dep.setdefault(dep, []).append(spec.window_id)
        if end_key in st.landed_rounds or spec.end_round <= spec.start_round:
            self.enqueue_candidate(st, spec.window_id)

    def _sync_plan_index(self, st: PatchRunState) -> None:
        n_plans = len(st.plans)
        while st.indexed_plan_count < n_plans:
            self._index_plan_spec(st, st.plans[st.indexed_plan_count])
            st.indexed_plan_count += 1

    def enqueue_candidate(self, st: PatchRunState, wid: int) -> None:
        """Queue `wid` for O(1) launch readiness inspection on `st`."""
        if wid not in st.ready_candidates_set:
            st.ready_candidates_set.add(wid)
            st.ready_candidates.append(wid)

    def notify_dep_ready(self, st: PatchRunState, wid: int) -> None:
        """Notify all windows depending on `wid` that `wid` is launch-ready."""
        st.notified_committed.add(wid)
        for dep_wid in st.pending_by_dep.get(wid, ()):
            self.enqueue_candidate(st, dep_wid)

    def _mark_round_landed(self, st: PatchRunState, r: int) -> None:
        st.landed_rounds.add(r)
        mc = st.max_contiguous_landed
        landed = st.landed_rounds
        while (mc + 1) in landed:
            mc += 1
        st.max_contiguous_landed = mc
        for wid in st.pending_by_end.get(r, ()):
            self.enqueue_candidate(st, wid)

    @staticmethod
    def rounds_ready(st: PatchRunState, start_round: int, end_round: int) -> bool:
        """Return True iff every round in `[start_round, end_round)` has landed (O(1) fast path)."""
        if end_round <= start_round:
            return True
        if end_round - 1 <= st.max_contiguous_landed:
            return True
        landed = st.landed_rounds
        return all(r in landed for r in range(start_round, end_round))

    def pin_retention(
        self,
        st: PatchRunState,
        window_id: int,
        keys: list[Any],
        *,
        holder_tier: str,
        now: int,
    ) -> None:
        """Pin `keys` under `(holder_tier, window_id)` and emit balanced `retention_pin` event."""
        if not keys:
            return
        self.system.retention.pin(keys, holder_tier=holder_tier, window_id=window_id)
        if self.system.observers:
            self.system._emit(
                "retention_pin",
                now,
                {
                    "shot": self.shot_idx,
                    "patch": st.patch.patch_id,
                    "stream_id": st.patch.patch_id,
                    "window_id": window_id,
                    "tier": holder_tier,
                    "keys": len(keys),
                },
            )

    def release_retention(
        self,
        st: PatchRunState,
        window_id: int,
        keys: list[Any],
        *,
        holder_tier: str,
        now: int,
    ) -> None:
        """Release `keys` from `(holder_tier, window_id)` and emit balanced `retention_unpin`."""
        if not keys:
            return
        self.flush_arrived_timing_rounds(st)
        self.system.retention.release(keys, holder_tier=holder_tier, window_id=window_id, now=now)
        if self.system.observers:
            self.system._emit(
                "retention_unpin",
                now,
                {
                    "shot": self.shot_idx,
                    "patch": st.patch.patch_id,
                    "stream_id": st.patch.patch_id,
                    "window_id": window_id,
                    "tier": holder_tier,
                    "keys": len(keys),
                },
            )
        self._drain_stalled_rounds()

    @staticmethod
    def _apply_pkt_detectors(
        st: PatchRunState,
        r_indices: tuple[int, ...],
        orig_r_dets: np.ndarray,
        pkt_det: np.ndarray | None,
    ) -> None:
        """Apply QPU/controller detector mutations with zero-cost fast-path when unmutated."""
        if pkt_det is None or pkt_det is orig_r_dets:
            return
        n_idx = len(r_indices)
        n_det = int(pkt_det.size)
        if n_idx == 0 or n_det == 0:
            return
        n = n_idx if n_idx <= n_det else n_det
        if n >= 24:
            idx_arr = np.asarray(r_indices[:n], dtype=np.intp)
            new_vals = np.asarray(pkt_det[:n], dtype=np.uint8) & 1
            old_vals = st.raw_dets[idx_arr] & 1
            diff = new_vals ^ old_vals
            if diff.any():
                st.raw_dets[idx_arr] = new_vals
                st.residual_dets[idx_arr] ^= diff
            return
        raw = st.raw_dets
        res = st.residual_dets
        for i in range(n):
            gd = r_indices[i]
            new_v = int(pkt_det[i]) & 1
            old_v = int(raw[gd]) & 1
            if new_v != old_v:
                raw[gd] = new_v
                res[gd] = (int(res[gd]) ^ 1) & 1

    @staticmethod
    def _map_global_erasures(
        r_indices: tuple[int, ...], local_erasures: tuple[int, ...]
    ) -> tuple[int, ...]:
        if not local_erasures or not r_indices:
            return ()
        return tuple(r_indices[idx] for idx in local_erasures if 0 <= idx < len(r_indices))

    def try_release_held_escalations(self, st: PatchRunState) -> None:
        """Resume any escalated slices whose required syndrome rounds have landed."""
        held = st.held_escalations
        if not held:
            return
        still_held: list[tuple[int, int, int, Callable[[int], None]]] = []
        to_fire: list[tuple[int, Callable[[int], None]]] = []
        for req_start, req_end, t_esc, resume_fn in held:
            if self.rounds_ready(st, req_start, req_end):
                to_fire.append((t_esc, resume_fn))
            else:
                still_held.append((req_start, req_end, t_esc, resume_fn))
        held[:] = still_held
        for t_esc, resume_fn in to_fire:
            resume_fn(max(self.eng.now, t_esc))

    def _charge_qpu_stall(self, st: PatchRunState, stall_ticks: int) -> None:
        """Record QPU stall ticks and XOR any physical idling flip onto `obs_stall_mask`."""
        if stall_ticks <= 0:
            return
        pid = st.patch.patch_id
        self.metrics.stall_ticks += stall_ticks
        self.metrics.patch_stall_ticks[pid] += stall_ticks
        if self.system.qpu.apply_stall(
            stall_ticks,
            zone_name=st.patch.zone_name,
            distance=st.patch.distance,
            physical_error_rate=self.workload.p if self.workload.p > 0.0 else None,
            noise_model=self.workload.noise_model,
        ):
            if st.obs_stall_mask.size > 0:
                st.obs_stall_mask[0] ^= 1
            else:
                self.metrics.failed = True
                self.metrics.patch_failed.add(pid)

    def _drain_stalled_rounds(self) -> None:
        if not self.stalled_rounds:
            return
        sys_inst = self.system
        remaining: list[StalledRound] = []
        woke: list[PatchRunState] = []
        seen_woke: set[str] = set()
        for entry in self.stalled_rounds:
            if _buf_has_room(sys_inst.syndrome_buffer, entry.unit.size_bits):
                admitted, t_buf = sys_inst.retention.ingest(entry.unit, self.eng.now)
                if admitted:
                    st = self.patch_states[entry.patch_id]
                    self._apply_pkt_detectors(
                        st, entry.r_indices, entry.orig_r_dets, entry.pkt.detectors
                    )
                    st.round_keys[entry.round_idx] = entry.unit_key
                    st.round_ready_at[entry.round_idx] = t_buf
                    st.round_readout_lat[entry.round_idx] = max(0, entry.t_ctrl - entry.t_actual)
                    st.round_uplink_lat[entry.round_idx] = max(0, entry.t_link - entry.t_ctrl)
                    st.round_buf_lat[entry.round_idx] = max(0, t_buf - entry.t_link)
                    st.round_erasures[entry.round_idx] = self._map_global_erasures(
                        entry.r_indices, entry.pkt.erasure_flags
                    )
                    self._mark_round_landed(st, entry.round_idx)
                    if st.buffer_stall_count > 0:
                        st.buffer_stall_count -= 1
                        if st.buffer_stall_count == 0:
                            buf_stall = max(0, self.eng.now - st.buffer_stall_started_at)
                            if buf_stall > 0:
                                self._charge_qpu_stall(st, buf_stall)
                                rts = st.round_ts
                                for j in range(st.next_round_idx, len(rts)):
                                    rts[j] += buf_stall
                            if st.next_round_idx < st.patch.total_rounds:
                                st.qpu_round_gen += 1
                                self._schedule_next_qpu_round(st)
                    if sys_inst.uplink is not None and hasattr(sys_inst.uplink, "release_credit"):
                        sys_inst.uplink.release_credit(t_buf, 1)
                    occ = _sys_buf_occupancy(sys_inst.syndrome_buffer)
                    if occ > self.metrics.peak_buf:
                        self.metrics.peak_buf = occ
                    if entry.patch_id not in seen_woke:
                        seen_woke.add(entry.patch_id)
                        woke.append(st)
                    continue
            remaining.append(entry)
        self.stalled_rounds[:] = remaining
        for st_w in woke:
            self.try_launch_ready_windows(st_w)

    def _apply_patch_stall(self, st: PatchRunState, barrier_round: int, stall_ticks: int) -> None:
        if stall_ticks <= 0:
            return
        start_j = max(barrier_round + 1, st.next_round_idx)
        rts = st.round_ts
        for j in range(start_j, len(rts)):
            rts[j] += stall_ticks
        if (
            st.buffer_stall_count == 0
            and st.next_round_idx < st.patch.total_rounds
            and st.next_round_idx >= start_j
        ):
            st.qpu_round_gen += 1
            self._schedule_next_qpu_round(st)

    def handle_barrier_violation(self, st: PatchRunState, barrier_round: int) -> None:
        """Apply `System.barrier_violation_policy` when a late flip violates a crossed barrier."""
        policy = self.system.barrier_violation_policy
        pid = st.patch.patch_id
        if policy == "logical_error":
            self.metrics.failed = True
            self.metrics.patch_failed.add(pid)
        elif policy == "rollback_stall":
            rb_ticks = max(self.shot_frame.rollback_penalty_ticks, us_to_ticks(1.0))
            self._charge_qpu_stall(st, rb_ticks)
            self._apply_patch_stall(st, barrier_round, rb_ticks)

    def _sync_entangled_barrier(self, st: PatchRunState, b_round: int) -> None:
        """Synchronize entangled peer patches at shared barrier `b_round` via max-arrival stall."""
        if not self.system.sync_entangled_barriers or not st.patch.entangled_with:
            return
        pid = st.patch.patch_id
        group = [pid]
        for peer_id in st.patch.entangled_with:
            peer_st = self.patch_states.get(peer_id)
            if peer_st is not None and b_round in peer_st.patch.t_barrier_rounds:
                group.append(peer_id)
        if len(group) <= 1:
            return
        if not all(b_round in self.patch_states[q].barrier_landed_at for q in group):
            return
        t_sync = max(self.patch_states[q].barrier_landed_at[b_round] for q in group)
        for q in group:
            st_q = self.patch_states[q]
            if b_round in st_q.barrier_synced:
                continue
            st_q.barrier_synced.add(b_round)
            sync_wait = max(0, t_sync - st_q.barrier_landed_at[b_round])
            if sync_wait > 0:
                st_q.last_barrier_resolved_at = max(st_q.last_barrier_resolved_at, t_sync)
                self._charge_qpu_stall(st_q, sync_wait)
                self._apply_patch_stall(st_q, b_round, sync_wait)

    def prepare_window_timing(
        self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool
    ) -> tuple[int, int, int, list[Any], int | None]:
        """Pin rounds and compute arrival, dependency wait, and deadline for `spec`."""
        last_r = max(spec.start_round, spec.end_round - 1)
        t_window_qpu = st.actual_round_ts.get(last_r, st.round_ts[last_r])
        t_round_ready = st.round_ready_at[last_r]
        t_window_arr = max(self.eng.now, t_round_ready)
        dep_wait_ticks = max(0, t_window_arr - t_round_ready)
        r_keys = [
            st.round_keys[r] for r in range(spec.start_round, spec.end_round) if r in st.round_keys
        ]
        if not is_rollback:
            self.pin_retention(
                st,
                spec.window_id,
                r_keys,
                holder_tier=self.system.hierarchy.entry_tier,
                now=t_window_arr,
            )
        patch_dl_ticks = (
            us_to_ticks(st.patch.deadline_us)
            if st.patch.deadline_us is not None
            else self.system.deadline_ticks
        )
        deadline = t_window_qpu + patch_dl_ticks if patch_dl_ticks is not None else None
        return last_r, t_window_arr, dep_wait_ticks, r_keys, deadline

    def build_decode_job(
        self,
        st: PatchRunState,
        spec: WindowSpec,
        wm: WindowErrorModel,
        src_dets: np.ndarray,
        *,
        arrival_ticks: int,
        deadline: int | None,
        speculation_depth: int,
    ) -> DecodeJob:
        """Build an entry-tier `DecodeJob` with extracted syndrome and erasure overlay."""
        patch = st.patch
        w_syn = wm.extract_syndrome(src_dets)
        win_erased_dets: list[int] = []
        for r in range(wm.round_start, wm.round_end):
            er = st.round_erasures.get(r)
            if er:
                win_erased_dets.extend(er)
        erased_edges = _erased_detectors_to_edges(win_erased_dets, wm)
        overlay = self.system.qpu.build_erasure_overlay(erased_edges, wm.num_edges)
        meta: dict[str, Any] = {"shot_idx": self.global_shot_idx}
        if w_syn.size == 0 and isinstance(patch.catalog, TimingCatalog):
            meta["size_bits"] = max(1, spec.num_rounds * patch.catalog.bits_per_round)
        return DecodeJob(
            stream_id=patch.patch_id,
            window_id=spec.window_id,
            syndrome=w_syn,
            num_rounds=spec.num_rounds,
            window_model=wm,
            arrival_ticks=arrival_ticks,
            deadline_ticks=deadline,
            weight_overlay=overlay,
            erasure_flags=erased_edges,
            is_critical=patch.is_critical,
            is_multi_patch=patch.is_multi_patch,
            speculation_depth=speculation_depth,
            metadata=meta,
        )

    def build_escalation_job(
        self,
        st: PatchRunState,
        window_id: int,
        ewm: WindowErrorModel,
        esrc: np.ndarray,
        *,
        s_r: int,
        e_r: int,
        arrival_ticks: int,
        deadline: int | None,
    ) -> DecodeJob:
        """Build an escalated-tier `DecodeJob` with extracted syndrome and erasure overlay."""
        patch = st.patch
        esyn = ewm.extract_syndrome(esrc)
        esc_erased_dets: list[int] = []
        for r in range(s_r, e_r):
            er = st.round_erasures.get(r)
            if er:
                esc_erased_dets.extend(er)
        e_erased_edges = _erased_detectors_to_edges(esc_erased_dets, ewm)
        e_overlay = self.system.qpu.build_erasure_overlay(e_erased_edges, ewm.num_edges)
        n_r = max(0, e_r - s_r)
        emeta: dict[str, Any] = {"shot_idx": self.global_shot_idx}
        if esyn.size == 0 and isinstance(patch.catalog, TimingCatalog):
            emeta["size_bits"] = max(1, n_r * patch.catalog.bits_per_round)
        return DecodeJob(
            stream_id=patch.patch_id,
            window_id=window_id,
            syndrome=esyn,
            num_rounds=n_r,
            window_model=ewm,
            arrival_ticks=arrival_ticks,
            deadline_ticks=deadline,
            weight_overlay=e_overlay,
            erasure_flags=e_erased_edges,
            is_critical=patch.is_critical,
            is_multi_patch=patch.is_multi_patch,
            metadata=emeta,
        )

    def emit_window_flow_start(self, pid: str, wid: int, t_window_arr: int) -> None:
        """Emit a Perfetto causal flow start event from Buffer to entry tier."""
        if self.system.observers:
            self.system._emit(
                "flow_start",
                t_window_arr,
                {
                    "shot": self.shot_idx,
                    "flow_id": f"{pid}:{wid}:buf->{self.system.hierarchy.entry_tier}",
                    "lane": "Buffer",
                    "name": f"Buffer->{self.system.hierarchy.entry_tier}",
                },
            )

    def try_launch_ready_windows(self, st: PatchRunState) -> None:
        """Dispatch every planned window whose rounds and deps are satisfied (O(1) amort.)."""
        if st.indexed_plan_count < len(st.plans):
            self._sync_plan_index(st)
        if len(st.committed_windows) > len(st.notified_committed):
            for cw in st.committed_windows - st.notified_committed:
                self.notify_dep_ready(st, cw)
        self.executor.on_patch_progress(st)
        if not st.ready_candidates:
            return
        candidates = st.ready_candidates
        st.ready_candidates = []
        st.ready_candidates_set.clear()
        if len(candidates) > 1:
            candidates.sort()
        deferred: list[int] = []
        for idx, wid in enumerate(candidates):
            if wid in st.launched_windows or self.executor.is_absorbed(st, wid):
                continue
            spec = st.plans_by_id.get(wid)
            if spec is None:
                continue
            if not self.executor.can_launch_more(st):
                deferred.extend(candidates[idx:])
                break
            if not self.rounds_ready(st, spec.start_round, spec.end_round):
                landed = st.landed_rounds
                for r_miss in range(spec.start_round, spec.end_round):
                    if r_miss not in landed:
                        st.pending_by_end.setdefault(r_miss, []).append(wid)
                        break
                continue
            if not all(self.executor.is_dep_ready(st, dep) for dep in spec.depends_on):
                continue
            st.launched_windows.add(wid)
            if self.system.observers:
                self.system._emit(
                    "window_ready",
                    self.eng.now,
                    {
                        "shot": self.shot_idx,
                        "patch": st.patch.patch_id,
                        "stream_id": st.patch.patch_id,
                        "window_id": wid,
                        "layer": spec.kind,
                        "deps": spec.depends_on,
                        "start_round": spec.start_round,
                        "end_round": spec.end_round,
                        "commit_start": spec.commit_start,
                        "commit_end": spec.commit_end,
                    },
                )
            self.executor.launch_window(
                st, spec, is_rollback=self.executor.is_rollback_launch(st, wid)
            )
        for wid in deferred:
            self.enqueue_candidate(st, wid)

    def finish_window_feedback(
        self,
        *,
        st: PatchRunState,
        spec: WindowSpec,
        flips: tuple[int, ...],
        finish_ticks: int,
        frame_ready_ticks: int,
        total_link_ticks: int,
        total_queue_ticks: int,
        total_decode_ticks: int,
        dep_wait_ticks: int,
        r_keys: list[Any],
        last_r: int,
        deadline: int | None,
        final_tier: str,
        dropped: bool,
        release_retention: bool = True,
        retention_holder_tier: str | None = None,
        spec_gen: int | None = None,
        barrier_span: tuple[int, int] | None = None,
    ) -> None:
        """Transmit final flips over feedback link, check barriers, and record metrics."""
        sys_inst = self.system
        patch = st.patch
        pid = patch.patch_id
        t_fb_start = max(self.eng.now, finish_ticks, frame_ready_ticks)
        fb_item = TransferItem(
            item_id=spec.window_id,
            flow_id=pid,
            arrival_ticks=t_fb_start,
            size_bits=max(1, len(flips)),
            header_bits=32,
        )

        def _on_fb(_it: TransferItem, t_fb_link: int, _drop: bool) -> None:
            if sys_inst.feedback_link is not None and hasattr(
                sys_inst.feedback_link, "release_credit"
            ):
                sys_inst.feedback_link.release_credit(t_fb_link, 1)
            if self.executor.is_stale_feedback(st, spec.window_id, spec_gen):
                return
            if _drop:
                self.metrics.window_drops += 1
                zeros = tuple(0 for _ in flips)
                drop_ready = self.shot_frame.commit(
                    pid, spec.window_id, zeros, t_fb_link, provisional=False
                )
                t_landed = max(t_fb_link, drop_ready)
            else:
                t_landed = sys_inst.controller.send_feedback(t_fb_link)
            fb_ticks = max(0, t_landed - finish_ticks)
            st.window_landed_at[spec.window_id] = t_landed

            decoder_stall_ticks = 0
            magic_wait_ticks = 0
            b_lo, b_hi = (
                barrier_span if barrier_span is not None else (spec.commit_start, spec.commit_end)
            )
            barriers_in_win = [b for b in patch.t_barrier_rounds if b_lo <= b < b_hi]
            if barriers_in_win and sys_inst.barrier_mode == "stall":
                b_max = max(barriers_in_win)
                t_last_needed = st.actual_round_ts.get(last_r, st.round_ts[last_r])
                barrier_due = max(
                    st.actual_round_ts.get(b_max, st.round_ts[b_max]),
                    t_last_needed,
                    st.last_barrier_resolved_at,
                )
                if t_landed > barrier_due:
                    decoder_stall_ticks = t_landed - barrier_due
                    self._charge_qpu_stall(st, decoder_stall_ticks)
                m_out = sys_inst.qpu.magic_factory.request_state(t_landed)
                if m_out.wait_ticks > 0:
                    magic_wait_ticks = m_out.wait_ticks
                    self._charge_qpu_stall(st, magic_wait_ticks)
                total_win_stall = decoder_stall_ticks + magic_wait_ticks
                st.last_barrier_resolved_at = max(
                    st.last_barrier_resolved_at,
                    t_landed + magic_wait_ticks,
                )
                st.barrier_landed_at[b_max] = t_landed + magic_wait_ticks
                if total_win_stall > 0:
                    self._apply_patch_stall(st, b_max, total_win_stall)
                self._sync_entangled_barrier(st, b_max)
                self.shot_frame.cross_non_clifford_barrier(
                    pid,
                    spec.window_id,
                    window_ids=(spec.window_id,),
                    stall_ticks=total_win_stall,
                )

            if release_retention:
                holder = (
                    retention_holder_tier
                    if retention_holder_tier is not None
                    else sys_inst.hierarchy.entry_tier
                )
                self.release_retention(st, spec.window_id, r_keys, holder_tier=holder, now=t_landed)

            if not (_drop or dropped):
                sys_inst.hierarchy.notify_congestion(None)

            t_complete = t_landed + magic_wait_ticks
            readout_t = st.round_readout_lat[last_r]
            link_t = st.round_uplink_lat[last_r] + total_link_ticks
            buf_t = st.round_buf_lat[last_r]
            bd = LatencyBreakdown(
                readout_us=ticks_to_us(readout_t),
                link_us=ticks_to_us(link_t),
                queue_us=ticks_to_us(total_queue_ticks + buf_t + dep_wait_ticks),
                decode_us=ticks_to_us(total_decode_ticks),
                feedback_us=ticks_to_us(fb_ticks),
                stall_us=ticks_to_us(magic_wait_ticks),
            )
            is_dl_miss = deadline is not None and t_complete > deadline
            self.executor.record_window_metrics(st, spec.window_id, bd, is_dl_miss)
            if t_complete > self.metrics.max_tick:
                self.metrics.max_tick = t_complete

            if sys_inst.observers:
                sys_inst._emit(
                    "window_complete",
                    t_landed,
                    {
                        "shot": self.shot_idx,
                        "patch": pid,
                        "stream_id": pid,
                        "window_id": spec.window_id,
                        "layer": spec.kind,
                        "deps": spec.depends_on,
                        "tier": final_tier,
                        "final_tier": final_tier,
                        "latency_us": bd.total_us,
                        "dropped": _drop or dropped,
                    },
                )

        if sys_inst.feedback_link is None:
            _on_fb(fb_item, t_fb_start, False)
        else:
            sys_inst.feedback_link.send(fb_item, t_fb_start, _on_fb)

    def _ingest_timing_round_range(self, st: PatchRunState, r_end_inclusive: int) -> None:
        """Ingest batched `TimingCatalog` rounds `[st.next_round_idx, r_end_inclusive]`."""
        r_start = st.next_round_idx
        if r_end_inclusive < r_start:
            return
        sys_inst = self.system
        patch = st.patch
        pid = patch.patch_id
        cat = patch.catalog
        assert isinstance(cat, TimingCatalog)
        st.next_round_idx = r_end_inclusive + 1
        n_emitted = r_end_inclusive - r_start + 1
        self.metrics.rounds_emitted += n_emitted

        readout_lat = sys_inst.controller.readout_pipeline_ticks
        soft_mult = 1 + sys_inst.controller.digitizer.soft_iq_bits
        size_bits = max(1, cat.bits_per_round * soft_mult)
        sys_inst.controller.digitizer.packets_digitized += n_emitted
        sys_inst.controller.packer._seq += n_emitted
        ret = sys_inst.retention
        for r in range(r_start, r_end_inclusive + 1):
            t_r = int(st.round_ts[r])
            t_c = t_r + readout_lat
            st.actual_round_ts[r] = t_r
            ukey = (self.shot_idx, pid, r)
            unit = BufferUnit(
                unit_key=ukey,
                stream_id=pid,
                size_bits=size_bits,
                arrival_ticks=t_c,
            )
            admitted, t_buf = ret.ingest(unit, t_c)
            if not admitted:
                self.metrics.round_drops += 1
            else:
                st.round_keys[r] = ukey
            st.round_ready_at[r] = t_buf
            st.round_readout_lat[r] = readout_lat
            st.round_uplink_lat[r] = 0
            st.round_buf_lat[r] = max(0, t_buf - t_c)
            st.round_erasures[r] = ()
            self._mark_round_landed(st, r)
        occ = _sys_buf_occupancy(sys_inst.syndrome_buffer)
        if occ > self.metrics.peak_buf:
            self.metrics.peak_buf = occ

    def flush_arrived_timing_rounds(self, st: PatchRunState) -> None:
        """Flush arrived unbatched `TimingCatalog` rounds up to `eng.now` before release."""
        if not st.milestone_rounds or st.next_milestone_idx >= len(st.milestone_rounds):
            return
        r_limit = st.milestone_rounds[st.next_milestone_idx]
        now = self.eng.now
        r_end = st.next_round_idx - 1
        r = st.next_round_idx
        while r < r_limit and int(st.round_ts[r]) < now:
            r_end = r
            r += 1
        if r_end >= st.next_round_idx:
            self._ingest_timing_round_range(st, r_end)

    def _schedule_next_milestone_batch(self, st: PatchRunState) -> None:
        """Advance zero-Stim `TimingCatalog` QPU rounds in exact window-milestone batches."""
        if st.next_milestone_idx >= len(st.milestone_rounds):
            return
        r_m = st.milestone_rounds[st.next_milestone_idx]
        t_qpu = max(self.eng.now, int(st.round_ts[r_m]))

        def _on_milestone() -> None:
            st.next_milestone_idx += 1
            self._schedule_next_milestone_batch(st)
            self._ingest_timing_round_range(st, r_m)
            self.try_launch_ready_windows(st)

        self.eng.schedule_at(t_qpu, _on_milestone, label=f"qpu_batch:{st.patch.patch_id}:r{r_m}")

    def _schedule_next_qpu_round(self, st: PatchRunState) -> None:
        patch = st.patch
        r = st.next_round_idx
        if r >= patch.total_rounds:
            return
        t_qpu = max(self.eng.now, int(st.round_ts[r]))
        gen = st.qpu_round_gen

        def _on_qpu_round() -> None:
            if st.qpu_round_gen != gen or st.next_round_idx != r:
                return
            sys_inst = self.system
            pid = patch.patch_id
            t_actual = self.eng.now
            st.actual_round_ts[r] = t_actual
            st.next_round_idx = r + 1
            self.metrics.rounds_emitted += 1

            if sys_inst.barrier_mode == "speculative" and r in patch.t_barrier_rounds:
                wids = [sp.window_id for sp in st.plans if sp.commit_start <= r]
                if wids:
                    self.shot_frame.cross_non_clifford_barrier(pid, max(wids), window_ids=wids)

            self._schedule_next_qpu_round(st)

            # Physically consistent catalog-level 1-round DEM burst injection
            # (flips BOTH detectors and ground-truth observables so stabilizer parity holds).
            zone = sys_inst.qpu.get_zone(patch.zone_name)
            if zone.burst_prob > 0.0 and float(sys_inst.qpu._rng.random()) < zone.burst_prob:
                sys_inst.qpu.burst_rounds_injected += 1
                r_faults = (
                    patch.catalog._faults_by_rmin[r]
                    if 0 <= r < len(patch.catalog._faults_by_rmin)
                    else ()
                )
                if r_faults:
                    mult = max(0.0, float(zone.burst_error_multiplier))
                    probs = np.array(
                        [min(0.45, f.probability * mult) for f in r_faults], dtype=np.float64
                    )
                    fired = np.flatnonzero(sys_inst.qpu._rng.random(len(r_faults)) < probs)
                    for fi in fired:
                        fm = r_faults[int(fi)]
                        for d_idx in fm.detectors:
                            st.raw_dets[d_idx] ^= 1
                            st.residual_dets[d_idx] ^= 1
                        for o_idx in fm.observables:
                            if 0 <= o_idx < st.obs_burst_mask.size:
                                st.obs_burst_mask[o_idx] ^= 1

            r_det_indices = patch.catalog.round_detector_indices(r)
            if r_det_indices:
                r_dets = st.raw_dets[list(r_det_indices)]
            else:
                r_dets = np.zeros(0, dtype=np.uint8)
            r_dets.setflags(write=False)

            pkt = sys_inst.qpu.emit_round_packet(
                block_id=pid,
                round_idx=r,
                t_ready_ticks=t_actual,
                detectors=r_dets,
                zone_name=patch.zone_name,
                is_final_round=(r == patch.total_rounds - 1),
                skip_burst=True,
            )
            if isinstance(patch.catalog, TimingCatalog) and pkt.size_bits == 0:
                pkt = type(pkt)(
                    block_id=pkt.block_id,
                    round_idx=pkt.round_idx,
                    t_ready_ticks=pkt.t_ready_ticks,
                    detectors=pkt.detectors,
                    size_bits=patch.catalog.bits_per_round,
                    erasure_flags=pkt.erasure_flags,
                    leakage_flags=pkt.leakage_flags,
                    soft_iq=pkt.soft_iq,
                    is_final_round=pkt.is_final_round,
                )
            pkt, item, t_ctrl = sys_inst.controller.ingest_round(pkt, t_actual)

            def _on_uplink_rx(_it: TransferItem, t_link: int, link_dropped: bool) -> None:
                ukey = (self.shot_idx, pid, r)
                dropped_round = link_dropped
                t_buf = t_link
                if not link_dropped:
                    unit = BufferUnit(
                        unit_key=ukey,
                        stream_id=pid,
                        size_bits=max(1, pkt.size_bits),
                        arrival_ticks=t_link,
                    )
                    admitted, t_buf = sys_inst.retention.ingest(unit, t_link)
                    new_sigs = (
                        sys_inst.syndrome_buffer.consume_signals()
                        if hasattr(sys_inst.syndrome_buffer, "consume_signals")
                        else ()
                    )
                    if new_sigs:
                        for sig in new_sigs:
                            sys_inst.hierarchy.notify_congestion(sig)

                    if not admitted:
                        if getattr(
                            sys_inst.syndrome_buffer, "on_full", "drop"
                        ) == "stall" and not _buf_has_room(
                            sys_inst.syndrome_buffer, unit.size_bits
                        ):
                            self.stalled_rounds.append(
                                StalledRound(
                                    patch_id=pid,
                                    round_idx=r,
                                    unit_key=ukey,
                                    unit=unit,
                                    t_actual=t_actual,
                                    t_ctrl=t_ctrl,
                                    t_link=t_link,
                                    pkt=pkt,
                                    orig_r_dets=r_dets,
                                    r_indices=r_det_indices,
                                )
                            )
                            if st.buffer_stall_count == 0:
                                st.buffer_stall_started_at = self.eng.now
                                st.qpu_round_gen += 1
                            st.buffer_stall_count += 1
                            return
                        dropped_round = True

                if sys_inst.uplink is not None and hasattr(sys_inst.uplink, "release_credit"):
                    sys_inst.uplink.release_credit(t_buf, 1)

                if dropped_round:
                    self.metrics.round_drops += 1
                    for gd in r_det_indices:
                        st.residual_dets[gd] = 0
                        st.raw_dets[gd] = 0
                else:
                    self._apply_pkt_detectors(st, r_det_indices, r_dets, pkt.detectors)
                    st.round_keys[r] = ukey

                st.round_ready_at[r] = t_buf
                st.round_readout_lat[r] = max(0, t_ctrl - t_actual)
                st.round_uplink_lat[r] = max(0, t_link - t_ctrl)
                st.round_buf_lat[r] = max(0, t_buf - t_link)
                st.round_erasures[r] = (
                    ()
                    if dropped_round
                    else self._map_global_erasures(r_det_indices, pkt.erasure_flags)
                )
                self._mark_round_landed(st, r)
                occ = _sys_buf_occupancy(sys_inst.syndrome_buffer)
                if occ > self.metrics.peak_buf:
                    self.metrics.peak_buf = occ
                if sys_inst.observers:
                    sys_inst._emit(
                        "counter:buffer_occupancy",
                        t_buf,
                        {"shot": self.shot_idx, "units": occ},
                    )
                self.try_launch_ready_windows(st)

            if sys_inst.uplink is None:
                _on_uplink_rx(item, t_ctrl, False)
            else:
                sys_inst.uplink.send(item, t_ctrl, _on_uplink_rx)

        self.eng.schedule_at(t_qpu, _on_qpu_round, label=f"qpu:{patch.patch_id}:r{r}:g{gen}")

    def _verify_completeness_and_score(self) -> None:
        if self.stalled_rounds:
            raise RuntimeError(
                f"SyndromeBuffer deadlock in on_full='stall' mode on shot {self.shot_idx}: "
                f"{len(self.stalled_rounds)} round(s) remained permanently stalled after engine "
                "completion (buffer capacity_units is smaller than required window/multi-patch "
                "pinning footprint)."
            )
        stalled_tiers = {
            tname: len(pool._stalled_q)
            for tname, pool in self.system.hierarchy.pools.items()
            if pool._stalled_q
        }
        if stalled_tiers:
            raise RuntimeError(
                f"Tier buffer deadlock in on_full='stall' mode on shot {self.shot_idx}: "
                f"permanently stalled tier queues {stalled_tiers}."
            )
        stuck_escs = {
            pid: len(st.held_escalations)
            for pid, st in self.patch_states.items()
            if st.held_escalations
        }
        if stuck_escs:
            raise RuntimeError(
                f"Held escalations remained unreleased after shot {self.shot_idx}: {stuck_escs}."
            )

        for patch in self.workload.patches:
            st = self.patch_states[patch.patch_id]
            missing_wids = [
                sp.window_id
                for sp in st.plans
                if sp.window_id not in st.committed_windows
                and not self.executor.is_absorbed(st, sp.window_id)
            ]
            if missing_wids:
                raise RuntimeError(
                    f"Shot {self.shot_idx} ended with undecoded/uncommitted window(s) on patch "
                    f"{patch.patch_id!r}: {missing_wids} (e.g. a link plug-in never invoked "
                    "its delivery callback or a window stalled permanently)."
                )
            missing_fb = [
                sp.window_id
                for sp in st.plans
                if sp.window_id in st.committed_windows
                and not self.executor.is_absorbed(st, sp.window_id)
                and sp.window_id not in st.window_landed_at
            ]
            if missing_fb:
                raise RuntimeError(
                    f"Shot {self.shot_idx} ended with undelivered feedback for committed "
                    f"window(s) on patch {patch.patch_id!r}: {missing_fb} (e.g. feedback_link "
                    "never invoked its delivery callback)."
                )
            covered_end = max((sp.commit_end for sp in st.plans), default=0)
            if covered_end < patch.total_rounds:
                raise RuntimeError(
                    f"Shot {self.shot_idx} window plan on patch {patch.patch_id!r} stopped at "
                    f"round {covered_end} < total_rounds={patch.total_rounds}."
                )
            self.executor.finalize_patch(st)

            if patch.t_barrier_rounds:
                active_plans = [
                    sp for sp in st.plans if not self.executor.is_absorbed(st, sp.window_id)
                ]
                for b_round in patch.t_barrier_rounds:
                    if not (0 <= b_round < patch.total_rounds):
                        continue
                    t_tg = st.actual_round_ts.get(b_round, st.round_ts[b_round])
                    dep_landed = [
                        st.window_landed_at[sp.window_id]
                        for sp in active_plans
                        if sp.commit_start <= b_round and sp.window_id in st.window_landed_at
                    ]
                    if dep_landed:
                        t_final = max(dep_landed)
                        if t_final < t_tg:
                            raise RuntimeError(
                                f"Causality violation on patch {patch.patch_id!r} barrier round "
                                f"{b_round}: final commit tick {t_final} < barrier QPU tick {t_tg}."
                            )
                        rxn_us = ticks_to_us(t_final - t_tg)
                        self.metrics.barrier_reaction_us.append(rxn_us)
                        if self.system.observers:
                            self.system._emit(
                                "t_gate_reaction",
                                t_final,
                                {
                                    "shot": self.shot_idx,
                                    "patch": patch.patch_id,
                                    "stream_id": patch.patch_id,
                                    "barrier_round": b_round,
                                    "t_tg": t_tg,
                                    "t_final": t_final,
                                    "reaction_us": rxn_us,
                                },
                            )

        for patch in self.workload.patches:
            st = self.patch_states[patch.patch_id]
            obs_true = self.patch_samples[patch.patch_id][1][self.shot_idx]
            pred = self.shot_frame.get_frame(patch.patch_id)
            for obs_i in range(obs_true.size):
                p_bit = pred[obs_i] if obs_i < len(pred) else 0
                b_bit = int(st.obs_burst_mask[obs_i]) if obs_i < st.obs_burst_mask.size else 0
                s_bit = int(st.obs_stall_mask[obs_i]) if obs_i < st.obs_stall_mask.size else 0
                if (p_bit ^ int(obs_true[obs_i]) ^ b_bit ^ s_bit) & 1:
                    self.metrics.failed = True
                    self.metrics.patch_failed.add(patch.patch_id)
                    break
            if (
                self.system.barrier_violation_policy == "logical_error"
                and patch.patch_id in self.shot_frame._violated_patches
            ):
                self.metrics.failed = True
                self.metrics.patch_failed.add(patch.patch_id)

        self.metrics.barrier_violations = self.shot_frame.stats.barrier_violations
        self.metrics.pauli_frame_stats = self.shot_frame.stats
        if isinstance(self.executor, SpeculativeExecutor):
            spec_tot = SpeculationTotals()
            for st in self.patch_states.values():
                if st.speculative is not None:
                    v = st.speculative.verifier
                    spec_tot.total_verified += v.total_verified
                    spec_tot.total_mismatches += v.total_mismatches
                    spec_tot.total_restarts += v.total_restarts
                    spec_tot.total_squashed_windows += v.total_squashed_windows
                    if v.max_temporal_blast_radius > spec_tot.max_temporal_blast_radius:
                        spec_tot.max_temporal_blast_radius = v.max_temporal_blast_radius
                    if v.max_spatial_blast_radius > spec_tot.max_spatial_blast_radius:
                        spec_tot.max_spatial_blast_radius = v.max_spatial_blast_radius
                    spec_tot.ui_window_count += v.ui_window_count
                    spec_tot.rollback_ticks += st.speculative.rollback_ticks
            self.metrics.speculation = spec_tot
        if isinstance(self.executor, NonBlockingSlidingExecutor):
            nb_tot = NonBlockingSlidingTotals()
            for st in self.patch_states.values():
                if st.non_blocking is not None:
                    nb = st.non_blocking
                    nb_tot.escalations += nb.escalations
                    nb_tot.seam_mismatches += nb.seam_mismatches
                    if nb.max_ripple_depth > nb_tot.max_ripple_depth:
                        nb_tot.max_ripple_depth = nb.max_ripple_depth
                    nb_tot.ripple_replays += nb.ripple_replays
                    nb_tot.out_of_order_completions += nb.out_of_order_completions
                    nb_tot.speculative_escalations_launched += nb.speculative_escalations_launched
                    nb_tot.speculative_escalation_hits += nb.speculative_escalation_hits
                    nb_tot.speculative_escalations_cancelled += nb.speculative_escalations_cancelled
                    if nb.max_unreconciled_gap > nb_tot.max_unreconciled_gap:
                        nb_tot.max_unreconciled_gap = nb.max_unreconciled_gap
            self.metrics.non_blocking = nb_tot


__all__ = ["ShotRunner"]
