"""Full closed-loop discrete-event QEC `System`, turnkey presets, and Sinter-style `collect()`.

Runs a true continuous-time discrete-event `Engine` per shot across all
concurrent patches:
  QPU rounds -> Controller -> Uplink (attached to Engine) ->
  SyndromeBuffer / RoundRetention -> DecodeHierarchy (L1 / L2 / L3 ... pools
  competing via live Schedulers & inter-tier Links) ->
  CommitStage (PauliFrame provisional + delayed XOR-delta repair + sliding-window
  past-face seam propagation) -> FeedbackLink -> PulseGenerator ->
  QPU T-gate Barriers & Stall-Induced Idling Noise
and emits standardized C1-C5 `ShotReport` objects.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.buffers.buffers import SyndromeBuffer
from decsim.confidence.signals import ClusterGap, ComplementaryGap
from decsim.controller.controller import Controller
from decsim.decoders.backends import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.lazy import LazyDecoder
from decsim.dem.model import WindowErrorModel
from decsim.engine import Engine, ticks_to_us, us_to_ticks
from decsim.escalation.policies import FixedThreshold
from decsim.escalation.scopes import DoubleWindow, EscalationSlice
from decsim.hierarchy import (
    CommitStage,
    DecodeHierarchy,
    HierarchyOutcome,
    Tier,
    TierEdge,
    TierExecutionRecord,
)
from decsim.interfaces import (
    BufferUnit,
    DecodeJob,
    IntegrationScope,
    LinkModel,
    Observer,
    TierContract,
    TransferItem,
)
from decsim.links.presets import BacklineRoCE, CryoSerDes
from decsim.observe.metrics import (
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    compute_latency_summary,
    wilson_ci,
)
from decsim.pauli_frame.frame import PauliFrame
from decsim.qpu.qpu import QPU, SuperconductingQpu
from decsim.schedulers.policies import MostCritical
from decsim.timing.models import FixedLatency, HeliosFpgaCycleModel
from decsim.windows.retention import RoundRetention
from decsim.windows.schemes import (
    AdaptiveWindow,
    ParallelWindow,
    SlidingWindow,
    SpeculativeVerifier,
    SpeculativeWindow,
    WindowSpec,
)
from decsim.workloads.workloads import PatchStream, Workload


class System:
    """Closed-loop event-driven QEC systems & microarchitecture simulator."""

    def __init__(
        self,
        *,
        hierarchy: DecodeHierarchy,
        qpu: QPU | None = None,
        controller: Controller | None = None,
        window_manager: Any = None,
        syndrome_buffer: SyndromeBuffer | None = None,
        retention: RoundRetention | None = None,
        uplink: LinkModel | None = None,
        feedback_link: LinkModel | None = None,
        pauli_frame: PauliFrame | None = None,
        deadline_us: float | None = None,
        barrier_mode: str = "stall",
        observers: Sequence[Observer] = (),
        integration_scope: IntegrationScope = IntegrationScope.LOGICAL_FEED_FORWARD,
    ) -> None:
        if barrier_mode not in ("stall", "speculative"):
            raise ValueError(f"barrier_mode must be 'stall' or 'speculative', got {barrier_mode!r}")
        self.hierarchy = hierarchy
        self.qpu = qpu if qpu is not None else SuperconductingQpu()
        self.controller = controller if controller is not None else Controller()
        self.window_manager = (
            window_manager
            if window_manager is not None
            else SlidingWindow(commit_rounds=3, buffer_rounds=3)
        )
        self.syndrome_buffer = (
            syndrome_buffer
            if syndrome_buffer is not None
            else SyndromeBuffer(capacity_units=256, on_full="drop")
        )
        self.retention = (
            retention
            if retention is not None
            else RoundRetention(self.syndrome_buffer, mode="pin_until_landed")
        )
        self.uplink = uplink
        self.feedback_link = feedback_link
        self.pauli_frame = pauli_frame if pauli_frame is not None else PauliFrame()
        self.deadline_ticks = us_to_ticks(deadline_us) if deadline_us is not None else None
        self.barrier_mode = barrier_mode
        self.observers: list[Observer] = list(observers)
        self.integration_scope = integration_scope

        self._window_model_cache: dict[tuple[str, int, int, int, int, bool], WindowErrorModel] = {}

    def _emit(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        for obs in self.observers:
            obs.on_event(kind, tick, data)

    def _get_window_model(
        self,
        patch: PatchStream,
        start_r: int,
        end_r: int,
        commit_start: int,
        commit_end: int,
        *,
        pin_past_face: bool | None = None,
    ) -> WindowErrorModel:
        pin = (
            pin_past_face
            if pin_past_face is not None
            else (start_r > 0 and start_r == commit_start)
        )
        key = (patch.patch_id, start_r, end_r, commit_start, commit_end, pin)
        cached = self._window_model_cache.get(key)
        if cached is not None:
            return cached
        wm = patch.catalog.slice_window(
            round_start=start_r,
            round_end=end_r,
            commit_start=commit_start,
            commit_end=commit_end,
            pin_past_face=pin,
        )
        self._window_model_cache[key] = wm
        return wm

    def _build_thermal_summary(self) -> ThermalSummary:
        stage_mw: dict[str, float] = {}
        stage_budgets: dict[str, float] = {}
        for tier in self.hierarchy.tiers.values():
            td = tier.thermal_domain
            if td.budget_mw is not None:
                stage_budgets[td.stage] = td.budget_mw
            if tier.footprint is not None:
                st = tier.footprint.thermal_stage
                stage_mw[st] = stage_mw.get(st, 0.0) + tier.footprint.total_mw * tier.num_units
        return ThermalSummary(stage_mw=stage_mw, stage_budgets_mw=stage_budgets)

    @staticmethod
    def _bind_link(link: LinkModel | None, engine: Engine) -> None:
        if link is None:
            return
        if hasattr(link, "reset_for_shot"):
            link.reset_for_shot()
        if hasattr(link, "attach_engine"):
            link.attach_engine(engine)

    def run(
        self,
        workload: Workload,
        *,
        shots: int = 100,
        seed: int = 0,
    ) -> ShotReport:
        """Run `shots` concurrent event-driven simulations of `workload` -> C1-C5 `ShotReport`."""
        if shots <= 0:
            raise ValueError(f"shots must be >= 1, got {shots!r}")

        # Reset cumulative per-run stats so reusing a `System` starts cleanly
        self.hierarchy.reset_run_stats()
        self.retention.reset_stats()
        self.qpu.reset_stats()
        self.controller.reset_stats()

        patch_samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, patch in enumerate(workload.patches):
            sampler = patch.circuit.compile_detector_sampler(seed=seed + idx * 1009)
            dets, obs = sampler.sample(shots=shots, separate_observables=True)
            patch_samples[patch.patch_id] = (
                dets.astype(np.uint8, copy=False),
                obs.astype(np.uint8, copy=False),
            )

        logical_errors = 0
        total_windows = 0
        deadline_misses = 0
        buffer_drops = 0
        total_barrier_violations = 0
        latencies_us: list[float] = []
        breakdowns: list[LatencyBreakdown] = []
        total_horizon_ticks = 0
        total_stall_ticks = 0
        peak_buf_units = 0

        is_adaptive = isinstance(self.window_manager, AdaptiveWindow)
        is_parallel = isinstance(self.window_manager, ParallelWindow)
        is_speculative = isinstance(self.window_manager, SpeculativeWindow)

        for shot_idx in range(shots):
            st = self._run_single_shot(
                workload=workload,
                patch_samples=patch_samples,
                shot_idx=shot_idx,
                is_adaptive=is_adaptive,
                is_parallel=is_parallel,
                is_speculative=is_speculative,
                latencies_us=latencies_us,
                breakdowns=breakdowns,
            )
            if st["failed"]:
                logical_errors += 1
            total_windows += st["windows"]
            deadline_misses += st["dl_misses"]
            buffer_drops += st["drops"]
            total_stall_ticks += st["stall_ticks"]
            total_barrier_violations += st["barrier_violations"]
            peak_buf_units = max(peak_buf_units, st["peak_buf"])
            total_horizon_ticks += max(1, st["max_tick"])

        ler = logical_errors / shots
        ci_lo, ci_hi = wilson_ci(logical_errors, shots)
        primary = workload.primary_patch
        ler_per_round = (
            1.0 - (1.0 - min(0.999999, ler)) ** (1.0 / max(1, primary.total_rounds))
            if ler < 1.0
            else 1.0
        )

        mean_us, p50_us, p99_us, p999_us, max_us, overall_bd, p99_bd = compute_latency_summary(
            latencies_us, breakdowns
        )

        round_us = ticks_to_us(
            self.qpu.get_zone(primary.zone_name).round_clock.round_duration_ticks(0)
        )
        cycle_sec = max(1e-9, round_us * 1e-6 * primary.distance)
        peak_qlops = workload.num_patches / cycle_sec
        avg_stall_per_shot_s = (ticks_to_us(total_stall_ticks) * 1e-6) / shots
        shot_wall_s = max(
            1e-9,
            (primary.total_rounds * round_us * 1e-6) + avg_stall_per_shot_s,
        )
        eff_rounds_per_s = (primary.total_rounds * workload.num_patches) / shot_wall_s
        effective_qlops = (
            (primary.total_rounds / max(1, primary.distance))
            * workload.num_patches
            * (1.0 - ler)
            / shot_wall_s
        )

        tier_reports = self.hierarchy.build_tier_reports(total_horizon_ticks)
        thermal_summary = self._build_thermal_summary()

        return ShotReport(
            workload_name=workload.name,
            noise_model=workload.noise_model,
            p=workload.p,
            distance=primary.distance,
            rounds=primary.total_rounds,
            num_patches=workload.num_patches,
            num_shots=shots,
            integration_scope=self.integration_scope,
            logical_errors=logical_errors,
            logical_error_rate=ler,
            ler_ci_low=ci_lo,
            ler_ci_high=ci_hi,
            ler_per_round=ler_per_round,
            latency_mean_us=mean_us,
            latency_p50_us=p50_us,
            latency_p99_us=p99_us,
            latency_p999_us=p999_us,
            latency_max_us=max_us,
            breakdown=overall_bd,
            p99_breakdown=p99_bd,
            deadline_miss_rate=deadline_misses / max(1, total_windows),
            buffer_drop_rate=buffer_drops / max(1, total_windows),
            buffer_peak_units=peak_buf_units,
            barrier_violations=total_barrier_violations,
            total_stall_us=ticks_to_us(total_stall_ticks),
            tier_reports=tier_reports,
            thermal_summary=thermal_summary,
            peak_qlops=peak_qlops,
            effective_qlops=effective_qlops,
            effective_rounds_per_sec=eff_rounds_per_s,
            total_windows=total_windows,
        )

    def _run_single_shot(
        self,
        *,
        workload: Workload,
        patch_samples: dict[str, tuple[np.ndarray, np.ndarray]],
        shot_idx: int,
        is_adaptive: bool,
        is_parallel: bool,
        is_speculative: bool,
        latencies_us: list[float],
        breakdowns: list[LatencyBreakdown],
    ) -> dict[str, Any]:
        eng = Engine()
        self.controller.reset()
        self.retention.reset_for_shot()
        self.hierarchy.reset_shot_timing()
        self.hierarchy.attach_engine(eng)
        self._bind_link(self.uplink, eng)
        self._bind_link(self.feedback_link, eng)

        shot_frame = PauliFrame(
            num_observables=max(1, max(p.catalog.num_observables for p in workload.patches)),
            rollback_penalty_ticks=self.pauli_frame.rollback_penalty_ticks,
        )
        commit_stage = CommitStage(shot_frame)
        spec_verifier = (
            SpeculativeVerifier(propagating_only_restart=True) if is_speculative else None
        )
        use_seam_prop = (not is_parallel) and (not is_speculative)

        shot_state: dict[str, Any] = {
            "failed": False,
            "max_tick": 0,
            "windows": 0,
            "dl_misses": 0,
            "drops": 0,
            "stall_ticks": 0,
            "peak_buf": 0,
            "barrier_violations": 0,
        }

        stalled_rounds: list[tuple[str, int, Any, BufferUnit, int, int, int, Any]] = []
        patch_ctx: dict[str, dict[str, Any]] = {}
        for patch in workload.patches:
            dets_shot = patch_samples[patch.patch_id][0][shot_idx]
            round_ts = self.qpu.round_timestamps(patch.total_rounds, zone_name=patch.zone_name)
            if is_adaptive:
                assert isinstance(self.window_manager, AdaptiveWindow)
                plans: list[WindowSpec] = [
                    self.window_manager.next_window(
                        window_id=0, commit_start=0, total_rounds=patch.total_rounds
                    )
                ]
            else:
                plans = self.window_manager.plan_windows(patch.total_rounds)

            patch_ctx[patch.patch_id] = {
                "patch": patch,
                "raw_dets": dets_shot.copy(),
                "residual_dets": dets_shot.copy(),
                "round_ts": round_ts,
                "plans": plans,
                "plans_by_id": {sp.window_id: sp for sp in plans},
                "landed_rounds": set(),
                "round_ready_at": {},
                "round_readout_lat": {},
                "round_uplink_lat": {},
                "round_buf_lat": {},
                "round_erasures": {},
                "round_keys": {},
                "launched_windows": set(),
                "committed_windows": set(),
                "window_landed_at": {},
            }

        def _drain_stalled_rounds() -> None:
            if not stalled_rounds:
                return
            remaining = []
            woke_pids: set[str] = set()
            for entry in stalled_rounds:
                pid_s, r_s, ukey_s, unit_s, tq_s, tc_s, tl_s, pkt_s = entry
                if self.syndrome_buffer.has_room(size_bits=unit_s.size_bits, units=1):
                    admitted, t_buf = self.retention.ingest(unit_s, eng.now)
                    if admitted:
                        c = patch_ctx[pid_s]
                        c["round_keys"][r_s] = ukey_s
                        c["round_ready_at"][r_s] = t_buf
                        c["round_readout_lat"][r_s] = max(0, tc_s - tq_s)
                        c["round_uplink_lat"][r_s] = max(0, tl_s - tc_s)
                        c["round_buf_lat"][r_s] = max(0, t_buf - tl_s)
                        c["round_erasures"][r_s] = pkt_s.erasure_flags
                        c["landed_rounds"].add(r_s)
                        if self.syndrome_buffer.occupancy_units > shot_state["peak_buf"]:
                            shot_state["peak_buf"] = self.syndrome_buffer.occupancy_units
                        woke_pids.add(pid_s)
                        continue
                remaining.append(entry)
            stalled_rounds[:] = remaining
            for pid_w in woke_pids:
                _try_launch_ready_windows(pid_w)

        def _try_launch_ready_windows(pid: str) -> None:
            ctx = patch_ctx[pid]
            for spec in list(ctx["plans"]):
                wid = spec.window_id
                if wid in ctx["launched_windows"]:
                    continue
                if not all(
                    r in ctx["landed_rounds"] for r in range(spec.start_round, spec.end_round)
                ):
                    continue
                if not all(dep in ctx["committed_windows"] for dep in spec.depends_on):
                    continue
                ctx["launched_windows"].add(wid)
                _launch_window(pid, spec)

        def _launch_window(pid: str, spec: WindowSpec) -> None:
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            shot_state["windows"] += 1
            last_r = max(spec.start_round, spec.end_round - 1)
            t_window_qpu = ctx["round_ts"][last_r]
            t_window_arr = max(eng.now, ctx["round_ready_at"][last_r])
            r_keys = [
                ctx["round_keys"][r]
                for r in range(spec.start_round, spec.end_round)
                if r in ctx["round_keys"]
            ]
            self.retention.pin(
                r_keys, holder_tier=self.hierarchy.entry_tier, window_id=spec.window_id
            )

            pin_past = (
                use_seam_prop
                and spec.start_round > 0
                and spec.start_round == spec.commit_start
                and bool(spec.depends_on)
            )
            wm = self._get_window_model(
                patch,
                spec.start_round,
                spec.end_round,
                spec.commit_start,
                spec.commit_end,
                pin_past_face=pin_past,
            )
            src_dets = ctx["residual_dets"] if use_seam_prop else ctx["raw_dets"]
            w_syn = wm.extract_syndrome(src_dets)

            win_erasures: list[int] = []
            for r in range(spec.start_round, spec.end_round):
                win_erasures.extend(ctx["round_erasures"].get(r, ()))
            overlay = self.qpu.build_erasure_overlay(tuple(win_erasures), wm.num_edges)

            deadline = (
                t_window_qpu + self.deadline_ticks if self.deadline_ticks is not None else None
            )
            job = DecodeJob(
                stream_id=pid,
                window_id=spec.window_id,
                syndrome=w_syn,
                num_rounds=spec.num_rounds,
                window_model=wm,
                arrival_ticks=t_window_arr,
                deadline_ticks=deadline,
                weight_overlay=overlay,
                erasure_flags=tuple(win_erasures),
                is_critical=patch.is_critical,
                is_multi_patch=patch.is_multi_patch,
                speculation_depth=spec.window_id if is_speculative else 0,
            )

            if spec_verifier is not None:
                spec_verifier.register(
                    spec.window_id,
                    pid,
                    predicted_boundary=(0,),
                    speculation_depth=spec.window_id,
                    entangled_patches=patch.entangled_with,
                )

            def _slice_builder(
                esc: EscalationSlice,
                _patch: PatchStream = patch,
                _ctx: dict[str, Any] = ctx,
                _spec: WindowSpec = spec,
                _arr: int = t_window_arr,
                _dl: int | None = deadline,
            ) -> DecodeJob:
                if is_parallel and _spec.kind == "parallel_a":
                    assert isinstance(self.window_manager, ParallelWindow)
                    seam_spec = self.window_manager.build_seam_redecode(
                        _spec, _patch.total_rounds, new_window_id=_spec.window_id
                    )
                    s_r, e_r = seam_spec.start_round, seam_spec.end_round
                    cs_r, ce_r = seam_spec.commit_start, seam_spec.commit_end
                else:
                    s_r, e_r = esc.start_round, esc.end_round
                    cs_r, ce_r = esc.commit_start, esc.commit_end
                esc_pin = use_seam_prop and s_r > 0 and s_r == cs_r
                ewm = self._get_window_model(
                    _patch,
                    s_r,
                    e_r,
                    cs_r,
                    ce_r,
                    pin_past_face=esc_pin,
                )
                esrc = _ctx["residual_dets"] if esc_pin else _ctx["raw_dets"]
                esyn = ewm.extract_syndrome(esrc)
                esc_erasures: list[int] = []
                for r in range(s_r, e_r):
                    esc_erasures.extend(_ctx["round_erasures"].get(r, ()))
                e_overlay = self.qpu.build_erasure_overlay(tuple(esc_erasures), ewm.num_edges)
                return DecodeJob(
                    stream_id=_patch.patch_id,
                    window_id=_spec.window_id,
                    syndrome=esyn,
                    num_rounds=max(0, e_r - s_r),
                    window_model=ewm,
                    arrival_ticks=_arr,
                    deadline_ticks=_dl,
                    weight_overlay=e_overlay,
                    erasure_flags=tuple(esc_erasures),
                    is_critical=_patch.is_critical,
                    is_multi_patch=_patch.is_multi_patch,
                )

            def _on_provisional(l1_rec: TierExecutionRecord, will_escalate: bool) -> None:
                commit_stage.commit_provisional(
                    pid,
                    spec.window_id,
                    l1_rec.result.logical_flips,
                    l1_rec.finish_ticks,
                    escalated=will_escalate,
                )
                if is_adaptive and l1_rec.result.confidence is not None:
                    assert isinstance(self.window_manager, AdaptiveWindow)
                    self.window_manager.observe_confidence(l1_rec.result.confidence.score)

            def _on_final(outcome: HierarchyOutcome) -> None:
                if outcome.dropped:
                    shot_state["drops"] += 1

                esc_happened = bool(outcome.escalated_tiers)
                if esc_happened:
                    commit_stage.commit_final(
                        pid,
                        spec.window_id,
                        outcome.final_result.logical_flips,
                        outcome.finish_ticks,
                    )

                # Apply past-face seam propagation ONLY for sequential sliding/adaptive windows
                final_wm = outcome.final_job.window_model
                if use_seam_prop and final_wm is not None and spec.commit_end < patch.total_rounds:
                    final_wm.apply_commit_seam(
                        outcome.final_result.physical_edges, ctx["residual_dets"]
                    )

                if spec_verifier is not None:
                    spec_verifier.verify(
                        spec.window_id,
                        outcome.final_result.logical_flips,
                        propagates=bool(patch.t_barrier_rounds),
                    )

                ctx["committed_windows"].add(spec.window_id)
                if is_adaptive and not spec.is_final:
                    assert isinstance(self.window_manager, AdaptiveWindow)
                    nxt = self.window_manager.next_window(
                        window_id=spec.window_id + 1,
                        commit_start=spec.commit_end,
                        total_rounds=patch.total_rounds,
                    )
                    ctx["plans"].append(nxt)
                    ctx["plans_by_id"][nxt.window_id] = nxt

                _try_launch_ready_windows(pid)

                t_fb_start = outcome.finish_ticks
                fb_item = TransferItem(
                    item_id=spec.window_id,
                    flow_id=pid,
                    arrival_ticks=t_fb_start,
                    size_bits=max(1, len(outcome.final_result.logical_flips)),
                    header_bits=32,
                )

                def _on_fb_delivered(_it: TransferItem, t_fb_link: int, _drop: bool) -> None:
                    t_landed = self.controller.send_feedback(t_fb_link)
                    fb_ticks = max(0, t_landed - t_fb_start)
                    ctx["window_landed_at"][spec.window_id] = t_landed

                    stall_ticks = 0
                    barriers_in_win = [
                        b
                        for b in patch.t_barrier_rounds
                        if spec.commit_start <= b < spec.commit_end
                    ]
                    if barriers_in_win and self.barrier_mode == "stall":
                        barrier_due = ctx["round_ts"][max(barriers_in_win)]
                        if t_landed > barrier_due:
                            stall_ticks = t_landed - barrier_due
                            shot_state["stall_ticks"] += stall_ticks
                            if self.qpu.apply_stall(stall_ticks, zone_name=patch.zone_name):
                                shot_state["failed"] = True
                        m_out = self.qpu.magic_factory.request_state(t_landed)
                        if m_out.wait_ticks > 0:
                            stall_ticks += m_out.wait_ticks
                            shot_state["stall_ticks"] += m_out.wait_ticks
                        shot_frame.cross_non_clifford_barrier(
                            pid, spec.window_id, stall_ticks=stall_ticks
                        )

                    self.retention.release(
                        r_keys,
                        holder_tier=self.hierarchy.entry_tier,
                        window_id=spec.window_id,
                        now=t_landed,
                    )
                    _drain_stalled_rounds()

                    readout_t = ctx["round_readout_lat"][last_r]
                    link_t = ctx["round_uplink_lat"][last_r] + outcome.total_link_ticks
                    buf_t = ctx["round_buf_lat"][last_r]
                    bd = LatencyBreakdown(
                        readout_us=ticks_to_us(readout_t),
                        link_us=ticks_to_us(link_t),
                        queue_us=ticks_to_us(outcome.total_queue_ticks + buf_t),
                        decode_us=ticks_to_us(outcome.total_decode_ticks),
                        feedback_us=ticks_to_us(fb_ticks),
                        stall_us=ticks_to_us(stall_ticks),
                    )
                    breakdowns.append(bd)
                    latencies_us.append(bd.total_us)
                    if deadline is not None and t_landed > deadline:
                        shot_state["dl_misses"] += 1
                    if t_landed > shot_state["max_tick"]:
                        shot_state["max_tick"] = t_landed

                    self._emit(
                        "window_complete",
                        t_landed,
                        {
                            "shot": shot_idx,
                            "patch": pid,
                            "window_id": spec.window_id,
                            "final_tier": outcome.final_tier,
                            "latency_us": bd.total_us,
                        },
                    )

                if self.feedback_link is None:
                    _on_fb_delivered(fb_item, t_fb_start, False)
                else:
                    self.feedback_link.send(fb_item, t_fb_start, _on_fb_delivered)

            if self.observers:
                self._emit(
                    "flow_start",
                    t_window_arr,
                    {
                        "flow_id": f"{pid}:{spec.window_id}:buf->{self.hierarchy.entry_tier}",
                        "lane": "Buffer",
                        "name": f"Buffer->{self.hierarchy.entry_tier}",
                    },
                )
            self.hierarchy.submit_window_async(
                eng,
                job,
                arrival_ticks=t_window_arr,
                slice_builder=_slice_builder,
                window_bounds=(
                    spec.start_round,
                    spec.end_round,
                    spec.commit_start,
                    spec.commit_end,
                    patch.total_rounds,
                ),
                observers=self.observers,
                on_provisional=_on_provisional,
                on_final=_on_final,
            )

        for pid, ctx in patch_ctx.items():
            patch = ctx["patch"]
            dets_shot = ctx["raw_dets"]
            round_ts = ctx["round_ts"]
            for r in range(patch.total_rounds):
                t_qpu = round_ts[r]

                def _on_qpu_round(
                    _pid: str = pid,
                    _r: int = r,
                    _t_qpu: int = t_qpu,
                    _patch: PatchStream = patch,
                    _dets: np.ndarray = dets_shot,
                ) -> None:
                    c = patch_ctx[_pid]
                    r_det_indices = _patch.catalog.round_detector_indices(_r)
                    r_dets = (
                        _dets[list(r_det_indices)] if r_det_indices else np.zeros(0, dtype=np.uint8)
                    )
                    pkt = self.qpu.emit_round_packet(
                        block_id=_pid,
                        round_idx=_r,
                        t_ready_ticks=_t_qpu,
                        detectors=r_dets,
                        zone_name=_patch.zone_name,
                        is_final_round=(_r == _patch.total_rounds - 1),
                    )
                    pkt, item, t_ctrl = self.controller.ingest_round(pkt, _t_qpu)

                    def _on_uplink_rx(
                        _it: TransferItem,
                        t_link: int,
                        link_dropped: bool,
                        _pkt: Any = pkt,
                        _tc: int = t_ctrl,
                        _r_indices: tuple[int, ...] = r_det_indices,
                    ) -> None:
                        ukey = (shot_idx, _pid, _r)
                        dropped_round = link_dropped
                        t_buf = t_link
                        if not link_dropped:
                            unit = BufferUnit(
                                unit_key=ukey,
                                stream_id=_pid,
                                size_bits=max(1, _pkt.size_bits),
                                arrival_ticks=t_link,
                            )
                            admitted, t_buf = self.retention.ingest(unit, t_link)
                            # Consume NEW AQM signals once; AI when uncongested!
                            new_sigs = self.syndrome_buffer.consume_signals()
                            if new_sigs:
                                for sig in new_sigs:
                                    self.hierarchy.notify_congestion(sig)
                            elif admitted:
                                self.hierarchy.notify_congestion(None)

                            if not admitted:
                                if (
                                    self.syndrome_buffer.on_full == "stall"
                                    and self.syndrome_buffer.occupancy_units > 0
                                ):
                                    stalled_rounds.append(
                                        (_pid, _r, ukey, unit, _t_qpu, _tc, t_link, _pkt)
                                    )
                                    return
                                dropped_round = True

                        if dropped_round:
                            shot_state["drops"] += 1
                            # Lost syndrome bits genuinely erase that round's detectors!
                            for gd in _r_indices:
                                c["residual_dets"][gd] = 0
                                c["raw_dets"][gd] = 0
                        else:
                            c["round_keys"][_r] = ukey

                        c["round_ready_at"][_r] = t_buf
                        c["round_readout_lat"][_r] = max(0, _tc - _t_qpu)
                        c["round_uplink_lat"][_r] = max(0, t_link - _tc)
                        c["round_buf_lat"][_r] = max(0, t_buf - t_link)
                        c["round_erasures"][_r] = () if dropped_round else _pkt.erasure_flags
                        c["landed_rounds"].add(_r)
                        if self.syndrome_buffer.occupancy_units > shot_state["peak_buf"]:
                            shot_state["peak_buf"] = self.syndrome_buffer.occupancy_units
                        if self.observers:
                            self._emit(
                                "counter:buffer_occupancy",
                                t_buf,
                                {"units": self.syndrome_buffer.occupancy_units},
                            )
                        _try_launch_ready_windows(_pid)

                    if self.uplink is None:
                        _on_uplink_rx(item, t_ctrl, False)
                    else:
                        self.uplink.send(item, t_ctrl, _on_uplink_rx)

                eng.schedule_at(t_qpu, _on_qpu_round, label=f"qpu:{pid}:r{r}")

            if self.barrier_mode == "speculative":
                for b_r in patch.t_barrier_rounds:
                    if 0 <= b_r < len(round_ts):
                        t_bar = round_ts[b_r]

                        def _on_barrier(_pid: str = pid, _br: int = b_r) -> None:
                            c = patch_ctx[_pid]
                            wids = [sp.window_id for sp in c["plans"] if sp.commit_start <= _br]
                            if wids:
                                shot_frame.cross_non_clifford_barrier(_pid, max(wids))

                        eng.schedule_at(t_bar, _on_barrier, label=f"tbar:{pid}:r{b_r}")

        eng.run()

        for patch in workload.patches:
            obs_true = patch_samples[patch.patch_id][1][shot_idx]
            pred = shot_frame.get_frame(patch.patch_id)
            for obs_i in range(obs_true.size):
                p_bit = pred[obs_i] if obs_i < len(pred) else 0
                if (p_bit ^ int(obs_true[obs_i])) & 1:
                    shot_state["failed"] = True
                    break

        shot_state["barrier_violations"] = shot_frame.stats.barrier_violations
        return shot_state

    # ------------------------------------------------------------------
    # Turnkey Architecture Presets (1-tier, 2-tier, 3-tier, Multi-patch)
    # ------------------------------------------------------------------

    @classmethod
    def single_tier(
        cls,
        *,
        decoder: Any = None,
        timing: Any = None,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        qpu: QPU | None = None,
        deadline_us: float | None = None,
    ) -> System:
        """1-tier baseline (`L1` only): default PyMatching or Union-Find."""
        dec = decoder if decoder is not None else PyMatchingDecoder()
        tm = timing if timing is not None else FixedLatency(latency_us=0.5)
        hierarchy = DecodeHierarchy(tiers=[Tier(name="L1", decoder=dec, timing=tm)])
        return cls(
            hierarchy=hierarchy,
            qpu=qpu,
            window_manager=SlidingWindow(commit_rounds=commit_rounds, buffer_rounds=buffer_rounds),
            deadline_us=deadline_us,
        )

    @classmethod
    def two_tier(
        cls,
        *,
        l1_threshold: float = 2.0,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        l2_units: int = 2,
        qpu: QPU | None = None,
        deadline_us: float | None = None,
    ) -> System:
        """2-tier hierarchy (`L1` Helios UF + ClusterGap -> `L2` PyMatching MWPM)."""
        l1 = Tier(
            name="L1",
            decoder=UnionFindDecoder(),
            timing=HeliosFpgaCycleModel(),
            confidence=ClusterGap(window_aware=True),
        )
        l2 = Tier(
            name="L2",
            decoder=PyMatchingDecoder(),
            num_units=l2_units,
            timing=FixedLatency(latency_us=4.0),
        )
        edge = TierEdge(
            src="L1",
            dst="L2",
            contract=TierContract.ALL_OR_FALLBACK,
            policy=FixedThreshold(threshold=l1_threshold),
            scope=DoubleWindow(buffer_rounds=buffer_rounds),
            link=BacklineRoCE(),
        )
        hierarchy = DecodeHierarchy(tiers=[l1, l2], edges=[edge])
        return cls(
            hierarchy=hierarchy,
            qpu=qpu,
            window_manager=SlidingWindow(commit_rounds=commit_rounds, buffer_rounds=buffer_rounds),
            deadline_us=deadline_us,
        )

    @classmethod
    def three_tier(
        cls,
        *,
        l2_threshold: float = 2.0,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        l2_units: int = 2,
        l3_units: int = 2,
        qpu: QPU | None = None,
        deadline_us: float | None = None,
    ) -> System:
        """3-tier hierarchy (`L1` Cryo Lazy -> `L2` FPGA UF -> `L3` Host MWPM)."""
        l1 = Tier(
            name="L1",
            decoder=LazyDecoder(),
            timing=FixedLatency(latency_us=0.05),
        )
        l2 = Tier(
            name="L2",
            decoder=UnionFindDecoder(),
            num_units=l2_units,
            timing=HeliosFpgaCycleModel(),
            confidence=ClusterGap(window_aware=True),
        )
        l3_dec = PyMatchingDecoder()
        l3 = Tier(
            name="L3",
            decoder=l3_dec,
            num_units=l3_units,
            timing=FixedLatency(latency_us=6.0),
            confidence=ComplementaryGap(l3_dec),
        )
        edges = [
            TierEdge(
                src="L1",
                dst="L2",
                contract=TierContract.ALL_OR_FALLBACK,
                policy=FixedThreshold(threshold=0.0),
                link=CryoSerDes(),
            ),
            TierEdge(
                src="L2",
                dst="L3",
                contract=TierContract.ALL_OR_FALLBACK,
                policy=FixedThreshold(threshold=l2_threshold),
                scope=DoubleWindow(buffer_rounds=buffer_rounds),
                link=BacklineRoCE(),
            ),
        ]
        hierarchy = DecodeHierarchy(tiers=[l1, l2, l3], edges=edges)
        return cls(
            hierarchy=hierarchy,
            qpu=qpu,
            window_manager=SlidingWindow(commit_rounds=commit_rounds, buffer_rounds=buffer_rounds),
            deadline_us=deadline_us,
        )

    @classmethod
    def multi_patch(
        cls,
        *,
        l1_units: int = 4,
        l2_units: int = 2,
        l1_threshold: float = 2.0,
        scheduler: Any = None,
        qpu: QPU | None = None,
        deadline_us: float | None = 25.0,
    ) -> System:
        """Shared multi-patch pool preset (`L1` UF + SWIPER MFD -> `L2` MWPM)."""
        sched = scheduler if scheduler is not None else MostCritical()
        l1 = Tier(
            name="L1",
            decoder=UnionFindDecoder(),
            num_units=l1_units,
            timing=HeliosFpgaCycleModel(),
            confidence=ClusterGap(window_aware=True),
            scheduler=sched,
        )
        l2 = Tier(
            name="L2",
            decoder=PyMatchingDecoder(),
            num_units=l2_units,
            timing=FixedLatency(latency_us=5.0),
            scheduler=MostCritical(),
        )
        edge = TierEdge(
            src="L1",
            dst="L2",
            contract=TierContract.ALL_OR_FALLBACK,
            policy=FixedThreshold(threshold=l1_threshold),
            link=BacklineRoCE(),
        )
        return cls(
            hierarchy=DecodeHierarchy(tiers=[l1, l2], edges=[edge]),
            qpu=qpu,
            deadline_us=deadline_us,
        )


@dataclasses.dataclass(frozen=True)
class Task:
    """One Sinter-style parallel experiment specification."""

    name: str
    system_factory: Callable[[], System]
    workload: Workload
    shots: int = 100
    seed: int = 0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


def _run_task(task: Task) -> tuple[str, ShotReport]:
    sys_obj = task.system_factory()
    return (task.name, sys_obj.run(task.workload, shots=task.shots, seed=task.seed))


def collect(
    tasks: Sequence[Task],
    *,
    num_workers: int = 1,
) -> list[tuple[str, ShotReport]]:
    """Execute a sweep of `Task`s sequentially or across `num_workers` threads."""
    if num_workers <= 1 or len(tasks) <= 1:
        return [_run_task(t) for t in tasks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        return list(pool.map(_run_task, tasks))
