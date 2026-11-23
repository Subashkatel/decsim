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
    audit_evidence,
    compute_ccdf_quantiles,
    compute_latency_histogram,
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


def _sys_buf_has_room(buf: Any, size_bits: int) -> bool:
    try:
        return bool(buf.has_room(size_bits=size_bits, units=1))
    except TypeError:
        return bool(buf.has_room(size_bits))


def _sys_buf_occupancy(buf: Any) -> int:
    if hasattr(buf, "occupancy_units"):
        return int(buf.occupancy_units)
    store = getattr(buf, "store", None)
    if store is not None:
        return len(store)
    try:
        return len(buf)
    except TypeError:
        return 0


def _erased_detectors_to_edges(
    erased_global_dets: Sequence[int], wm: WindowErrorModel
) -> tuple[int, ...]:
    """Map global erased detector IDs onto local window fault/edge indices touching them."""
    if not erased_global_dets or wm.fault_count == 0 or wm.detector_count == 0:
        return ()
    erased_set = set(erased_global_dets)
    local_dets = [
        local_i for local_i, g_id in enumerate(wm.global_detector_ids) if int(g_id) in erased_set
    ]
    if not local_dets:
        return ()
    h_csr = wm.check_matrix.tocsr()
    edge_ids: set[int] = set()
    for ld in local_dets:
        cols = h_csr.indices[h_csr.indptr[ld] : h_csr.indptr[ld + 1]]
        edge_ids.update(int(c) for c in cols)
    return tuple(sorted(edge_ids))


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
        for _edge in self.hierarchy.edges:
            if isinstance(_edge.scope, DoubleWindow) and _edge.scope.absorbing:
                if not isinstance(self.window_manager, SlidingWindow):
                    raise ValueError(
                        "Absorbing DoubleWindow(absorbing=True) is only supported with "
                        f"SlidingWindow, got {type(self.window_manager).__name__!r}. "
                        "Use DoubleWindow(absorbing=False) or RedoWindow for other window managers."
                    )
                if _edge.src != self.hierarchy.entry_tier:
                    raise ValueError(
                        "Absorbing DoubleWindow(absorbing=True) is only supported on edges "
                        f"leaving entry_tier {self.hierarchy.entry_tier!r}, got {_edge.src!r}."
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

        self._window_model_cache: dict[
            tuple[str, int, int, int, int, bool, bool, bool], WindowErrorModel
        ] = {}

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
        pin_future_face: bool = False,
        own_past_seam: bool = False,
    ) -> WindowErrorModel:
        pin = (
            pin_past_face
            if pin_past_face is not None
            else (start_r > 0 and start_r == commit_start)
        )
        key = (
            patch.patch_id,
            start_r,
            end_r,
            commit_start,
            commit_end,
            pin,
            bool(pin_future_face),
            bool(own_past_seam),
        )
        cached = self._window_model_cache.get(key)
        if cached is not None:
            return cached
        wm = patch.catalog.slice_window(
            round_start=start_r,
            round_end=end_r,
            commit_start=commit_start,
            commit_end=commit_end,
            pin_past_face=pin,
            pin_future_face=pin_future_face,
            own_past_seam=own_past_seam,
        )
        self._window_model_cache[key] = wm
        return wm

    def _build_thermal_summary(self) -> ThermalSummary:
        stage_mw: dict[str, float] = {}
        stage_budgets: dict[str, float] = {}
        for tier in self.hierarchy.tiers.values():
            td = tier.thermal_domain
            if td is not None and td.budget_mw is not None:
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
        shot_offset: int = 0,
        precomputed_samples: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> ShotReport:
        """Run `shots` concurrent event-driven simulations of `workload` -> C1-C5 `ShotReport`.

        When `precomputed_samples` is provided (`{patch_id: (detectors, observables)}`),
        replays those exact traces instead of sampling Stim — enabling deterministic
        offline hardware latency replay and external `.b8` trace benchmarking.
        """
        if shots <= 0:
            raise ValueError(f"shots must be >= 1, got {shots!r}")
        if shot_offset < 0:
            raise ValueError(f"shot_offset must be >= 0, got {shot_offset!r}")

        # Reset cumulative per-run stats & caches so reusing a `System` starts cleanly
        self._window_model_cache.clear()
        self.hierarchy.reset_run_stats()
        self.retention.reset_stats()
        self.qpu.reset_stats()
        self.controller.reset_stats()
        if self.uplink is not None and hasattr(self.uplink, "reset_stats"):
            self.uplink.reset_stats()
        if self.feedback_link is not None and hasattr(self.feedback_link, "reset_stats"):
            self.feedback_link.reset_stats()
        if hasattr(self.window_manager, "reset_stats"):
            self.window_manager.reset_stats()

        patch_samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, patch in enumerate(workload.patches):
            if precomputed_samples is not None and patch.patch_id in precomputed_samples:
                dets, obs = precomputed_samples[patch.patch_id]
                if len(dets) < shots or len(obs) < shots:
                    raise ValueError(
                        f"precomputed_samples[{patch.patch_id!r}] has {len(dets)} shots, "
                        f"need >= {shots}"
                    )
                patch_samples[patch.patch_id] = (
                    np.asarray(dets[:shots], dtype=np.uint8),
                    np.asarray(obs[:shots], dtype=np.uint8),
                )
            else:
                patch_seed = int(np.random.SeedSequence([int(seed), idx]).generate_state(1)[0])
                sampler = patch.circuit.compile_detector_sampler(seed=patch_seed)
                dets, obs = sampler.sample(shots=shots, separate_observables=True)
                patch_samples[patch.patch_id] = (
                    dets.astype(np.uint8, copy=False),
                    obs.astype(np.uint8, copy=False),
                )

        logical_errors = 0
        patch_errors: dict[str, int] = {p.patch_id: 0 for p in workload.patches}
        patch_stall_ticks: dict[str, int] = {p.patch_id: 0 for p in workload.patches}
        total_windows = 0
        total_rounds_emitted = 0
        deadline_misses = 0
        round_drops = 0
        window_drops = 0
        total_barrier_violations = 0
        latencies_us: list[float] = []
        breakdowns: list[LatencyBreakdown] = []
        total_horizon_ticks = 0
        total_stall_ticks = 0
        peak_buf_units = 0
        pf_totals: dict[str, int] = {
            "provisional_commits": 0,
            "final_commits": 0,
            "repair_deltas": 0,
            "commuted_repairs": 0,
            "barrier_checks": 0,
            "barrier_stalls": 0,
            "barrier_violations": 0,
            "total_barrier_stall_ticks": 0,
            "total_rollback_ticks": 0,
            "total_write_port_wait_ticks": 0,
        }
        spec_totals: dict[str, int] = {
            "total_verified": 0,
            "total_mismatches": 0,
            "total_restarts": 0,
            "total_squashed_windows": 0,
            "max_temporal_blast_radius": 0,
            "max_spatial_blast_radius": 0,
            "ui_window_count": 0,
            "rollback_ticks": 0,
        }

        is_adaptive = isinstance(self.window_manager, AdaptiveWindow)
        is_parallel = isinstance(self.window_manager, ParallelWindow)
        is_speculative = isinstance(self.window_manager, SpeculativeWindow)

        for shot_idx in range(shots):
            st = self._run_single_shot(
                workload=workload,
                patch_samples=patch_samples,
                shot_idx=shot_idx,
                global_shot_idx=shot_offset + shot_idx,
                is_adaptive=is_adaptive,
                is_parallel=is_parallel,
                is_speculative=is_speculative,
                latencies_us=latencies_us,
                breakdowns=breakdowns,
            )
            if st["failed"]:
                logical_errors += 1
            for pid_f in st["patch_failed"]:
                patch_errors[pid_f] = patch_errors.get(pid_f, 0) + 1
            for pid_s, st_t in st["patch_stall_ticks"].items():
                patch_stall_ticks[pid_s] = patch_stall_ticks.get(pid_s, 0) + int(st_t)
            total_windows += st["windows"]
            total_rounds_emitted += st["rounds_emitted"]
            deadline_misses += st["dl_misses"]
            round_drops += st["round_drops"]
            window_drops += st["window_drops"]
            total_stall_ticks += st["stall_ticks"]
            total_barrier_violations += st["barrier_violations"]
            peak_buf_units = max(peak_buf_units, st["peak_buf"])
            total_horizon_ticks += max(1, st["max_tick"])
            for k, v in st["pauli_frame_stats"].items():
                pf_totals[k] += int(v)
            if is_speculative and "speculation" in st:
                sp_st = st["speculation"]
                for k in (
                    "total_verified",
                    "total_mismatches",
                    "total_restarts",
                    "total_squashed_windows",
                    "ui_window_count",
                    "rollback_ticks",
                ):
                    spec_totals[k] += int(sp_st[k])
                spec_totals["max_temporal_blast_radius"] = max(
                    spec_totals["max_temporal_blast_radius"],
                    int(sp_st["max_temporal_blast_radius"]),
                )
                spec_totals["max_spatial_blast_radius"] = max(
                    spec_totals["max_spatial_blast_radius"],
                    int(sp_st["max_spatial_blast_radius"]),
                )

        ler = logical_errors / shots
        ci_lo, ci_hi = wilson_ci(logical_errors, shots)
        primary = workload.primary_patch
        per_patch_ler = {pid: patch_errors[pid] / shots for pid in patch_errors}

        def _patch_ler_per_round(p_ler: float, n_rounds: int) -> float:
            if p_ler >= 0.5:
                return 0.5
            if p_ler <= 0.0:
                return 0.0
            return 0.5 * (1.0 - (1.0 - 2.0 * p_ler) ** (1.0 / max(1, n_rounds)))

        # Standard QEC mod-2 parity per-round LER (per-patch mean for multi-patch workloads)
        if workload.num_patches == 1:
            ler_per_round = _patch_ler_per_round(ler, primary.total_rounds)
        else:
            ler_per_round = float(
                sum(
                    _patch_ler_per_round(per_patch_ler[p.patch_id], p.total_rounds)
                    for p in workload.patches
                )
                / workload.num_patches
            )

        mean_us, p50_us, p99_us, p999_us, max_us, overall_bd, p99_bd = compute_latency_summary(
            latencies_us, breakdowns
        )

        # Heterogeneous patch round periods, distances, and survival probabilities
        peak_qlops = 0.0
        max_patch_wall_s = 0.0
        total_patch_rounds = 0
        eff_logical_cycles = 0.0
        for patch in workload.patches:
            p_round_us = ticks_to_us(
                self.qpu.get_zone(patch.zone_name).round_clock.round_duration_ticks(0)
            )
            p_cycle_s = max(1e-9, p_round_us * 1e-6 * max(1, patch.distance))
            peak_qlops += 1.0 / p_cycle_s
            p_nominal_s = patch.total_rounds * p_round_us * 1e-6
            p_avg_stall_s = (ticks_to_us(patch_stall_ticks.get(patch.patch_id, 0)) * 1e-6) / shots
            p_wall_s = p_nominal_s + p_avg_stall_s
            if p_wall_s > max_patch_wall_s:
                max_patch_wall_s = p_wall_s
            total_patch_rounds += patch.total_rounds
            p_surv = (
                (1.0 - ler) if workload.num_patches == 1 else (1.0 - per_patch_ler[patch.patch_id])
            )
            eff_logical_cycles += (patch.total_rounds / max(1, patch.distance)) * p_surv

        shot_wall_s = max(1e-9, max_patch_wall_s)
        eff_rounds_per_s = total_patch_rounds / shot_wall_s
        effective_qlops = eff_logical_cycles / shot_wall_s

        tier_reports = self.hierarchy.build_tier_reports(total_horizon_ticks)
        thermal_summary = self._build_thermal_summary()
        # Normalize round drops by rounds emitted and window drops by windows (bounded in [0, 1])
        drop_rate = min(
            1.0,
            (round_drops / max(1, total_rounds_emitted)) + (window_drops / max(1, total_windows)),
        )

        comp_ev: dict[str, Any] = {}
        for z_name, z_obj in self.qpu.zones.items():
            if hasattr(z_obj, "evidence"):
                comp_ev[f"qpu:zone:{z_name}"] = z_obj.evidence
        if self.uplink is not None and hasattr(self.uplink, "evidence"):
            comp_ev["link:uplink"] = self.uplink.evidence
        if self.feedback_link is not None and hasattr(self.feedback_link, "evidence"):
            comp_ev["link:feedback"] = self.feedback_link.evidence
        for edge in self.hierarchy.edges:
            if edge.link is not None and hasattr(edge.link, "evidence"):
                comp_ev[f"link:{edge.src}->{edge.dst}"] = edge.link.evidence

        extra_payload: dict[str, Any] = {
            "ccdf": compute_ccdf_quantiles(latencies_us),
            "latency_hist": compute_latency_histogram(latencies_us),
            "per_patch_ler": per_patch_ler,
            "per_patch_rounds": {p.patch_id: p.total_rounds for p in workload.patches},
            "pauli_frame": {
                "provisional_commits": pf_totals["provisional_commits"],
                "final_commits": pf_totals["final_commits"],
                "repair_deltas": pf_totals["repair_deltas"],
                "commuted_repairs": pf_totals["commuted_repairs"],
                "barrier_checks": pf_totals["barrier_checks"],
                "barrier_stalls": pf_totals["barrier_stalls"],
                "barrier_violations": pf_totals["barrier_violations"],
                "total_barrier_stall_us": ticks_to_us(pf_totals["total_barrier_stall_ticks"]),
                "total_rollback_us": ticks_to_us(pf_totals["total_rollback_ticks"]),
                "total_write_port_wait_us": ticks_to_us(pf_totals["total_write_port_wait_ticks"]),
            },
        }
        if is_speculative:
            extra_payload["speculation"] = {
                "total_verified": spec_totals["total_verified"],
                "total_mismatches": spec_totals["total_mismatches"],
                "total_restarts": spec_totals["total_restarts"],
                "total_squashed_windows": spec_totals["total_squashed_windows"],
                "max_temporal_blast_radius": spec_totals["max_temporal_blast_radius"],
                "max_spatial_blast_radius": spec_totals["max_spatial_blast_radius"],
                "ui_window_count": spec_totals["ui_window_count"],
                "rollback_us": ticks_to_us(spec_totals["rollback_ticks"]),
            }

        report = ShotReport(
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
            buffer_drop_rate=drop_rate,
            buffer_peak_units=peak_buf_units,
            barrier_violations=total_barrier_violations,
            total_stall_us=ticks_to_us(total_stall_ticks),
            tier_reports=tier_reports,
            thermal_summary=thermal_summary,
            peak_qlops=peak_qlops,
            effective_qlops=effective_qlops,
            effective_rounds_per_sec=eff_rounds_per_s,
            total_windows=total_windows,
            extra=extra_payload,
        )
        ev_audit = audit_evidence(report, component_evidence=comp_ev)
        report.extra["evidence_audit"] = ev_audit.to_dict()
        return report

    def _run_single_shot(
        self,
        *,
        workload: Workload,
        patch_samples: dict[str, tuple[np.ndarray, np.ndarray]],
        shot_idx: int,
        global_shot_idx: int,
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
        if hasattr(self.qpu.magic_factory, "reset_for_shot"):
            self.qpu.magic_factory.reset_for_shot()
        if hasattr(self.window_manager, "reset_for_shot"):
            self.window_manager.reset_for_shot()

        shot_frame = PauliFrame(
            num_observables=max(1, max(p.catalog.num_observables for p in workload.patches)),
            write_ports=len(self.pauli_frame._port_free),
            clock=self.pauli_frame.clock,
            write_cycles=self.pauli_frame.write_cycles,
            rollback_penalty_ticks=self.pauli_frame.rollback_penalty_ticks,
        )
        commit_stage = CommitStage(shot_frame)
        use_seam_prop = not is_parallel
        absorbing_edge: TierEdge | None = None
        if use_seam_prop and not is_speculative:
            for _edge in self.hierarchy.edges:
                if (
                    _edge.src == self.hierarchy.entry_tier
                    and isinstance(_edge.scope, DoubleWindow)
                    and _edge.scope.absorbing
                ):
                    absorbing_edge = _edge
                    break

        shot_state: dict[str, Any] = {
            "failed": False,
            "patch_failed": set(),
            "patch_stall_ticks": {p.patch_id: 0 for p in workload.patches},
            "max_tick": 0,
            "windows": 0,
            "rounds_emitted": 0,
            "dl_misses": 0,
            "round_drops": 0,
            "window_drops": 0,
            "stall_ticks": 0,
            "peak_buf": 0,
            "barrier_violations": 0,
        }

        stalled_rounds: list[
            tuple[str, int, Any, BufferUnit, int, int, int, Any, tuple[int, ...]]
        ] = []
        patch_ctx: dict[str, dict[str, Any]] = {}
        for patch in workload.patches:
            dets_shot = patch_samples[patch.patch_id][0][shot_idx]
            round_ts = list(
                self.qpu.round_timestamps(patch.total_rounds, zone_name=patch.zone_name)
            )
            if is_adaptive:
                assert isinstance(self.window_manager, AdaptiveWindow)
                plans: list[WindowSpec] = [
                    self.window_manager.next_window(
                        window_id=0,
                        commit_start=0,
                        total_rounds=patch.total_rounds,
                        patch_id=patch.patch_id,
                    )
                ]
            else:
                plans = self.window_manager.plan_windows(patch.total_rounds)

            patch_ctx[patch.patch_id] = {
                "patch": patch,
                "raw_dets": dets_shot.copy(),
                "residual_dets": dets_shot.copy(),
                "round_ts": round_ts,
                "actual_round_ts": {},
                "next_round_idx": 0,
                "qpu_round_gen": 0,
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
                "absorbed_windows": set(),
                "restart_own_past_seam": set(),
                "weak_committed": set(),
                "held_double_windows": [],
                "held_escalations": [],
                "frame_ready": {},
                "window_landed_at": {},
                "spec_verifier": (
                    SpeculativeVerifier(propagating_only_restart=True) if is_speculative else None
                ),
                "spec_gen": {},
                "spec_applied_seam": {},
                "spec_window_metrics": {},
                "spec_rollback_ticks": 0,
            }

        def _apply_pkt_detectors(
            c: dict[str, Any], r_indices: tuple[int, ...], pkt_det: np.ndarray
        ) -> None:
            n_det = int(pkt_det.size)
            for idx, gd in enumerate(r_indices):
                if idx < n_det:
                    new_v = int(pkt_det[idx]) & 1
                    old_v = int(c["raw_dets"][gd]) & 1
                    if new_v != old_v:
                        c["raw_dets"][gd] = new_v
                        c["residual_dets"][gd] = (int(c["residual_dets"][gd]) ^ 1) & 1

        def _map_global_erasures(
            r_indices: tuple[int, ...], local_erasures: tuple[int, ...]
        ) -> tuple[int, ...]:
            if not local_erasures or not r_indices:
                return ()
            return tuple(r_indices[idx] for idx in local_erasures if 0 <= idx < len(r_indices))

        def _drain_stalled_rounds() -> None:
            if not stalled_rounds:
                return
            remaining = []
            woke_pids: set[str] = set()
            for entry in stalled_rounds:
                pid_s, r_s, ukey_s, unit_s, tq_s, tc_s, tl_s, pkt_s, r_idx_s = entry
                if _sys_buf_has_room(self.syndrome_buffer, unit_s.size_bits):
                    admitted, t_buf = self.retention.ingest(unit_s, eng.now)
                    if admitted:
                        c = patch_ctx[pid_s]
                        _apply_pkt_detectors(c, r_idx_s, pkt_s.detectors)
                        c["round_keys"][r_s] = ukey_s
                        c["round_ready_at"][r_s] = t_buf
                        c["round_readout_lat"][r_s] = max(0, tc_s - tq_s)
                        c["round_uplink_lat"][r_s] = max(0, tl_s - tc_s)
                        c["round_buf_lat"][r_s] = max(0, t_buf - tl_s)
                        c["round_erasures"][r_s] = _map_global_erasures(
                            r_idx_s, pkt_s.erasure_flags
                        )
                        c["landed_rounds"].add(r_s)
                        if self.uplink is not None and hasattr(self.uplink, "release_credit"):
                            self.uplink.release_credit(t_buf, 1)
                        occ = _sys_buf_occupancy(self.syndrome_buffer)
                        if occ > shot_state["peak_buf"]:
                            shot_state["peak_buf"] = occ
                        woke_pids.add(pid_s)
                        continue
                remaining.append(entry)
            stalled_rounds[:] = remaining
            for pid_w in woke_pids:
                _try_launch_ready_windows(pid_w)

        def _try_release_held_double_windows(pid: str) -> None:
            if absorbing_edge is None:
                return
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            dst_rt = self.hierarchy.pools[absorbing_edge.dst]
            for h in ctx["held_double_windows"]:
                if h["launched"]:
                    continue
                s0, s1 = h["strong_start"], h["strong_end"]
                if not all(r in ctx["landed_rounds"] for r in range(s0, s1)):
                    continue
                rw_id = h["restart_wid"]
                if rw_id is not None and rw_id not in ctx["weak_committed"]:
                    continue
                h["launched"] = True
                pin_past = s0 > 0
                pin_future = rw_id is not None
                swm = self._get_window_model(
                    patch,
                    s0,
                    s1,
                    s0,
                    s1,
                    pin_past_face=pin_past,
                    pin_future_face=pin_future,
                )
                ssyn = swm.extract_syndrome(ctx["residual_dets"])
                s_erased_dets: list[int] = []
                for r in range(s0, s1):
                    s_erased_dets.extend(ctx["round_erasures"].get(r, ()))
                s_erased_edges = _erased_detectors_to_edges(s_erased_dets, swm)
                s_overlay = self.qpu.build_erasure_overlay(s_erased_edges, swm.num_edges)
                t_rel = max(eng.now, h["t_esc"])
                hold_wait = max(0, t_rel - h["t_esc"])
                sjob = DecodeJob(
                    stream_id=pid,
                    window_id=h["owner_wid"],
                    syndrome=ssyn,
                    num_rounds=max(0, s1 - s0),
                    window_model=swm,
                    arrival_ticks=t_rel,
                    deadline_ticks=h["deadline"],
                    weight_overlay=s_overlay,
                    erasure_flags=s_erased_edges,
                    is_critical=patch.is_critical,
                    is_multi_patch=patch.is_multi_patch,
                    metadata={"shot_idx": global_shot_idx},
                )
                t_link_start = t_rel

                def _dispatch_l2(
                    _t_arr_l2: int,
                    _drop_link: bool,
                    _h: dict[str, Any] = h,
                    _sjob: DecodeJob = sjob,
                    _t_ls: int = t_link_start,
                    _hw: int = hold_wait,
                ) -> None:
                    link_t_inter = max(0, _t_arr_l2 - _t_ls)
                    if _drop_link:
                        if absorbing_edge.link is not None and hasattr(
                            absorbing_edge.link, "release_credit"
                        ):
                            absorbing_edge.link.release_credit(_t_arr_l2, 1)
                        shot_state["window_drops"] += 1
                        # Fall back to upstream L1 decoder on the pinned strong slice
                        fb_res = self.hierarchy.pools[absorbing_edge.src].decoder.decode(_sjob)
                        f_ready, _ = commit_stage.commit_final(
                            pid, _h["owner_wid"], fb_res.logical_flips, _t_arr_l2
                        )
                        ctx["frame_ready"][_h["owner_wid"]] = max(
                            ctx["frame_ready"].get(_h["owner_wid"], 0), f_ready
                        )
                        ctx["committed_windows"].add(_h["owner_wid"])
                        _finish_window_feedback(
                            pid=pid,
                            spec=_h["spec"],
                            flips=fb_res.logical_flips,
                            finish_ticks=_t_arr_l2,
                            frame_ready_ticks=ctx["frame_ready"][_h["owner_wid"]],
                            total_link_ticks=link_t_inter,
                            total_queue_ticks=_h["l1_rec"].queue_wait_ticks + _hw,
                            total_decode_ticks=_h["l1_rec"].service_ticks,
                            dep_wait_ticks=_h["dep_wait_ticks"],
                            r_keys=_h["r_keys"],
                            last_r=_h["last_r"],
                            deadline=_h["deadline"],
                            final_tier=absorbing_edge.src,
                            dropped=True,
                            barrier_span=(_h["strong_start"], _h["strong_end"]),
                        )
                        return

                    def _on_l2_done(
                        l2_rec: TierExecutionRecord,
                        _h2: dict[str, Any] = _h,
                        _sjob2: DecodeJob = _sjob,
                        _lt: int = link_t_inter,
                        _hw2: int = _hw,
                    ) -> None:
                        if absorbing_edge.link is not None and hasattr(
                            absorbing_edge.link, "release_credit"
                        ):
                            absorbing_edge.link.release_credit(l2_rec.finish_ticks, 1)
                        if l2_rec.dropped:
                            shot_state["window_drops"] += 1
                        if l2_rec.dropped or l2_rec.result.timed_out or not l2_rec.result.converged:
                            fb_res = self.hierarchy.pools[absorbing_edge.src].decoder.decode(_sjob2)
                            final_flips = fb_res.logical_flips
                            final_tier_name = absorbing_edge.src
                        else:
                            final_flips = l2_rec.result.logical_flips
                            final_tier_name = absorbing_edge.dst
                            if absorbing_edge.policy is not None and hasattr(
                                absorbing_edge.policy, "observe_outcome"
                            ):
                                disagreed = final_flips != _h2["l1_rec"].result.logical_flips
                                absorbing_edge.policy.observe_outcome(
                                    escalated=True,
                                    probed=bool(_h2.get("was_probed", False)),
                                    disagreed=disagreed,
                                )
                        f_ready, _ = commit_stage.commit_final(
                            pid,
                            _h2["owner_wid"],
                            final_flips,
                            l2_rec.finish_ticks,
                        )
                        ctx["frame_ready"][_h2["owner_wid"]] = max(
                            ctx["frame_ready"].get(_h2["owner_wid"], 0), f_ready
                        )
                        ctx["committed_windows"].add(_h2["owner_wid"])
                        _finish_window_feedback(
                            pid=pid,
                            spec=_h2["spec"],
                            flips=final_flips,
                            finish_ticks=l2_rec.finish_ticks,
                            frame_ready_ticks=ctx["frame_ready"][_h2["owner_wid"]],
                            total_link_ticks=_lt,
                            total_queue_ticks=(
                                _h2["l1_rec"].queue_wait_ticks + l2_rec.queue_wait_ticks + _hw2
                            ),
                            total_decode_ticks=(_h2["l1_rec"].service_ticks + l2_rec.service_ticks),
                            dep_wait_ticks=_h2["dep_wait_ticks"],
                            r_keys=_h2["r_keys"],
                            last_r=_h2["last_r"],
                            deadline=_h2["deadline"],
                            final_tier=final_tier_name,
                            dropped=l2_rec.dropped,
                            barrier_span=(_h2["strong_start"], _h2["strong_end"]),
                        )

                    dst_rt.submit_async(
                        eng,
                        _sjob,
                        arrival_ticks=_t_arr_l2,
                        link_ticks=link_t_inter,
                        on_complete=_on_l2_done,
                    )

                if absorbing_edge.link is None:
                    _dispatch_l2(t_rel, False)
                else:
                    l_item = TransferItem(
                        item_id=h["owner_wid"],
                        flow_id=f"{pid}:{absorbing_edge.src}->{absorbing_edge.dst}",
                        arrival_ticks=t_rel,
                        size_bits=max(1, int(ssyn.size)),
                        header_bits=64,
                    )
                    absorbing_edge.link.send(
                        l_item,
                        t_rel,
                        lambda _it, _ta, _dr, _fn=_dispatch_l2: _fn(_ta, _dr),
                    )

        def _try_release_held_escalations(pid: str) -> None:
            ctx = patch_ctx[pid]
            held = ctx["held_escalations"]
            if not held:
                return
            still_held = []
            to_fire = []
            for req_start, req_end, t_esc, resume_fn in held:
                if all(r in ctx["landed_rounds"] for r in range(req_start, req_end)):
                    to_fire.append((t_esc, resume_fn))
                else:
                    still_held.append((req_start, req_end, t_esc, resume_fn))
            held[:] = still_held
            for t_esc, resume_fn in to_fire:
                resume_fn(max(eng.now, t_esc))

        def _apply_patch_stall(pid: str, barrier_round: int, stall_ticks: int) -> None:
            if stall_ticks <= 0:
                return
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            rts = ctx["round_ts"]
            # Never shift rounds already emitted by the QPU — only shift future un-emitted rounds!
            start_j = max(barrier_round + 1, int(ctx["next_round_idx"]))
            for j in range(start_j, len(rts)):
                rts[j] += stall_ticks
            if ctx["next_round_idx"] < patch.total_rounds and ctx["next_round_idx"] >= start_j:
                ctx["qpu_round_gen"] += 1
                _schedule_next_qpu_round(pid)

        def _finish_window_feedback(
            *,
            pid: str,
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
            spec_gen: int | None = None,
            barrier_span: tuple[int, int] | None = None,
        ) -> None:
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            t_fb_start = max(finish_ticks, frame_ready_ticks)
            fb_item = TransferItem(
                item_id=spec.window_id,
                flow_id=pid,
                arrival_ticks=t_fb_start,
                size_bits=max(1, len(flips)),
                header_bits=32,
            )

            def _on_fb(_it: TransferItem, t_fb_link: int, _drop: bool) -> None:
                if self.feedback_link is not None and hasattr(self.feedback_link, "release_credit"):
                    self.feedback_link.release_credit(t_fb_link, 1)
                if (
                    is_speculative
                    and spec_gen is not None
                    and spec_gen != ctx["spec_gen"].get(spec.window_id, 0)
                ):
                    return
                if _drop:
                    shot_state["window_drops"] += 1
                    zeros = tuple(0 for _ in flips)
                    drop_ready = shot_frame.commit(
                        pid, spec.window_id, zeros, t_fb_link, provisional=False
                    )
                    t_landed = max(t_fb_link, drop_ready)
                else:
                    t_landed = self.controller.send_feedback(t_fb_link)
                fb_ticks = max(0, t_landed - finish_ticks)
                ctx["window_landed_at"][spec.window_id] = t_landed

                decoder_stall_ticks = 0
                magic_wait_ticks = 0
                b_lo, b_hi = (
                    barrier_span
                    if barrier_span is not None
                    else (spec.commit_start, spec.commit_end)
                )
                barriers_in_win = [b for b in patch.t_barrier_rounds if b_lo <= b < b_hi]
                if barriers_in_win and self.barrier_mode == "stall":
                    b_max = max(barriers_in_win)
                    # Count only NEW delay AFTER the last needed round left the QPU AND after
                    # any earlier barrier stall on this patch (no buffer wait / double charge).
                    t_last_needed = ctx["actual_round_ts"].get(last_r, ctx["round_ts"][last_r])
                    barrier_due = max(
                        ctx["actual_round_ts"].get(b_max, ctx["round_ts"][b_max]),
                        t_last_needed,
                        ctx.get("last_barrier_resolved_at", 0),
                    )
                    if t_landed > barrier_due:
                        decoder_stall_ticks = t_landed - barrier_due
                        shot_state["stall_ticks"] += decoder_stall_ticks
                        shot_state["patch_stall_ticks"][pid] += decoder_stall_ticks
                        if self.qpu.apply_stall(
                            decoder_stall_ticks,
                            zone_name=patch.zone_name,
                            distance=patch.distance,
                        ):
                            shot_state["failed"] = True
                            shot_state["patch_failed"].add(pid)
                    m_out = self.qpu.magic_factory.request_state(t_landed)
                    if m_out.wait_ticks > 0:
                        magic_wait_ticks = m_out.wait_ticks
                        shot_state["stall_ticks"] += magic_wait_ticks
                        shot_state["patch_stall_ticks"][pid] += magic_wait_ticks
                        if self.qpu.apply_stall(
                            magic_wait_ticks,
                            zone_name=patch.zone_name,
                            distance=patch.distance,
                        ):
                            shot_state["failed"] = True
                            shot_state["patch_failed"].add(pid)
                    total_win_stall = decoder_stall_ticks + magic_wait_ticks
                    ctx["last_barrier_resolved_at"] = max(
                        ctx.get("last_barrier_resolved_at", 0),
                        t_landed + magic_wait_ticks,
                    )
                    if total_win_stall > 0:
                        _apply_patch_stall(pid, b_max, total_win_stall)
                    shot_frame.cross_non_clifford_barrier(
                        pid,
                        spec.window_id,
                        window_ids=(spec.window_id,),
                        stall_ticks=total_win_stall,
                    )

                if release_retention:
                    self.retention.release(
                        r_keys,
                        holder_tier=self.hierarchy.entry_tier,
                        window_id=spec.window_id,
                        now=t_landed,
                    )
                    _drain_stalled_rounds()

                # AIMD additive increase once per uncongested completed window (not per QPU round)
                if not (_drop or dropped):
                    self.hierarchy.notify_congestion(None)

                t_complete = t_landed + magic_wait_ticks
                readout_t = ctx["round_readout_lat"][last_r]
                link_t = ctx["round_uplink_lat"][last_r] + total_link_ticks
                buf_t = ctx["round_buf_lat"][last_r]
                # Eq. 1 wall-clock conservation: bd.stall_us holds strictly additive
                # post-feedback wait (magic_wait_ticks); overlapping decoder_stall is
                # already captured in readout+link+queue+decode+feedback and total_stall_us.
                bd = LatencyBreakdown(
                    readout_us=ticks_to_us(readout_t),
                    link_us=ticks_to_us(link_t),
                    queue_us=ticks_to_us(total_queue_ticks + buf_t + dep_wait_ticks),
                    decode_us=ticks_to_us(total_decode_ticks),
                    feedback_us=ticks_to_us(fb_ticks),
                    stall_us=ticks_to_us(magic_wait_ticks),
                )
                is_dl_miss = deadline is not None and t_complete > deadline
                if is_speculative:
                    ctx["spec_window_metrics"][spec.window_id] = (bd, bd.total_us, is_dl_miss)
                else:
                    breakdowns.append(bd)
                    latencies_us.append(bd.total_us)
                    if is_dl_miss:
                        shot_state["dl_misses"] += 1
                if t_complete > shot_state["max_tick"]:
                    shot_state["max_tick"] = t_complete

                self._emit(
                    "window_complete",
                    t_landed,
                    {
                        "shot": shot_idx,
                        "patch": pid,
                        "window_id": spec.window_id,
                        "final_tier": final_tier,
                        "latency_us": bd.total_us,
                        "dropped": _drop or dropped,
                    },
                )

            if self.feedback_link is None:
                _on_fb(fb_item, t_fb_start, False)
            else:
                self.feedback_link.send(fb_item, t_fb_start, _on_fb)

        def _spec_causal_dets(c: dict[str, Any], up_to_wid: int) -> np.ndarray:
            """Return `raw_dets` XORed strictly with applied seams of windows `< up_to_wid`."""
            dets = c["raw_dets"].copy()
            for j in sorted(c["spec_applied_seam"]):
                if j < up_to_wid:
                    s_wm, s_edges = c["spec_applied_seam"][j]
                    s_wm.apply_commit_seam(s_edges, dets)
            return dets

        def _try_launch_ready_windows(pid: str) -> None:
            _try_release_held_escalations(pid)
            _try_release_held_double_windows(pid)
            ctx = patch_ctx[pid]
            if is_speculative and eng.now < ctx.get("spec_cooldown_until", 0):
                return
            max_spec_depth = (
                int(self.window_manager.max_speculation_depth)
                if is_speculative and isinstance(self.window_manager, SpeculativeWindow)
                else 0
            )
            for spec in list(ctx["plans"]):
                wid = spec.window_id
                if wid in ctx["launched_windows"] or wid in ctx["absorbed_windows"]:
                    continue
                if is_speculative and max_spec_depth > 0:
                    in_flight = len(ctx["launched_windows"] - ctx["committed_windows"])
                    if in_flight >= max_spec_depth:
                        break
                if not all(
                    r in ctx["landed_rounds"] for r in range(spec.start_round, spec.end_round)
                ):
                    continue
                if not all(
                    dep in ctx["committed_windows"] or dep in ctx["absorbed_windows"]
                    for dep in spec.depends_on
                ):
                    continue
                ctx["launched_windows"].add(wid)
                _launch_window(pid, spec, is_rollback=(ctx["spec_gen"].get(wid, 0) > 0))

        def _launch_window(
            pid: str,
            spec: WindowSpec,
            *,
            is_rollback: bool = False,
        ) -> None:
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            if not is_speculative:
                shot_state["windows"] += 1
            last_r = max(spec.start_round, spec.end_round - 1)
            t_window_qpu = ctx["actual_round_ts"].get(last_r, ctx["round_ts"][last_r])
            t_round_ready = ctx["round_ready_at"][last_r]
            t_window_arr = max(eng.now, t_round_ready)
            dep_wait_ticks = max(0, t_window_arr - t_round_ready)
            r_keys = [
                ctx["round_keys"][r]
                for r in range(spec.start_round, spec.end_round)
                if r in ctx["round_keys"]
            ]
            if not is_rollback:
                self.retention.pin(
                    r_keys, holder_tier=self.hierarchy.entry_tier, window_id=spec.window_id
                )

            my_spec_gen = ctx["spec_gen"].get(spec.window_id, 0)
            is_restart_win = spec.window_id in ctx["restart_own_past_seam"]
            if is_parallel:
                if spec.kind == "parallel_a":
                    wm = self._get_window_model(
                        patch,
                        spec.start_round,
                        spec.end_round,
                        spec.commit_start,
                        spec.commit_end,
                        pin_past_face=False,
                        pin_future_face=False,
                        own_past_seam=(spec.commit_start > 0),
                    )
                    src_dets = ctx["raw_dets"]
                else:
                    # Skoric 2-layer Layer B: both adjacent Layer A windows already
                    # committed and pinned their seams into `residual_dets`!
                    has_right_a = len(spec.depends_on) == 2
                    wm = self._get_window_model(
                        patch,
                        spec.commit_start,
                        spec.commit_end,
                        spec.commit_start,
                        spec.commit_end,
                        pin_past_face=True,
                        pin_future_face=has_right_a,
                        own_past_seam=False,
                    )
                    src_dets = ctx["residual_dets"]
            else:
                pin_past = (
                    use_seam_prop
                    and not is_restart_win
                    and spec.start_round > 0
                    and spec.start_round == spec.commit_start
                    and (bool(spec.depends_on) or is_speculative)
                )
                wm = self._get_window_model(
                    patch,
                    spec.start_round,
                    spec.end_round,
                    spec.commit_start,
                    spec.commit_end,
                    pin_past_face=pin_past,
                    own_past_seam=is_restart_win,
                )
                if is_speculative:
                    src_dets = _spec_causal_dets(ctx, spec.window_id)
                elif use_seam_prop:
                    src_dets = ctx["residual_dets"]
                else:
                    src_dets = ctx["raw_dets"]
            w_syn = wm.extract_syndrome(src_dets)

            win_erased_dets: list[int] = []
            for r in range(wm.round_start, wm.round_end):
                win_erased_dets.extend(ctx["round_erasures"].get(r, ()))
            erased_edges = _erased_detectors_to_edges(win_erased_dets, wm)
            overlay = self.qpu.build_erasure_overlay(erased_edges, wm.num_edges)

            patch_dl_ticks = (
                us_to_ticks(patch.deadline_us)
                if patch.deadline_us is not None
                else self.deadline_ticks
            )
            deadline = t_window_qpu + patch_dl_ticks if patch_dl_ticks is not None else None
            job = DecodeJob(
                stream_id=pid,
                window_id=spec.window_id,
                syndrome=w_syn,
                num_rounds=spec.num_rounds,
                window_model=wm,
                arrival_ticks=t_window_arr,
                deadline_ticks=deadline,
                weight_overlay=overlay,
                erasure_flags=erased_edges,
                is_critical=patch.is_critical,
                is_multi_patch=patch.is_multi_patch,
                speculation_depth=spec.window_id if is_speculative else 0,
                metadata={"shot_idx": global_shot_idx},
            )

            patch_spec_verifier = ctx["spec_verifier"]
            if patch_spec_verifier is not None:
                speculated_syn = tuple(int(b) & 1 for b in w_syn)
                patch_spec_verifier.register(
                    spec.window_id,
                    pid,
                    predicted_boundary=speculated_syn,
                    speculation_depth=spec.window_id,
                    entangled_patches=patch.entangled_with,
                    unconfirmed_input=(
                        spec.window_id > 0 and (spec.window_id - 1) not in ctx["committed_windows"]
                    ),
                )

            def _resolve_slice_bounds(
                esc: EscalationSlice | None,
                *,
                count_redecode: bool = False,
                _patch: PatchStream = patch,
                _spec: WindowSpec = spec,
            ) -> tuple[int, int, int, int]:
                if is_parallel and _spec.kind == "parallel_a":
                    assert isinstance(self.window_manager, ParallelWindow)
                    if count_redecode:
                        seam_spec = self.window_manager.build_seam_redecode(
                            _spec, _patch.total_rounds, new_window_id=_spec.window_id
                        )
                        s_r, e_r = seam_spec.start_round, seam_spec.end_round
                        cs_r, ce_r = seam_spec.commit_start, seam_spec.commit_end
                    else:
                        pad = self.window_manager.buffer_rounds
                        s_r = max(0, _spec.start_round - pad)
                        e_r = min(_patch.total_rounds, _spec.end_round + pad)
                        cs_r, ce_r = _spec.commit_start, _spec.commit_end
                elif is_parallel and _spec.kind == "parallel_b":
                    s_r, e_r = _spec.commit_start, _spec.commit_end
                    cs_r, ce_r = _spec.commit_start, _spec.commit_end
                elif esc is not None:
                    s_r, e_r = esc.start_round, esc.end_round
                    cs_r, ce_r = esc.commit_start, esc.commit_end
                    # Preserve already-committed past seam on forward sliding windows:
                    # window k-1 already pinned commit_start in `residual_dets`, so L2
                    # expands future buffer [cs_r, e_r) without unpinning past face!
                    if use_seam_prop and _spec.start_round == _spec.commit_start > 0:
                        s_r = max(s_r, cs_r)
                else:
                    s_r, e_r = _spec.start_round, _spec.end_round
                    cs_r, ce_r = _spec.commit_start, _spec.commit_end
                e_r = min(e_r, _patch.total_rounds)
                ce_r = min(ce_r, e_r)
                return s_r, e_r, cs_r, ce_r

            def _await_slice(
                esc: EscalationSlice | None,
                t_esc: int,
                resume_fn: Callable[[int], None],
                _ctx: dict[str, Any] = ctx,
            ) -> None:
                s_r, e_r, _, _ = _resolve_slice_bounds(esc, count_redecode=False)
                if all(r in _ctx["landed_rounds"] for r in range(s_r, e_r)):
                    resume_fn(t_esc)
                else:
                    _ctx["held_escalations"].append((s_r, e_r, t_esc, resume_fn))

            def _slice_builder(
                esc: EscalationSlice,
                _patch: PatchStream = patch,
                _ctx: dict[str, Any] = ctx,
                _spec: WindowSpec = spec,
                _arr: int = t_window_arr,
                _dl: int | None = deadline,
            ) -> DecodeJob:
                s_r, e_r, cs_r, ce_r = _resolve_slice_bounds(esc, count_redecode=True)
                if not all(r in _ctx["landed_rounds"] for r in range(s_r, e_r)):
                    raise RuntimeError(
                        f"Causality violation on patch {_patch.patch_id!r} window "
                        f"{_spec.window_id}: requested rounds [{s_r}, {e_r}) before all "
                        "rounds landed from QPU."
                    )
                if is_parallel and _spec.kind == "parallel_a":
                    ewm = self._get_window_model(
                        _patch,
                        s_r,
                        e_r,
                        cs_r,
                        ce_r,
                        pin_past_face=False,
                        pin_future_face=False,
                        own_past_seam=(cs_r > 0),
                    )
                    esrc = _ctx["raw_dets"]
                elif is_parallel and _spec.kind == "parallel_b":
                    ewm = self._get_window_model(
                        _patch,
                        s_r,
                        e_r,
                        cs_r,
                        ce_r,
                        pin_past_face=True,
                        pin_future_face=(len(_spec.depends_on) == 2),
                        own_past_seam=False,
                    )
                    esrc = _ctx["residual_dets"]
                else:
                    esc_pin = use_seam_prop and s_r > 0 and s_r == cs_r
                    ewm = self._get_window_model(
                        _patch,
                        s_r,
                        e_r,
                        cs_r,
                        ce_r,
                        pin_past_face=esc_pin,
                    )
                    if is_speculative and esc_pin:
                        esrc = _spec_causal_dets(_ctx, _spec.window_id)
                    elif esc_pin:
                        esrc = _ctx["residual_dets"]
                    else:
                        esrc = _ctx["raw_dets"]
                esyn = ewm.extract_syndrome(esrc)
                esc_erased_dets: list[int] = []
                for r in range(s_r, e_r):
                    esc_erased_dets.extend(_ctx["round_erasures"].get(r, ()))
                e_erased_edges = _erased_detectors_to_edges(esc_erased_dets, ewm)
                e_overlay = self.qpu.build_erasure_overlay(e_erased_edges, ewm.num_edges)
                return DecodeJob(
                    stream_id=_patch.patch_id,
                    window_id=_spec.window_id,
                    syndrome=esyn,
                    num_rounds=max(0, e_r - s_r),
                    window_model=ewm,
                    arrival_ticks=max(_arr, eng.now),
                    deadline_ticks=_dl,
                    weight_overlay=e_overlay,
                    erasure_flags=e_erased_edges,
                    is_critical=_patch.is_critical,
                    is_multi_patch=_patch.is_multi_patch,
                    metadata={"shot_idx": global_shot_idx},
                )

            def _on_provisional(l1_rec: TierExecutionRecord, will_escalate: bool) -> None:
                if is_speculative and my_spec_gen != ctx["spec_gen"].get(spec.window_id, 0):
                    return
                p_ready = commit_stage.commit_provisional(
                    pid,
                    spec.window_id,
                    l1_rec.result.logical_flips,
                    l1_rec.finish_ticks,
                    escalated=will_escalate,
                )
                ctx["frame_ready"][spec.window_id] = max(
                    ctx["frame_ready"].get(spec.window_id, 0), p_ready
                )
                if is_adaptive and l1_rec.result.confidence is not None:
                    assert isinstance(self.window_manager, AdaptiveWindow)
                    self.window_manager.observe_confidence(
                        l1_rec.result.confidence.score, patch_id=pid
                    )

            def _on_final(outcome: HierarchyOutcome) -> None:
                if is_speculative and my_spec_gen != ctx["spec_gen"].get(spec.window_id, 0):
                    return
                if outcome.dropped:
                    shot_state["window_drops"] += 1

                esc_happened = bool(outcome.escalated_tiers)
                if esc_happened:
                    f_ready, _ = commit_stage.commit_final(
                        pid,
                        spec.window_id,
                        outcome.final_result.logical_flips,
                        outcome.finish_ticks,
                    )
                    ctx["frame_ready"][spec.window_id] = max(
                        ctx["frame_ready"].get(spec.window_id, 0), f_ready
                    )

                # Apply seam propagation for sliding/adaptive/speculative AND Skoric Layer A
                final_wm = outcome.final_job.window_model
                needs_seam_prop = (use_seam_prop and spec.commit_end < patch.total_rounds) or (
                    is_parallel and spec.kind == "parallel_a"
                )
                if needs_seam_prop and final_wm is not None:
                    if (
                        not outcome.dropped
                        and not outcome.final_result.timed_out
                        and outcome.final_result.physical_edges is None
                    ):
                        raise ValueError(
                            f"Decoder on tier {outcome.final_tier!r} returned physical_edges=None "
                            f"on non-final window {spec.window_id} (commit_end={spec.commit_end} < "
                            f"total_rounds={patch.total_rounds}). Window seam propagation requires "
                            "physical fault selections (`physical_edges`) to propagate boundary "
                            "defects cleanly. Either return `physical_edges` from your decoder "
                            "or run whole-shot decoding (`SlidingWindow("
                            "commit_rounds=total_rounds, buffer_rounds=0)`)."
                        )
                    if is_speculative:
                        if outcome.final_result.physical_edges is not None:
                            ctx["spec_applied_seam"][spec.window_id] = (
                                final_wm,
                                outcome.final_result.physical_edges.copy(),
                            )
                        else:
                            ctx["spec_applied_seam"].pop(spec.window_id, None)
                    elif outcome.final_result.physical_edges is not None:
                        final_wm.apply_commit_seam(
                            outcome.final_result.physical_edges, ctx["residual_dets"]
                        )

                ctx["committed_windows"].add(spec.window_id)

                # Real speculative verification & full causal-cone rollback of all later windows
                if patch_spec_verifier is not None:
                    later_launched = sorted(
                        w for w in ctx["launched_windows"] if w > spec.window_id
                    )
                    for w_chk in later_launched:
                        sp_chk = ctx["plans_by_id"].get(w_chk)
                        if sp_chk is None:
                            continue
                        chk_pin = (
                            sp_chk.start_round > 0 and sp_chk.start_round == sp_chk.commit_start
                        )
                        wm_chk = self._get_window_model(
                            patch,
                            sp_chk.start_round,
                            sp_chk.end_round,
                            sp_chk.commit_start,
                            sp_chk.commit_end,
                            pin_past_face=chk_pin,
                        )
                        actual_syn = tuple(
                            int(b) & 1
                            for b in wm_chk.extract_syndrome(_spec_causal_dets(ctx, w_chk))
                        )
                        v_out = patch_spec_verifier.verify(w_chk, actual_syn, propagates=True)
                        if v_out.restarted:
                            rb_pen = shot_frame.rollback_penalty_ticks
                            if rb_pen > 0:
                                shot_state["stall_ticks"] += rb_pen
                                ctx["spec_rollback_ticks"] += rb_pen
                            # Squash EVERY launched window >= w_chk in the causal cone
                            to_squash = [w for w in later_launched if w >= w_chk]
                            for w_sq in to_squash:
                                ctx["spec_applied_seam"].pop(w_sq, None)
                                commit_stage.reset_window(pid, w_sq)
                                ctx["spec_gen"][w_sq] = ctx["spec_gen"].get(w_sq, 0) + 1
                                ctx["launched_windows"].discard(w_sq)
                                ctx["committed_windows"].discard(w_sq)
                                ctx["frame_ready"].pop(w_sq, None)
                                ctx["spec_window_metrics"].pop(w_sq, None)
                            if rb_pen > 0:
                                resume_at = eng.now + rb_pen
                                ctx["spec_cooldown_until"] = max(
                                    ctx.get("spec_cooldown_until", 0), resume_at
                                )
                                eng.schedule_at(
                                    resume_at,
                                    lambda _pid=pid: _try_launch_ready_windows(_pid),
                                    label=f"spec_rb:{pid}:from_w{w_chk}",
                                )
                            break

                if is_adaptive and not spec.is_final:
                    assert isinstance(self.window_manager, AdaptiveWindow)
                    nxt = self.window_manager.next_window(
                        window_id=spec.window_id + 1,
                        commit_start=spec.commit_end,
                        total_rounds=patch.total_rounds,
                        patch_id=pid,
                    )
                    ctx["plans"].append(nxt)
                    ctx["plans_by_id"][nxt.window_id] = nxt

                _try_launch_ready_windows(pid)

                _finish_window_feedback(
                    pid=pid,
                    spec=spec,
                    flips=outcome.final_result.logical_flips,
                    finish_ticks=outcome.finish_ticks,
                    frame_ready_ticks=ctx["frame_ready"].get(spec.window_id, outcome.finish_ticks),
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
                    spec_gen=my_spec_gen if is_speculative else None,
                )

            if self.observers:
                self._emit(
                    "flow_start",
                    t_window_arr,
                    {
                        "shot": shot_idx,
                        "flow_id": f"{pid}:{spec.window_id}:buf->{self.hierarchy.entry_tier}",
                        "lane": "Buffer",
                        "name": f"Buffer->{self.hierarchy.entry_tier}",
                    },
                )
            if absorbing_edge is not None:
                entry_rt = self.hierarchy.pools[self.hierarchy.entry_tier]

                def _on_absorbing_l1_done(
                    l1_rec: TierExecutionRecord,
                    _pid: str = pid,
                    _spec: WindowSpec = spec,
                    _wm: WindowErrorModel = wm,
                    _is_restart: bool = is_restart_win,
                    _job: DecodeJob = job,
                    _r_keys: list[Any] = r_keys,
                    _last_r: int = last_r,
                    _dep_wait: int = dep_wait_ticks,
                    _dl: int | None = deadline,
                ) -> None:
                    c = patch_ctx[_pid]
                    p_obj: PatchStream = c["patch"]
                    edge = absorbing_edge
                    assert edge is not None and isinstance(edge.scope, DoubleWindow)
                    will_esc = (
                        edge.policy.should_escalate(_job, l1_rec.result, l1_rec.finish_ticks)
                        if edge.policy is not None
                        else False
                    )
                    was_probed = (
                        bool(will_esc)
                        and edge.policy is not None
                        and float(getattr(edge.policy, "last_propensity", 1.0)) < 1.0
                    )
                    if not will_esc:
                        if edge.policy is not None and hasattr(edge.policy, "observe_outcome"):
                            edge.policy.observe_outcome(
                                escalated=False, probed=False, disagreed=False
                            )
                        if _is_restart or _spec.commit_end < p_obj.total_rounds:
                            if (
                                not l1_rec.dropped
                                and not l1_rec.result.timed_out
                                and l1_rec.result.physical_edges is None
                            ):
                                raise ValueError(
                                    f"Decoder on tier {self.hierarchy.entry_tier!r} returned "
                                    f"physical_edges=None on non-final window {_spec.window_id}."
                                )
                            _wm.apply_commit_seam(l1_rec.result.physical_edges, c["residual_dets"])
                        p_ready = commit_stage.commit_provisional(
                            _pid,
                            _spec.window_id,
                            l1_rec.result.logical_flips,
                            l1_rec.finish_ticks,
                            escalated=False,
                        )
                        c["frame_ready"][_spec.window_id] = max(
                            c["frame_ready"].get(_spec.window_id, 0), p_ready
                        )
                        c["weak_committed"].add(_spec.window_id)
                        c["committed_windows"].add(_spec.window_id)
                        _try_release_held_double_windows(_pid)
                        _try_launch_ready_windows(_pid)
                        _finish_window_feedback(
                            pid=_pid,
                            spec=_spec,
                            flips=l1_rec.result.logical_flips,
                            finish_ticks=l1_rec.finish_ticks,
                            frame_ready_ticks=c["frame_ready"][_spec.window_id],
                            total_link_ticks=l1_rec.link_ticks,
                            total_queue_ticks=l1_rec.queue_wait_ticks,
                            total_decode_ticks=l1_rec.service_ticks,
                            dep_wait_ticks=_dep_wait,
                            r_keys=_r_keys,
                            last_r=_last_r,
                            deadline=_dl,
                            final_tier=self.hierarchy.entry_tier,
                            dropped=l1_rec.dropped,
                        )
                        return

                    # Escalate via Toshio absorbing forward DoubleWindow:
                    # If this was itself a restart window (back-to-back escalation), commit
                    # ONLY the faults straddling its past seam so Region 1's future face AND
                    # Region 2's past face are both pinned cleanly with zero double-counting.
                    if (
                        _is_restart
                        and l1_rec.result.physical_edges is not None
                        and _wm.past_seam_fault_mask is not None
                    ):
                        past_sel = (
                            np.asarray(l1_rec.result.physical_edges, dtype=np.uint8)
                            & _wm.past_seam_fault_mask
                        ).astype(np.uint8)
                        # XOR ALL detectors of committed past-seam faults (both < commit_start
                        # into Region 1 AND >= commit_start into Region 2) so Region 2's
                        # pin_past_face=True never sees an orphan defect at commit_start!
                        if past_sel.any():
                            local_flips = (_wm.check_matrix @ past_sel) % 2
                            for ld in np.flatnonzero(local_flips):
                                c["residual_dets"][int(_wm.global_detector_ids[int(ld)])] ^= 1
                        past_flips = tuple(
                            int(x) for x in ((_wm.owned_observable_matrix @ past_sel) % 2)
                        )
                        shot_frame.commit(
                            _pid,
                            (_spec.window_id, "past_seam"),
                            past_flips,
                            l1_rec.finish_ticks,
                            provisional=False,
                        )
                    c["weak_committed"].add(_spec.window_id)
                    entry_rt.escalations_out += 1

                    r_com = max(1, _spec.commit_end - _spec.commit_start)
                    r_buf = edge.scope.buffer_rounds
                    strong_start = _spec.commit_start
                    strong_end = min(p_obj.total_rounds, strong_start + r_com + 2 * r_buf)
                    later = [w for w in c["plans"] if w.window_id > _spec.window_id]
                    for w in later:
                        if w.commit_start < strong_end:
                            c["absorbed_windows"].add(w.window_id)
                            strong_end = max(strong_end, w.commit_end)
                    rw: WindowSpec | None = None
                    if strong_end < p_obj.total_rounds:
                        for w in later:
                            if (
                                w.window_id not in c["absorbed_windows"]
                                and w.commit_start == strong_end
                            ):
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
                        c["plans"] = [
                            new_rw if w.window_id == rw.window_id else w for w in c["plans"]
                        ]
                        c["plans_by_id"][rw.window_id] = new_rw
                        c["restart_own_past_seam"].add(rw.window_id)

                    zeros = tuple(0 for _ in l1_rec.result.logical_flips)
                    p_ready = commit_stage.commit_provisional(
                        _pid,
                        _spec.window_id,
                        zeros,
                        l1_rec.finish_ticks,
                        escalated=True,
                    )
                    c["frame_ready"][_spec.window_id] = max(
                        c["frame_ready"].get(_spec.window_id, 0), p_ready
                    )
                    c["held_double_windows"].append(
                        {
                            "owner_wid": _spec.window_id,
                            "spec": _spec,
                            "strong_start": strong_start,
                            "strong_end": strong_end,
                            "restart_wid": rw.window_id if rw is not None else None,
                            "t_esc": l1_rec.finish_ticks,
                            "l1_rec": l1_rec,
                            "deadline": _dl,
                            "dep_wait_ticks": _dep_wait,
                            "r_keys": _r_keys,
                            "last_r": _last_r,
                            "was_probed": was_probed,
                            "launched": False,
                        }
                    )
                    _try_release_held_double_windows(_pid)
                    _try_launch_ready_windows(_pid)

                entry_rt.submit_async(
                    eng,
                    job,
                    arrival_ticks=t_window_arr,
                    on_complete=_on_absorbing_l1_done,
                )
                return

            self.hierarchy.submit_window_async(
                eng,
                job,
                arrival_ticks=t_window_arr,
                shot_idx=shot_idx,
                slice_builder=_slice_builder,
                await_slice=_await_slice,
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

        def _schedule_next_qpu_round(pid: str) -> None:
            ctx = patch_ctx[pid]
            patch: PatchStream = ctx["patch"]
            r = int(ctx["next_round_idx"])
            if r >= patch.total_rounds:
                return
            t_qpu = max(eng.now, int(ctx["round_ts"][r]))
            gen = int(ctx["qpu_round_gen"])
            dets_shot = ctx["raw_dets"]

            def _on_qpu_round(
                _pid: str = pid,
                _r: int = r,
                _gen: int = gen,
                _patch: PatchStream = patch,
                _dets: np.ndarray = dets_shot,
            ) -> None:
                c = patch_ctx[_pid]
                if c["qpu_round_gen"] != _gen or c["next_round_idx"] != _r:
                    return
                t_actual = eng.now
                c["actual_round_ts"][_r] = t_actual
                c["next_round_idx"] = _r + 1
                shot_state["rounds_emitted"] += 1

                if self.barrier_mode == "speculative" and _r in _patch.t_barrier_rounds:
                    wids = [sp.window_id for sp in c["plans"] if sp.commit_start <= _r]
                    if wids:
                        shot_frame.cross_non_clifford_barrier(_pid, max(wids), window_ids=wids)

                # Schedule the subsequent round dynamically (reflecting any future T-gate stalls)
                _schedule_next_qpu_round(_pid)

                r_det_indices = _patch.catalog.round_detector_indices(_r)
                r_dets = (
                    _dets[list(r_det_indices)] if r_det_indices else np.zeros(0, dtype=np.uint8)
                )
                pkt = self.qpu.emit_round_packet(
                    block_id=_pid,
                    round_idx=_r,
                    t_ready_ticks=t_actual,
                    detectors=r_dets,
                    zone_name=_patch.zone_name,
                    is_final_round=(_r == _patch.total_rounds - 1),
                )
                pkt, item, t_ctrl = self.controller.ingest_round(pkt, t_actual)

                def _on_uplink_rx(
                    _it: TransferItem,
                    t_link: int,
                    link_dropped: bool,
                    _pkt: Any = pkt,
                    _tc: int = t_ctrl,
                    _ta: int = t_actual,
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
                        # Consume NEW AQM signals once (AI fires per window, not per round)
                        new_sigs = (
                            self.syndrome_buffer.consume_signals()
                            if hasattr(self.syndrome_buffer, "consume_signals")
                            else ()
                        )
                        if new_sigs:
                            for sig in new_sigs:
                                self.hierarchy.notify_congestion(sig)

                        if not admitted:
                            if getattr(
                                self.syndrome_buffer, "on_full", "drop"
                            ) == "stall" and not _sys_buf_has_room(
                                self.syndrome_buffer, unit.size_bits
                            ):
                                stalled_rounds.append(
                                    (
                                        _pid,
                                        _r,
                                        ukey,
                                        unit,
                                        _ta,
                                        _tc,
                                        t_link,
                                        _pkt,
                                        _r_indices,
                                    )
                                )
                                return
                            dropped_round = True

                    if self.uplink is not None and hasattr(self.uplink, "release_credit"):
                        self.uplink.release_credit(t_buf, 1)

                    if dropped_round:
                        shot_state["round_drops"] += 1
                        # Lost syndrome bits genuinely erase that round's detectors!
                        for gd in _r_indices:
                            c["residual_dets"][gd] = 0
                            c["raw_dets"][gd] = 0
                    else:
                        _apply_pkt_detectors(c, _r_indices, _pkt.detectors)
                        c["round_keys"][_r] = ukey

                    c["round_ready_at"][_r] = t_buf
                    c["round_readout_lat"][_r] = max(0, _tc - _ta)
                    c["round_uplink_lat"][_r] = max(0, t_link - _tc)
                    c["round_buf_lat"][_r] = max(0, t_buf - t_link)
                    c["round_erasures"][_r] = (
                        ()
                        if dropped_round
                        else _map_global_erasures(_r_indices, _pkt.erasure_flags)
                    )
                    c["landed_rounds"].add(_r)
                    occ = _sys_buf_occupancy(self.syndrome_buffer)
                    if occ > shot_state["peak_buf"]:
                        shot_state["peak_buf"] = occ
                    if self.observers:
                        self._emit(
                            "counter:buffer_occupancy",
                            t_buf,
                            {"shot": shot_idx, "units": occ},
                        )
                    _try_launch_ready_windows(_pid)

                if self.uplink is None:
                    _on_uplink_rx(item, t_ctrl, False)
                else:
                    self.uplink.send(item, t_ctrl, _on_uplink_rx)

            eng.schedule_at(t_qpu, _on_qpu_round, label=f"qpu:{pid}:r{r}:g{gen}")

        for pid in patch_ctx:
            _schedule_next_qpu_round(pid)

        eng.run()

        if stalled_rounds:
            raise RuntimeError(
                f"SyndromeBuffer deadlock in on_full='stall' mode on shot {shot_idx}: "
                f"{len(stalled_rounds)} round(s) remained permanently stalled after engine "
                "completion (buffer capacity_units is smaller than required window/multi-patch "
                "pinning footprint)."
            )
        stalled_tiers = {
            tname: len(pool._stalled_q)
            for tname, pool in self.hierarchy.pools.items()
            if pool._stalled_q
        }
        if stalled_tiers:
            raise RuntimeError(
                f"Tier buffer deadlock in on_full='stall' mode on shot {shot_idx}: "
                f"permanently stalled tier queues {stalled_tiers}."
            )
        stuck_escs = {
            pid: len(c["held_escalations"]) for pid, c in patch_ctx.items() if c["held_escalations"]
        }
        if stuck_escs:
            raise RuntimeError(
                f"Held escalations remained unreleased after shot {shot_idx}: {stuck_escs}."
            )

        # P0 completeness invariant: every planned window must finish committed or absorbed,
        # and the window plan must cover up to total_rounds (catches silent link-callback loss,
        # unextended adaptive plans, or dropped window callbacks).
        for patch in workload.patches:
            c = patch_ctx[patch.patch_id]
            missing_wids = [
                sp.window_id
                for sp in c["plans"]
                if sp.window_id not in c["committed_windows"]
                and sp.window_id not in c["absorbed_windows"]
            ]
            if missing_wids:
                raise RuntimeError(
                    f"Shot {shot_idx} ended with undecoded/uncommitted window(s) on patch "
                    f"{patch.patch_id!r}: {missing_wids} (e.g. a link plug-in never invoked "
                    "its delivery callback or a window stalled permanently)."
                )
            covered_end = max((sp.commit_end for sp in c["plans"]), default=0)
            if covered_end < patch.total_rounds:
                raise RuntimeError(
                    f"Shot {shot_idx} window plan on patch {patch.patch_id!r} stopped at "
                    f"round {covered_end} < total_rounds={patch.total_rounds}."
                )
            if is_speculative:
                for wid in sorted(c["spec_window_metrics"]):
                    bd_w, lat_w, is_dl_w = c["spec_window_metrics"][wid]
                    shot_state["windows"] += 1
                    breakdowns.append(bd_w)
                    latencies_us.append(lat_w)
                    if is_dl_w:
                        shot_state["dl_misses"] += 1

        for patch in workload.patches:
            obs_true = patch_samples[patch.patch_id][1][shot_idx]
            pred = shot_frame.get_frame(patch.patch_id)
            for obs_i in range(obs_true.size):
                p_bit = pred[obs_i] if obs_i < len(pred) else 0
                if (p_bit ^ int(obs_true[obs_i])) & 1:
                    shot_state["failed"] = True
                    shot_state["patch_failed"].add(patch.patch_id)
                    break

        shot_state["barrier_violations"] = shot_frame.stats.barrier_violations
        shot_state["pauli_frame_stats"] = dataclasses.asdict(shot_frame.stats)
        if is_speculative:
            shot_state["speculation"] = {
                "total_verified": sum(
                    c["spec_verifier"].total_verified
                    for c in patch_ctx.values()
                    if c["spec_verifier"] is not None
                ),
                "total_mismatches": sum(
                    c["spec_verifier"].total_mismatches
                    for c in patch_ctx.values()
                    if c["spec_verifier"] is not None
                ),
                "total_restarts": sum(
                    c["spec_verifier"].total_restarts
                    for c in patch_ctx.values()
                    if c["spec_verifier"] is not None
                ),
                "total_squashed_windows": sum(
                    c["spec_verifier"].total_squashed_windows
                    for c in patch_ctx.values()
                    if c["spec_verifier"] is not None
                ),
                "max_temporal_blast_radius": max(
                    (
                        c["spec_verifier"].max_temporal_blast_radius
                        for c in patch_ctx.values()
                        if c["spec_verifier"] is not None
                    ),
                    default=0,
                ),
                "max_spatial_blast_radius": max(
                    (
                        c["spec_verifier"].max_spatial_blast_radius
                        for c in patch_ctx.values()
                        if c["spec_verifier"] is not None
                    ),
                    default=0,
                ),
                "ui_window_count": sum(
                    c["spec_verifier"].ui_window_count
                    for c in patch_ctx.values()
                    if c["spec_verifier"] is not None
                ),
                "rollback_ticks": sum(int(c["spec_rollback_ticks"]) for c in patch_ctx.values()),
            }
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
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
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
            window_manager=SlidingWindow(commit_rounds=commit_rounds, buffer_rounds=buffer_rounds),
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
    """Execute a sweep of `Task`s sequentially or across `num_workers` threads.

    Pre-imports compiled C++ extensions (`stim`, `pymatching`) on the main
    thread before starting worker threads to prevent CPython import-lock
    deadlocks on cold starts.
    """
    if num_workers <= 1 or len(tasks) <= 1:
        return [_run_task(t) for t in tasks]
    # Warm C++ extension imports & compile one sampler on main thread to avoid cold-start deadlock
    import stim

    try:
        import pymatching  # noqa: F401
    except ImportError:
        pass
    for t in tasks:
        for p in t.workload.patches:
            p.circuit.compile_detector_sampler(seed=t.seed).sample(shots=1)
            break
        break
    del stim
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        return list(pool.map(_run_task, tasks))
