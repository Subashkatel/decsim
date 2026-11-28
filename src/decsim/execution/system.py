"""Full closed-loop discrete-event QEC `System`, turnkey presets, and Sinter-style `collect()`.

Runs a true continuous-time discrete-event `Engine` per shot across all
concurrent patches via `ShotRunner` and Strategy window executors in
`decsim.execution.shot_runner`:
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
import gc
import multiprocessing
import pickle
import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from decsim.core.engine import Engine, ticks_to_us, us_to_ticks
from decsim.core.interfaces import (
    ControllerProtocol,
    IntegrationScope,
    LinkModel,
    Observer,
    PauliFrameProtocol,
    QPUProtocol,
    SyndromeBufferProtocol,
    TierContract,
    WindowManagerProtocol,
)
from decsim.core.lifecycle import collect_component_telemetry, reset_component_for_run
from decsim.decoders.backends import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.confidence import ClusterGap, ComplementaryGap
from decsim.decoders.lazy import LazyDecoder
from decsim.decoders.timing import FixedLatency, HeliosFpgaCycleModel
from decsim.execution.shot_runner import ShotRunner
from decsim.execution.shot_state import (
    _buffer_occupancy_units as _sys_buf_occupancy,
)
from decsim.execution.shot_state import (
    _erased_detectors_to_edges,
)
from decsim.hardware.controller import Controller
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hardware.qpu import QPU, SuperconductingQpu
from decsim.hierarchy import (
    DecodeHierarchy,
    Tier,
    TierEdge,
)
from decsim.hierarchy.escalation import FixedThreshold
from decsim.hierarchy.pool import _buffer_has_room as _sys_buf_has_room
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.schedulers import MostCritical
from decsim.hierarchy.scopes import DoubleWindow
from decsim.hierarchy.windows import NonBlockingSlidingWindow, SlidingWindow, SpeculativeWindow
from decsim.observe.metrics import (
    LatencyBreakdown,
    ShotReport,
    StreamingLatencyAccumulator,
    StreamingScalarAccumulator,
    ThermalSummary,
    audit_evidence,
    histogram_bin_key,
    wilson_ci,
)
from decsim.transport.buffers import SyndromeBuffer
from decsim.transport.presets import BacklineRoCE, CryoSerDes
from decsim.workloads.dem import WindowErrorModel, compute_stim_chunk_shots
from decsim.workloads.workloads import PatchStream, Workload

__all__ = [
    "System",
    "Task",
    "collect",
    "_erased_detectors_to_edges",
    "_sys_buf_has_room",
    "_sys_buf_occupancy",
]


class System:
    """Closed-loop event-driven QEC systems & microarchitecture simulator."""

    def __init__(
        self,
        *,
        hierarchy: DecodeHierarchy,
        qpu: QPUProtocol | None = None,
        controller: ControllerProtocol | None = None,
        window_manager: WindowManagerProtocol | None = None,
        syndrome_buffer: SyndromeBufferProtocol | None = None,
        retention: Any = None,
        uplink: LinkModel | None = None,
        feedback_link: LinkModel | None = None,
        pauli_frame: PauliFrameProtocol | None = None,
        deadline_us: float | None = None,
        barrier_mode: str = "stall",
        barrier_violation_policy: Literal[
            "logical_error", "rollback_stall", "record_only"
        ] = "logical_error",
        sync_entangled_barriers: bool = True,
        thermal_model: Literal["static", "activity"] = "static",
        observers: Sequence[Observer] = (),
        integration_scope: IntegrationScope = IntegrationScope.LOGICAL_FEED_FORWARD,
    ) -> None:
        if barrier_mode not in ("stall", "speculative", "observe"):
            raise ValueError(
                f"barrier_mode must be 'stall', 'speculative', or 'observe', got {barrier_mode!r}"
            )
        if barrier_violation_policy not in ("logical_error", "rollback_stall", "record_only"):
            raise ValueError(
                "barrier_violation_policy must be 'logical_error', 'rollback_stall', or "
                f"'record_only', got {barrier_violation_policy!r}"
            )
        if thermal_model not in ("static", "activity"):
            raise ValueError(f"thermal_model must be 'static' or 'activity', got {thermal_model!r}")
        self.hierarchy = hierarchy
        self.qpu = qpu if qpu is not None else SuperconductingQpu()
        self.controller = controller if controller is not None else Controller()
        self.window_manager: WindowManagerProtocol = (
            window_manager
            if window_manager is not None
            else SlidingWindow(commit_rounds=3, buffer_rounds=3)
        )
        for _edge in self.hierarchy.edges:
            if isinstance(_edge.scope, DoubleWindow) and _edge.scope.absorbing:
                if not isinstance(self.window_manager, SlidingWindow) or isinstance(
                    self.window_manager, NonBlockingSlidingWindow
                ):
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
                if _edge.contract not in (
                    TierContract.ALL_OR_FALLBACK,
                    TierContract.TIMEOUT_FALLBACK,
                ):
                    raise ValueError(
                        "Absorbing DoubleWindow(absorbing=True) requires ALL_OR_FALLBACK or "
                        f"TIMEOUT_FALLBACK contract, got {_edge.contract.value!r}. "
                        "Use DoubleWindow(absorbing=False) or RedoWindow for other contracts."
                    )
                if _edge.race_group is not None:
                    raise ValueError(
                        "Absorbing DoubleWindow(absorbing=True) does not support parallel "
                        f"race_group={_edge.race_group!r}; use DoubleWindow(absorbing=False)."
                    )
                if self.hierarchy._outgoing_edges_by_tier.get(_edge.dst):
                    raise ValueError(
                        "Absorbing DoubleWindow(absorbing=True) does not support downstream "
                        f"edges leaving {_edge.dst!r} (3+ tiers); "
                        "use DoubleWindow(absorbing=False)."
                    )
        if isinstance(self.window_manager, NonBlockingSlidingWindow):
            entry_edges = [e for e in self.hierarchy.edges if e.src == self.hierarchy.entry_tier]
            if len(entry_edges) > 1:
                raise ValueError(
                    "NonBlockingSlidingWindow supports at most one escalation edge leaving "
                    f"entry_tier {self.hierarchy.entry_tier!r}, got {len(entry_edges)}."
                )
            for _edge in entry_edges:
                if _edge.race_group is not None or self.hierarchy._outgoing_edges_by_tier.get(
                    _edge.dst
                ):
                    raise ValueError(
                        "NonBlockingSlidingWindow supports 1- or 2-tier non-racing hierarchies; "
                        f"found downstream edges or race_group on {_edge.src!r}->{_edge.dst!r}."
                    )
        if (
            syndrome_buffer is not None
            and retention is not None
            and hasattr(retention, "primary_buffer")
            and retention.primary_buffer is not syndrome_buffer
        ):
            raise ValueError(
                "syndrome_buffer and retention.primary_buffer must refer to the same buffer "
                "instance when both are explicitly supplied."
            )
        if syndrome_buffer is not None:
            self.syndrome_buffer: SyndromeBufferProtocol = syndrome_buffer
        elif retention is not None and hasattr(retention, "primary_buffer"):
            self.syndrome_buffer = retention.primary_buffer
        else:
            self.syndrome_buffer = SyndromeBuffer(capacity_units=256, on_full="drop")
        self.retention = (
            retention
            if retention is not None
            else RoundRetention(self.syndrome_buffer, mode="pin_until_landed")
        )
        if getattr(self.retention, "primary_tier", None) is None and hasattr(
            self.retention, "primary_tier"
        ):
            self.retention.primary_tier = self.hierarchy.entry_tier
        self.uplink = uplink
        self.feedback_link = feedback_link
        self.pauli_frame = pauli_frame if pauli_frame is not None else PauliFrame()
        self.deadline_ticks = us_to_ticks(deadline_us) if deadline_us is not None else None
        self.barrier_mode = barrier_mode
        self.barrier_violation_policy = barrier_violation_policy
        self.sync_entangled_barriers = bool(sync_entangled_barriers)
        self.thermal_model = thermal_model
        self.observers: list[Observer] = list(observers)
        self.integration_scope = integration_scope

        self._window_model_cache: dict[
            tuple[int, int, int, int, int, bool, bool, bool, bool], WindowErrorModel
        ] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_window_model_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._window_model_cache = {}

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
        include_right_seam_slice: bool = False,
    ) -> WindowErrorModel:
        pin = (
            pin_past_face
            if pin_past_face is not None
            else (start_r > 0 and start_r == commit_start)
        )
        # Key by id(patch.catalog) so identical multi-patch catalogs share one cache entry!
        key = (
            id(patch.catalog),
            start_r,
            end_r,
            commit_start,
            commit_end,
            pin,
            bool(pin_future_face),
            bool(own_past_seam),
            bool(include_right_seam_slice),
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
            include_right_seam_slice=include_right_seam_slice,
        )
        self._window_model_cache[key] = wm
        return wm

    def _build_thermal_summary(
        self,
        tier_reports: dict[str, Any],
        total_horizon_ticks: int,
    ) -> ThermalSummary:
        stage_mw: dict[str, float] = {}
        active_stage_mw: dict[str, float] = {}
        link_stage_mw: dict[str, float] = {}
        stage_budgets: dict[str, float] = {}
        for tname, pool in self.hierarchy.pools.items():
            td = pool.thermal_domain
            if td is not None and td.budget_mw is not None:
                stage_budgets[td.stage] = (
                    min(stage_budgets[td.stage], td.budget_mw)
                    if td.stage in stage_budgets
                    else td.budget_mw
                )
            fp = pool.footprint
            if fp is not None:
                st = fp.thermal_stage
                stage_mw[st] = stage_mw.get(st, 0.0) + fp.total_mw * pool.num_units
                util = tier_reports[tname].utilization if tname in tier_reports else 0.0
                active_mw = (fp.static_mw + util * fp.dynamic_mw) * pool.num_units
                active_stage_mw[st] = active_stage_mw.get(st, 0.0) + active_mw

        horizon_s = max(1e-12, ticks_to_us(max(1, total_horizon_ticks)) * 1e-6)
        seen_links: set[int] = set()
        links: list[Any] = [self.uplink, self.feedback_link]
        links.extend(e.link for e in self.hierarchy.edges)
        for lnk in links:
            if lnk is None or id(lnk) in seen_links:
                continue
            seen_links.add(id(lnk))
            if hasattr(lnk, "telemetry_by_stage"):
                stage_data = lnk.telemetry_by_stage()
                for st, metrics in stage_data.items():
                    dyn_mw = float(metrics.get("energy_pj", 0.0)) * 1e-9 / horizon_s
                    stat_mw = float(metrics.get("static_mw", 0.0))
                    if stat_mw > 0.0:
                        stage_mw[st] = stage_mw.get(st, 0.0) + stat_mw
                    tot_lnk_mw = stat_mw + dyn_mw
                    if tot_lnk_mw > 0.0:
                        link_stage_mw[st] = link_stage_mw.get(st, 0.0) + tot_lnk_mw
                        active_stage_mw[st] = active_stage_mw.get(st, 0.0) + tot_lnk_mw
                    if "budget_mw" in metrics and metrics["budget_mw"] is not None:
                        bmw = float(metrics["budget_mw"])
                        stage_budgets[st] = (
                            min(stage_budgets[st], bmw) if st in stage_budgets else bmw
                        )
            elif hasattr(lnk, "energy_pj_by_stage"):
                e_map, b_map = lnk.energy_pj_by_stage()
                for st, e_pj in e_map.items():
                    # 1 pJ / 1 s = 1e-12 W = 1e-9 mW
                    mw = float(e_pj) * 1e-9 / horizon_s
                    link_stage_mw[st] = link_stage_mw.get(st, 0.0) + mw
                    active_stage_mw[st] = active_stage_mw.get(st, 0.0) + mw
                for st, bmw in b_map.items():
                    stage_budgets[st] = min(stage_budgets[st], bmw) if st in stage_budgets else bmw

        return ThermalSummary(
            stage_mw=stage_mw,
            stage_budgets_mw=stage_budgets,
            active_stage_mw=active_stage_mw,
            link_stage_mw=link_stage_mw,
            thermal_model=self.thermal_model,
        )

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

        self._window_model_cache.clear()
        self.hierarchy.reset_run_stats()
        reset_component_for_run(self.retention)
        if self.syndrome_buffer is not None and self.syndrome_buffer is not self.retention:
            reset_component_for_run(self.syndrome_buffer)
        reset_component_for_run(self.qpu)
        magic_factory = getattr(self.qpu, "magic_factory", None)
        if magic_factory is not None:
            reset_component_for_run(magic_factory)
        reset_component_for_run(self.controller)
        reset_component_for_run(self.uplink)
        reset_component_for_run(self.feedback_link)
        reset_component_for_run(self.window_manager)
        reset_component_for_run(self.pauli_frame)
        for observer in self.observers:
            reset_component_for_run(observer)

        # Prepare per-patch samplers / precomputed views (chunked bit-packed Stim avoids OOM)
        precomp_views: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        stim_samplers: dict[str, tuple[Any, int, int]] = {}
        empty_samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        det_counts: list[int] = []
        obs_counts: list[int] = []
        for idx, patch in enumerate(workload.patches):
            if precomputed_samples is not None and patch.patch_id in precomputed_samples:
                dets, obs = precomputed_samples[patch.patch_id]
                if len(dets) < shots or len(obs) < shots:
                    raise ValueError(
                        f"precomputed_samples[{patch.patch_id!r}] has {len(dets)} shots, "
                        f"need >= {shots}"
                    )
                det_arr = np.asarray(dets)
                obs_arr = np.asarray(obs)
                det_u8 = (
                    det_arr.view(np.uint8)
                    if det_arr.dtype == np.bool_
                    else np.asarray(det_arr, dtype=np.uint8)
                )
                obs_u8 = (
                    obs_arr.view(np.uint8)
                    if obs_arr.dtype == np.bool_
                    else np.asarray(obs_arr, dtype=np.uint8)
                )
                precomp_views[patch.patch_id] = (det_u8, obs_u8)
                det_counts.append(0)
                obs_counts.append(0)
            elif patch.circuit is None:
                n_obs = max(1, int(patch.catalog.num_observables))
                empty_samples[patch.patch_id] = (
                    np.zeros((1, 0), dtype=np.uint8),
                    np.zeros((1, n_obs), dtype=np.uint8),
                )
                det_counts.append(0)
                obs_counts.append(0)
            else:
                patch_seed = int(np.random.SeedSequence([int(seed), idx]).generate_state(1)[0])
                sampler = patch.circuit.compile_detector_sampler(seed=patch_seed)
                n_det = patch.circuit.num_detectors
                n_obs = patch.circuit.num_observables
                stim_samplers[patch.patch_id] = (sampler, n_det, n_obs)
                det_counts.append(n_det)
                obs_counts.append(n_obs)

        chunk_shots = compute_stim_chunk_shots(det_counts, obs_counts, shots)

        logical_errors = 0
        patch_errors: dict[str, int] = {p.patch_id: 0 for p in workload.patches}
        patch_stall_ticks: dict[str, int] = {p.patch_id: 0 for p in workload.patches}
        total_windows = 0
        total_rounds_emitted = 0
        deadline_misses = 0
        round_drops = 0
        window_drops = 0
        total_barrier_violations = 0
        latency_acc = StreamingLatencyAccumulator(exact_cap=200_000)
        total_horizon_ticks = 0
        total_stall_ticks = 0
        peak_buf_units = 0
        slope_sum = 0.0
        slope_comp = 0.0
        q_delta_sum = 0.0
        q_delta_comp = 0.0
        slope_count = 0
        max_windows_per_shot = 0
        max_backlog_run_windows = 0
        max_deadline_miss_run_windows = 0
        barrier_backlog_sum_ticks = 0
        barrier_backlog_max_ticks = 0
        barrier_backlog_count = 0
        barrier_queue_depth_max = 0
        shot_ler_by_latency_bin: dict[str, list[int]] = {}
        pf_prov = 0
        pf_final = 0
        pf_rep = 0
        pf_comm = 0
        pf_bchk = 0
        pf_bstall = 0
        pf_bviol = 0
        pf_bstall_t = 0
        pf_rb_t = 0
        pf_wp_t = 0

        from decsim.execution.shot_state import NonBlockingSlidingTotals, SpeculationTotals

        is_speculative = isinstance(self.window_manager, SpeculativeWindow)
        is_non_blocking = isinstance(self.window_manager, NonBlockingSlidingWindow)
        barrier_rxn_acc = StreamingScalarAccumulator(exact_cap=50_000)
        terminal_rxn_acc = StreamingScalarAccumulator(exact_cap=50_000)
        spec_totals = SpeculationTotals()
        nb_totals = NonBlockingSlidingTotals()

        for chunk_start in range(0, shots, chunk_shots):
            chunk_len = min(chunk_shots, shots - chunk_start)
            packed_chunk: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}
            for pid, (sampler, n_det, n_obs) in stim_samplers.items():
                dp, op = sampler.sample(shots=chunk_len, separate_observables=True, bit_packed=True)
                packed_chunk[pid] = (dp, op, n_det, n_obs)

            for local_idx in range(chunk_len):
                shot_idx = chunk_start + local_idx
                shot_patch_samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for patch in workload.patches:
                    pid = patch.patch_id
                    if pid in packed_chunk:
                        dp, op, n_det, n_obs = packed_chunk[pid]
                        det_row = np.unpackbits(dp[local_idx], bitorder="little")[:n_det]
                        obs_row = np.unpackbits(op[local_idx], bitorder="little")[:n_obs]
                        shot_patch_samples[pid] = (det_row[np.newaxis, :], obs_row[np.newaxis, :])
                    elif pid in precomp_views:
                        det_u8, obs_u8 = precomp_views[pid]
                        shot_patch_samples[pid] = (
                            det_u8[shot_idx : shot_idx + 1],
                            obs_u8[shot_idx : shot_idx + 1],
                        )
                    else:
                        shot_patch_samples[pid] = empty_samples[pid]

                shot_latencies: list[float] = []
                shot_breakdowns: list[LatencyBreakdown] = []
                st = ShotRunner(
                    system=self,
                    workload=workload,
                    patch_samples=shot_patch_samples,
                    shot_index=shot_idx,
                    sample_index=0,
                    global_shot_index=shot_offset + shot_idx,
                    latencies_us=shot_latencies,
                    breakdowns=shot_breakdowns,
                ).run()
                latency_acc.add_shot(shot_latencies, shot_breakdowns)

                n_bd = len(shot_breakdowns)
                if n_bd > max_windows_per_shot:
                    max_windows_per_shot = n_bd
                cur_q_run = 0
                for bd in shot_breakdowns:
                    if bd.queue_us > 0.0:
                        cur_q_run += 1
                        if cur_q_run > max_backlog_run_windows:
                            max_backlog_run_windows = cur_q_run
                    else:
                        cur_q_run = 0
                if n_bd >= 3:
                    q_arr = np.fromiter(
                        (bd.queue_us for bd in shot_breakdowns),
                        dtype=np.float64,
                        count=n_bd,
                    )
                    idx_mean = 0.5 * (n_bd - 1)
                    q_mean = float(q_arr.mean())
                    var_x = (n_bd * n_bd - 1) / 12.0
                    slope = float(
                        np.dot(np.arange(n_bd, dtype=np.float64) - idx_mean, q_arr - q_mean)
                    ) / (n_bd * var_x)
                    half = n_bd // 2
                    t_slope = slope_sum + slope
                    if abs(slope_sum) >= abs(slope):
                        slope_comp += (slope_sum - t_slope) + slope
                    else:
                        slope_comp += (slope - t_slope) + slope_sum
                    slope_sum = t_slope
                    q_delta = float(q_arr[-half:].mean() - q_arr[:half].mean())
                    t_q = q_delta_sum + q_delta
                    if abs(q_delta_sum) >= abs(q_delta):
                        q_delta_comp += (q_delta_sum - t_q) + q_delta
                    else:
                        q_delta_comp += (q_delta - t_q) + q_delta_sum
                    q_delta_sum = t_q
                    slope_count += 1
                if shot_latencies:
                    shot_max_lat = max(shot_latencies)
                    lat_key = histogram_bin_key(shot_max_lat)
                    if lat_key is not None:
                        bucket = shot_ler_by_latency_bin.get(lat_key)
                        if bucket is None:
                            shot_ler_by_latency_bin[lat_key] = [1, int(st.failed)]
                        else:
                            bucket[0] += 1
                            bucket[1] += int(st.failed)
                if st.max_deadline_miss_run_windows > max_deadline_miss_run_windows:
                    max_deadline_miss_run_windows = st.max_deadline_miss_run_windows
                barrier_backlog_sum_ticks += st.barrier_backlog_sum_ticks
                barrier_backlog_count += st.barrier_backlog_count
                if st.barrier_backlog_max_ticks > barrier_backlog_max_ticks:
                    barrier_backlog_max_ticks = st.barrier_backlog_max_ticks
                if st.barrier_queue_depth_max > barrier_queue_depth_max:
                    barrier_queue_depth_max = st.barrier_queue_depth_max
                terminal_rxn_acc.add(ticks_to_us(max(0, st.max_ticks - st.final_qpu_round_ticks)))

                if st.failed:
                    logical_errors += 1
                for pid_f in st.patch_failed:
                    patch_errors[pid_f] = patch_errors.get(pid_f, 0) + 1
                for pid_s, st_t in st.patch_stall_ticks_by_patch.items():
                    patch_stall_ticks[pid_s] = patch_stall_ticks.get(pid_s, 0) + st_t
                total_windows += st.window_count
                total_rounds_emitted += st.rounds_emitted_count
                deadline_misses += st.deadline_miss_count
                round_drops += st.round_drop_count
                window_drops += st.window_drop_count
                total_stall_ticks += st.stall_ticks
                total_barrier_violations += st.barrier_violation_count
                if st.barrier_reaction_us:
                    barrier_rxn_acc.extend(st.barrier_reaction_us)
                if st.peak_buffer_units > peak_buf_units:
                    peak_buf_units = st.peak_buffer_units
                total_horizon_ticks += max(1, st.max_ticks)

                pfs = st.pauli_frame_stats
                pf_prov += pfs.provisional_commits
                pf_final += pfs.final_commits
                pf_rep += pfs.repair_deltas
                pf_comm += pfs.commuted_repairs
                pf_bchk += pfs.barrier_checks
                pf_bstall += pfs.barrier_stalls
                pf_bviol += pfs.barrier_violations
                pf_bstall_t += pfs.total_barrier_stall_ticks
                pf_rb_t += pfs.total_rollback_ticks
                pf_wp_t += pfs.total_write_port_wait_ticks

                if st.speculation is not None:
                    is_speculative = True
                    spec_totals.merge_from(st.speculation)
                if st.non_blocking is not None:
                    is_non_blocking = True
                    nb_totals.merge_from(st.non_blocking)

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

        mean_us, p50_us, p99_us, p999_us, max_us, overall_bd, p99_bd = latency_acc.summarize()

        peak_qlops = 0.0
        max_patch_wall_s = 0.0
        total_patch_rounds = 0
        eff_logical_cycles = 0.0
        for patch in workload.patches:
            if hasattr(self.qpu, "nominal_round_ticks"):
                p_round_us = ticks_to_us(self.qpu.nominal_round_ticks(patch.zone_name))
            elif hasattr(self.qpu, "get_zone"):
                p_round_us = ticks_to_us(
                    self.qpu.get_zone(patch.zone_name).round_clock.round_duration_ticks(0)
                )
            else:
                ts_sample = self.qpu.round_timestamps(1, zone_name=patch.zone_name)
                p_round_us = ticks_to_us(int(ts_sample[0])) if ts_sample else 1.0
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
        thermal_summary = self._build_thermal_summary(tier_reports, total_horizon_ticks)
        drop_rate = min(
            1.0,
            (round_drops / max(1, total_rounds_emitted)) + (window_drops / max(1, total_windows)),
        )
        total_qpu_emit_ticks = max(1, int(round(shot_wall_s * 1e12 * shots)))
        offered_load = max(
            (
                pool.total_busy_ticks / max(1, pool.num_units * total_qpu_emit_ticks)
                for pool in self.hierarchy.pools.values()
            ),
            default=0.0,
        )
        backlog_slope = float((slope_sum + slope_comp) / slope_count) if slope_count else 0.0
        mean_q_delta = float((q_delta_sum + q_delta_comp) / slope_count) if slope_count else 0.0
        is_diverging = (
            max_windows_per_shot >= 3 and backlog_slope > 0.05 and mean_q_delta > 0.1
        ) or (max_windows_per_shot >= 2 and offered_load >= 1.0)
        keeps_up = not is_diverging

        comp_ev: dict[str, Any] = {}
        if hasattr(self.qpu, "evidence_by_component"):
            comp_ev.update(self.qpu.evidence_by_component())
        elif hasattr(self.qpu, "zones") and isinstance(self.qpu.zones, dict):
            for z_name, z_obj in self.qpu.zones.items():
                if hasattr(z_obj, "evidence"):
                    comp_ev[f"qpu:zone:{z_name}"] = z_obj.evidence
        elif hasattr(self.qpu, "evidence"):
            comp_ev["qpu"] = self.qpu.evidence
        if self.uplink is not None and hasattr(self.uplink, "evidence"):
            comp_ev["link:uplink"] = self.uplink.evidence
        if self.feedback_link is not None and hasattr(self.feedback_link, "evidence"):
            comp_ev["link:feedback"] = self.feedback_link.evidence
        for edge in self.hierarchy.edges:
            if edge.link is not None and hasattr(edge.link, "evidence"):
                comp_ev[f"link:{edge.src}->{edge.dst}"] = edge.link.evidence

        extra_payload: dict[str, Any] = {
            "ccdf": latency_acc.ccdf_quantiles(),
            "latency_hist": latency_acc.histogram(),
            "latency_min_us": latency_acc.min_latency_us(),
            "shot_ler_by_latency_bin": shot_ler_by_latency_bin,
            "amortized_round_us": (shot_wall_s * 1e6) / max(1, total_patch_rounds),
            "backlog_telemetry": {
                "max_backlog_run_windows": max_backlog_run_windows,
                "max_deadline_miss_run_windows": max_deadline_miss_run_windows,
                "barrier_backlog_count": barrier_backlog_count,
                "barrier_backlog_mean_us": (
                    ticks_to_us(barrier_backlog_sum_ticks) / barrier_backlog_count
                    if barrier_backlog_count > 0
                    else 0.0
                ),
                "barrier_backlog_max_us": ticks_to_us(barrier_backlog_max_ticks),
                "barrier_queue_depth_max": barrier_queue_depth_max,
            },
            "terminal_reaction_summary": terminal_rxn_acc.summary(),
            "terminal_reaction_hist": terminal_rxn_acc.histogram(),
            "per_patch_ler": per_patch_ler,
            "per_patch_rounds": {p.patch_id: p.total_rounds for p in workload.patches},
            "offered_load": offered_load,
            "keeps_up": keeps_up,
            "backlog_slope_us_per_window": backlog_slope,
            "pauli_frame": {
                "provisional_commits": pf_prov,
                "final_commits": pf_final,
                "repair_deltas": pf_rep,
                "commuted_repairs": pf_comm,
                "barrier_checks": pf_bchk,
                "barrier_stalls": pf_bstall,
                "barrier_violations": pf_bviol,
                "total_barrier_stall_us": ticks_to_us(pf_bstall_t),
                "total_rollback_us": ticks_to_us(pf_rb_t),
                "total_write_port_wait_us": ticks_to_us(pf_wp_t),
            },
        }
        if is_speculative:
            extra_payload["speculation"] = {
                "total_verified": spec_totals.total_verified,
                "total_mismatches": spec_totals.total_mismatches,
                "mismatch_rate": spec_totals.total_mismatches / max(1, spec_totals.total_verified),
                "total_restarts": spec_totals.total_restarts,
                "total_squashed_windows": spec_totals.total_squashed_windows,
                "max_temporal_blast_radius": spec_totals.max_temporal_blast_radius,
                "max_spatial_blast_radius": spec_totals.max_spatial_blast_radius,
                "ui_window_count": spec_totals.ui_window_count,
                "rollback_us": ticks_to_us(spec_totals.rollback_ticks),
            }
        if is_non_blocking:
            extra_payload["non_blocking_sliding"] = dataclasses.asdict(nb_totals)
        extra_payload["barrier_reaction_us"] = (
            list(barrier_rxn_acc.exact_samples) if not barrier_rxn_acc.spilled else []
        )
        extra_payload["barrier_reaction_summary"] = barrier_rxn_acc.summary()
        barrier_rxn_hist = barrier_rxn_acc.histogram()
        if barrier_rxn_hist:
            extra_payload["barrier_reaction_hist"] = barrier_rxn_hist
        extra_payload["non_converged_total"] = sum(tr.non_converged for tr in tier_reports.values())
        extra_payload["retention"] = {
            "per_stream_overflows": int(getattr(self.retention, "per_stream_overflows", 0)),
            "overflow_events_per_stream": dict(
                getattr(self.retention, "overflow_events_per_stream", {})
            ),
            "peak_units_per_stream": dict(getattr(self.retention, "peak_units_per_stream", {})),
        }
        subsystem_components: list[tuple[str, Any]] = [
            ("qpu", self.qpu),
            ("magic_factory", getattr(self.qpu, "magic_factory", None)),
            ("controller", self.controller),
            ("digitizer", getattr(self.controller, "digitizer", None)),
            ("event_former", getattr(self.controller, "event_former", None)),
            ("round_packer", getattr(self.controller, "packer", None)),
            ("pulse_generator", getattr(self.controller, "pulse_gen", None)),
            ("uplink", self.uplink),
            ("feedback_link", self.feedback_link),
            ("syndrome_buffer", self.syndrome_buffer),
            ("retention", self.retention),
            ("window_manager", self.window_manager),
            ("pauli_frame", self.pauli_frame),
        ]
        for tier_name, pool in self.hierarchy.pools.items():
            subsystem_components.extend(
                [
                    (f"tier.{tier_name}.decoder", pool.decoder),
                    (f"tier.{tier_name}.timing", pool.timing),
                    (f"tier.{tier_name}.confidence", pool.confidence),
                    (f"tier.{tier_name}.predecoder", pool.predecoder),
                    (f"tier.{tier_name}.predecoder_timing", pool.predecoder_timing),
                    (f"tier.{tier_name}.buffer", pool.buffer),
                    (f"tier.{tier_name}.scheduler", pool.scheduler),
                ]
            )
        for edge_idx, edge in enumerate(self.hierarchy.edges):
            edge_prefix = f"edge.{edge.src}->{edge.dst}.{edge_idx}"
            subsystem_components.extend(
                [
                    (f"{edge_prefix}.policy", edge.policy),
                    (f"{edge_prefix}.scope", edge.scope),
                    (f"{edge_prefix}.link", edge.link),
                ]
            )
        for obs_idx, observer in enumerate(self.observers):
            subsystem_components.append((f"observer.{obs_idx}", observer))
        subsystem_telemetry = collect_component_telemetry(subsystem_components)
        if subsystem_telemetry:
            extra_payload["subsystems"] = subsystem_telemetry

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
            keeps_up=keeps_up,
            backlog_slope_us_per_window=backlog_slope,
            extra=extra_payload,
        )
        ev_audit = audit_evidence(report, component_evidence=comp_ev)
        report.extra["evidence_audit"] = ev_audit.to_dict()
        return report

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


def _validate_process_system(sys_obj: System, task_name: str) -> None:
    """Validate that an instantiated `System` is safe for worker-process execution."""
    if sys_obj.observers:
        raise ValueError(
            f"Task {task_name!r} attaches in-process observers ({len(sys_obj.observers)}), "
            "which would silently lose events in worker processes. Use backend='thread' "
            "when recording Perfetto/custom observers."
        )
    for tier in sys_obj.hierarchy.tiers.values():
        if type(tier.decoder).__name__ == "SubprocessDecoder":
            raise ValueError(
                f"Task {task_name!r} tier {tier.name!r} uses SubprocessDecoder, which "
                "cannot safely be shared across process workers. Use backend='thread'."
            )


def _run_task(task: Task) -> tuple[str, ShotReport]:
    sys_obj = task.system_factory()
    return (task.name, sys_obj.run(task.workload, shots=task.shots, seed=task.seed))


def _run_task_process(task: Task) -> tuple[str, ShotReport]:
    sys_obj = task.system_factory()
    try:
        _validate_process_system(sys_obj, task.name)
        return (task.name, sys_obj.run(task.workload, shots=task.shots, seed=task.seed))
    finally:
        sys_obj._window_model_cache.clear()
        del sys_obj
        gc.collect()


def _validate_process_backend(
    tasks: Sequence[Task], *, mp_start_method: str | None
) -> multiprocessing.context.BaseContext:
    """Pre-flight safety checks for `backend='process'` without instantiating all N systems."""
    method = mp_start_method if mp_start_method is not None else "spawn"
    if method == "fork" and threading.active_count() > 1:
        raise RuntimeError(
            "mp_start_method='fork' is unsafe when multiple threads are active "
            f"(active_count={threading.active_count()}). Use mp_start_method='spawn' "
            "or backend='thread'."
        )
    ctx = multiprocessing.get_context(method)
    if method != "fork":
        checked_factories: set[int] = set()
        checked_workloads: set[int] = set()
        for task in tasks:
            try:
                fid = id(task.system_factory)
                if fid not in checked_factories:
                    pickle.dumps(task.system_factory)
                    checked_factories.add(fid)
                wid = id(task.workload)
                if wid not in checked_workloads:
                    pickle.dumps(task.workload)
                    checked_workloads.add(wid)
            except Exception as exc:
                raise TypeError(
                    f"Task {task.name!r} is not picklable for backend='process' "
                    f"(mp_start_method={method!r}): {exc}. Pass a top-level factory "
                    "(or functools.partial) or use backend='thread'."
                ) from exc
    return ctx


def warmup_stim_for_threads(tasks: Sequence[Task]) -> None:
    """Pre-import Stim/PyMatching and warm one sampler before launching worker threads."""
    import stim

    try:
        import pymatching  # noqa: F401
    except ImportError:
        pass
    for t in tasks:
        for p in t.workload.patches:
            if p.circuit is not None:
                p.circuit.compile_detector_sampler(seed=t.seed).sample(shots=1)
                return
    del stim


def collect(
    tasks: Sequence[Task],
    *,
    num_workers: int = 1,
    backend: Literal["thread", "process"] = "thread",
    mp_start_method: str | None = None,
) -> list[tuple[str, ShotReport]]:
    """Execute a sweep of `Task`s sequentially, across threads, or across processes.

    Defaults to `backend='thread'` (safe for lambdas, observers, and
    `SubprocessDecoder`). Pass `backend='process'` for multi-core CPU scaling
    with picklable top-level `system_factory` callables.
    """
    if backend not in ("thread", "process"):
        raise ValueError(f"backend must be 'thread' or 'process', got {backend!r}")
    if backend == "process" and num_workers > 1:
        mp_ctx = _validate_process_backend(tasks, mp_start_method=mp_start_method)
        if len(tasks) <= 1:
            return [_run_task_process(t) for t in tasks]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers, mp_context=mp_ctx
        ) as pool:
            return list(pool.map(_run_task_process, tasks))
    if num_workers <= 1 or len(tasks) <= 1:
        return [_run_task(t) for t in tasks]

    warmup_stim_for_threads(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        return list(pool.map(_run_task, tasks))
