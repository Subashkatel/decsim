"""Full closed-loop QEC `System`, turnkey presets, and Sinter-style `collect()`.

Wires together:
  QPU -> Controller -> Uplink -> SyndromeBuffer/RoundRetention ->
  DecodeHierarchy (L1 / L2 / L3 ...) -> CommitStage (PauliFrame) ->
  PulseGenerator Feedback -> QPU T-gate Barriers & Idling Noise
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
from decsim.engine import ticks_to_us, us_to_ticks
from decsim.escalation.policies import FixedThreshold
from decsim.escalation.scopes import DoubleWindow, EscalationSlice
from decsim.hierarchy import CommitStage, DecodeHierarchy, Tier, TierEdge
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
from decsim.windows.schemes import SlidingWindow, WindowSpec
from decsim.workloads.workloads import PatchStream, Workload


class System:
    """Closed-loop QEC systems & microarchitecture simulator."""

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
        observers: Sequence[Observer] = (),
        integration_scope: IntegrationScope = IntegrationScope.LOGICAL_FEED_FORWARD,
    ) -> None:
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
        self.observers: list[Observer] = list(observers)
        self.integration_scope = integration_scope

        # Cache sliced WindowErrorModels keyed by (patch_id, start, end, c_start, c_end)
        self._window_model_cache: dict[tuple[str, int, int, int, int], WindowErrorModel] = {}
        self._sampler_cache: dict[str, Any] = {}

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
    ) -> WindowErrorModel:
        key = (patch.patch_id, start_r, end_r, commit_start, commit_end)
        cached = self._window_model_cache.get(key)
        if cached is not None:
            return cached
        wm = patch.catalog.slice_window(
            round_start=start_r,
            round_end=end_r,
            commit_start=commit_start,
            commit_end=commit_end,
        )
        self._window_model_cache[key] = wm
        return wm

    def _send_link(self, link: LinkModel | None, item: TransferItem, now: int) -> tuple[int, bool]:
        if link is None:
            return now, False
        box = {"tick": now, "dropped": False}

        def _cb(_it: TransferItem, t: int, dropped: bool) -> None:
            box["tick"] = t
            box["dropped"] = dropped

        link.send(item, now, _cb)
        return int(box["tick"]), bool(box["dropped"])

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

    def run(
        self,
        workload: Workload,
        *,
        shots: int = 100,
        seed: int = 0,
    ) -> ShotReport:
        """Run `shots` closed-loop simulations of `workload` and return C1-C5 `ShotReport`."""
        if shots <= 0:
            raise ValueError(f"shots must be >= 1, got {shots!r}")

        # Pre-sample all shots per patch in vectorized batches using Stim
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
        latencies_us: list[float] = []
        breakdowns: list[LatencyBreakdown] = []
        total_horizon_ticks = 0
        total_stall_ticks = 0
        peak_buf_units = 0

        # Window plan per patch
        patch_plans: dict[str, list[WindowSpec]] = {
            p.patch_id: self.window_manager.plan_windows(p.total_rounds) for p in workload.patches
        }

        for shot_idx in range(shots):
            self.controller.reset()
            self.hierarchy.reset_shot_timing()
            shot_frame = PauliFrame(
                num_observables=max(1, max(p.catalog.num_observables for p in workload.patches)),
                rollback_penalty_ticks=self.pauli_frame.rollback_penalty_ticks,
            )
            commit_stage = CommitStage(shot_frame)
            shot_failed = False
            shot_max_tick = 0

            for patch in workload.patches:
                dets_shot = patch_samples[patch.patch_id][0][shot_idx]
                obs_true = patch_samples[patch.patch_id][1][shot_idx]
                round_ts = self.qpu.round_timestamps(patch.total_rounds, zone_name=patch.zone_name)
                barriers = set(patch.t_barrier_rounds)

                # Ingest rounds through QPU -> Controller -> Uplink -> Buffer
                round_ready_at: dict[int, int] = {}
                round_readout_lat: dict[int, int] = {}
                round_uplink_lat: dict[int, int] = {}
                round_erasures: dict[int, tuple[int, ...]] = {}
                round_keys: dict[int, tuple[Any, ...]] = {}

                for r in range(patch.total_rounds):
                    t_qpu = round_ts[r]
                    r_det_indices = patch.catalog.round_detector_indices(r)
                    r_dets = (
                        dets_shot[list(r_det_indices)]
                        if r_det_indices
                        else np.zeros(0, dtype=np.uint8)
                    )
                    pkt = self.qpu.emit_round_packet(
                        block_id=patch.patch_id,
                        round_idx=r,
                        t_ready_ticks=t_qpu,
                        detectors=r_dets,
                        zone_name=patch.zone_name,
                        is_final_round=(r == patch.total_rounds - 1),
                    )
                    pkt, item, t_ctrl = self.controller.ingest_round(pkt, t_qpu)
                    t_link, link_dropped = self._send_link(self.uplink, item, t_ctrl)
                    ukey = (shot_idx, patch.patch_id, r)
                    round_keys[r] = ukey
                    if not link_dropped:
                        unit = BufferUnit(
                            unit_key=ukey,
                            stream_id=patch.patch_id,
                            size_bits=max(1, pkt.size_bits),
                            arrival_ticks=t_link,
                        )
                        admitted, t_buf = self.retention.ingest(unit, t_link)
                        if not admitted:
                            buffer_drops += 1
                    else:
                        buffer_drops += 1
                        t_buf = t_link

                    round_ready_at[r] = t_buf
                    round_readout_lat[r] = max(0, t_ctrl - t_qpu)
                    round_uplink_lat[r] = max(0, t_link - t_ctrl)
                    round_erasures[r] = pkt.erasure_flags
                    if self.syndrome_buffer.occupancy_units > peak_buf_units:
                        peak_buf_units = self.syndrome_buffer.occupancy_units

                # Process each planned decode window for this patch
                plans = patch_plans[patch.patch_id]
                for spec in plans:
                    total_windows += 1
                    last_r = max(spec.start_round, spec.end_round - 1)
                    t_window_qpu = round_ts[last_r]
                    t_window_arr = round_ready_at[last_r]
                    r_keys = [
                        round_keys[r]
                        for r in range(spec.start_round, spec.end_round)
                        if r in round_keys
                    ]
                    self.retention.pin(
                        r_keys,
                        holder_tier=self.hierarchy.entry_tier,
                        window_id=spec.window_id,
                    )

                    wm = self._get_window_model(
                        patch,
                        spec.start_round,
                        spec.end_round,
                        spec.commit_start,
                        spec.commit_end,
                    )
                    w_syn = wm.extract_syndrome(dets_shot)

                    # Combine erasure flags inside window into zero-rebuild overlay
                    win_erasures: list[int] = []
                    for r in range(spec.start_round, spec.end_round):
                        win_erasures.extend(round_erasures.get(r, ()))
                    overlay = self.qpu.build_erasure_overlay(tuple(win_erasures), wm.num_edges)

                    deadline = (
                        t_window_qpu + self.deadline_ticks
                        if self.deadline_ticks is not None
                        else None
                    )
                    job = DecodeJob(
                        stream_id=patch.patch_id,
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
                    )

                    def _slice_builder(
                        esc: EscalationSlice,
                        _patch: PatchStream = patch,
                        _dets: np.ndarray = dets_shot,
                        _spec: WindowSpec = spec,
                        _arr: int = t_window_arr,
                        _dl: int | None = deadline,
                    ) -> DecodeJob:
                        ewm = self._get_window_model(
                            _patch,
                            esc.start_round,
                            esc.end_round,
                            esc.commit_start,
                            esc.commit_end,
                        )
                        esyn = ewm.extract_syndrome(_dets)
                        return DecodeJob(
                            stream_id=_patch.patch_id,
                            window_id=_spec.window_id,
                            syndrome=esyn,
                            num_rounds=esc.num_rounds,
                            window_model=ewm,
                            arrival_ticks=_arr,
                            deadline_ticks=_dl,
                            is_critical=_patch.is_critical,
                            is_multi_patch=_patch.is_multi_patch,
                        )

                    outcome = self.hierarchy.process_window(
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
                        observer=self.observers[0] if self.observers else None,
                    )
                    if outcome.dropped:
                        buffer_drops += 1

                    # Commit provisional & authoritative flips to PauliFrame
                    esc_happened = bool(outcome.escalated_tiers)
                    commit_stage.commit_provisional(
                        patch.patch_id,
                        spec.window_id,
                        outcome.provisional_result.logical_flips,
                        outcome.records[0].finish_ticks,
                        escalated=esc_happened,
                    )
                    if esc_happened:
                        commit_stage.commit_final(
                            patch.patch_id,
                            spec.window_id,
                            outcome.final_result.logical_flips,
                            outcome.finish_ticks,
                        )

                    # Feedback pulse back to QPU
                    t_fb_start = outcome.finish_ticks
                    fb_item = TransferItem(
                        item_id=spec.window_id,
                        flow_id=patch.patch_id,
                        arrival_ticks=t_fb_start,
                        size_bits=max(1, len(outcome.final_result.logical_flips)),
                        header_bits=32,
                    )
                    t_fb_link, _ = self._send_link(self.feedback_link, fb_item, t_fb_start)
                    t_landed = self.controller.send_feedback(t_fb_link)
                    fb_ticks = max(0, t_landed - t_fb_start)

                    # Non-Clifford T-gate barrier & QPU stall-induced idling noise
                    stall_ticks = 0
                    window_barriers = [
                        b for b in barriers if spec.commit_start <= b < spec.commit_end
                    ]
                    if window_barriers:
                        barrier_r = max(window_barriers)
                        barrier_due = round_ts[barrier_r]
                        if t_landed > barrier_due:
                            stall_ticks = t_landed - barrier_due
                            total_stall_ticks += stall_ticks
                            if self.qpu.apply_stall(stall_ticks, zone_name=patch.zone_name):
                                shot_failed = True
                        # Request magic state from factory
                        m_out = self.qpu.magic_factory.request_state(t_landed)
                        if m_out.wait_ticks > 0:
                            stall_ticks += m_out.wait_ticks
                            total_stall_ticks += m_out.wait_ticks
                        shot_frame.cross_non_clifford_barrier(
                            patch.patch_id,
                            spec.window_id,
                            stall_ticks=stall_ticks,
                        )

                    self.retention.release(
                        r_keys,
                        holder_tier=self.hierarchy.entry_tier,
                        window_id=spec.window_id,
                        now=t_landed,
                    )

                    # Record exact Eq. 1 breakdown for this window
                    readout_t = round_readout_lat[last_r]
                    link_t = round_uplink_lat[last_r] + outcome.total_link_ticks
                    queue_t = outcome.total_queue_ticks
                    decode_t = outcome.total_decode_ticks
                    bd = LatencyBreakdown(
                        readout_us=ticks_to_us(readout_t),
                        link_us=ticks_to_us(link_t),
                        queue_us=ticks_to_us(queue_t),
                        decode_us=ticks_to_us(decode_t),
                        feedback_us=ticks_to_us(fb_ticks),
                        stall_us=ticks_to_us(stall_ticks),
                    )
                    breakdowns.append(bd)
                    latencies_us.append(bd.total_us)

                    if deadline is not None and t_landed > deadline:
                        deadline_misses += 1
                    if t_landed > shot_max_tick:
                        shot_max_tick = t_landed

                    self._emit(
                        "window_complete",
                        t_landed,
                        {
                            "shot": shot_idx,
                            "patch": patch.patch_id,
                            "window_id": spec.window_id,
                            "final_tier": outcome.final_tier,
                            "latency_us": bd.total_us,
                        },
                    )

                # Verify predicted logical frame against true Stim observables
                pred = shot_frame.get_frame(patch.patch_id)
                for obs_i in range(obs_true.size):
                    p_bit = pred[obs_i] if obs_i < len(pred) else 0
                    if (p_bit ^ int(obs_true[obs_i])) & 1:
                        shot_failed = True
                        break

            if shot_failed:
                logical_errors += 1
            total_horizon_ticks += max(1, shot_max_tick)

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

        # C5: Peak & Effective QLOPS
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
            total_stall_us=ticks_to_us(total_stall_ticks),
            tier_reports=tier_reports,
            thermal_summary=thermal_summary,
            peak_qlops=peak_qlops,
            effective_qlops=effective_qlops,
            effective_rounds_per_sec=eff_rounds_per_s,
            total_windows=total_windows,
        )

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
