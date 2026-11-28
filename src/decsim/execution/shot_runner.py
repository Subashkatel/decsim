"""Shared continuous-time discrete-event `ShotRunner` for `System._run_single_shot()`.

Separates the shared discrete-event QPU/link/buffer/barrier/feedback lifecycle
(`ShotRunner`) from typed runtime state (`shot_state.py`) and windowing strategy
executors (`decsim/executors/`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.core.engine import Engine, ticks_to_us, us_to_ticks
from decsim.core.interfaces import BufferUnit, DecodeJob, TransferItem
from decsim.core.lifecycle import attach_component_engine, reset_component_for_shot
from decsim.execution.executors import (
    AbsorbingDoubleWindowExecutor,
    AdaptiveSlidingExecutor,
    NonBlockingSlidingExecutor,
    ParallelExecutor,
    SlidingExecutor,
    SpeculativeExecutor,
    WindowExecutor,
    WindowTimingContext,
    _release_link_credit,
)
from decsim.execution.shot_state import (
    NonBlockingSlidingTotals,
    PatchRunState,
    ShotMetrics,
    SpeculationTotals,
    StalledRound,
    _buffer_occupancy_units,
    _erased_detectors_to_edges,
)
from decsim.hardware.controller import (
    Controller,
    Digitizer,
    EventFormer,
    PulseGenerator,
    RoundPacker,
    invoke_send_feedback,
    invoke_send_feedback_async,
)
from decsim.hardware.factories import invoke_request_state
from decsim.hardware.pauli_frame import PauliFrameStats
from decsim.hardware.qpu import QPU, invoke_apply_stall
from decsim.hierarchy import CommitStage
from decsim.hierarchy.pool import _buffer_has_room
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.scopes import DoubleWindow
from decsim.hierarchy.windows import (
    AdaptiveWindow,
    NonBlockingSlidingWindow,
    ParallelWindow,
    SpeculativeWindow,
    WindowSpec,
)
from decsim.observe.metrics import LatencyBreakdown
from decsim.transport.aqm import NoAQM
from decsim.transport.buffers import SyndromeBuffer
from decsim.workloads.dem import FaultCatalog, TimingCatalog, WindowErrorModel
from decsim.workloads.workloads import Workload

if TYPE_CHECKING:
    from decsim.execution.system import System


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
        shot_index: int,
        global_shot_index: int,
        latencies_us: list[float],
        breakdowns: list[LatencyBreakdown],
        sample_index: int | None = None,
    ) -> None:
        """Initialize one shot runner (`patch_samples[patch_id]` is `(detectors, observables)`).

        `shot_index` is the monotonic shot index within the current `System.run()` call,
        `sample_index` indexes into the current sample chunk's `patch_samples` arrays
        (defaults to `shot_index`), and `global_shot_index` is the cumulative shot counter
        across streaming batches.
        """
        self.system = system
        self.workload = workload
        self.patch_samples = patch_samples
        self.shot_index = shot_index
        self.sample_index = shot_index if sample_index is None else sample_index
        self.global_shot_index = global_shot_index
        self.latencies_us = latencies_us
        self.breakdowns = breakdowns

        self.engine = Engine()
        self.metrics = ShotMetrics(
            patch_stall_ticks_by_patch={patch.patch_id: 0 for patch in workload.patches}
        )
        self.stalled_rounds: list[StalledRound] = []
        max_observables = max(1, max(patch.catalog.num_observables for patch in workload.patches))
        if hasattr(system.pauli_frame, "spawn_for_shot"):
            self.shot_frame: Any = system.pauli_frame.spawn_for_shot(max_observables)
        else:
            if hasattr(system.pauli_frame, "reset_for_shot"):
                system.pauli_frame.reset_for_shot()
            self.shot_frame = system.pauli_frame
        self.commit_stage = CommitStage(self.shot_frame)
        self.executor: WindowExecutor = self._select_executor()
        self.patch_states: dict[str, PatchRunState] = {}

    def _select_executor(self) -> WindowExecutor:
        window_manager = self.system.window_manager
        if hasattr(window_manager, "make_executor"):
            return window_manager.make_executor(self)
        if isinstance(window_manager, ParallelWindow):
            return ParallelExecutor(self)
        if isinstance(window_manager, NonBlockingSlidingWindow):
            return NonBlockingSlidingExecutor(self)
        if isinstance(window_manager, SpeculativeWindow):
            return SpeculativeExecutor(self)
        if isinstance(window_manager, AdaptiveWindow):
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
        """Reset per-shot hardware state, drive `Engine`, verify invariants, and return metrics."""
        system = self.system
        if hasattr(system.controller, "reset_for_shot"):
            system.controller.reset_for_shot()
        elif hasattr(system.controller, "reset"):
            system.controller.reset()
        attach_component_engine(system.controller, self.engine)
        reset_component_for_shot(system.retention)
        attach_component_engine(system.retention, self.engine)
        if system.syndrome_buffer is not None and system.syndrome_buffer is not system.retention:
            reset_component_for_shot(system.syndrome_buffer)
            attach_component_engine(system.syndrome_buffer, self.engine)
        system.hierarchy.reset_shot_timing()
        system.hierarchy.attach_engine(self.engine)
        system._bind_link(system.uplink, self.engine)
        system._bind_link(system.feedback_link, self.engine)
        reset_component_for_shot(system.qpu)
        attach_component_engine(system.qpu, self.engine)
        magic_factory = getattr(system.qpu, "magic_factory", None)
        if magic_factory is not None:
            reset_component_for_shot(magic_factory)
            attach_component_engine(magic_factory, self.engine)
        reset_component_for_shot(system.window_manager)
        attach_component_engine(system.window_manager, self.engine)
        attach_component_engine(self.shot_frame, self.engine)
        for observer in system.observers:
            reset_component_for_shot(observer)
            attach_component_engine(observer, self.engine)

        has_dynamic_qpu_clock = hasattr(system.qpu, "next_round_tick")
        for patch in self.workload.patches:
            detectors_matrix, _ = self.patch_samples[patch.patch_id]
            shot_detectors = detectors_matrix[self.sample_index]
            if has_dynamic_qpu_clock:
                round_timestamps_ticks = [0] * patch.total_rounds
            else:
                raw_timestamps = system.qpu.round_timestamps(
                    patch.total_rounds, zone_name=patch.zone_name
                )
                offset_ticks = int(patch.start_offset_ticks)
                round_timestamps_ticks = (
                    [tick + offset_ticks for tick in raw_timestamps]
                    if offset_ticks
                    else list(raw_timestamps)
                )
            plans = self.executor.init_patch_plans(patch)
            observable_width = max(1, patch.catalog.num_observables)
            # `residual_detectors` is mutated in-place by sequential/parallel/speculative
            # executors when propagating committed seams; `NonBlockingSlidingExecutor` keeps
            # `raw_detectors` immutable and overlays per-window seams explicitly.
            patch_state = PatchRunState(
                patch=patch,
                raw_detectors=shot_detectors.copy(),
                residual_detectors=shot_detectors.copy(),
                round_timestamps_ticks=round_timestamps_ticks,
                plans=plans,
                plans_by_window_id={window_spec.window_id: window_spec for window_spec in plans},
                observable_burst_mask=np.zeros(observable_width, dtype=np.uint8),
                observable_stall_mask=np.zeros(observable_width, dtype=np.uint8),
            )
            self.executor.init_patch_extras(patch_state)
            self._sync_plan_index(patch_state)
            self.patch_states[patch.patch_id] = patch_state

        for patch_state in self.patch_states.values():
            if self._can_batch_timing_rounds(patch_state):
                milestones = {
                    max(0, window_spec.end_round - 1) for window_spec in patch_state.plans
                }
                milestones.update(
                    max(0, window_spec.commit_end - 1) for window_spec in patch_state.plans
                )
                milestones.add(max(0, patch_state.patch.total_rounds - 1))
                patch_state.milestone_rounds = tuple(
                    sorted(
                        round_index
                        for round_index in milestones
                        if 0 <= round_index < patch_state.patch.total_rounds
                    )
                )
                self._schedule_next_milestone_batch(patch_state)
            else:
                self._schedule_next_qpu_round(patch_state)

        self.engine.run()
        self._verify_completeness_and_score()
        return self.metrics

    def _can_batch_timing_rounds(self, patch_state: PatchRunState) -> bool:
        """Return True iff `patch_state` can batch QPU rounds to window milestones exactly."""
        system = self.system
        catalog = patch_state.patch.catalog
        if not (isinstance(catalog, TimingCatalog) and catalog.batch_timing_rounds):
            return False
        if system.uplink is not None or system.observers:
            return False
        if system.barrier_mode != "observe" and any(
            patch.t_barrier_rounds for patch in self.workload.patches
        ):
            return False
        if not getattr(system.qpu, "supports_timing_batch", type(system.qpu) is QPU):
            return False
        if hasattr(system.qpu, "next_round_tick"):
            return False
        if hasattr(system.qpu, "get_zone"):
            if system.qpu.get_zone(patch_state.patch.zone_name).burst_prob > 0.0:
                return False
        controller = system.controller
        default_controller_batchable = (
            type(controller) is Controller
            and type(controller.digitizer) is Digitizer
            and type(controller.event_former) is EventFormer
            and type(controller.packer) is RoundPacker
            and type(controller.pulse_gen) is PulseGenerator
            and not hasattr(controller, "ingest_round_async")
            and not hasattr(controller, "send_feedback_async")
            and not hasattr(controller.pulse_gen, "issue_feedback_async")
        )
        if not getattr(controller, "supports_timing_batch", default_controller_batchable):
            return False
        syndrome_buffer = system.syndrome_buffer
        default_buffer_batchable = (
            type(syndrome_buffer) is SyndromeBuffer
            and getattr(syndrome_buffer, "on_full", "drop") != "stall"
            and isinstance(getattr(syndrome_buffer, "aqm", None), NoAQM)
        )
        if not getattr(syndrome_buffer, "supports_timing_batch", default_buffer_batchable):
            return False
        default_window_batchable = not isinstance(
            system.window_manager, AdaptiveWindow
        ) and not hasattr(system.window_manager, "make_executor")
        return bool(
            getattr(system.window_manager, "supports_timing_batch", default_window_batchable)
        )

    def _index_plan_spec(self, patch_state: PatchRunState, window_spec: WindowSpec) -> None:
        end_round_key = max(0, window_spec.end_round - 1)
        patch_state.pending_windows_by_waiting_round.setdefault(end_round_key, []).append(
            window_spec.window_id
        )
        for dependency_window_id in window_spec.depends_on:
            patch_state.pending_windows_by_dependency.setdefault(dependency_window_id, []).append(
                window_spec.window_id
            )
        if (
            end_round_key in patch_state.landed_rounds
            or window_spec.end_round <= window_spec.start_round
        ):
            self.enqueue_candidate(patch_state, window_spec.window_id)

    def _sync_plan_index(self, patch_state: PatchRunState) -> None:
        plan_count = len(patch_state.plans)
        while patch_state.indexed_plan_count < plan_count:
            self._index_plan_spec(patch_state, patch_state.plans[patch_state.indexed_plan_count])
            patch_state.indexed_plan_count += 1

    def enqueue_candidate(self, patch_state: PatchRunState, window_id: int) -> None:
        """Queue `window_id` for O(1) launch readiness inspection on `patch_state`."""
        if window_id not in patch_state.ready_candidates_set:
            patch_state.ready_candidates_set.add(window_id)
            patch_state.ready_candidates.append(window_id)

    def invalidate_window(self, patch_id: str, window_id: int) -> bool:
        """Rollback committed/launched state for `(patch_id, window_id)` and re-enqueue it.

        Enables external speculative verifiers (e.g. spatial corner-adjacent recovery)
        to invalidate and re-decode any window across patches without touching core.
        """
        patch_state = self.patch_states.get(patch_id)
        if patch_state is None or window_id not in patch_state.plans_by_window_id:
            return False
        self.commit_stage.reset_window(patch_id, window_id)
        patch_state.launched_windows.discard(window_id)
        patch_state.committed_windows.discard(window_id)
        patch_state.notified_dependency_windows.discard(window_id)
        patch_state.frame_ready_ticks_by_window.pop(window_id, None)
        patch_state.window_landed_ticks_by_window.pop(window_id, None)
        if patch_state.held_escalations:
            patch_state.held_escalations = [
                entry for entry in patch_state.held_escalations if entry[4] != window_id
            ]
        self.enqueue_candidate(patch_state, window_id)
        return True

    def notify_dependency_ready(self, patch_state: PatchRunState, window_id: int) -> None:
        """Notify all windows depending on `window_id` that it is launch-ready."""
        patch_state.notified_dependency_windows.add(window_id)
        for dependent_window_id in patch_state.pending_windows_by_dependency.get(window_id, ()):
            self.enqueue_candidate(patch_state, dependent_window_id)

    def _mark_round_landed(self, patch_state: PatchRunState, round_index: int) -> None:
        patch_state.landed_rounds.add(round_index)
        max_contiguous = patch_state.max_contiguous_landed_round
        landed = patch_state.landed_rounds
        while (max_contiguous + 1) in landed:
            max_contiguous += 1
        patch_state.max_contiguous_landed_round = max_contiguous
        for window_id in patch_state.pending_windows_by_waiting_round.get(round_index, ()):
            self.enqueue_candidate(patch_state, window_id)

    @staticmethod
    def rounds_ready(patch_state: PatchRunState, start_round: int, end_round: int) -> bool:
        """Return True iff every round in `[start_round, end_round)` has landed (O(1) fast path)."""
        if end_round <= start_round:
            return True
        if end_round - 1 <= patch_state.max_contiguous_landed_round:
            return True
        landed = patch_state.landed_rounds
        return all(round_index in landed for round_index in range(start_round, end_round))

    def _emit_retention_event(
        self,
        kind: str,
        patch_state: PatchRunState,
        window_id: int,
        holder_tier: str,
        key_count: int,
        now_ticks: int,
    ) -> None:
        if self.system.observers:
            self.system._emit(
                kind,
                now_ticks,
                {
                    "shot": self.shot_index,
                    "patch": patch_state.patch.patch_id,
                    "stream_id": patch_state.patch.patch_id,
                    "window_id": window_id,
                    "tier": holder_tier,
                    "keys": key_count,
                },
            )

    def pin_retention(
        self,
        patch_state: PatchRunState,
        window_id: int,
        keys: list[Any],
        *,
        holder_tier: str,
        now_ticks: int,
    ) -> None:
        """Pin `keys` under `(holder_tier, window_id)` and emit a balanced `retention_pin` event."""
        if not keys:
            return
        self.system.retention.pin(keys, holder_tier=holder_tier, window_id=window_id)
        self._emit_retention_event(
            "retention_pin", patch_state, window_id, holder_tier, len(keys), now_ticks
        )

    def release_retention(
        self,
        patch_state: PatchRunState,
        window_id: int,
        keys: list[Any],
        *,
        holder_tier: str,
        now_ticks: int,
    ) -> None:
        """Release `keys` from `(holder_tier, window_id)` and emit a balanced `retention_unpin`."""
        if not keys:
            return
        self.flush_arrived_timing_rounds(patch_state)
        self.system.retention.release(
            keys, holder_tier=holder_tier, window_id=window_id, now=now_ticks
        )
        self._emit_retention_event(
            "retention_unpin", patch_state, window_id, holder_tier, len(keys), now_ticks
        )
        self._drain_stalled_rounds()

    @staticmethod
    def _apply_packet_detectors(
        patch_state: PatchRunState,
        round_detector_indices: tuple[int, ...],
        original_round_detectors: np.ndarray,
        packet_detectors: np.ndarray | None,
    ) -> None:
        """Apply QPU or controller detector mutations with a zero-cost fast path when unmutated."""
        if packet_detectors is None or packet_detectors is original_round_detectors:
            return
        index_count = len(round_detector_indices)
        detector_count = int(packet_detectors.size)
        if index_count == 0 or detector_count == 0:
            return
        limit = index_count if index_count <= detector_count else detector_count
        if limit >= 24:
            index_array = np.asarray(round_detector_indices[:limit], dtype=np.intp)
            new_values = np.asarray(packet_detectors[:limit], dtype=np.uint8) & 1
            old_values = patch_state.raw_detectors[index_array] & 1
            diff = new_values ^ old_values
            if diff.any():
                patch_state.raw_detectors[index_array] = new_values
                patch_state.residual_detectors[index_array] ^= diff
            return
        raw_detectors = patch_state.raw_detectors
        residual_detectors = patch_state.residual_detectors
        for local_offset in range(limit):
            global_detector_id = round_detector_indices[local_offset]
            new_bit = int(packet_detectors[local_offset]) & 1
            old_bit = int(raw_detectors[global_detector_id]) & 1
            if new_bit != old_bit:
                raw_detectors[global_detector_id] = new_bit
                residual_detectors[global_detector_id] = (
                    int(residual_detectors[global_detector_id]) ^ 1
                ) & 1

    @staticmethod
    def _map_global_erasures(
        round_detector_indices: tuple[int, ...], local_erasures: tuple[int, ...]
    ) -> tuple[int, ...]:
        if not local_erasures or not round_detector_indices:
            return ()
        return tuple(
            round_detector_indices[local_index]
            for local_index in local_erasures
            if 0 <= local_index < len(round_detector_indices)
        )

    def try_release_held_escalations(self, patch_state: PatchRunState) -> None:
        """Resume deferred escalation slices (used by widening scopes such as `DoubleWindow`)."""
        held = patch_state.held_escalations
        if not held:
            return
        still_held: list[tuple[int, int, int, Callable[[int], None], int]] = []
        ready_callbacks: list[tuple[int, Callable[[int], None]]] = []
        for required_start, required_end, escalated_ticks, resume_callback, window_id in held:
            if self.rounds_ready(patch_state, required_start, required_end):
                ready_ticks = (
                    patch_state.round_ready_ticks_by_round.get(required_end - 1, 0)
                    if required_end > required_start
                    else 0
                )
                ready_callbacks.append(
                    (max(self.engine.now, escalated_ticks, ready_ticks), resume_callback)
                )
            else:
                still_held.append(
                    (required_start, required_end, escalated_ticks, resume_callback, window_id)
                )
        held[:] = still_held
        for resume_ticks, resume_callback in ready_callbacks:
            resume_callback(resume_ticks)

    def _charge_qpu_stall(
        self, patch_state: PatchRunState, stall_ticks: int, *, reason: str = "barrier"
    ) -> None:
        """Record QPU stall ticks and XOR any physical idling flip onto `observable_stall_mask`."""
        if stall_ticks <= 0:
            return
        patch_id = patch_state.patch.patch_id
        self.metrics.stall_ticks += stall_ticks
        self.metrics.patch_stall_ticks_by_patch[patch_id] += stall_ticks
        if invoke_apply_stall(
            self.system.qpu,
            stall_ticks,
            zone_name=patch_state.patch.zone_name,
            distance=patch_state.patch.distance,
            physical_error_rate=self.workload.p if self.workload.p > 0.0 else None,
            noise_model=self.workload.noise_model,
            patch_id=patch_id,
            stall_start_tick=self.engine.now,
            reason=reason,
        ):
            if patch_state.observable_stall_mask.size > 0:
                patch_state.observable_stall_mask[0] ^= 1
            else:
                self.metrics.failed = True
                self.metrics.patch_failed.add(patch_id)

    def _record_round_arrival(
        self,
        patch_state: PatchRunState,
        round_index: int,
        unit_key: Any,
        *,
        emitted_at_ticks: int,
        controller_ready_at_ticks: int,
        uplink_arrived_at_ticks: int,
        buffer_ready_at_ticks: int,
        round_detector_indices: tuple[int, ...],
        original_round_detectors: np.ndarray,
        packet: Any,
        dropped_round: bool,
    ) -> None:
        """Record round admission or drop using absolute stage timestamps (`*_at_ticks`)."""
        system = self.system
        if dropped_round:
            self.metrics.round_drop_count += 1
            for global_detector_id in round_detector_indices:
                patch_state.residual_detectors[global_detector_id] = 0
                patch_state.raw_detectors[global_detector_id] = 0
        else:
            self._apply_packet_detectors(
                patch_state, round_detector_indices, original_round_detectors, packet.detectors
            )
            patch_state.buffer_key_by_round[round_index] = unit_key
        patch_state.round_ready_ticks_by_round[round_index] = buffer_ready_at_ticks
        patch_state.readout_latency_ticks_by_round[round_index] = max(
            0, controller_ready_at_ticks - emitted_at_ticks
        )
        patch_state.uplink_latency_ticks_by_round[round_index] = max(
            0, uplink_arrived_at_ticks - controller_ready_at_ticks
        )
        patch_state.buffer_latency_ticks_by_round[round_index] = max(
            0, buffer_ready_at_ticks - uplink_arrived_at_ticks
        )
        patch_state.erased_detectors_by_round[round_index] = (
            ()
            if dropped_round
            else self._map_global_erasures(round_detector_indices, packet.erasure_flags)
        )
        if not dropped_round:
            if packet.leakage_flags:
                patch_state.leakage_detectors_by_round[round_index] = self._map_global_erasures(
                    round_detector_indices, packet.leakage_flags
                )
            if packet.soft_iq is not None:
                patch_state.soft_iq_by_round[round_index] = packet.soft_iq
            packet_metadata = getattr(packet, "metadata", None)
            if packet_metadata:
                patch_state.round_metadata_by_round[round_index] = packet_metadata
        self._mark_round_landed(patch_state, round_index)
        occupancy_units = _buffer_occupancy_units(system.syndrome_buffer)
        if occupancy_units > self.metrics.peak_buffer_units:
            self.metrics.peak_buffer_units = occupancy_units
        if system.observers:
            system._emit(
                "counter:buffer_occupancy",
                buffer_ready_at_ticks,
                {"shot": self.shot_index, "units": occupancy_units},
            )

    def _drain_stalled_rounds(self) -> None:
        if not self.stalled_rounds:
            return
        system = self.system
        remaining: list[StalledRound] = []
        woke_patches: list[PatchRunState] = []
        seen_woke_ids: set[str] = set()
        for entry in self.stalled_rounds:
            if not _buffer_has_room(system.syndrome_buffer, entry.unit.size_bits):
                remaining.append(entry)
                continue
            admitted, buffer_ready_at_ticks = system.retention.ingest(entry.unit, self.engine.now)
            patch_state = self.patch_states[entry.patch_id]
            self._record_round_arrival(
                patch_state,
                entry.round_index,
                entry.unit_key,
                emitted_at_ticks=entry.emitted_at_ticks,
                controller_ready_at_ticks=entry.controller_ready_at_ticks,
                uplink_arrived_at_ticks=entry.uplink_arrived_at_ticks,
                buffer_ready_at_ticks=buffer_ready_at_ticks if admitted else self.engine.now,
                round_detector_indices=entry.round_detector_indices,
                original_round_detectors=entry.original_round_detectors,
                packet=entry.packet,
                dropped_round=not admitted,
            )
            if patch_state.buffer_stall_count > 0:
                patch_state.buffer_stall_count -= 1
                if patch_state.buffer_stall_count == 0:
                    buffer_stall_ticks = max(
                        0, self.engine.now - patch_state.buffer_stall_started_ticks
                    )
                    if (
                        buffer_stall_ticks > 0
                        and patch_state.next_round_index < patch_state.patch.total_rounds
                    ):
                        self._charge_qpu_stall(patch_state, buffer_stall_ticks)
                        timestamps = patch_state.round_timestamps_ticks
                        for future_round in range(patch_state.next_round_index, len(timestamps)):
                            timestamps[future_round] += buffer_stall_ticks
                    if patch_state.next_round_index < patch_state.patch.total_rounds:
                        # Bump generation token so superseded QPU callbacks become no-ops.
                        patch_state.qpu_round_generation += 1
                        self._schedule_next_qpu_round(patch_state)
            _release_link_credit(
                system.uplink, buffer_ready_at_ticks if admitted else self.engine.now
            )
            if entry.patch_id not in seen_woke_ids:
                seen_woke_ids.add(entry.patch_id)
                woke_patches.append(patch_state)
        self.stalled_rounds[:] = remaining
        for woke_patch_state in woke_patches:
            self.try_launch_ready_windows(woke_patch_state)

    def _apply_patch_stall(
        self, patch_state: PatchRunState, barrier_round: int, stall_ticks: int
    ) -> None:
        if stall_ticks <= 0:
            return
        shift_start = max(barrier_round + 1, patch_state.next_round_index)
        timestamps = patch_state.round_timestamps_ticks
        for future_round in range(shift_start, len(timestamps)):
            timestamps[future_round] += stall_ticks
        if (
            patch_state.buffer_stall_count == 0
            and patch_state.next_round_index < patch_state.patch.total_rounds
            and patch_state.next_round_index >= shift_start
        ):
            patch_state.qpu_round_generation += 1
            self._schedule_next_qpu_round(patch_state)

    def handle_barrier_violation(self, patch_state: PatchRunState, barrier_round: int) -> None:
        """Apply `System.barrier_violation_policy` when a late flip violates a crossed barrier."""
        policy = self.system.barrier_violation_policy
        patch_id = patch_state.patch.patch_id
        if policy == "logical_error":
            self.metrics.failed = True
            self.metrics.patch_failed.add(patch_id)
        elif policy == "rollback_stall":
            rollback_ticks = max(
                int(getattr(self.shot_frame, "rollback_penalty_ticks", 0)), us_to_ticks(1.0)
            )
            self._charge_qpu_stall(patch_state, rollback_ticks, reason="rollback")
            self._apply_patch_stall(patch_state, barrier_round, rollback_ticks)

    def _sync_entangled_barrier(self, patch_state: PatchRunState, barrier_round: int) -> None:
        """Synchronize entangled peer patches at shared `barrier_round` via max-arrival stall."""
        if not self.system.sync_entangled_barriers or not patch_state.patch.entangled_with:
            return
        patch_id = patch_state.patch.patch_id
        group = [patch_id]
        for peer_id in patch_state.patch.entangled_with:
            peer_state = self.patch_states.get(peer_id)
            if peer_state is not None and barrier_round in peer_state.patch.t_barrier_rounds:
                group.append(peer_id)
        if len(group) <= 1:
            return
        if not all(
            barrier_round in self.patch_states[member_id].barrier_landed_ticks_by_round
            for member_id in group
        ):
            return
        sync_ticks = max(
            self.patch_states[member_id].barrier_landed_ticks_by_round[barrier_round]
            for member_id in group
        )
        for member_id in group:
            member_state = self.patch_states[member_id]
            if barrier_round in member_state.synced_barrier_rounds:
                continue
            member_state.synced_barrier_rounds.add(barrier_round)
            sync_wait_ticks = max(
                0, sync_ticks - member_state.barrier_landed_ticks_by_round[barrier_round]
            )
            if sync_wait_ticks > 0:
                member_state.last_barrier_resolved_ticks = max(
                    member_state.last_barrier_resolved_ticks, sync_ticks
                )
                self._charge_qpu_stall(member_state, sync_wait_ticks)
                self._apply_patch_stall(member_state, barrier_round, sync_wait_ticks)

    def prepare_window_timing(
        self, patch_state: PatchRunState, window_spec: WindowSpec, *, is_rollback: bool
    ) -> WindowTimingContext:
        """Pin rounds and compute arrival, dependency wait, and deadline for `window_spec`."""
        last_round = max(window_spec.start_round, window_spec.end_round - 1)
        window_qpu_ticks = patch_state.actual_round_ticks_by_round.get(
            last_round, patch_state.round_timestamps_ticks[last_round]
        )
        round_ready_ticks = patch_state.round_ready_ticks_by_round[last_round]
        arrival_ticks = max(self.engine.now, round_ready_ticks)
        dependency_wait_ticks = max(0, arrival_ticks - round_ready_ticks)
        round_keys = [
            patch_state.buffer_key_by_round[round_index]
            for round_index in range(window_spec.start_round, window_spec.end_round)
            if round_index in patch_state.buffer_key_by_round
        ]
        if round_keys and hasattr(self.system.syndrome_buffer, "read"):
            read_ready_ticks = int(self.system.syndrome_buffer.read(round_keys, arrival_ticks))
            if read_ready_ticks > arrival_ticks:
                arrival_ticks = read_ready_ticks
                dependency_wait_ticks = max(0, arrival_ticks - round_ready_ticks)
        if not is_rollback:
            self.pin_retention(
                patch_state,
                window_spec.window_id,
                round_keys,
                holder_tier=self.system.hierarchy.entry_tier,
                now_ticks=arrival_ticks,
            )
        patch_deadline_ticks = (
            us_to_ticks(patch_state.patch.deadline_us)
            if patch_state.patch.deadline_us is not None
            else self.system.deadline_ticks
        )
        deadline_ticks = (
            window_qpu_ticks + patch_deadline_ticks if patch_deadline_ticks is not None else None
        )
        return WindowTimingContext(
            last_round, arrival_ticks, dependency_wait_ticks, round_keys, deadline_ticks
        )

    def _build_job(
        self,
        patch_state: PatchRunState,
        window_id: int,
        window_model: WindowErrorModel,
        source_detectors: np.ndarray,
        *,
        start_round: int,
        end_round: int,
        round_count: int,
        arrival_ticks: int,
        deadline_ticks: int | None,
        speculation_depth: int = 0,
    ) -> DecodeJob:
        patch = patch_state.patch
        syndrome = window_model.extract_syndrome(source_detectors)
        erased_detectors: list[int] = []
        for round_index in range(start_round, end_round):
            round_erasure = patch_state.erased_detectors_by_round.get(round_index)
            if round_erasure:
                erased_detectors.extend(round_erasure)
        erased_edges = _erased_detectors_to_edges(erased_detectors, window_model)
        build_overlay = getattr(self.system.qpu, "build_erasure_overlay", None)
        overlay = (
            build_overlay(erased_edges, window_model.num_edges) if callable(build_overlay) else None
        )
        metadata: dict[str, Any] = {"shot_idx": self.global_shot_index}
        if patch_state.leakage_detectors_by_round:
            leakage_flags = tuple(
                detector_id
                for round_index in range(start_round, end_round)
                for detector_id in patch_state.leakage_detectors_by_round.get(round_index, ())
            )
            if leakage_flags:
                metadata["leakage_flags"] = leakage_flags
        if patch_state.soft_iq_by_round:
            soft_iq_slice = {
                round_index: patch_state.soft_iq_by_round[round_index]
                for round_index in range(start_round, end_round)
                if round_index in patch_state.soft_iq_by_round
            }
            if soft_iq_slice:
                metadata["soft_iq_by_round"] = soft_iq_slice
        if patch_state.round_metadata_by_round:
            round_meta_slice = {
                round_index: patch_state.round_metadata_by_round[round_index]
                for round_index in range(start_round, end_round)
                if round_index in patch_state.round_metadata_by_round
            }
            if round_meta_slice:
                metadata["round_metadata"] = round_meta_slice
        if syndrome.size == 0 and isinstance(patch.catalog, TimingCatalog):
            metadata["size_bits"] = max(1, round_count * patch.catalog.bits_per_round)
        return DecodeJob(
            stream_id=patch.patch_id,
            window_id=window_id,
            syndrome=syndrome,
            num_rounds=round_count,
            window_model=window_model,
            arrival_ticks=arrival_ticks,
            deadline_ticks=deadline_ticks,
            weight_overlay=overlay,
            erasure_flags=erased_edges,
            is_critical=patch.is_critical,
            is_multi_patch=patch.is_multi_patch,
            speculation_depth=speculation_depth,
            metadata=metadata,
        )

    def build_decode_job(
        self,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        window_model: WindowErrorModel,
        source_detectors: np.ndarray,
        *,
        arrival_ticks: int,
        deadline_ticks: int | None,
        speculation_depth: int,
    ) -> DecodeJob:
        """Build an entry-tier `DecodeJob` with extracted syndrome and erasure overlay."""
        return self._build_job(
            patch_state,
            window_spec.window_id,
            window_model,
            source_detectors,
            start_round=window_model.round_start,
            end_round=window_model.round_end,
            round_count=window_spec.num_rounds,
            arrival_ticks=arrival_ticks,
            deadline_ticks=deadline_ticks,
            speculation_depth=speculation_depth,
        )

    def build_escalation_job(
        self,
        patch_state: PatchRunState,
        window_id: int,
        escalation_window_model: WindowErrorModel,
        source_detectors: np.ndarray,
        *,
        start_round: int,
        end_round: int,
        arrival_ticks: int,
        deadline_ticks: int | None,
    ) -> DecodeJob:
        """Build an escalated-tier `DecodeJob` with extracted syndrome and erasure overlay."""
        return self._build_job(
            patch_state,
            window_id,
            escalation_window_model,
            source_detectors,
            start_round=start_round,
            end_round=end_round,
            round_count=max(0, end_round - start_round),
            arrival_ticks=arrival_ticks,
            deadline_ticks=deadline_ticks,
        )

    def emit_window_flow_start(self, patch_id: str, window_id: int, arrival_ticks: int) -> None:
        """Emit a Perfetto causal flow start event from Buffer to entry tier."""
        if self.system.observers:
            self.system._emit(
                "flow_start",
                arrival_ticks,
                {
                    "shot": self.shot_index,
                    "flow_id": f"{patch_id}:{window_id}:buf->{self.system.hierarchy.entry_tier}",
                    "lane": "Buffer",
                    "name": f"Buffer->{self.system.hierarchy.entry_tier}",
                },
            )

    def try_launch_ready_windows(self, patch_state: PatchRunState) -> None:
        """Dispatch every planned window whose rounds and dependencies are satisfied."""
        if patch_state.indexed_plan_count < len(patch_state.plans):
            self._sync_plan_index(patch_state)
        if patch_state.last_synced_committed_count != len(patch_state.committed_windows):
            if not patch_state.committed_windows.issubset(patch_state.notified_dependency_windows):
                for committed_window_id in (
                    patch_state.committed_windows - patch_state.notified_dependency_windows
                ):
                    self.notify_dependency_ready(patch_state, committed_window_id)
            patch_state.last_synced_committed_count = len(patch_state.committed_windows)
        self.executor.on_patch_progress(patch_state)
        if not patch_state.ready_candidates:
            return
        candidates = patch_state.ready_candidates
        patch_state.ready_candidates = []
        patch_state.ready_candidates_set.clear()
        if len(candidates) > 1:
            candidates.sort()
        deferred: list[int] = []
        for candidate_offset, window_id in enumerate(candidates):
            if window_id in patch_state.launched_windows or self.executor.is_absorbed(
                patch_state, window_id
            ):
                continue
            window_spec = patch_state.plans_by_window_id.get(window_id)
            if window_spec is None:
                continue
            if not self.executor.can_launch_more(patch_state):
                deferred.extend(candidates[candidate_offset:])
                break
            if not self.rounds_ready(patch_state, window_spec.start_round, window_spec.end_round):
                landed = patch_state.landed_rounds
                for missing_round in range(window_spec.start_round, window_spec.end_round):
                    if missing_round not in landed:
                        patch_state.pending_windows_by_waiting_round.setdefault(
                            missing_round, []
                        ).append(window_id)
                        break
                continue
            if not all(
                self.executor.is_dependency_ready(patch_state, dependency_window_id)
                for dependency_window_id in window_spec.depends_on
            ):
                continue
            patch_state.launched_windows.add(window_id)
            if self.system.observers:
                self.system._emit(
                    "window_ready",
                    self.engine.now,
                    {
                        "shot": self.shot_index,
                        "patch": patch_state.patch.patch_id,
                        "stream_id": patch_state.patch.patch_id,
                        "window_id": window_id,
                        "layer": window_spec.kind,
                        "deps": window_spec.depends_on,
                        "start_round": window_spec.start_round,
                        "end_round": window_spec.end_round,
                        "commit_start": window_spec.commit_start,
                        "commit_end": window_spec.commit_end,
                    },
                )
            self.executor.launch_window(
                patch_state,
                window_spec,
                is_rollback=self.executor.is_rollback_launch(patch_state, window_id),
            )
        for window_id in deferred:
            self.enqueue_candidate(patch_state, window_id)

    def _resolve_window_barriers(
        self,
        *,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        last_round: int,
        landed_ticks: int,
        barrier_span: tuple[int, int] | None,
    ) -> int:
        """Apply stall-mode T-gate barrier delays and magic-state waits for a landed window."""
        system = self.system
        patch = patch_state.patch
        patch_id = patch.patch_id
        span_start, span_end = (
            barrier_span
            if barrier_span is not None
            else (window_spec.commit_start, window_spec.commit_end)
        )
        barriers_in_window = sorted(
            barrier_round
            for barrier_round in patch.t_barrier_rounds
            if span_start <= barrier_round < span_end
            and barrier_round not in patch_state.barrier_landed_ticks_by_round
        )
        if not barriers_in_window or system.barrier_mode != "stall":
            return 0
        magic_wait_ticks = 0
        last_needed_ticks = patch_state.actual_round_ticks_by_round.get(
            last_round, patch_state.round_timestamps_ticks[last_round]
        )
        cursor_ticks = landed_ticks
        for barrier_round in barriers_in_window:
            # A barrier cannot resolve before the window's final lookahead round
            # (`last_needed_ticks`) has been emitted by the QPU or earlier barriers finished.
            barrier_due_ticks = max(
                patch_state.actual_round_ticks_by_round.get(
                    barrier_round, patch_state.round_timestamps_ticks[barrier_round]
                ),
                last_needed_ticks,
                patch_state.last_barrier_resolved_ticks,
            )
            decode_stall_ticks = max(0, cursor_ticks - barrier_due_ticks)
            self.metrics.barrier_backlog_sum_ticks += decode_stall_ticks
            self.metrics.barrier_backlog_count += 1
            if decode_stall_ticks > self.metrics.barrier_backlog_max_ticks:
                self.metrics.barrier_backlog_max_ticks = decode_stall_ticks
            for tier_pool in system.hierarchy.pools.values():
                queued_depth = int(getattr(tier_pool, "_queued_count", 0))
                if queued_depth > self.metrics.barrier_queue_depth_max:
                    self.metrics.barrier_queue_depth_max = queued_depth
            if decode_stall_ticks > 0:
                self._charge_qpu_stall(patch_state, decode_stall_ticks, reason="decode_barrier")
            magic_factory = getattr(system.qpu, "magic_factory", None)
            magic_delay_ticks = 0
            if magic_factory is not None:
                patch_ids = (
                    (patch_id, *patch.entangled_with) if patch.entangled_with else (patch_id,)
                )
                magic_outcome = invoke_request_state(
                    magic_factory,
                    cursor_ticks,
                    patch_id=patch_id,
                    patch_ids=patch_ids,
                    zone_name=patch.zone_name,
                    decoder_lag_ticks=decode_stall_ticks,
                    barrier_round=barrier_round,
                    window_id=window_spec.window_id,
                    distance=patch.distance,
                )
                magic_delay_ticks = max(0, int(magic_outcome.wait_ticks))
                if not bool(getattr(magic_outcome, "accepted", True)):
                    if hasattr(system.qpu, "magic_state_rejections"):
                        system.qpu.magic_state_rejections = (
                            int(system.qpu.magic_state_rejections) + 1
                        )
                    self.metrics.failed = True
                    self.metrics.patch_failed.add(patch_id)
                else:
                    sample_magic = getattr(system.qpu, "sample_magic_error", None)
                    magic_error_flipped = (
                        bool(sample_magic(magic_outcome))
                        if callable(sample_magic)
                        else bool(getattr(magic_outcome, "error_injected", False))
                    )
                    if magic_error_flipped:
                        if patch_state.observable_stall_mask.size > 0:
                            patch_state.observable_stall_mask[0] ^= 1
                        else:
                            self.metrics.failed = True
                            self.metrics.patch_failed.add(patch_id)
            if magic_delay_ticks > 0:
                magic_wait_ticks += magic_delay_ticks
                self._charge_qpu_stall(patch_state, magic_delay_ticks, reason="magic_wait")
            total_barrier_stall_ticks = decode_stall_ticks + magic_delay_ticks
            cursor_ticks += magic_delay_ticks
            patch_state.last_barrier_resolved_ticks = max(
                patch_state.last_barrier_resolved_ticks, cursor_ticks
            )
            patch_state.barrier_landed_ticks_by_round[barrier_round] = cursor_ticks
            if total_barrier_stall_ticks > 0:
                self._apply_patch_stall(patch_state, barrier_round, total_barrier_stall_ticks)
            self._sync_entangled_barrier(patch_state, barrier_round)
            self.shot_frame.cross_non_clifford_barrier(
                patch_id,
                window_spec.window_id,
                window_ids=(window_spec.window_id,),
                stall_ticks=total_barrier_stall_ticks,
            )
        return magic_wait_ticks

    def _apply_delivered_feedback(
        self,
        *,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        flips: tuple[int, ...],
        finish_ticks: int,
        feedback_arrived_at_ticks: int,
        feedback_dropped: bool,
        total_link_ticks: int,
        total_queue_ticks: int,
        total_decode_ticks: int,
        dependency_wait_ticks: int,
        round_keys: list[Any],
        last_round: int,
        deadline_ticks: int | None,
        final_tier: str,
        dropped: bool,
        release_retention: bool,
        retention_holder_tier: str | None,
        generation: int | None,
        barrier_span: tuple[int, int] | None,
    ) -> None:
        """Complete feedback landing, barrier resolution, pin release, and window telemetry."""
        system = self.system
        patch_id = patch_state.patch.patch_id
        _release_link_credit(system.feedback_link, feedback_arrived_at_ticks)
        if self.executor.is_stale_feedback(patch_state, window_spec.window_id, generation):
            return

        def _finalize_landed_feedback(landed_at_ticks: int) -> None:
            if self.executor.is_stale_feedback(patch_state, window_spec.window_id, generation):
                return
            feedback_latency_ticks = max(0, landed_at_ticks - finish_ticks)
            patch_state.window_landed_ticks_by_window[window_spec.window_id] = landed_at_ticks

            magic_wait_ticks = self._resolve_window_barriers(
                patch_state=patch_state,
                window_spec=window_spec,
                last_round=last_round,
                landed_ticks=landed_at_ticks,
                barrier_span=barrier_span,
            )

            if release_retention and self.executor.consume_pin_holder(
                patch_state, window_spec.window_id
            ):
                holder_tier = (
                    retention_holder_tier
                    if retention_holder_tier is not None
                    else system.hierarchy.entry_tier
                )
                self.release_retention(
                    patch_state,
                    window_spec.window_id,
                    round_keys,
                    holder_tier=holder_tier,
                    now_ticks=landed_at_ticks,
                )

            if not (feedback_dropped or dropped):
                # Signal an uncongested window completion for AIMD escalation policies.
                system.hierarchy.notify_congestion(None)

            complete_at_ticks = landed_at_ticks + magic_wait_ticks
            readout_latency_ticks = patch_state.readout_latency_ticks_by_round[last_round]
            total_link_latency_ticks = (
                patch_state.uplink_latency_ticks_by_round[last_round] + total_link_ticks
            )
            buffer_latency_ticks = patch_state.buffer_latency_ticks_by_round[last_round]
            breakdown = LatencyBreakdown(
                readout_us=ticks_to_us(readout_latency_ticks),
                link_us=ticks_to_us(total_link_latency_ticks),
                queue_us=ticks_to_us(
                    total_queue_ticks + buffer_latency_ticks + dependency_wait_ticks
                ),
                decode_us=ticks_to_us(total_decode_ticks),
                feedback_us=ticks_to_us(feedback_latency_ticks),
                stall_us=ticks_to_us(magic_wait_ticks),
            )
            is_deadline_miss = deadline_ticks is not None and complete_at_ticks > deadline_ticks
            if is_deadline_miss:
                self.metrics.current_deadline_miss_run_windows += 1
                if (
                    self.metrics.current_deadline_miss_run_windows
                    > self.metrics.max_deadline_miss_run_windows
                ):
                    self.metrics.max_deadline_miss_run_windows = (
                        self.metrics.current_deadline_miss_run_windows
                    )
            else:
                self.metrics.current_deadline_miss_run_windows = 0
            self.executor.record_window_metrics(
                patch_state, window_spec.window_id, breakdown, is_deadline_miss
            )
            if complete_at_ticks > self.metrics.max_ticks:
                self.metrics.max_ticks = complete_at_ticks

            if system.observers:
                system._emit(
                    "window_complete",
                    landed_at_ticks,
                    {
                        "shot": self.shot_index,
                        "patch": patch_id,
                        "stream_id": patch_id,
                        "window_id": window_spec.window_id,
                        "layer": window_spec.kind,
                        "deps": window_spec.depends_on,
                        "tier": final_tier,
                        "final_tier": final_tier,
                        "latency_us": breakdown.total_us,
                        "dropped": feedback_dropped or dropped,
                    },
                )

        if feedback_dropped:
            self.metrics.window_drop_count += 1
            zeros = tuple(0 for _ in flips)
            drop_ready_ticks = self.shot_frame.commit(
                patch_id,
                window_spec.window_id,
                zeros,
                feedback_arrived_at_ticks,
                provisional=False,
            )
            _finalize_landed_feedback(max(feedback_arrived_at_ticks, drop_ready_ticks))
            return

        patch = patch_state.patch
        span_start, span_end = (
            barrier_span
            if barrier_span is not None
            else (window_spec.commit_start, window_spec.commit_end)
        )
        has_barrier = any(
            span_start <= barrier_round < span_end for barrier_round in patch.t_barrier_rounds
        )
        feedback_kind = "t_barrier_feedforward" if has_barrier else "pauli_flip"
        target_patches = (patch_id, *patch.entangled_with) if patch.entangled_with else (patch_id,)
        async_feedback_handler = getattr(system.controller, "send_feedback_async", None)
        if not callable(async_feedback_handler):
            pulse_gen = getattr(system.controller, "pulse_gen", None)
            async_feedback_handler = getattr(pulse_gen, "issue_feedback_async", None)
        if callable(async_feedback_handler):
            invoke_send_feedback_async(
                async_feedback_handler,
                feedback_arrived_at_ticks,
                _finalize_landed_feedback,
                patch_id=patch_id,
                flips=flips,
                feedback_kind=feedback_kind,
                target_patches=target_patches,
            )
            return

        landed_at_ticks = invoke_send_feedback(
            system.controller,
            feedback_arrived_at_ticks,
            patch_id=patch_id,
            flips=flips,
            feedback_kind=feedback_kind,
            target_patches=target_patches,
        )
        _finalize_landed_feedback(landed_at_ticks)

    def finish_window_feedback(
        self,
        *,
        patch_state: PatchRunState,
        window_spec: WindowSpec,
        flips: tuple[int, ...],
        finish_ticks: int,
        frame_ready_ticks: int,
        total_link_ticks: int,
        total_queue_ticks: int,
        total_decode_ticks: int,
        dependency_wait_ticks: int,
        round_keys: list[Any],
        last_round: int,
        deadline_ticks: int | None,
        final_tier: str,
        dropped: bool,
        release_retention: bool = True,
        retention_holder_tier: str | None = None,
        generation: int | None = None,
        barrier_span: tuple[int, int] | None = None,
    ) -> None:
        """Transmit final flips over feedback link, check barriers, and record metrics."""
        system = self.system
        patch_id = patch_state.patch.patch_id
        feedback_start_ticks = max(self.engine.now, finish_ticks, frame_ready_ticks)
        feedback_item = TransferItem(
            item_id=window_spec.window_id,
            flow_id=patch_id,
            arrival_ticks=feedback_start_ticks,
            size_bits=max(1, len(flips)),
            header_bits=32,
        )

        def _deliver(
            _item: TransferItem, feedback_arrived_at_ticks: int, feedback_dropped: bool
        ) -> None:
            self._apply_delivered_feedback(
                patch_state=patch_state,
                window_spec=window_spec,
                flips=flips,
                finish_ticks=finish_ticks,
                feedback_arrived_at_ticks=feedback_arrived_at_ticks,
                feedback_dropped=feedback_dropped,
                total_link_ticks=total_link_ticks,
                total_queue_ticks=total_queue_ticks,
                total_decode_ticks=total_decode_ticks,
                dependency_wait_ticks=dependency_wait_ticks,
                round_keys=round_keys,
                last_round=last_round,
                deadline_ticks=deadline_ticks,
                final_tier=final_tier,
                dropped=dropped,
                release_retention=release_retention,
                retention_holder_tier=retention_holder_tier,
                generation=generation,
                barrier_span=barrier_span,
            )

        if system.feedback_link is None:
            _deliver(feedback_item, feedback_start_ticks, False)
        else:
            system.feedback_link.send(feedback_item, feedback_start_ticks, _deliver)

    def _ingest_timing_round_range(
        self, patch_state: PatchRunState, end_round_inclusive: int
    ) -> None:
        """Ingest batched `TimingCatalog` rounds `[next_round_index, end_round_inclusive]`."""
        start_round = patch_state.next_round_index
        if end_round_inclusive < start_round:
            return
        system = self.system
        patch = patch_state.patch
        patch_id = patch.patch_id
        catalog = patch.catalog
        assert isinstance(catalog, TimingCatalog)
        patch_state.next_round_index = end_round_inclusive + 1
        emitted_count = end_round_inclusive - start_round + 1
        self.metrics.rounds_emitted_count += emitted_count

        readout_latency_ticks = system.controller.readout_pipeline_ticks
        soft_multiplier = 1 + system.controller.digitizer.soft_iq_bits
        size_bits = max(1, catalog.bits_per_round * soft_multiplier)
        system.controller.digitizer.packets_digitized += emitted_count
        if system.controller.event_former_in_controller:
            system.controller.event_former.events_formed += emitted_count
        system.controller.packer._seq += emitted_count
        retention = system.retention
        syndrome_buffer = system.syndrome_buffer
        can_bulk_insert = (
            type(syndrome_buffer) is SyndromeBuffer
            and isinstance(syndrome_buffer.aqm, NoAQM)
            and type(retention) is RoundRetention
            and retention.primary_buffer is syndrome_buffer
            and retention.mode == "pin_until_landed"
            and retention.shadow_buffer is None
            and syndrome_buffer.has_room(
                size_bits=size_bits * emitted_count,
                units=emitted_count,
            )
        )
        if can_bulk_insert:
            assert isinstance(syndrome_buffer, SyndromeBuffer)
            assert isinstance(retention, RoundRetention)
            stream_keys = retention._primary_stream_keys.setdefault(patch_id, set())
            previous_stream_occupancy = len(stream_keys)
            for round_index in range(start_round, end_round_inclusive + 1):
                round_ticks = int(patch_state.round_timestamps_ticks[round_index])
                controller_ticks = round_ticks + readout_latency_ticks
                patch_state.actual_round_ticks_by_round[round_index] = round_ticks
                unit_key = (self.shot_index, patch_id, round_index)
                unit = BufferUnit(
                    unit_key=unit_key,
                    stream_id=patch_id,
                    size_bits=size_bits,
                    arrival_ticks=controller_ticks,
                )
                syndrome_buffer._advance_time(controller_ticks)
                syndrome_buffer._entries[unit_key] = (unit, controller_ticks)
                syndrome_buffer._used_bits += size_bits
                syndrome_buffer.stats.writes_admitted += 1
                current_units = len(syndrome_buffer._entries)
                if current_units > syndrome_buffer.stats.peak_units:
                    syndrome_buffer.stats.peak_units = current_units
                if syndrome_buffer._used_bits > syndrome_buffer.stats.peak_bits:
                    syndrome_buffer.stats.peak_bits = syndrome_buffer._used_bits
                retention._key_stream[unit_key] = patch_id
                stream_keys.add(unit_key)
                patch_state.buffer_key_by_round[round_index] = unit_key
                patch_state.round_ready_ticks_by_round[round_index] = controller_ticks
                patch_state.readout_latency_ticks_by_round[round_index] = readout_latency_ticks
                patch_state.uplink_latency_ticks_by_round[round_index] = 0
                patch_state.buffer_latency_ticks_by_round[round_index] = 0
                patch_state.erased_detectors_by_round[round_index] = ()
                self._mark_round_landed(patch_state, round_index)
            new_stream_occupancy = len(stream_keys)
            if new_stream_occupancy > retention.peak_units_per_stream.get(patch_id, 0):
                retention.peak_units_per_stream[patch_id] = new_stream_occupancy
            if retention.per_stream_capacity_units is not None:
                capacity_limit = retention.per_stream_capacity_units
                overflow_delta = max(0, new_stream_occupancy - capacity_limit) - max(
                    0, previous_stream_occupancy - capacity_limit
                )
                if overflow_delta > 0:
                    retention.per_stream_overflows += overflow_delta
                    retention.overflow_events_per_stream[patch_id] = (
                        retention.overflow_events_per_stream.get(patch_id, 0) + overflow_delta
                    )
        else:
            for round_index in range(start_round, end_round_inclusive + 1):
                round_ticks = int(patch_state.round_timestamps_ticks[round_index])
                controller_ticks = round_ticks + readout_latency_ticks
                patch_state.actual_round_ticks_by_round[round_index] = round_ticks
                unit_key = (self.shot_index, patch_id, round_index)
                unit = BufferUnit(
                    unit_key=unit_key,
                    stream_id=patch_id,
                    size_bits=size_bits,
                    arrival_ticks=controller_ticks,
                )
                admitted, buffer_ticks = retention.ingest(unit, controller_ticks)
                if not admitted:
                    self.metrics.round_drop_count += 1
                else:
                    patch_state.buffer_key_by_round[round_index] = unit_key
                patch_state.round_ready_ticks_by_round[round_index] = buffer_ticks
                patch_state.readout_latency_ticks_by_round[round_index] = readout_latency_ticks
                patch_state.uplink_latency_ticks_by_round[round_index] = 0
                patch_state.buffer_latency_ticks_by_round[round_index] = max(
                    0, buffer_ticks - controller_ticks
                )
                patch_state.erased_detectors_by_round[round_index] = ()
                self._mark_round_landed(patch_state, round_index)
        occupancy_units = _buffer_occupancy_units(system.syndrome_buffer)
        if occupancy_units > self.metrics.peak_buffer_units:
            self.metrics.peak_buffer_units = occupancy_units

    def flush_arrived_timing_rounds(self, patch_state: PatchRunState) -> None:
        """Flush arrived unbatched `TimingCatalog` rounds up to `engine.now` before release."""
        if not patch_state.milestone_rounds or patch_state.next_milestone_index >= len(
            patch_state.milestone_rounds
        ):
            return
        milestone_limit = patch_state.milestone_rounds[patch_state.next_milestone_index]
        readout_latency_ticks = self.system.controller.readout_pipeline_ticks
        now_ticks = self.engine.now
        flush_end_round = patch_state.next_round_index - 1
        candidate_round = patch_state.next_round_index
        while (
            candidate_round < milestone_limit
            and int(patch_state.round_timestamps_ticks[candidate_round]) + readout_latency_ticks
            <= now_ticks
        ):
            flush_end_round = candidate_round
            candidate_round += 1
        if flush_end_round >= patch_state.next_round_index:
            self._ingest_timing_round_range(patch_state, flush_end_round)

    def _schedule_next_milestone_batch(self, patch_state: PatchRunState) -> None:
        """Advance zero-Stim `TimingCatalog` QPU rounds in exact window-milestone batches."""
        if patch_state.next_milestone_index >= len(patch_state.milestone_rounds):
            return
        milestone_round = patch_state.milestone_rounds[patch_state.next_milestone_index]
        readout_latency_ticks = self.system.controller.readout_pipeline_ticks
        arrival_ticks = max(
            self.engine.now,
            int(patch_state.round_timestamps_ticks[milestone_round]) + readout_latency_ticks,
        )

        def _on_milestone() -> None:
            patch_state.next_milestone_index += 1
            self._schedule_next_milestone_batch(patch_state)
            self._ingest_timing_round_range(patch_state, milestone_round)
            self.try_launch_ready_windows(patch_state)

        self.engine.schedule_at(
            arrival_ticks,
            _on_milestone,
            label=f"qpu_batch:{patch_state.patch.patch_id}:r{milestone_round}",
        )

    def _inject_round_burst(self, patch_state: PatchRunState, round_index: int) -> None:
        """Apply catalog-level round burst errors so detector and observable parity stays exact."""
        system = self.system
        patch = patch_state.patch
        round_faults = (
            patch.catalog._faults_by_round_min[round_index]
            if isinstance(patch.catalog, FaultCatalog)
            and 0 <= round_index < len(patch.catalog._faults_by_round_min)
            else ()
        )
        sample_bursts = getattr(system.qpu, "sample_round_burst_faults", None)
        if callable(sample_bursts):
            fired_indices = sample_bursts(round_faults, zone_name=patch.zone_name)
        else:
            fired_indices = ()
        if not fired_indices:
            return
        for fault_offset in fired_indices:
            fault_mechanism = round_faults[int(fault_offset)]
            for detector_id in fault_mechanism.detectors:
                patch_state.raw_detectors[detector_id] ^= 1
                patch_state.residual_detectors[detector_id] ^= 1
            for observable_id in fault_mechanism.observables:
                if 0 <= observable_id < patch_state.observable_burst_mask.size:
                    patch_state.observable_burst_mask[observable_id] ^= 1

    def _admit_uplink_round(
        self,
        patch_state: PatchRunState,
        round_index: int,
        *,
        emitted_at_ticks: int,
        controller_ready_at_ticks: int,
        uplink_arrived_at_ticks: int,
        link_dropped: bool,
        packet: Any,
        round_detectors: np.ndarray,
        round_detector_indices: tuple[int, ...],
        release_credit: bool = True,
    ) -> None:
        """Admit a round delivered over uplink into retention buffer, stall if full, or launch."""
        system = self.system
        patch_id = patch_state.patch.patch_id
        unit_key = (self.shot_index, patch_id, round_index)
        dropped_round = link_dropped
        buffer_ready_at_ticks = uplink_arrived_at_ticks
        if not link_dropped:
            unit = BufferUnit(
                unit_key=unit_key,
                stream_id=patch_id,
                size_bits=max(1, packet.size_bits),
                arrival_ticks=uplink_arrived_at_ticks,
            )
            admitted, buffer_ready_at_ticks = system.retention.ingest(unit, uplink_arrived_at_ticks)
            new_signals = (
                system.syndrome_buffer.consume_signals()
                if hasattr(system.syndrome_buffer, "consume_signals")
                else ()
            )
            if new_signals:
                for signal in new_signals:
                    system.hierarchy.notify_congestion(signal)

            if not admitted:
                if getattr(
                    system.syndrome_buffer, "on_full", "drop"
                ) == "stall" and not _buffer_has_room(system.syndrome_buffer, unit.size_bits):
                    self.stalled_rounds.append(
                        StalledRound(
                            patch_id=patch_id,
                            round_index=round_index,
                            unit_key=unit_key,
                            unit=unit,
                            emitted_at_ticks=emitted_at_ticks,
                            controller_ready_at_ticks=controller_ready_at_ticks,
                            uplink_arrived_at_ticks=uplink_arrived_at_ticks,
                            packet=packet,
                            original_round_detectors=round_detectors,
                            round_detector_indices=round_detector_indices,
                        )
                    )
                    if patch_state.buffer_stall_count == 0:
                        patch_state.buffer_stall_started_ticks = self.engine.now
                        patch_state.qpu_round_generation += 1
                    patch_state.buffer_stall_count += 1
                    return
                dropped_round = True

        if release_credit:
            _release_link_credit(system.uplink, buffer_ready_at_ticks)
        self._record_round_arrival(
            patch_state,
            round_index,
            unit_key,
            emitted_at_ticks=emitted_at_ticks,
            controller_ready_at_ticks=controller_ready_at_ticks,
            uplink_arrived_at_ticks=uplink_arrived_at_ticks,
            buffer_ready_at_ticks=buffer_ready_at_ticks,
            round_detector_indices=round_detector_indices,
            original_round_detectors=round_detectors,
            packet=packet,
            dropped_round=dropped_round,
        )
        self.try_launch_ready_windows(patch_state)

    def _emit_qpu_round(
        self, patch_state: PatchRunState, round_index: int, expected_generation: int
    ) -> None:
        """Emit one scheduled QPU syndrome round, ingest via controller, and transmit on uplink."""
        if (
            patch_state.qpu_round_generation != expected_generation
            or patch_state.next_round_index != round_index
        ):
            return
        system = self.system
        patch = patch_state.patch
        patch_id = patch.patch_id
        emitted_at_ticks = self.engine.now
        patch_state.actual_round_ticks_by_round[round_index] = emitted_at_ticks
        patch_state.next_round_index = round_index + 1
        self.metrics.rounds_emitted_count += 1

        if system.barrier_mode == "speculative" and round_index in patch.t_barrier_rounds:
            crossed_window_ids = [
                window_spec.window_id
                for window_spec in patch_state.plans
                if window_spec.commit_start <= round_index
            ]
            if crossed_window_ids:
                self.shot_frame.cross_non_clifford_barrier(
                    patch_id, max(crossed_window_ids), window_ids=crossed_window_ids
                )

        self._schedule_next_qpu_round(patch_state)
        self._inject_round_burst(patch_state, round_index)

        round_detector_indices = patch.catalog.round_detector_indices(round_index)
        if round_detector_indices:
            round_detectors = patch_state.raw_detectors[list(round_detector_indices)]
        else:
            round_detectors = np.zeros(0, dtype=np.uint8)
        round_detectors.setflags(write=False)

        packet = system.qpu.emit_round_packet(
            block_id=patch_id,
            round_idx=round_index,
            t_ready_ticks=emitted_at_ticks,
            detectors=round_detectors,
            zone_name=patch.zone_name,
            is_final_round=(round_index == patch.total_rounds - 1),
            skip_burst=True,
        )
        if isinstance(patch.catalog, TimingCatalog) and packet.size_bits == 0:
            packet = type(packet)(
                block_id=packet.block_id,
                round_idx=packet.round_idx,
                t_ready_ticks=packet.t_ready_ticks,
                detectors=packet.detectors,
                size_bits=patch.catalog.bits_per_round,
                erasure_flags=packet.erasure_flags,
                leakage_flags=packet.leakage_flags,
                soft_iq=packet.soft_iq,
                is_final_round=packet.is_final_round,
                metadata=getattr(packet, "metadata", None),
            )

        def _after_controller(
            processed_packet: Any,
            transfer_item: TransferItem | Sequence[TransferItem] | None,
            controller_ready_at_ticks: int,
        ) -> None:
            current_entry = (
                round_index,
                emitted_at_ticks,
                processed_packet,
                round_detectors,
                round_detector_indices,
            )
            if transfer_item is None:
                if processed_packet.is_final_round:
                    raise ValueError(
                        "Controller.ingest_round returned item=None on final round without "
                        "flushing pending packed rounds."
                    )
                patch_state.pending_packed_rounds.append(current_entry)
                return

            if patch_state.pending_packed_rounds:
                entries_to_admit = [*patch_state.pending_packed_rounds, current_entry]
                patch_state.pending_packed_rounds.clear()
            else:
                entries_to_admit = [current_entry]

            def _admit_entries(uplink_arrived_at_ticks: int, link_dropped: bool) -> None:
                last_offset = len(entries_to_admit) - 1
                for entry_offset, (
                    entry_round,
                    entry_emitted_ticks,
                    entry_packet,
                    entry_detectors,
                    entry_detector_indices,
                ) in enumerate(entries_to_admit):
                    self._admit_uplink_round(
                        patch_state,
                        entry_round,
                        emitted_at_ticks=entry_emitted_ticks,
                        controller_ready_at_ticks=controller_ready_at_ticks,
                        uplink_arrived_at_ticks=uplink_arrived_at_ticks,
                        link_dropped=link_dropped,
                        packet=entry_packet,
                        round_detectors=entry_detectors,
                        round_detector_indices=entry_detector_indices,
                        release_credit=(entry_offset == last_offset),
                    )

            if isinstance(transfer_item, Sequence) and not isinstance(transfer_item, (str, bytes)):
                fragments = list(transfer_item)
                if not fragments:
                    _admit_entries(controller_ready_at_ticks, False)
                    return
                if system.uplink is None:
                    _admit_entries(controller_ready_at_ticks, False)
                    return
                remaining_fragments = [len(fragments)]
                max_arrived_ticks = [controller_ready_at_ticks]
                any_fragment_dropped = [False]

                def _on_fragment(
                    _frag_item: TransferItem, frag_arrived_at_ticks: int, frag_dropped: bool
                ) -> None:
                    if frag_arrived_at_ticks > max_arrived_ticks[0]:
                        max_arrived_ticks[0] = frag_arrived_at_ticks
                    if frag_dropped:
                        any_fragment_dropped[0] = True
                    remaining_fragments[0] -= 1
                    if remaining_fragments[0] > 0:
                        _release_link_credit(system.uplink, frag_arrived_at_ticks)
                    else:
                        _admit_entries(max_arrived_ticks[0], any_fragment_dropped[0])

                for fragment in fragments:
                    system.uplink.send(fragment, controller_ready_at_ticks, _on_fragment)
                return

            if system.uplink is None:
                _admit_entries(controller_ready_at_ticks, False)
            else:
                system.uplink.send(
                    transfer_item,
                    controller_ready_at_ticks,
                    lambda _item, arrived_ticks, dropped: _admit_entries(arrived_ticks, dropped),
                )

        if hasattr(system.controller, "ingest_round_async"):
            system.controller.ingest_round_async(packet, emitted_at_ticks, _after_controller)
        else:
            processed_packet, transfer_item, controller_ready_at_ticks = (
                system.controller.ingest_round(packet, emitted_at_ticks)
            )
            _after_controller(processed_packet, transfer_item, controller_ready_at_ticks)

    def _schedule_next_qpu_round(self, patch_state: PatchRunState) -> None:
        patch = patch_state.patch
        round_index = patch_state.next_round_index
        if round_index >= patch.total_rounds:
            return
        if (
            hasattr(self.system.qpu, "next_round_tick")
            and round_index > patch_state.dynamic_scheduled_round
        ):
            base_tick = (
                int(patch.start_offset_ticks)
                if round_index == 0
                else max(self.engine.now, int(patch_state.round_timestamps_ticks[round_index - 1]))
            )
            next_round_tick_callable = self.system.qpu.next_round_tick
            try:
                scheduled_tick = int(
                    next_round_tick_callable(
                        round_index,
                        base_tick,
                        zone_name=patch.zone_name,
                        patch_id=patch.patch_id,
                    )
                )
            except TypeError:
                scheduled_tick = int(next_round_tick_callable(round_index, base_tick))
            patch_state.round_timestamps_ticks[round_index] = scheduled_tick
            patch_state.dynamic_scheduled_round = round_index
        qpu_ticks = max(self.engine.now, int(patch_state.round_timestamps_ticks[round_index]))
        generation = patch_state.qpu_round_generation
        self.engine.schedule_at(
            qpu_ticks,
            lambda: self._emit_qpu_round(patch_state, round_index, generation),
            label=f"qpu:{patch.patch_id}:r{round_index}:g{generation}",
        )

    def _assert_no_deadlocks_or_missing_windows(self) -> None:
        if self.stalled_rounds:
            raise RuntimeError(
                f"SyndromeBuffer deadlock in on_full='stall' mode on shot {self.shot_index}: "
                f"{len(self.stalled_rounds)} round(s) remained permanently stalled after engine "
                "completion (buffer capacity_units is smaller than required window/multi-patch "
                "pinning footprint)."
            )
        stalled_tiers = {
            tier_name: len(pool._stalled_queue)
            for tier_name, pool in self.system.hierarchy.pools.items()
            if pool._stalled_queue
        }
        if stalled_tiers:
            raise RuntimeError(
                f"Tier buffer deadlock in on_full='stall' mode on shot {self.shot_index}: "
                f"permanently stalled tier queues {stalled_tiers}."
            )
        stuck_escalations = {
            patch_id: len(patch_state.held_escalations)
            for patch_id, patch_state in self.patch_states.items()
            if patch_state.held_escalations
        }
        if stuck_escalations:
            raise RuntimeError(
                f"Held escalations remained unreleased after shot {self.shot_index}: "
                f"{stuck_escalations}."
            )

    def _record_barrier_reactions(self, patch_state: PatchRunState) -> None:
        patch = patch_state.patch
        if not patch.t_barrier_rounds:
            return
        active_plans = [
            window_spec
            for window_spec in patch_state.plans
            if not self.executor.is_absorbed(patch_state, window_spec.window_id)
        ]
        for barrier_round in patch.t_barrier_rounds:
            if not (0 <= barrier_round < patch.total_rounds):
                continue
            barrier_qpu_ticks = patch_state.actual_round_ticks_by_round.get(
                barrier_round, patch_state.round_timestamps_ticks[barrier_round]
            )
            dependent_landed_ticks = [
                patch_state.window_landed_ticks_by_window[window_spec.window_id]
                for window_spec in active_plans
                if window_spec.commit_start <= barrier_round
                and window_spec.window_id in patch_state.window_landed_ticks_by_window
            ]
            if not dependent_landed_ticks:
                continue
            final_commit_ticks = max(dependent_landed_ticks)
            if final_commit_ticks < barrier_qpu_ticks:
                raise RuntimeError(
                    f"Causality violation on patch {patch.patch_id!r} barrier round "
                    f"{barrier_round}: final commit tick {final_commit_ticks} "
                    f"< barrier QPU tick {barrier_qpu_ticks}."
                )
            reaction_microseconds = ticks_to_us(final_commit_ticks - barrier_qpu_ticks)
            self.metrics.barrier_reaction_us.append(reaction_microseconds)
            if self.system.observers:
                # Serialized observer schema keys (`t_tg`, `t_final`, `reaction_us`) are frozen.
                self.system._emit(
                    "t_gate_reaction",
                    final_commit_ticks,
                    {
                        "shot": self.shot_index,
                        "patch": patch.patch_id,
                        "stream_id": patch.patch_id,
                        "barrier_round": barrier_round,
                        "t_tg": barrier_qpu_ticks,
                        "t_final": final_commit_ticks,
                        "reaction_us": reaction_microseconds,
                    },
                )

    def _score_logical_observables(self) -> None:
        for patch in self.workload.patches:
            patch_state = self.patch_states[patch.patch_id]
            if patch.total_rounds > 0:
                last_round_index = patch.total_rounds - 1
                last_round_tick = patch_state.actual_round_ticks_by_round.get(
                    last_round_index, patch_state.round_timestamps_ticks[last_round_index]
                )
                if last_round_tick > self.metrics.final_qpu_round_ticks:
                    self.metrics.final_qpu_round_ticks = last_round_tick
            _, observables_matrix = self.patch_samples[patch.patch_id]
            true_observables = observables_matrix[self.sample_index]
            predicted_frame = self.shot_frame.get_frame(patch.patch_id)
            for observable_index in range(true_observables.size):
                predicted_bit = (
                    predicted_frame[observable_index]
                    if observable_index < len(predicted_frame)
                    else 0
                )
                burst_bit = (
                    int(patch_state.observable_burst_mask[observable_index])
                    if observable_index < patch_state.observable_burst_mask.size
                    else 0
                )
                stall_bit = (
                    int(patch_state.observable_stall_mask[observable_index])
                    if observable_index < patch_state.observable_stall_mask.size
                    else 0
                )
                if (
                    predicted_bit ^ int(true_observables[observable_index]) ^ burst_bit ^ stall_bit
                ) & 1:
                    self.metrics.failed = True
                    self.metrics.patch_failed.add(patch.patch_id)
                    break
            patch_violated = (
                bool(self.shot_frame.is_patch_violated(patch.patch_id))
                if hasattr(self.shot_frame, "is_patch_violated")
                else patch.patch_id in getattr(self.shot_frame, "_violated_patches", ())
            )
            if self.system.barrier_violation_policy == "logical_error" and patch_violated:
                self.metrics.failed = True
                self.metrics.patch_failed.add(patch.patch_id)

    def _verify_completeness_and_score(self) -> None:
        self._assert_no_deadlocks_or_missing_windows()
        for patch in self.workload.patches:
            patch_state = self.patch_states[patch.patch_id]
            missing_window_ids = [
                window_spec.window_id
                for window_spec in patch_state.plans
                if window_spec.window_id not in patch_state.committed_windows
                and not self.executor.is_absorbed(patch_state, window_spec.window_id)
            ]
            if missing_window_ids:
                raise RuntimeError(
                    f"Shot {self.shot_index} ended with undecoded/uncommitted window(s) on patch "
                    f"{patch.patch_id!r}: {missing_window_ids} (e.g. a link plug-in never invoked "
                    "its delivery callback or a window stalled permanently)."
                )
            missing_feedback_ids = [
                window_spec.window_id
                for window_spec in patch_state.plans
                if window_spec.window_id in patch_state.committed_windows
                and not self.executor.is_absorbed(patch_state, window_spec.window_id)
                and window_spec.window_id not in patch_state.window_landed_ticks_by_window
            ]
            if missing_feedback_ids:
                raise RuntimeError(
                    f"Shot {self.shot_index} ended with undelivered feedback for committed "
                    f"window(s) on patch {patch.patch_id!r}: {missing_feedback_ids} (e.g. "
                    "feedback_link never invoked its delivery callback)."
                )
            covered_end = max(
                (window_spec.commit_end for window_spec in patch_state.plans), default=0
            )
            if covered_end < patch.total_rounds:
                raise RuntimeError(
                    f"Shot {self.shot_index} window plan on patch {patch.patch_id!r} stopped at "
                    f"round {covered_end} < total_rounds={patch.total_rounds}."
                )
            self.executor.finalize_patch(patch_state)
            self._record_barrier_reactions(patch_state)

        self._score_logical_observables()
        frame_stats = getattr(self.shot_frame, "stats", None)
        if frame_stats is None:
            frame_stats = PauliFrameStats()
        self.metrics.barrier_violation_count = frame_stats.barrier_violations
        self.metrics.pauli_frame_stats = frame_stats
        if isinstance(self.executor, SpeculativeExecutor):
            speculation_totals = SpeculationTotals()
            for patch_state in self.patch_states.values():
                if patch_state.speculative is not None:
                    speculation_totals.merge_from(
                        patch_state.speculative.verifier, patch_state.speculative.rollback_ticks
                    )
            self.metrics.speculation = speculation_totals
        if isinstance(self.executor, NonBlockingSlidingExecutor):
            nonblocking_totals = NonBlockingSlidingTotals()
            for patch_state in self.patch_states.values():
                if patch_state.non_blocking is not None:
                    nonblocking_totals.merge_from(patch_state.non_blocking)
            self.metrics.non_blocking = nonblocking_totals


__all__ = ["ShotRunner"]
