"""Slotted per-shot runtime state containers for `ShotRunner` and strategy executors."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.core.interfaces import BufferUnit
from decsim.hardware.pauli_frame import PauliFrameStats
from decsim.hierarchy.pool import TierExecutionRecord
from decsim.hierarchy.windows import SpeculativeVerifier, WindowSpec
from decsim.observe.metrics import LatencyBreakdown
from decsim.workloads.dem import WindowErrorModel
from decsim.workloads.workloads import PatchStream


def _buffer_occupancy_units(syndrome_buffer: Any) -> int:
    if hasattr(syndrome_buffer, "occupancy_units"):
        return int(syndrome_buffer.occupancy_units)
    depth_callable = getattr(syndrome_buffer, "depth", None)
    if callable(depth_callable):
        return int(depth_callable())
    store = getattr(syndrome_buffer, "store", None)
    if store is not None:
        return len(store)
    try:
        return len(syndrome_buffer)
    except TypeError:
        return 0


def _erased_detectors_to_edges(
    erased_global_detectors: Sequence[int], window_model: WindowErrorModel
) -> tuple[int, ...]:
    """Map global erased detector IDs onto local window fault indices touching them."""
    if (
        not erased_global_detectors
        or window_model.fault_count == 0
        or window_model.detector_count == 0
    ):
        return ()
    erased_set = set(erased_global_detectors)
    local_detectors = [
        local_index
        for local_index, global_id in enumerate(window_model.global_detector_ids)
        if int(global_id) in erased_set
    ]
    if not local_detectors:
        return ()
    check_matrix_csr = window_model.check_matrix.tocsr()
    edge_ids: set[int] = set()
    for local_detector in local_detectors:
        row_start = check_matrix_csr.indptr[local_detector]
        row_end = check_matrix_csr.indptr[local_detector + 1]
        columns = check_matrix_csr.indices[row_start:row_end]
        edge_ids.update(int(column) for column in columns)
    return tuple(sorted(edge_ids))


# ---------------------------------------------------------------------------
# Slotted Per-Shot and Per-Patch State Objects
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class StalledRound:
    """One round temporarily queued under `on_full='stall'` buffer backpressure."""

    patch_id: str
    round_index: int
    unit_key: tuple[Any, ...]
    unit: BufferUnit
    emitted_at_ticks: int
    controller_ready_at_ticks: int
    uplink_arrived_at_ticks: int
    packet: Any
    original_round_detectors: np.ndarray
    round_detector_indices: tuple[int, ...]


@dataclasses.dataclass(slots=True)
class HeldDoubleWindow:
    """One escalated absorbing double window awaiting strong-region rounds and restart seam."""

    owner_window_id: int
    window_spec: WindowSpec
    strong_start_round: int
    strong_end_round: int
    restart_window_id: int | None
    escalated_ticks: int
    entry_record: TierExecutionRecord
    deadline_ticks: int | None
    dependency_wait_ticks: int
    round_keys: list[Any]
    last_round: int
    was_probed: bool
    retention_holder_tier: str = ""
    is_launched: bool = False
    merged_entry_queue_ticks: int = 0
    merged_entry_decode_ticks: int = 0


@dataclasses.dataclass(slots=True)
class AbsorbingPatchState:
    """Extra per-patch state allocated only when absorbing `DoubleWindow` is active."""

    absorbed_windows: set[int] = dataclasses.field(default_factory=set)
    weak_committed_windows: set[int] = dataclasses.field(default_factory=set)
    restart_own_past_seam_windows: set[int] = dataclasses.field(default_factory=set)
    held_double_windows: list[HeldDoubleWindow] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class SpeculativePatchState:
    """Extra per-patch state allocated only when `SpeculativeWindow` is active."""

    verifier: SpeculativeVerifier
    generation_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    pin_holder_tier_by_window: dict[int, str] = dataclasses.field(default_factory=dict)
    applied_seam_by_window: dict[
        int, tuple[WindowErrorModel, np.ndarray | dict[str, frozenset[int]]]
    ] = dataclasses.field(default_factory=dict)
    metrics_by_window: dict[int, tuple[LatencyBreakdown, float, bool]] = dataclasses.field(
        default_factory=dict
    )
    rollback_ticks: int = 0
    cooldown_until_ticks: int = 0


@dataclasses.dataclass(slots=True)
class NonBlockingSlidingPatchState:
    """Extra per-patch state allocated only when `NonBlockingSlidingWindow` is active."""

    finalized_window_cursor: int = 0
    speculative_window_cursor: int = 0
    entry_completed_windows: set[int] = dataclasses.field(default_factory=set)
    entry_speculatable_windows: set[int] = dataclasses.field(default_factory=set)
    entry_input_seam_by_window: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    provisional_windows: set[int] = dataclasses.field(default_factory=set)
    provisional_right_seam_by_window: dict[int, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )
    final_right_seam_by_window: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    provisional_flips_by_window: dict[int, tuple[int, ...]] = dataclasses.field(
        default_factory=dict
    )
    was_escalated_by_window: dict[int, bool] = dataclasses.field(default_factory=dict)
    was_probed_by_window: dict[int, bool] = dataclasses.field(default_factory=dict)
    was_dropped_by_window: dict[int, bool] = dataclasses.field(default_factory=dict)
    entry_record_by_window: dict[int, TierExecutionRecord] = dataclasses.field(default_factory=dict)
    timing_context_by_window: dict[int, tuple[int, int, list[Any], int | None]] = dataclasses.field(
        default_factory=dict
    )
    replay_queue_ticks_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    replay_decode_ticks_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    offloaded_holder_tier_by_window: dict[int, str] = dataclasses.field(default_factory=dict)
    entry_job_by_window: dict[int, Any] = dataclasses.field(default_factory=dict)
    escalation_job_id_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    windows_in_escalation_transit: set[int] = dataclasses.field(default_factory=set)
    escalation_generation_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    speculative_escalation_windows: set[int] = dataclasses.field(default_factory=set)
    escalation_input_seam_by_window: dict[int, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )
    completed_escalation_by_window: dict[int, tuple[TierExecutionRecord, WindowErrorModel, int]] = (
        dataclasses.field(default_factory=dict)
    )
    is_head_reconciliation_inflight: bool = False
    active_ripple_depth: int = 0
    # Per-patch telemetry counters
    escalations: int = 0
    seam_mismatches: int = 0
    max_ripple_depth: int = 0
    ripple_replays: int = 0
    out_of_order_completions: int = 0
    speculative_escalations_launched: int = 0
    speculative_escalation_hits: int = 0
    speculative_escalations_cancelled: int = 0
    max_unreconciled_gap: int = 0


@dataclasses.dataclass(slots=True)
class PatchRunState:
    """Typed slotted per-patch execution state for one discrete-event shot."""

    patch: PatchStream
    raw_detectors: np.ndarray
    residual_detectors: np.ndarray
    round_timestamps_ticks: list[int]
    plans: list[WindowSpec]
    plans_by_window_id: dict[int, WindowSpec]
    actual_round_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    next_round_index: int = 0
    qpu_round_generation: int = 0
    landed_rounds: set[int] = dataclasses.field(default_factory=set)
    max_contiguous_landed_round: int = -1
    pending_windows_by_waiting_round: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    pending_windows_by_dependency: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    ready_candidates: list[int] = dataclasses.field(default_factory=list)
    ready_candidates_set: set[int] = dataclasses.field(default_factory=set)
    indexed_plan_count: int = 0
    notified_dependency_windows: set[int] = dataclasses.field(default_factory=set)
    milestone_rounds: tuple[int, ...] = ()
    next_milestone_index: int = 0
    round_ready_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    readout_latency_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    uplink_latency_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    buffer_latency_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    erased_detectors_by_round: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    leakage_detectors_by_round: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    soft_iq_by_round: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    round_metadata_by_round: dict[int, dict[str, Any]] = dataclasses.field(default_factory=dict)
    pending_packed_rounds: list[tuple[int, int, Any, np.ndarray, tuple[int, ...]]] = (
        dataclasses.field(default_factory=list)
    )
    dynamic_scheduled_round: int = -1
    buffer_key_by_round: dict[int, Any] = dataclasses.field(default_factory=dict)
    launched_windows: set[int] = dataclasses.field(default_factory=set)
    committed_windows: set[int] = dataclasses.field(default_factory=set)
    last_synced_committed_count: int = 0
    frame_ready_ticks_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    window_landed_ticks_by_window: dict[int, int] = dataclasses.field(default_factory=dict)
    held_escalations: list[tuple[int, int, int, Callable[[int], None], int]] = dataclasses.field(
        default_factory=list
    )
    last_barrier_resolved_ticks: int = 0
    observable_burst_mask: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.uint8)
    )
    observable_stall_mask: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.uint8)
    )
    buffer_stall_count: int = 0
    buffer_stall_started_ticks: int = 0
    barrier_landed_ticks_by_round: dict[int, int] = dataclasses.field(default_factory=dict)
    synced_barrier_rounds: set[int] = dataclasses.field(default_factory=set)
    absorbing: AbsorbingPatchState | None = None
    speculative: SpeculativePatchState | None = None
    non_blocking: NonBlockingSlidingPatchState | None = None


@dataclasses.dataclass(slots=True)
class SpeculationTotals:
    """Aggregated speculative verification and rollback counters for one shot."""

    total_verified: int = 0
    total_mismatches: int = 0
    total_restarts: int = 0
    total_squashed_windows: int = 0
    max_temporal_blast_radius: int = 0
    max_spatial_blast_radius: int = 0
    ui_window_count: int = 0
    rollback_ticks: int = 0

    def merge_from(
        self, other: SpeculationTotals | SpeculativeVerifier, rollback_ticks: int = 0
    ) -> None:
        """Accumulate counters from another `SpeculationTotals` or `SpeculativeVerifier`."""
        self.total_verified += other.total_verified
        self.total_mismatches += other.total_mismatches
        self.total_restarts += other.total_restarts
        self.total_squashed_windows += other.total_squashed_windows
        if other.max_temporal_blast_radius > self.max_temporal_blast_radius:
            self.max_temporal_blast_radius = other.max_temporal_blast_radius
        if other.max_spatial_blast_radius > self.max_spatial_blast_radius:
            self.max_spatial_blast_radius = other.max_spatial_blast_radius
        self.ui_window_count += other.ui_window_count
        self.rollback_ticks += (
            other.rollback_ticks if isinstance(other, SpeculationTotals) else rollback_ticks
        )


@dataclasses.dataclass(slots=True)
class NonBlockingSlidingTotals:
    """Aggregated non-blocking sliding-window reconciliation counters for one shot."""

    escalations: int = 0
    seam_mismatches: int = 0
    max_ripple_depth: int = 0
    ripple_replays: int = 0
    out_of_order_completions: int = 0
    speculative_escalations_launched: int = 0
    speculative_escalation_hits: int = 0
    speculative_escalations_cancelled: int = 0
    max_unreconciled_gap: int = 0

    def merge_from(self, other: NonBlockingSlidingTotals | NonBlockingSlidingPatchState) -> None:
        """Accumulate counters from another totals or patch-state object."""
        self.escalations += other.escalations
        self.seam_mismatches += other.seam_mismatches
        if other.max_ripple_depth > self.max_ripple_depth:
            self.max_ripple_depth = other.max_ripple_depth
        self.ripple_replays += other.ripple_replays
        self.out_of_order_completions += other.out_of_order_completions
        self.speculative_escalations_launched += other.speculative_escalations_launched
        self.speculative_escalation_hits += other.speculative_escalation_hits
        self.speculative_escalations_cancelled += other.speculative_escalations_cancelled
        if other.max_unreconciled_gap > self.max_unreconciled_gap:
            self.max_unreconciled_gap = other.max_unreconciled_gap


@dataclasses.dataclass(slots=True)
class ShotMetrics:
    """Typed slotted metrics returned by `ShotRunner.run()`."""

    failed: bool = False
    patch_failed: set[str] = dataclasses.field(default_factory=set)
    patch_stall_ticks_by_patch: dict[str, int] = dataclasses.field(default_factory=dict)
    max_ticks: int = 0
    window_count: int = 0
    rounds_emitted_count: int = 0
    deadline_miss_count: int = 0
    round_drop_count: int = 0
    window_drop_count: int = 0
    stall_ticks: int = 0
    peak_buffer_units: int = 0
    barrier_violation_count: int = 0
    pauli_frame_stats: PauliFrameStats = dataclasses.field(default_factory=PauliFrameStats)
    speculation: SpeculationTotals | None = None
    non_blocking: NonBlockingSlidingTotals | None = None
    barrier_reaction_us: list[float] = dataclasses.field(default_factory=list)
    max_deadline_miss_run_windows: int = 0
    current_deadline_miss_run_windows: int = 0
    barrier_backlog_sum_ticks: int = 0
    barrier_backlog_max_ticks: int = 0
    barrier_backlog_count: int = 0
    barrier_queue_depth_max: int = 0
    final_qpu_round_ticks: int = 0


__all__ = [
    "AbsorbingPatchState",
    "HeldDoubleWindow",
    "NonBlockingSlidingPatchState",
    "NonBlockingSlidingTotals",
    "PatchRunState",
    "ShotMetrics",
    "SpeculationTotals",
    "SpeculativePatchState",
    "StalledRound",
]
