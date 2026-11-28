"""Slotted per-shot runtime state containers for `ShotRunner` and Strategy executors."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.interfaces import BufferUnit
from decsim.observe.metrics import LatencyBreakdown
from decsim.pauli_frame.frame import PauliFrameStats
from decsim.pool import TierExecutionRecord
from decsim.windows.schemes import SpeculativeVerifier, WindowSpec
from decsim.workloads.workloads import PatchStream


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


# ---------------------------------------------------------------------------
# Slotted Per-Shot & Per-Patch State Objects (Zero `dict[str, Any]` Bags)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class StalledRound:
    """One round temporarily queued on `on_full='stall'` backpressure."""

    patch_id: str
    round_idx: int
    unit_key: tuple[Any, ...]
    unit: BufferUnit
    t_actual: int
    t_ctrl: int
    t_link: int
    pkt: Any
    orig_r_dets: np.ndarray
    r_indices: tuple[int, ...]


@dataclasses.dataclass(slots=True)
class HeldDoubleWindow:
    """One escalated absorbing DoubleWindow awaiting strong-region rounds & restart seam."""

    owner_wid: int
    spec: WindowSpec
    strong_start: int
    strong_end: int
    restart_wid: int | None
    t_esc: int
    l1_rec: TierExecutionRecord
    deadline: int | None
    dep_wait_ticks: int
    r_keys: list[Any]
    last_r: int
    was_probed: bool
    retention_holder_tier: str = ""
    launched: bool = False
    merged_l1_queue_ticks: int = 0
    merged_l1_decode_ticks: int = 0


@dataclasses.dataclass(slots=True)
class AbsorbingPatchState:
    """Extra per-patch state allocated only when absorbing `DoubleWindow` is active."""

    absorbed_windows: set[int] = dataclasses.field(default_factory=set)
    weak_committed: set[int] = dataclasses.field(default_factory=set)
    restart_own_past_seam: set[int] = dataclasses.field(default_factory=set)
    held_double_windows: list[HeldDoubleWindow] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class SpeculativePatchState:
    """Extra per-patch state allocated only when `SpeculativeWindow` is active."""

    verifier: SpeculativeVerifier
    spec_gen: dict[int, int] = dataclasses.field(default_factory=dict)
    window_pin_holder: dict[int, str] = dataclasses.field(default_factory=dict)
    spec_applied_seam: dict[
        int, tuple[WindowErrorModel, np.ndarray | dict[str, frozenset[int]]]
    ] = dataclasses.field(default_factory=dict)
    spec_window_metrics: dict[int, tuple[LatencyBreakdown, float, bool]] = dataclasses.field(
        default_factory=dict
    )
    rollback_ticks: int = 0
    cooldown_until: int = 0


@dataclasses.dataclass(slots=True)
class NonBlockingSlidingPatchState:
    """Extra per-patch state allocated only when `NonBlockingSlidingWindow` is active."""

    k_final: int = 0
    k_spec: int = 0
    l1_done_windows: set[int] = dataclasses.field(default_factory=set)
    l1_speculatable_windows: set[int] = dataclasses.field(default_factory=set)
    l1_used_seam_in: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    spec_provisional: set[int] = dataclasses.field(default_factory=set)
    spec_seam_out: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    final_seam_out: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    spec_flips: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    spec_escalated: dict[int, bool] = dataclasses.field(default_factory=dict)
    spec_was_probed: dict[int, bool] = dataclasses.field(default_factory=dict)
    spec_dropped: dict[int, bool] = dataclasses.field(default_factory=dict)
    spec_l1_rec: dict[int, TierExecutionRecord] = dataclasses.field(default_factory=dict)
    spec_timing: dict[int, tuple[int, int, list[Any], int | None]] = dataclasses.field(
        default_factory=dict
    )
    spec_replay_queue_ticks: dict[int, int] = dataclasses.field(default_factory=dict)
    spec_replay_decode_ticks: dict[int, int] = dataclasses.field(default_factory=dict)
    offloaded_holder_tier: dict[int, str] = dataclasses.field(default_factory=dict)
    l2_inflight_jid: dict[int, int] = dataclasses.field(default_factory=dict)
    l2_on_link: set[int] = dataclasses.field(default_factory=set)
    l2_spec_gen: dict[int, int] = dataclasses.field(default_factory=dict)
    l2_speculative: set[int] = dataclasses.field(default_factory=set)
    l2_spec_seam_in: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    pending_l2_results: dict[int, tuple[TierExecutionRecord, WindowErrorModel, int]] = (
        dataclasses.field(default_factory=dict)
    )
    repair_inflight: bool = False
    active_ripple_depth: int = 0
    # Per-patch telemetry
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
    raw_dets: np.ndarray
    residual_dets: np.ndarray
    round_ts: list[int]
    plans: list[WindowSpec]
    plans_by_id: dict[int, WindowSpec]
    actual_round_ts: dict[int, int] = dataclasses.field(default_factory=dict)
    next_round_idx: int = 0
    qpu_round_gen: int = 0
    landed_rounds: set[int] = dataclasses.field(default_factory=set)
    max_contiguous_landed: int = -1
    pending_by_end: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    pending_by_dep: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    ready_candidates: list[int] = dataclasses.field(default_factory=list)
    ready_candidates_set: set[int] = dataclasses.field(default_factory=set)
    indexed_plan_count: int = 0
    notified_committed: set[int] = dataclasses.field(default_factory=set)
    milestone_rounds: tuple[int, ...] = ()
    next_milestone_idx: int = 0
    round_ready_at: dict[int, int] = dataclasses.field(default_factory=dict)
    round_readout_lat: dict[int, int] = dataclasses.field(default_factory=dict)
    round_uplink_lat: dict[int, int] = dataclasses.field(default_factory=dict)
    round_buf_lat: dict[int, int] = dataclasses.field(default_factory=dict)
    round_erasures: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    round_keys: dict[int, Any] = dataclasses.field(default_factory=dict)
    launched_windows: set[int] = dataclasses.field(default_factory=set)
    committed_windows: set[int] = dataclasses.field(default_factory=set)
    frame_ready: dict[int, int] = dataclasses.field(default_factory=dict)
    window_landed_at: dict[int, int] = dataclasses.field(default_factory=dict)
    held_escalations: list[tuple[int, int, int, Callable[[int], None], int]] = dataclasses.field(
        default_factory=list
    )
    last_barrier_resolved_at: int = 0
    obs_burst_mask: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.uint8)
    )
    obs_stall_mask: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.uint8)
    )
    buffer_stall_count: int = 0
    buffer_stall_started_at: int = 0
    barrier_landed_at: dict[int, int] = dataclasses.field(default_factory=dict)
    barrier_synced: set[int] = dataclasses.field(default_factory=set)
    absorbing: AbsorbingPatchState | None = None
    speculative: SpeculativePatchState | None = None
    non_blocking: NonBlockingSlidingPatchState | None = None


@dataclasses.dataclass(slots=True)
class SpeculationTotals:
    """Aggregated speculative verification & rollback counters for one shot."""

    total_verified: int = 0
    total_mismatches: int = 0
    total_restarts: int = 0
    total_squashed_windows: int = 0
    max_temporal_blast_radius: int = 0
    max_spatial_blast_radius: int = 0
    ui_window_count: int = 0
    rollback_ticks: int = 0

    def merge_from(self, other: SpeculationTotals | SpeculativeVerifier, rb_ticks: int = 0) -> None:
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
            other.rollback_ticks if isinstance(other, SpeculationTotals) else rb_ticks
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
    patch_stall_ticks: dict[str, int] = dataclasses.field(default_factory=dict)
    max_tick: int = 0
    windows: int = 0
    rounds_emitted: int = 0
    dl_misses: int = 0
    round_drops: int = 0
    window_drops: int = 0
    stall_ticks: int = 0
    peak_buf: int = 0
    barrier_violations: int = 0
    pauli_frame_stats: PauliFrameStats = dataclasses.field(default_factory=PauliFrameStats)
    speculation: SpeculationTotals | None = None
    non_blocking: NonBlockingSlidingTotals | None = None
    barrier_reaction_us: list[float] = dataclasses.field(default_factory=list)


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
