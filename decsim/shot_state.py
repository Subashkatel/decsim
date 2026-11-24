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
    launched: bool = False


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
    spec_applied_seam: dict[int, tuple[WindowErrorModel, np.ndarray]] = dataclasses.field(
        default_factory=dict
    )
    spec_window_metrics: dict[int, tuple[LatencyBreakdown, float, bool]] = dataclasses.field(
        default_factory=dict
    )
    rollback_ticks: int = 0
    cooldown_until: int = 0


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
    held_escalations: list[tuple[int, int, int, Callable[[int], None]]] = dataclasses.field(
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
