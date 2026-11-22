"""Escalation scope builders: RedoWindow, DoubleWindow, and Pinpoint ClusterHaloScope.

- RedoWindow: re-decodes the exact same window `[start, end)` at the next tier.
- DoubleWindow (Toshio et al. 2505.23892): widens the window symmetrically with
  a past and future buffer of `r_buf` rounds, giving total span
  `r_strong = r_com + 2 * r_buf` around the commit region `[commit_start, commit_end)`.
- ClusterHaloScope (Pinpoint 2603.11125): extracts the bounding box of active
  clusters/defects, expands by `(halo_spatial, halo_temporal)`, and stitches
  downstream flips back into the local prediction via XOR.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np


@dataclasses.dataclass(frozen=True)
class EscalationSlice:
    """Round range (and optional detector mask) requested for a downstream tier."""

    start_round: int
    end_round: int
    commit_start: int
    commit_end: int
    detector_indices: tuple[int, ...] | None = None
    scope_name: str = "redo"

    @property
    def num_rounds(self) -> int:
        """Total number of rounds included in this escalated slice."""
        return max(0, self.end_round - self.start_round)


class RedoWindow:
    """Re-decode the identical `[start_round, end_round)` window at the next tier."""

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
    ) -> EscalationSlice:
        """Return the unchanged window bounds clamped to `[0, total_rounds]`."""
        s = max(0, start_round)
        e = min(total_rounds, end_round)
        return EscalationSlice(
            start_round=s,
            end_round=e,
            commit_start=max(s, commit_start),
            commit_end=min(e, commit_end),
            scope_name="redo_window",
        )


class DoubleWindow:
    """Toshio et al. (2505.23892) double-buffered escalation window.

    Given a commit region `[commit_start, commit_end)` of length `r_com` and
    buffer depth `r_buf`, spans `[commit_start - r_buf, commit_end + r_buf)`
    so `r_strong = r_com + 2 * r_buf` (clamped at `[0, total_rounds]`).
    """

    def __init__(self, *, buffer_rounds: int) -> None:
        if buffer_rounds < 0:
            raise ValueError(f"buffer_rounds must be >= 0, got {buffer_rounds!r}")
        self.buffer_rounds = buffer_rounds

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
    ) -> EscalationSlice:
        """Return `[commit_start - r_buf, commit_end + r_buf)` clamped to shot bounds."""
        del start_round, end_round
        s = max(0, commit_start - self.buffer_rounds)
        e = min(total_rounds, commit_end + self.buffer_rounds)
        return EscalationSlice(
            start_round=s,
            end_round=e,
            commit_start=max(s, commit_start),
            commit_end=min(e, commit_end),
            scope_name="double_window",
        )


class ClusterHaloScope:
    """Pinpoint (2603.11125) cluster bounding-box + halo extraction and stitching.

    Locates lit detection events (using 3D detector coordinates `(x, y, t)`),
    computes their bounding box, dilates spatially by `halo_spatial` and
    temporally by `halo_temporal`, and selects only detectors inside the halo
    for low-bandwidth escalation.
    """

    def __init__(
        self,
        *,
        halo_spatial: float = 2.0,
        halo_temporal: int = 1,
    ) -> None:
        if halo_spatial < 0 or halo_temporal < 0:
            raise ValueError("halo_spatial and halo_temporal must be >= 0")
        self.halo_spatial = halo_spatial
        self.halo_temporal = halo_temporal

    def select_detectors(
        self,
        syndrome: np.ndarray,
        detector_coords: np.ndarray,
    ) -> tuple[int, ...]:
        """Return indices of detectors within the dilated cluster bounding box."""
        lit = np.flatnonzero(syndrome)
        if lit.size == 0 or detector_coords.size == 0:
            return ()
        lit_coords = detector_coords[lit]
        mins = lit_coords.min(axis=0)
        maxs = lit_coords.max(axis=0)
        pad = np.full(detector_coords.shape[1], self.halo_spatial, dtype=np.float64)
        if detector_coords.shape[1] >= 3:
            pad[-1] = float(self.halo_temporal)
        lo = mins - pad
        hi = maxs + pad
        inside = np.all((detector_coords >= lo) & (detector_coords <= hi), axis=1)
        return tuple(int(i) for i in np.flatnonzero(inside))

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
        syndrome: np.ndarray | None = None,
        detector_coords: np.ndarray | None = None,
    ) -> EscalationSlice:
        """Build an EscalationSlice containing only the halo detector subset."""
        s = max(0, start_round - self.halo_temporal)
        e = min(total_rounds, end_round + self.halo_temporal)
        dets: tuple[int, ...] | None = None
        if syndrome is not None and detector_coords is not None:
            dets = self.select_detectors(syndrome, detector_coords)
        return EscalationSlice(
            start_round=s,
            end_round=e,
            commit_start=max(s, commit_start),
            commit_end=min(e, commit_end),
            detector_indices=dets,
            scope_name="cluster_halo",
        )

    @staticmethod
    def stitch_flips(
        local_flips: Sequence[int],
        subregion_delta: Sequence[int],
    ) -> tuple[int, ...]:
        """Stitch a Pinpoint subregion delta into local logical flips via XOR."""
        if len(local_flips) != len(subregion_delta):
            raise ValueError(f"flip length mismatch: {len(local_flips)} vs {len(subregion_delta)}")
        return tuple(
            (int(a) ^ int(b)) & 1 for a, b in zip(local_flips, subregion_delta, strict=True)
        )
