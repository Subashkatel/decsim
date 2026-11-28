"""Escalation scope builders: RedoWindow, DoubleWindow, and ClusterHaloScope.

- RedoWindow: re-decodes the exact same window `[start, end)` at the next tier.
- DoubleWindow (Toshio et al. 2510.25222): widens the window symmetrically with
  a past and future buffer of `r_buf` rounds, giving total span
  `r_strong = r_com + 2 * r_buf` around the commit region `[commit_start, commit_end)`.
- ClusterHaloScope: extracts the bounding box of active clusters/defects,
  expands by `(halo_spatial, halo_temporal)`, and stitches downstream flips back
  into the local prediction via XOR.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


@functools.lru_cache(maxsize=128)
def _scope_accepted_kwargs(func: Any) -> tuple[frozenset[str], bool]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return frozenset(), False
    names: set[str] = set()
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(param.name)
    return frozenset(names), has_var_kw


def invoke_build_slice(
    scope: Any,
    *,
    start_round: int,
    end_round: int,
    commit_start: int,
    commit_end: int,
    total_rounds: int,
    job: Any = None,
    result: Any = None,
) -> EscalationSlice:
    """Invoke `scope.build_slice`, forwarding `job`/`result` only if accepted."""
    fn = scope.build_slice
    key_fn = getattr(fn, "__func__", fn)
    accepted, has_var_kw = _scope_accepted_kwargs(key_fn)
    kwargs: dict[str, Any] = {
        "start_round": start_round,
        "end_round": end_round,
        "commit_start": commit_start,
        "commit_end": commit_end,
        "total_rounds": total_rounds,
    }
    if has_var_kw or "job" in accepted:
        kwargs["job"] = job
    if has_var_kw or "result" in accepted:
        kwargs["result"] = result
    return fn(**kwargs)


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
    """Toshio et al. (2510.25222 Sec. III-C, Fig. 12) double window.

    Supports two modes:
    - `absorbing=False` (default, backward-compatible synchronous symmetric buffer):
      Given commit `[commit_start, commit_end)` and buffer `r_buf`, spans
      `[commit_start - r_buf, commit_end + r_buf)` (`r_strong = r_com + 2 * r_buf`).
    - `absorbing=True` (Toshio Fig. 12 asynchronous forward absorbing double window):
      Starts at `commit_start` and extends forward `r_strong = r_com + 2 * r_buf`
      to `strong_end = min(total_rounds, commit_start + r_com + 2 * r_buf)`.
      Absorbs subsequent weak windows inside `[commit_start, strong_end)` so the
      weak chain skips ahead immediately to a re-sliced restart window at
      `strong_end` (re-reading `restart_reread_buffer_regions * r_buf` rounds of
      past context). Once the restart window commits its weak boundary, both faces
      of the strong double window are pinned and the strong decode runs without
      blocking the weak chain.
    """

    def __init__(
        self,
        *,
        buffer_rounds: int,
        absorbing: bool = False,
        restart_reread_buffer_regions: int = 1,
        merge_consecutive_holes: bool = False,
    ) -> None:
        if buffer_rounds < 0:
            raise ValueError(f"buffer_rounds must be >= 0, got {buffer_rounds!r}")
        if restart_reread_buffer_regions < 0:
            raise ValueError(
                f"restart_reread_buffer_regions must be >= 0, got {restart_reread_buffer_regions!r}"
            )
        self.buffer_rounds = buffer_rounds
        self.absorbing = bool(absorbing)
        self.restart_reread_buffer_regions = int(restart_reread_buffer_regions)
        self.merge_consecutive_holes = bool(merge_consecutive_holes)

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
    ) -> EscalationSlice:
        """Return the strong escalation slice for `[commit_start, commit_end)`."""
        del start_round, end_round
        if self.absorbing:
            r_com = max(1, commit_end - commit_start)
            s = commit_start
            e = min(total_rounds, commit_start + r_com + 2 * self.buffer_rounds)
            return EscalationSlice(
                start_round=s,
                end_round=e,
                commit_start=s,
                commit_end=e,
                scope_name="absorbing_double_window",
            )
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
    """Cluster bounding-box + halo extraction and XOR subregion stitching.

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
        """Stitch a subregion delta into local logical flips via XOR."""
        if len(local_flips) != len(subregion_delta):
            raise ValueError(f"flip length mismatch: {len(local_flips)} vs {len(subregion_delta)}")
        return tuple(
            (int(a) ^ int(b)) & 1 for a, b in zip(local_flips, subregion_delta, strict=True)
        )

    @staticmethod
    def select_cluster_complete_halo(
        cluster_bboxes: Mapping[int, tuple[float, float, float, float, float, float]],
        seed_cluster_ids: Iterable[int],
        *,
        halo_spatial: float,
        halo_temporal: float,
        transitive: bool = False,
    ) -> set[int]:
        """Select all complete clusters whose 3D bbox intersects dilated seed bboxes.

        Operates in unified 3D coordinate space `(x_min, x_max, y_min, y_max, t_min, t_max)`
        so clusters from both bases are included without ever bisecting any cluster.
        When `transitive=True`, iteratively expands the halo until fixed point.
        """
        if halo_spatial < 0.0 or halo_temporal < 0.0:
            raise ValueError("halo_spatial and halo_temporal must be >= 0")
        selected: set[int] = {int(cid) for cid in seed_cluster_ids if int(cid) in cluster_bboxes}
        if not selected:
            return set()

        def _overlaps(
            box_a: tuple[float, float, float, float, float, float],
            box_b: tuple[float, float, float, float, float, float],
        ) -> bool:
            ax0, ax1, ay0, ay1, at0, at1 = box_a
            bx0, bx1, by0, by1, bt0, bt1 = box_b
            return (
                bx1 >= ax0 - halo_spatial
                and bx0 <= ax1 + halo_spatial
                and by1 >= ay0 - halo_spatial
                and by0 <= ay1 + halo_spatial
                and bt1 >= at0 - halo_temporal
                and bt0 <= at1 + halo_temporal
            )

        frontier = set(selected)
        while frontier:
            newly_added: set[int] = set()
            frontier_boxes = [cluster_bboxes[cid] for cid in frontier]
            for cid, cbox in cluster_bboxes.items():
                if cid in selected:
                    continue
                if any(_overlaps(fbox, cbox) for fbox in frontier_boxes):
                    newly_added.add(cid)
            selected.update(newly_added)
            if not transitive:
                break
            frontier = newly_added
        return selected
