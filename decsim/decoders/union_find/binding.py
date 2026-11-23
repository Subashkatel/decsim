"""ctypes bindings to union_find.c and cluster_gap.c (plain & ASan/UBSan).

Calls:
- union_find_decode (Delfosse & Nickerson 1709.06218; Helios 2301.08419)
- union_find_cluster_gap (Meister et al. 2405.07433; Mishima 2605.14637)
- union_find_extra_growth (Kishi et al. 2602.03336 Algorithm 1 & Theorems 1-2)
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
import pathlib
from typing import Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.interfaces import (
    ClusterGrowthEvidence,
    EdgeWeightOverlay,
    GrowthStep,
)

_I32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_I64 = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
_U8 = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
_LIB_DIR = pathlib.Path(__file__).resolve().parent


@functools.lru_cache(maxsize=4)
def _load_library(path_str: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path_str)
    lib.union_find_decode.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        _I32,
        _I32,
        _I64,
        _U8,
        _U8,
        _U8,
        _I64,
        _I64,
        _I32,
        _I32,
        _I32,
        _I32,
        _I32,
        _I32,
        _I64,
        _U8,
        _I32,
        _I32,
    ]
    lib.union_find_decode.restype = ctypes.c_int32

    lib.union_find_cluster_gap.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        _I32,
        _I32,
        _I64,
        _U8,
        _U8,
        _I64,
        _I64,
        ctypes.c_double,
        _I64,
        ctypes.c_void_p,
    ]
    lib.union_find_cluster_gap.restype = ctypes.c_int32

    lib.union_find_extra_growth.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        _I32,
        _I32,
        _I64,
        _U8,
        _U8,
        ctypes.c_int64,
        _U8,
        _I64,
        _I64,
        _I32,
        _I32,
        _I64,
        _U8,
        _I32,
        _I64,
    ]
    lib.union_find_extra_growth.restype = ctypes.c_int32
    return lib


_CEXT: Any
try:
    from decsim.decoders.union_find import _uf_cext as _uf_cext_mod  # type: ignore[attr-defined]

    _CEXT = _uf_cext_mod
except ImportError:  # pragma: no cover - fallback when extension is not built in-place
    _CEXT = None


def _use_cext() -> bool:
    """Use CPython C-API extension unless `DECSIM_UNION_FIND_LIBRARY` override is active."""
    return _CEXT is not None and not os.environ.get("DECSIM_UNION_FIND_LIBRARY")


def _library() -> ctypes.CDLL:
    override = os.environ.get("DECSIM_UNION_FIND_LIBRARY")
    path_str = override if override else str(_LIB_DIR / "union_find.so")
    try:
        return _load_library(path_str)
    except OSError as exc:
        if not pathlib.Path(path_str).exists():
            raise FileNotFoundError(
                f"Compiled Union-Find library not found at {path_str}. "
                "Run `python setup.py build_ext --inplace` or `tools/build_union_find.sh`."
            ) from exc
        raise


def decode_union_find_checked(
    model: WindowErrorModel,
    syndrome: np.ndarray,
    *,
    weight_step: float = 0.5,
    overlay: EdgeWeightOverlay | None = None,
    uniform_weights: bool = False,
    check_residual: bool = False,
) -> tuple[np.ndarray, ClusterGrowthEvidence, bool | None]:
    """Run C weighted/unweighted Union-Find & optional O(V+E) C residual check."""
    n_det = int(model.detector_count)
    n_edge = int(model.fault_count)
    syn = np.ascontiguousarray(syndrome, dtype=np.uint8)
    if syn.shape != (n_det,):
        raise ValueError(f"syndrome shape {syn.shape} != ({n_det},)")

    ep_a = np.ascontiguousarray(model.endpoint_a, dtype=np.int32)
    ep_b = np.ascontiguousarray(model.endpoint_b, dtype=np.int32)
    if ep_a.shape != (n_edge,) or ep_b.shape != (n_edge,):
        raise ValueError(f"endpoint_a/endpoint_b shapes {ep_a.shape}/{ep_b.shape} != ({n_edge},)")
    if uniform_weights:
        lengths = np.full(n_edge, 2, dtype=np.int64)
        if overlay is not None and overlay.zero_weight_edges:
            for idx in overlay.zero_weight_edges:
                if 0 <= idx < n_edge:
                    lengths[idx] = 0
    else:
        lengths = np.ascontiguousarray(
            model.length_half_ticks(weight_step=weight_step, overlay=overlay),
            dtype=np.int64,
        )
    logical_parity = np.ascontiguousarray(model.owned_observable_row(0), dtype=np.uint8)

    if n_edge == 0:
        empty_u8 = np.zeros(0, dtype=np.uint8)
        empty_i64 = np.zeros(0, dtype=np.int64)
        ev = ClusterGrowthEvidence(
            detector_count=n_det,
            edge_count=0,
            endpoint_a=ep_a,
            endpoint_b=ep_b,
            length_half_ticks=lengths,
            logical_parity=logical_parity,
            residual_syndrome=syn,
            interval_is_closed=empty_u8,
            interval_lower_tick=empty_i64,
            interval_upper_tick=empty_i64,
            steps=(),
            forest_depth=0,
            weight_step=weight_step,
            buffer_boundary_edges=model.buffer_boundary_edges,
        )
        c_conv = (not bool((syn & 1).any())) if check_residual else None
        return empty_u8, ev, c_conv

    selected = np.zeros(n_edge, dtype=np.uint8)
    is_closed = np.zeros(n_edge, dtype=np.uint8)
    lo_tick = np.zeros(n_edge, dtype=np.int64)
    hi_tick = np.zeros(n_edge, dtype=np.int64)

    if _use_cext():
        assert _CEXT is not None
        steps, f_depth, c_conv = _CEXT.decode(
            n_det,
            n_edge,
            ep_a,
            ep_b,
            lengths,
            syn,
            selected,
            is_closed,
            lo_tick,
            hi_tick,
            GrowthStep,
            bool(check_residual),
        )
    else:
        if int(ep_a.min()) < 0 or int(ep_a.max()) >= n_det:
            raise ValueError(
                f"endpoint_a out of range [0, {n_det}): "
                f"min={int(ep_a.min())}, max={int(ep_a.max())}"
            )
        if int(ep_b.min()) < -1 or int(ep_b.max()) >= n_det:
            raise ValueError(
                f"endpoint_b out of range [-1, {n_det}): "
                f"min={int(ep_b.min())}, max={int(ep_b.max())}"
            )
        contact_edges = np.zeros(n_edge, dtype=np.int32)
        contact_count = np.zeros(1, dtype=np.int32)
        forest_edges = np.zeros(n_edge, dtype=np.int32)
        forest_count = np.zeros(1, dtype=np.int32)
        step_edges = np.zeros(n_edge, dtype=np.int32)
        step_hops = np.zeros(n_edge, dtype=np.int32)
        step_ticks = np.zeros(n_edge, dtype=np.int64)
        step_fusions = np.zeros(n_edge, dtype=np.uint8)
        step_count = np.zeros(1, dtype=np.int32)
        forest_depth_arr = np.zeros(1, dtype=np.int32)

        status = _library().union_find_decode(
            n_det,
            n_edge,
            ep_a,
            ep_b,
            lengths,
            syn,
            selected,
            is_closed,
            lo_tick,
            hi_tick,
            contact_edges,
            contact_count,
            forest_edges,
            forest_count,
            step_edges,
            step_hops,
            step_ticks,
            step_fusions,
            step_count,
            forest_depth_arr,
        )
        if status != 0:
            raise RuntimeError(f"union_find_decode failed with C status {status}")

        sc = int(step_count[0])
        steps = tuple(
            GrowthStep(
                edge_count=int(step_edges[i]),
                hop_count=int(step_hops[i]),
                growth_ticks=int(step_ticks[i]),
                fusion_kind=int(step_fusions[i]),
            )
            for i in range(sc)
        )
        f_depth = int(forest_depth_arr[0])
        c_conv = None

    evidence = ClusterGrowthEvidence(
        detector_count=n_det,
        edge_count=n_edge,
        endpoint_a=ep_a,
        endpoint_b=ep_b,
        length_half_ticks=lengths,
        logical_parity=logical_parity,
        residual_syndrome=syn,
        interval_is_closed=is_closed,
        interval_lower_tick=lo_tick,
        interval_upper_tick=hi_tick,
        steps=steps,
        forest_depth=f_depth,
        weight_step=weight_step,
        buffer_boundary_edges=model.buffer_boundary_edges,
    )
    return selected, evidence, c_conv


def decode_union_find(
    model: WindowErrorModel,
    syndrome: np.ndarray,
    *,
    weight_step: float = 0.5,
    overlay: EdgeWeightOverlay | None = None,
    uniform_weights: bool = False,
) -> tuple[np.ndarray, ClusterGrowthEvidence]:
    """Run C weighted (or unweighted Helios) Union-Find & return ClusterGrowthEvidence."""
    selected, evidence, _ = decode_union_find_checked(
        model,
        syndrome,
        weight_step=weight_step,
        overlay=overlay,
        uniform_weights=uniform_weights,
        check_residual=False,
    )
    return selected, evidence


def cluster_gap_c(
    evidence: ClusterGrowthEvidence,
    *,
    closes_buffer_boundary: bool = False,
) -> float:
    """Compute the Meister cluster gap (in nats) via cluster_gap.c.

    When `closes_buffer_boundary=True` (Mishima et al. 2605.14637 Sec. III-B2),
    buffer-boundary edges crossing into the unowned buffer region are excluded
    from the quotient walk so the walk cannot shortcut through the future/past
    time boundary.
    """
    if evidence.edge_count == 0:
        return math.inf

    if _use_cext():
        assert _CEXT is not None
        bb = (
            np.ascontiguousarray(evidence.buffer_boundary_edges, dtype=np.uint8)
            if (closes_buffer_boundary and evidence.buffer_boundary_edges is not None)
            else None
        )
        raw = int(
            _CEXT.cluster_gap(
                evidence.detector_count,
                evidence.edge_count,
                evidence.endpoint_a,
                evidence.endpoint_b,
                evidence.length_half_ticks,
                evidence.logical_parity,
                evidence.interval_is_closed,
                evidence.interval_lower_tick,
                evidence.interval_upper_tick,
                bb,
            )
        )
        if raw < 0:
            return math.inf
        return raw * 0.5 * evidence.weight_step

    if not evidence.logical_parity.any():
        return math.inf

    if (
        closes_buffer_boundary
        and evidence.buffer_boundary_edges is not None
        and evidence.buffer_boundary_edges.any()
    ):
        keep = evidence.buffer_boundary_edges == 0
        ep_a = np.ascontiguousarray(evidence.endpoint_a[keep], dtype=np.int32)
        ep_b = np.ascontiguousarray(evidence.endpoint_b[keep], dtype=np.int32)
        lengths = np.ascontiguousarray(evidence.length_half_ticks[keep], dtype=np.int64)
        parity = np.ascontiguousarray(evidence.logical_parity[keep], dtype=np.uint8)
        closed = np.ascontiguousarray(evidence.interval_is_closed[keep], dtype=np.uint8)
        lo = np.ascontiguousarray(evidence.interval_lower_tick[keep], dtype=np.int64)
        hi = np.ascontiguousarray(evidence.interval_upper_tick[keep], dtype=np.int64)
    else:
        ep_a = evidence.endpoint_a
        ep_b = evidence.endpoint_b
        lengths = evidence.length_half_ticks
        parity = evidence.logical_parity
        closed = evidence.interval_is_closed
        lo = evidence.interval_lower_tick
        hi = evidence.interval_upper_tick

    n_edge = int(ep_a.size)
    if n_edge == 0 or not parity.any():
        return math.inf

    gap_out = np.zeros(1, dtype=np.int64)
    status = _library().union_find_cluster_gap(
        evidence.detector_count,
        n_edge,
        ep_a,
        ep_b,
        lengths,
        parity,
        closed,
        lo,
        hi,
        -1.0,
        gap_out,
        None,
    )
    if status != 0:
        raise RuntimeError(f"union_find_cluster_gap failed with C status {status}")
    raw = int(gap_out[0])
    if raw < 0:
        return math.inf
    return raw * 0.5 * evidence.weight_step


def extra_cluster_growth_c(
    evidence: ClusterGrowthEvidence,
    growth_limit_ticks: int,
) -> tuple[float, tuple[GrowthStep, ...]]:
    """Run Kishi et al. (2602.03336) extra-cluster growth via union_find.c.

    Returns `(gap_nats, extra_steps)` where `gap_nats` is `math.inf` if the
    growth limit is reached before the boundaries join (confident case), or
    `joined_ticks * weight_step` otherwise (satisfying Kishi Theorems 1 & 2).
    """
    if evidence.edge_count == 0:
        return math.inf, ()

    if _use_cext():
        assert _CEXT is not None
        raw, steps = _CEXT.extra_growth(
            evidence.detector_count,
            evidence.edge_count,
            evidence.endpoint_a,
            evidence.endpoint_b,
            evidence.length_half_ticks,
            evidence.logical_parity,
            evidence.residual_syndrome,
            int(growth_limit_ticks),
            evidence.interval_is_closed,
            evidence.interval_lower_tick,
            evidence.interval_upper_tick,
            GrowthStep,
        )
        if int(raw) < 0:
            return math.inf, steps
        return int(raw) * evidence.weight_step, steps

    if not evidence.logical_parity.any():
        return math.inf, ()
    n_edge = evidence.edge_count
    closed = evidence.interval_is_closed.copy()
    lo = evidence.interval_lower_tick.copy()
    hi = evidence.interval_upper_tick.copy()
    cap = n_edge + 1
    step_edges = np.zeros(cap, dtype=np.int32)
    step_hops = np.zeros(cap, dtype=np.int32)
    step_ticks = np.zeros(cap, dtype=np.int64)
    step_fusions = np.zeros(cap, dtype=np.uint8)
    step_count = np.zeros(1, dtype=np.int32)
    joined_at = np.zeros(1, dtype=np.int64)

    status = _library().union_find_extra_growth(
        evidence.detector_count,
        n_edge,
        evidence.endpoint_a,
        evidence.endpoint_b,
        evidence.length_half_ticks,
        evidence.logical_parity,
        evidence.residual_syndrome,
        int(growth_limit_ticks),
        closed,
        lo,
        hi,
        step_edges,
        step_hops,
        step_ticks,
        step_fusions,
        step_count,
        joined_at,
    )
    if status != 0:
        raise RuntimeError(f"union_find_extra_growth failed with C status {status}")
    sc = int(step_count[0])
    steps = tuple(
        GrowthStep(
            edge_count=int(step_edges[i]),
            hop_count=int(step_hops[i]),
            growth_ticks=int(step_ticks[i]),
            fusion_kind=int(step_fusions[i]),
        )
        for i in range(sc)
    )
    raw = int(joined_at[0])
    if raw < 0:
        return math.inf, steps
    return raw * evidence.weight_step, steps
