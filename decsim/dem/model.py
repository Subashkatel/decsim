"""Detector error model catalog, window slicing, ownership, and weight overlays.

Extracts graphlike and hypergraph fault catalogs from any Stim circuit or DEM,
slices overlapping sliding or parallel windows (Bombin 2303.04846; Skoric
2209.08552), tracks owned vs. buffer faults (so Lee/Gidney complementary-gap
forced-class solves mask unowned buffer faults), marks buffer-boundary edges
for Mishima window-aware STCG (2605.14637), and supports zero-rebuild per-shot
EdgeWeightOverlay mutation for neutral-atom erasure / trapped-ion leakage
decoding (2506.09936; 2511.05465).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
from collections.abc import Callable

import numpy as np
import scipy.sparse
import stim

from decsim.interfaces import EdgeWeightOverlay


@functools.lru_cache(maxsize=64)
def _cached_fault_catalog(
    circuit_digest: str,
    circuit_str: str,
    decompose_errors: bool,
    fold_final_layer: bool,
    round_count: int | None,
) -> FaultCatalog:
    del circuit_digest
    return FaultCatalog(
        stim.Circuit(circuit_str),
        decompose_errors=decompose_errors,
        fold_final_layer=fold_final_layer,
        round_count=round_count,
    )


def _rebuild_fault_catalog(
    circuit_str: str,
    decompose_errors: bool,
    fold_final_layer: bool,
    round_count: int | None,
) -> FaultCatalog:
    digest = hashlib.blake2b(circuit_str.encode("utf-8"), digest_size=16).hexdigest()
    return _cached_fault_catalog(
        digest, circuit_str, decompose_errors, fold_final_layer, round_count
    )


@dataclasses.dataclass(frozen=True)
class FaultMechanism:
    """One decomposed error mechanism in a circuit or window."""

    probability: float
    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    round_min: int
    round_max: int

    @property
    def log_odds_weight(self) -> float:
        """Natural-log odds weight ln((1 - p) / p), clamped for numerical safety."""
        p = min(max(self.probability, 1e-12), 1.0 - 1e-12)
        return math.log((1.0 - p) / p)


@dataclasses.dataclass(frozen=True)
class WindowErrorModel:
    """One window's check/observable matrices, ownership masks, and C graph arrays."""

    detector_count: int
    observable_count: int
    fault_count: int
    round_start: int
    round_end: int
    commit_start: int
    commit_end: int
    global_detector_ids: np.ndarray  # int32 [detector_count]
    check_matrix: scipy.sparse.csc_matrix  # uint8 [detector_count, fault_count]
    observable_matrix: np.ndarray  # uint8 [observable_count, fault_count]
    owned_observable_matrix: np.ndarray  # uint8 [observable_count, fault_count]
    fault_is_owned: np.ndarray  # bool [fault_count]
    buffer_boundary_edges: np.ndarray  # uint8 [fault_count]
    priors: np.ndarray  # float64 [fault_count]
    weights: np.ndarray  # float64 [fault_count]
    endpoint_a: np.ndarray  # int32 [fault_count]
    endpoint_b: np.ndarray  # int32 [fault_count], -1 = boundary
    is_graphlike: bool
    owned_seam_detectors: tuple[tuple[int, ...], ...] = ()
    correlated_errors: tuple[tuple[float, tuple[int, ...]], ...] = ()
    past_seam_fault_mask: np.ndarray | None = None
    pin_past_face: bool = False
    pin_future_face: bool = False
    _half_ticks_cache: dict[float, np.ndarray] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )
    _digest_cache: list[str] = dataclasses.field(default_factory=list, repr=False, compare=False)
    _corr_builder: Callable[[], tuple[tuple[float, tuple[int, ...]], ...]] | None = (
        dataclasses.field(default=None, repr=False, compare=False)
    )
    _corr_cache: list[tuple[tuple[float, tuple[int, ...]], ...]] = dataclasses.field(
        default_factory=list, repr=False, compare=False
    )

    def content_digest(self) -> str:
        """Stable content hash for safe decoder caching (immune to GC `id()` reuse)."""
        if self._digest_cache:
            return self._digest_cache[0]
        h = hashlib.blake2b(digest_size=16)
        h.update(
            f"{self.detector_count}:{self.observable_count}:{self.fault_count}:"
            f"{self.round_start}:{self.round_end}:{self.commit_start}:{self.commit_end}:"
            f"{int(self.pin_past_face)}:{int(self.pin_future_face)}".encode()
        )
        h.update(np.ascontiguousarray(self.global_detector_ids, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(self.endpoint_a, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(self.endpoint_b, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(self.weights, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.owned_observable_matrix, dtype=np.uint8).tobytes())
        h.update(np.ascontiguousarray(self.fault_is_owned, dtype=np.uint8).tobytes())
        digest = h.hexdigest()
        self._digest_cache.append(digest)
        return digest

    def _get_correlated_errors(self) -> tuple[tuple[float, tuple[int, ...]], ...]:
        if self.correlated_errors:
            return self.correlated_errors
        if self._corr_cache:
            return self._corr_cache[0]
        if self._corr_builder is not None:
            built = self._corr_builder()
            self._corr_cache.append(built)
            return built
        return ()

    def to_correlated_dem(
        self,
        *,
        weights_override: np.ndarray | None = None,
    ) -> stim.DetectorErrorModel:
        """Build a Stim DEM preserving `^`-separator hyperedge correlations.

        Each graphlike column `col` carries logical target `L{col}` so
        `pymatching.Matching.from_detector_error_model(..., enable_correlations=True)`
        returns the exact selected physical column bit-vector on two-pass Fowler
        correlated decoding (Fowler arXiv:1310.0863). When `weights_override` is
        provided, overridden edges receive the corresponding channel probability
        `1 / (1 + exp(w))` (supporting erasure overlays and posterior priors).
        """
        h_csc = self.check_matrix.tocsc()
        words: list[str] = []
        for col in range(self.fault_count):
            rows = h_csc.indices[h_csc.indptr[col] : h_csc.indptr[col + 1]]
            toks = [f"D{int(r)}" for r in rows]
            toks.append(f"L{col}")
            words.append(" ".join(toks))

        overridden: dict[int, float] = {}
        if weights_override is not None:
            w_arr = np.asarray(weights_override, dtype=np.float64)
            if w_arr.shape != (self.fault_count,):
                raise ValueError(f"weights_override shape {w_arr.shape} != ({self.fault_count},)")
            if not bool(np.all(np.isfinite(w_arr))):
                bad = int(np.flatnonzero(~np.isfinite(w_arr))[0])
                raise ValueError(f"non-finite weight override at edge {bad}: {float(w_arr[bad])!r}")
            diff = np.abs(w_arr - self.weights) > 1e-12
            for c_idx in np.flatnonzero(diff):
                c = int(c_idx)
                wc = float(w_arr[c])
                wc_clamped = min(max(wc, -30.0), 30.0)
                # PyMatching correlated DEM expects 0 < p <= 0.5 (w >= 0)
                p_eff = min(max(1.0 / (1.0 + math.exp(wc_clamped)), 1e-12), 0.5)
                overridden[c] = p_eff

        corr_errs = self._get_correlated_errors()
        lines: list[str] = []
        if corr_errs:
            covered: set[int] = set()
            for prob, cols in corr_errs:
                valid_cols = [c for c in cols if 0 <= c < self.fault_count]
                if not valid_cols:
                    continue
                if len(valid_cols) == 1 and valid_cols[0] in overridden:
                    # Single-edge mechanism overridden: emit exact overridden prob below
                    continue
                p_c = min(max(float(prob), 1e-12), 0.5)
                if overridden and any(c in overridden for c in valid_cols):
                    # Scale multi-edge hyperedge downward if any component became less likely
                    ratios = [
                        overridden[c] / max(1e-12, float(self.priors[c]))
                        for c in valid_cols
                        if c in overridden and overridden[c] < float(self.priors[c])
                    ]
                    if ratios:
                        p_c = min(max(p_c * min(ratios), 1e-12), 0.5)
                targets = " ^ ".join(words[c] for c in valid_cols)
                if targets:
                    lines.append(f"error({p_c!r}) {targets}")
                    covered.update(valid_cols)
            for col in range(self.fault_count):
                if col in overridden and words[col]:
                    lines.append(f"error({overridden[col]!r}) {words[col]}")
                elif col not in covered and words[col]:
                    p_c = min(max(float(self.priors[col]), 1e-12), 0.5)
                    lines.append(f"error({p_c!r}) {words[col]}")
        else:
            for col in range(self.fault_count):
                p_raw = overridden[col] if col in overridden else float(self.priors[col])
                p_c = min(max(p_raw, 1e-12), 0.5)
                lines.append(f"error({p_c!r}) {words[col]}")

        if self.detector_count > 0:
            lines.append(f"detector D{self.detector_count - 1}")
        return stim.DetectorErrorModel("\n".join(lines))

    def apply_commit_seam(
        self, selected_edges: np.ndarray | None, residual_detectors: np.ndarray
    ) -> int:
        """XOR committed owned faults' future-seam parities into `residual_detectors`.

        Implements Bombin (2303.04846) / Skoric (2209.08552) pinned past-face
        propagation so window k+1 does not double-count faults straddling the
        commit boundary `commit_end`. Returns the number of seam flips applied.
        """
        if selected_edges is None or not self.owned_seam_detectors:
            return 0
        lit = np.flatnonzero(selected_edges)
        flips = 0
        for col in lit:
            c = int(col)
            if c < len(self.owned_seam_detectors) and self.fault_is_owned[c]:
                for g_det in self.owned_seam_detectors[c]:
                    residual_detectors[g_det] ^= 1
                    flips += 1
        return flips

    def apply_overlay(self, overlay: EdgeWeightOverlay | None) -> np.ndarray:
        """Return effective edge weights with per-shot erasure/leakage overlay."""
        if overlay is None or (not overlay.zero_weight_edges and not overlay.edge_weight_overrides):
            return self.weights
        w = self.weights.copy()
        for idx in overlay.zero_weight_edges:
            if 0 <= idx < self.fault_count:
                w[idx] = 0.0
        for idx, new_w in overlay.edge_weight_overrides:
            if 0 <= idx < self.fault_count:
                fw = float(new_w)
                if not math.isfinite(fw):
                    raise ValueError(f"non-finite edge weight override at edge {idx}: {new_w!r}")
                w[idx] = fw
        return w

    def length_half_ticks(
        self,
        weight_step: float = 0.5,
        overlay: EdgeWeightOverlay | None = None,
    ) -> np.ndarray:
        """Quantize log-odds weights to even int64 half-ticks (`2 * round(w / step)`).

        Matches Huang, Newman & Brown (2004.04693) integer edge lengths in exact
        rational arithmetic: `0` for `w <= 0`, otherwise `2 * max(1, round_half_up(w / step))`.
        """
        if not math.isfinite(weight_step) or weight_step <= 0:
            raise ValueError(f"weight_step must be finite and > 0, got {weight_step}")
        has_overlay = overlay is not None and bool(
            overlay.zero_weight_edges or overlay.edge_weight_overrides
        )
        ws = float(weight_step)
        max_ticks = 1 << 40  # keeps 2 * ticks safely below int64_t overflow in cluster_gap.c

        def _quantize_scalar(fv: float, step_num: int, step_den: int) -> int:
            if not math.isfinite(fv):
                raise ValueError(f"edge weight must be finite, got {fv!r}")
            if fv <= 0.0:
                return 0
            w_num, w_den = fv.as_integer_ratio()
            num = w_num * step_den
            den = w_den * step_num
            whole, rem = divmod(num, den)
            ticks = whole + (1 if 2 * rem >= den else 0)
            return 2 * min(max_ticks, max(1, ticks))

        base = self._half_ticks_cache.get(ws)
        if base is None:
            step_num, step_den = ws.as_integer_ratio()
            base_arr = np.empty(self.weights.shape[0], dtype=np.int64)
            for i, val in enumerate(self.weights):
                base_arr[i] = _quantize_scalar(float(val), step_num, step_den)
            base_arr.setflags(write=False)
            self._half_ticks_cache[ws] = base_arr
            base = base_arr

        if not has_overlay:
            return base

        # Fast O(|overlay|) path: copy cached base lengths and update only touched edges
        assert overlay is not None
        out = base.copy()
        step_num, step_den = ws.as_integer_ratio()
        for idx in overlay.zero_weight_edges:
            if 0 <= idx < self.fault_count:
                out[idx] = 0
        for idx, new_w in overlay.edge_weight_overrides:
            if 0 <= idx < self.fault_count:
                out[idx] = _quantize_scalar(float(new_w), step_num, step_den)
        return out

    def owned_observable_row(self, observable_index: int = 0) -> np.ndarray:
        """Observable row masked strictly to owned commit-region faults.

        Prevents unowned buffer-region faults from leaking into forced-class
        complementary-gap solves (Lee et al. 2510.05795; Gidney 2312.04522).
        """
        if self.observable_count == 0:
            return np.zeros(self.fault_count, dtype=np.uint8)
        return self.owned_observable_matrix[observable_index]

    @property
    def num_edges(self) -> int:
        """Number of fault mechanisms / edges in this window."""
        return self.fault_count

    @property
    def num_observables(self) -> int:
        """Number of logical observables tracked by this window."""
        return self.observable_count

    def extract_syndrome(self, full_detectors: np.ndarray) -> np.ndarray:
        """Extract this window's local detector bit-vector from a full shot."""
        if self.detector_count == 0:
            return np.zeros(0, dtype=np.uint8)
        return np.asarray(full_detectors[self.global_detector_ids], dtype=np.uint8)


class FaultCatalog:
    """Parsed circuit-level detector chronology and fault catalog from Stim."""

    def __init__(
        self,
        circuit: stim.Circuit,
        *,
        decompose_errors: bool = True,
        fold_final_layer: bool = False,
        round_count: int | None = None,
    ) -> None:
        if not isinstance(circuit, stim.Circuit):
            raise TypeError(f"expected stim.Circuit, got {type(circuit).__name__}")
        if circuit.num_detectors == 0:
            raise ValueError("circuit must declare at least one DETECTOR")
        self.circuit = circuit
        self._decompose_errors = bool(decompose_errors)
        self._fold_final_layer = bool(fold_final_layer)
        self._round_count_arg = round_count
        self.detector_count = circuit.num_detectors
        self.observable_count = circuit.num_observables
        self.dem = circuit.detector_error_model(
            decompose_errors=decompose_errors,
            ignore_decomposition_failures=True,
        )
        self.detector_rounds = _extract_detector_rounds(
            circuit,
            fold_final_layer=fold_final_layer,
            round_count=round_count,
        )
        self.round_count = int(self.detector_rounds.max()) + 1 if self.detector_count else 0
        self._det_rounds_list: list[int] = self.detector_rounds.tolist()
        self._round_det_indices: list[tuple[int, ...]] = []
        by_round: list[list[int]] = [[] for _ in range(self.round_count)]
        for det_id, r_idx in enumerate(self._det_rounds_list):
            if 0 <= r_idx < self.round_count:
                by_round[r_idx].append(det_id)
        self._round_det_indices = [tuple(xs) for xs in by_round]
        self.faults, self.hyperedges = _parse_dem_faults(self.dem, self.detector_rounds)
        # Pre-index faults and hyperedges by round_min for O(window) slicing on large d
        self._faults_by_rmin: list[list[FaultMechanism]] = [[] for _ in range(self.round_count)]
        max_f_span = 0
        for f in self.faults:
            if 0 <= f.round_min < self.round_count:
                self._faults_by_rmin[f.round_min].append(f)
            span = f.round_max - f.round_min
            if span > max_f_span:
                max_f_span = span
        self._max_fault_span = max_f_span

        self._hyperedges_by_rmin: list[list[tuple[float, tuple[FaultMechanism, ...]]]] = [
            [] for _ in range(self.round_count)
        ]
        max_h_span = 0
        for h_entry in self.hyperedges:
            comps = h_entry[1]
            r_lo = min(c.round_min for c in comps)
            r_hi = max(c.round_max for c in comps)
            if 0 <= r_lo < self.round_count:
                self._hyperedges_by_rmin[r_lo].append(h_entry)
            span = r_hi - r_lo
            if span > max_h_span:
                max_h_span = span
        self._max_hyper_span = max_h_span
        self._window_cache: dict[tuple[int, int, int, int, bool, bool, bool], WindowErrorModel] = {}

    def __reduce__(self) -> tuple[Callable[..., FaultCatalog], tuple[object, ...]]:
        """Compact pickling via Stim circuit text + per-worker LRU reconstruction."""
        return (
            _rebuild_fault_catalog,
            (
                str(self.circuit),
                self._decompose_errors,
                self._fold_final_layer,
                self._round_count_arg,
            ),
        )

    def full_window(self) -> WindowErrorModel:
        """Return a WindowErrorModel covering the entire circuit."""
        return self.slice_window(0, self.round_count, 0, self.round_count)

    @property
    def num_rounds(self) -> int:
        """Total number of detector rounds in this circuit."""
        return self.round_count

    @property
    def num_observables(self) -> int:
        """Total number of logical observables in this circuit."""
        return self.observable_count

    def round_detector_indices(self, round_idx: int) -> tuple[int, ...]:
        """Return global detector indices belonging to `round_idx`."""
        if 0 <= round_idx < len(self._round_det_indices):
            return self._round_det_indices[round_idx]
        return ()

    def slice_window(
        self,
        round_start: int,
        round_end: int,
        commit_start: int,
        commit_end: int,
        *,
        pin_past_face: bool | None = None,
        pin_future_face: bool = False,
        own_past_seam: bool = False,
    ) -> WindowErrorModel:
        """Build a restricted WindowErrorModel for [round_start, round_end).

        Faults touching at least one in-window detector are retained; faults
        whose earliest round lies in [commit_start, commit_end) are owned by
        this window's commit region (Bombin 2303.04846; Skoric 2209.08552).
        When `pin_past_face` is True (default for forward sliding windows where
        `round_start == commit_start > 0`), faults with `round_min < round_start`
        were already committed by the previous window and are omitted so the
        past face is pinned cleanly.
        When `pin_future_face` is True (Toshio 2510.25222 Sec. III-C absorbing
        double window), faults with `round_max >= round_end` were already
        committed by the restart window past the region and are omitted.
        When `own_past_seam` is True (restart window after an absorbing double
        window), faults straddling `commit_start` (`round_min < commit_start <= round_max`)
        are owned by this window and their detectors `< commit_start` are placed
        in `owned_seam_detectors` so `apply_commit_seam()` pins the strong
        region's future face.
        """
        pin_past = (
            pin_past_face
            if pin_past_face is not None
            else (round_start > 0 and round_start == commit_start)
        )
        key = (
            round_start,
            round_end,
            commit_start,
            commit_end,
            pin_past,
            bool(pin_future_face),
            bool(own_past_seam),
        )
        cached = self._window_cache.get(key)
        if cached is not None:
            return cached

        global_dets = np.nonzero(
            (self.detector_rounds >= round_start) & (self.detector_rounds < round_end)
        )[0].astype(np.int32)
        det_map = [-1] * self.detector_count
        for local, g in enumerate(global_dets.tolist()):
            det_map[g] = local
        det_rounds = self._det_rounds_list

        # Merge distinct faults that collapse onto the same
        # (local_dets, obs, owned, seam_dets, is_past_seam) key via independent combination.
        merged: dict[
            tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool], list
        ] = {}

        def _fault_mkey(
            fault: FaultMechanism,
        ) -> tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool] | None:
            if pin_past and fault.round_min < round_start:
                return None
            if pin_future_face and fault.round_max >= round_end:
                return None
            dets = fault.detectors
            if len(dets) == 2:
                l0 = det_map[dets[0]]
                l1 = det_map[dets[1]]
                if l0 >= 0:
                    if l1 >= 0:
                        local_dets: tuple[int, ...] = (l0, l1) if l0 <= l1 else (l1, l0)
                    else:
                        local_dets = (l0,)
                elif l1 >= 0:
                    local_dets = (l1,)
                else:
                    return None
            elif len(dets) == 1:
                l0 = det_map[dets[0]]
                if l0 < 0:
                    return None
                local_dets = (l0,)
            else:
                lds = [det_map[d] for d in dets if det_map[d] >= 0]
                if not lds:
                    return None
                lds.sort()
                local_dets = tuple(lds)

            if own_past_seam:
                is_past_seam = fault.round_min < commit_start <= fault.round_max
                owned = (commit_start <= fault.round_min < commit_end) or is_past_seam
            else:
                is_past_seam = False
                owned = commit_start <= fault.round_min < commit_end
            obs = fault.observables if owned else ()
            if owned:
                if own_past_seam:
                    if fault.round_max >= commit_end or fault.round_min < commit_start:
                        seam_dets = tuple(
                            sorted(
                                d
                                for d in dets
                                if det_rounds[d] >= commit_end or det_rounds[d] < commit_start
                            )
                        )
                    else:
                        seam_dets = ()
                elif fault.round_max >= commit_end:
                    seam_dets = tuple(sorted(d for d in dets if det_rounds[d] >= commit_end))
                else:
                    seam_dets = ()
            else:
                seam_dets = ()
            return (local_dets, obs, owned, seam_dets, is_past_seam)

        rmin_lo = max(0, round_start) if pin_past else max(0, round_start - self._max_fault_span)
        rmin_hi = min(self.round_count, round_end)
        for r_bucket in range(rmin_lo, rmin_hi):
            for fault in self._faults_by_rmin[r_bucket]:
                if fault.round_max < round_start:
                    continue
                mkey = _fault_mkey(fault)
                if mkey is None:
                    continue
                crosses_buf = (fault.round_max >= round_end) or (
                    (not pin_past) and fault.round_min < round_start
                )
                entry = merged.get(mkey)
                if entry is None:
                    merged[mkey] = [fault.probability, crosses_buf]
                else:
                    p_old = entry[0]
                    p_new = fault.probability
                    entry[0] = p_old * (1.0 - p_new) + p_new * (1.0 - p_old)
                    if crosses_buf:
                        entry[1] = True

        mkey_to_col = {mkey: col for col, mkey in enumerate(merged)}
        h_rmin_lo = max(0, round_start - self._max_hyper_span)
        h_rmin_hi = min(self.round_count, round_end)

        def _build_correlated_errors(
            _mkey_to_col: dict[
                tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool], int
            ] = mkey_to_col,
            _lo: int = h_rmin_lo,
            _hi: int = h_rmin_hi,
        ) -> tuple[tuple[float, tuple[int, ...]], ...]:
            corr_merged: dict[tuple[int, ...], float] = {}
            for rb in range(_lo, _hi):
                for h_prob, comps in self._hyperedges_by_rmin[rb]:
                    cols_list: list[int] = []
                    for comp in comps:
                        mk = _fault_mkey(comp)
                        if mk is not None:
                            c_idx = _mkey_to_col.get(mk)
                            if c_idx is not None:
                                cols_list.append(c_idx)
                    if not cols_list:
                        continue
                    ckey = tuple(sorted(set(cols_list)))
                    p_old = corr_merged.get(ckey)
                    if p_old is None:
                        corr_merged[ckey] = h_prob
                    else:
                        corr_merged[ckey] = p_old * (1.0 - h_prob) + h_prob * (1.0 - p_old)
            return tuple((p_val, ckey) for ckey, p_val in corr_merged.items())

        n_dets = len(global_dets)
        n_faults = len(merged)
        rows: list[int] = []
        cols: list[int] = []
        obs_mat = np.zeros((self.observable_count, n_faults), dtype=np.uint8)
        owned_obs_mat = np.zeros((self.observable_count, n_faults), dtype=np.uint8)
        owned_mask = np.zeros(n_faults, dtype=bool)
        past_seam_mask = np.zeros(n_faults, dtype=np.uint8) if own_past_seam else None
        buf_bnd = np.zeros(n_faults, dtype=np.uint8)
        priors = np.zeros(n_faults, dtype=np.float64)
        weights = np.zeros(n_faults, dtype=np.float64)
        ep_a = np.full(n_faults, -1, dtype=np.int32)
        ep_b = np.full(n_faults, -1, dtype=np.int32)
        seam_table: list[tuple[int, ...]] = []
        graphlike = True

        for col, (
            (local_dets, obs, owned, seam_dets, is_past_seam),
            (prob, crosses_buf),
        ) in enumerate(merged.items()):
            for r in local_dets:
                rows.append(r)
                cols.append(col)
            if len(local_dets) == 1:
                ep_a[col] = local_dets[0]
                ep_b[col] = -1
            elif len(local_dets) == 2:
                ep_a[col] = local_dets[0]
                ep_b[col] = local_dets[1]
            else:
                graphlike = False
                ep_a[col] = local_dets[0]
                ep_b[col] = local_dets[1]
            p_clamped = min(max(prob, 1e-12), 1.0 - 1e-12)
            priors[col] = p_clamped
            weights[col] = math.log((1.0 - p_clamped) / p_clamped)
            owned_mask[col] = owned
            if past_seam_mask is not None and is_past_seam:
                past_seam_mask[col] = 1
            seam_table.append(seam_dets)
            if crosses_buf and len(local_dets) == 1:
                buf_bnd[col] = 1
            for o in obs:
                if 0 <= o < self.observable_count:
                    obs_mat[o, col] = 1
                    if owned:
                        owned_obs_mat[o, col] = 1

        data = np.ones(len(rows), dtype=np.uint8)
        check = scipy.sparse.csc_matrix(
            (data, (rows, cols)), shape=(n_dets, n_faults), dtype=np.uint8
        )
        wm = WindowErrorModel(
            detector_count=n_dets,
            observable_count=self.observable_count,
            fault_count=n_faults,
            round_start=round_start,
            round_end=round_end,
            commit_start=commit_start,
            commit_end=commit_end,
            global_detector_ids=global_dets,
            check_matrix=check,
            observable_matrix=obs_mat,
            owned_observable_matrix=owned_obs_mat,
            fault_is_owned=owned_mask,
            buffer_boundary_edges=buf_bnd,
            priors=priors,
            weights=weights,
            endpoint_a=ep_a,
            endpoint_b=ep_b,
            is_graphlike=graphlike,
            owned_seam_detectors=tuple(seam_table),
            correlated_errors=(),
            past_seam_fault_mask=past_seam_mask,
            pin_past_face=pin_past,
            pin_future_face=bool(pin_future_face),
            _corr_builder=_build_correlated_errors,
        )
        self._window_cache[key] = wm
        return wm


def _extract_detector_rounds(
    circuit: stim.Circuit,
    *,
    fold_final_layer: bool = False,
    round_count: int | None = None,
) -> np.ndarray:
    """Infer integer 0-based round index for every DETECTOR from its last coord.

    When `round_count` is provided (e.g. `round_count = R` for an `R`-round memory
    circuit whose final data-qubit readout sits at layer `R`) or `fold_final_layer`
    is True, the trailing readout layer folds into the last round `R - 1`, matching
    `decsim` v1's `detector_chronology._round_of_layer` and `qLDPC` sliding windows.
    """
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    raw_t = np.zeros(n, dtype=np.float64)
    for d in range(n):
        c = coords.get(d)
        raw_t[d] = float(c[-1]) if c else 0.0
    unique_t = np.unique(raw_t)
    t_to_round = {float(t): idx for idx, t in enumerate(unique_t)}
    rounds = np.array([t_to_round[float(t)] for t in raw_t], dtype=np.int32)
    if round_count is not None:
        if round_count < 1:
            raise ValueError(f"round_count must be >= 1, got {round_count!r}")
        if len(unique_t) > round_count + 1:
            raise ValueError(
                f"circuit has {len(unique_t)} detector layers, exceeding round_count + 1 "
                f"({round_count + 1})"
            )
        rounds = np.minimum(rounds, round_count - 1)
    elif fold_final_layer and len(unique_t) >= 2:
        rounds = np.minimum(rounds, len(unique_t) - 2)
    return rounds


def _parse_dem_faults(
    dem: stim.DetectorErrorModel, detector_rounds: np.ndarray
) -> tuple[tuple[FaultMechanism, ...], tuple[tuple[float, tuple[FaultMechanism, ...]], ...]]:
    """Flatten a Stim DEM into decomposed graphlike faults & preserved `^` hyperedges."""
    faults: list[FaultMechanism] = []
    hyperedges: list[tuple[float, tuple[FaultMechanism, ...]]] = []
    flat = dem.flattened()
    for inst in flat:
        if inst.type != "error":
            continue
        prob = float(inst.args_copy()[0])
        if prob <= 0.0:
            continue
        # Split on separator targets (^) while preserving component grouping!
        comp_dets: list[int] = []
        comp_obs: list[int] = []
        inst_comps: list[FaultMechanism] = []

        def _flush(
            dets: list[int],
            obs: list[int],
            p: float = prob,
            out_comps: list[FaultMechanism] = inst_comps,
        ) -> None:
            if not dets:
                return
            rounds = [int(detector_rounds[d]) for d in dets]
            fm = FaultMechanism(
                probability=p,
                detectors=tuple(sorted(set(dets))),
                observables=tuple(sorted(set(obs))),
                round_min=min(rounds),
                round_max=max(rounds),
            )
            faults.append(fm)
            out_comps.append(fm)

        for target in inst.targets_copy():
            if target.is_separator():
                _flush(comp_dets, comp_obs)
                comp_dets = []
                comp_obs = []
            elif target.is_relative_detector_id():
                comp_dets.append(int(target.val))
            elif target.is_logical_observable_id():
                comp_obs.append(int(target.val))
        _flush(comp_dets, comp_obs)
        if inst_comps:
            hyperedges.append((prob, tuple(inst_comps)))
    return tuple(faults), tuple(hyperedges)
