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
import math

import numpy as np
import scipy.sparse
import stim

from decsim.interfaces import EdgeWeightOverlay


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
                w[idx] = float(new_w)
        return w

    def length_half_ticks(
        self,
        weight_step: float = 0.5,
        overlay: EdgeWeightOverlay | None = None,
    ) -> np.ndarray:
        """Quantize log-odds edge weights to int64 half-ticks for union_find.c."""
        if weight_step <= 0:
            raise ValueError(f"weight_step must be > 0, got {weight_step}")
        w = self.apply_overlay(overlay)
        half = np.maximum(0, np.rint(2.0 * np.maximum(w, 0.0) / weight_step))
        return half.astype(np.int64, copy=False)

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
    ) -> None:
        if not isinstance(circuit, stim.Circuit):
            raise TypeError(f"expected stim.Circuit, got {type(circuit).__name__}")
        if circuit.num_detectors == 0:
            raise ValueError("circuit must declare at least one DETECTOR")
        self.circuit = circuit
        self.detector_count = circuit.num_detectors
        self.observable_count = circuit.num_observables
        self.dem = circuit.detector_error_model(
            decompose_errors=decompose_errors,
            ignore_decomposition_failures=True,
        )
        self.detector_rounds = _extract_detector_rounds(circuit)
        self.round_count = int(self.detector_rounds.max()) + 1 if self.detector_count else 0
        self.faults = _parse_dem_faults(self.dem, self.detector_rounds)
        self._window_cache: dict[tuple[int, int, int, int], WindowErrorModel] = {}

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
        return tuple(int(i) for i in np.nonzero(self.detector_rounds == round_idx)[0])

    def slice_window(
        self,
        round_start: int,
        round_end: int,
        commit_start: int,
        commit_end: int,
    ) -> WindowErrorModel:
        """Build a restricted WindowErrorModel for [round_start, round_end).

        Faults touching at least one in-window detector are retained; faults
        whose earliest round lies in [commit_start, commit_end) are owned by
        this window's commit region (Bombin 2303.04846; Skoric 2209.08552).
        Faults crossing out into future buffer rounds (>= round_end) become
        boundary edges flagged in `buffer_boundary_edges` for window-aware
        cluster/complementary gaps (Mishima 2605.14637).
        """
        key = (round_start, round_end, commit_start, commit_end)
        cached = self._window_cache.get(key)
        if cached is not None:
            return cached

        global_dets = np.nonzero(
            (self.detector_rounds >= round_start) & (self.detector_rounds < round_end)
        )[0].astype(np.int32)
        det_map = {int(g): local for local, g in enumerate(global_dets)}

        # Merge distinct faults that collapse onto the same (local_dets, obs, owned)
        # key with independent error combination p_comb = p1(1-p2) + p2(1-p1).
        merged: dict[tuple[tuple[int, ...], tuple[int, ...], bool], list] = {}
        for fault in self.faults:
            local_dets = tuple(sorted(det_map[d] for d in fault.detectors if d in det_map))
            if not local_dets:
                continue
            crosses_future = any(int(self.detector_rounds[d]) >= round_end for d in fault.detectors)
            owned = commit_start <= fault.round_min < commit_end
            obs = fault.observables if owned else ()
            mkey = (local_dets, obs, owned)
            if mkey not in merged:
                merged[mkey] = [fault.probability, crosses_future]
            else:
                p_old = merged[mkey][0]
                p_new = fault.probability
                merged[mkey][0] = p_old * (1.0 - p_new) + p_new * (1.0 - p_old)
                merged[mkey][1] = merged[mkey][1] or crosses_future

        n_dets = len(global_dets)
        n_faults = len(merged)
        rows: list[int] = []
        cols: list[int] = []
        obs_mat = np.zeros((self.observable_count, n_faults), dtype=np.uint8)
        owned_obs_mat = np.zeros((self.observable_count, n_faults), dtype=np.uint8)
        owned_mask = np.zeros(n_faults, dtype=bool)
        buf_bnd = np.zeros(n_faults, dtype=np.uint8)
        priors = np.zeros(n_faults, dtype=np.float64)
        weights = np.zeros(n_faults, dtype=np.float64)
        ep_a = np.full(n_faults, -1, dtype=np.int32)
        ep_b = np.full(n_faults, -1, dtype=np.int32)
        graphlike = True

        for col, ((local_dets, obs, owned), (prob, crosses_future)) in enumerate(merged.items()):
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
            if crosses_future and len(local_dets) == 1:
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
        )
        self._window_cache[key] = wm
        return wm


def _extract_detector_rounds(circuit: stim.Circuit) -> np.ndarray:
    """Infer integer 0-based round index for every DETECTOR from its last coord."""
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    raw_t = np.zeros(n, dtype=np.float64)
    for d in range(n):
        c = coords.get(d)
        raw_t[d] = float(c[-1]) if c else 0.0
    unique_t = np.unique(raw_t)
    t_to_round = {float(t): idx for idx, t in enumerate(unique_t)}
    return np.array([t_to_round[float(t)] for t in raw_t], dtype=np.int32)


def _parse_dem_faults(
    dem: stim.DetectorErrorModel, detector_rounds: np.ndarray
) -> tuple[FaultMechanism, ...]:
    """Flatten a Stim DEM into decomposed graphlike/hypergraph FaultMechanisms."""
    faults: list[FaultMechanism] = []
    flat = dem.flattened()
    for inst in flat:
        if inst.type != "error":
            continue
        prob = float(inst.args_copy()[0])
        if prob <= 0.0:
            continue
        # Split on separator targets (^) into decomposed graphlike components.
        comp_dets: list[int] = []
        comp_obs: list[int] = []

        def _flush(
            dets: list[int],
            obs: list[int],
            p: float = prob,
        ) -> None:
            if not dets:
                return
            rounds = [int(detector_rounds[d]) for d in dets]
            faults.append(
                FaultMechanism(
                    probability=p,
                    detectors=tuple(sorted(set(dets))),
                    observables=tuple(sorted(set(obs))),
                    round_min=min(rounds),
                    round_max=max(rounds),
                )
            )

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
    return tuple(faults)
