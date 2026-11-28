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
from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse
import stim

from decsim.core.interfaces import EdgeWeightOverlay


@functools.lru_cache(maxsize=4)
def _rebuild_fault_catalog(
    circuit_str: str,
    decompose_errors: bool,
    fold_final_layer: bool,
    round_count: int | None,
) -> FaultCatalog:
    return FaultCatalog(
        stim.Circuit(circuit_str),
        decompose_errors=decompose_errors,
        fold_final_layer=fold_final_layer,
        round_count=round_count,
    )


def compute_stim_chunk_shots(
    num_detectors_per_patch: Sequence[int],
    num_observables_per_patch: Sequence[int],
    shots: int,
    *,
    max_chunk_bytes: int = 64 * 1024 * 1024,
    max_chunk_shots: int = 256,
) -> int:
    """Return deterministic byte-budgeted chunk size for bit-packed Stim sampling."""
    if shots <= 0:
        return 1
    packed_bytes_per_shot = sum(
        ((int(detectors) + 7) // 8) + ((int(observables) + 7) // 8)
        for detectors, observables in zip(
            num_detectors_per_patch, num_observables_per_patch, strict=True
        )
    )
    if packed_bytes_per_shot <= 0:
        return min(shots, max_chunk_shots)
    budget_shots = max(1, max_chunk_bytes // packed_bytes_per_shot)
    return min(shots, max_chunk_shots, budget_shots)


@dataclasses.dataclass(frozen=True, slots=True)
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
        clamped_probability = min(max(self.probability, 1e-12), 1.0 - 1e-12)
        return math.log((1.0 - clamped_probability) / clamped_probability)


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
    include_right_seam_slice: bool = False
    left_seam_detector_ids: tuple[int, ...] = ()
    right_seam_detector_ids: tuple[int, ...] = ()
    detector_coordinates: np.ndarray | None = None
    boundary_kind: str = "standard"
    metadata: dict[str, object] | None = dataclasses.field(default=None, repr=False, compare=False)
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
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(
            f"{self.detector_count}:{self.observable_count}:{self.fault_count}:"
            f"{self.round_start}:{self.round_end}:{self.commit_start}:{self.commit_end}:"
            f"{int(self.pin_past_face)}:{int(self.pin_future_face)}:"
            f"{int(self.include_right_seam_slice)}".encode()
        )
        hasher.update(np.ascontiguousarray(self.global_detector_ids, dtype=np.int32).tobytes())
        hasher.update(np.ascontiguousarray(self.endpoint_a, dtype=np.int32).tobytes())
        hasher.update(np.ascontiguousarray(self.endpoint_b, dtype=np.int32).tobytes())
        hasher.update(np.ascontiguousarray(self.weights, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.owned_observable_matrix, dtype=np.uint8).tobytes())
        hasher.update(np.ascontiguousarray(self.fault_is_owned, dtype=np.uint8).tobytes())
        digest = hasher.hexdigest()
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

    def _emit_dem_lines(
        self,
        words: list[str],
        weights_override: np.ndarray | None,
    ) -> list[str]:
        """Build Stim DEM error lines for per-column `words` with optional weight overrides."""
        overridden: dict[int, float] = {}
        if weights_override is not None:
            weight_array = np.asarray(weights_override, dtype=np.float64)
            if weight_array.shape != (self.fault_count,):
                raise ValueError(
                    f"weights_override shape {weight_array.shape} != ({self.fault_count},)"
                )
            if not bool(np.all(np.isfinite(weight_array))):
                bad_index = int(np.flatnonzero(~np.isfinite(weight_array))[0])
                raise ValueError(
                    f"non-finite weight override at edge {bad_index}: "
                    f"{float(weight_array[bad_index])!r}"
                )
            diff_mask = np.abs(weight_array - self.weights) > 1e-12
            for raw_column_index in np.flatnonzero(diff_mask):
                column_index = int(raw_column_index)
                clamped_weight = min(max(float(weight_array[column_index]), -30.0), 30.0)
                overridden[column_index] = min(
                    max(1.0 / (1.0 + math.exp(clamped_weight)), 1e-12), 1.0 - 1e-12
                )

        correlated_errors = self._get_correlated_errors()
        lines: list[str] = []
        if correlated_errors:
            covered: set[int] = set()
            for probability, columns in correlated_errors:
                valid_columns = [
                    column_index for column_index in columns if 0 <= column_index < self.fault_count
                ]
                if not valid_columns or (
                    len(valid_columns) == 1 and valid_columns[0] in overridden
                ):
                    continue
                clamped_probability = min(max(float(probability), 1e-12), 1.0 - 1e-12)
                if overridden and any(column_index in overridden for column_index in valid_columns):
                    ratios = [
                        overridden[column_index] / max(1e-12, float(self.priors[column_index]))
                        for column_index in valid_columns
                        if column_index in overridden
                        and overridden[column_index] < float(self.priors[column_index])
                    ]
                    if ratios:
                        clamped_probability = min(
                            max(clamped_probability * min(ratios), 1e-12), 1.0 - 1e-12
                        )
                targets = " ^ ".join(
                    words[column_index] for column_index in valid_columns if words[column_index]
                )
                if targets:
                    lines.append(f"error({clamped_probability!r}) {targets}")
                    for column_index in valid_columns:
                        # Leave columns whose override raises p > prior uncovered so the
                        # fallback loop emits their exact elevated/negative-LLR probability.
                        if column_index not in overridden or overridden[column_index] <= float(
                            self.priors[column_index]
                        ):
                            covered.add(column_index)
            for column_index in range(self.fault_count):
                if (
                    column_index in overridden
                    and column_index not in covered
                    and words[column_index]
                ):
                    lines.append(f"error({overridden[column_index]!r}) {words[column_index]}")
                elif column_index not in covered and words[column_index]:
                    clamped_probability = min(
                        max(float(self.priors[column_index]), 1e-12), 1.0 - 1e-12
                    )
                    lines.append(f"error({clamped_probability!r}) {words[column_index]}")
        else:
            for column_index in range(self.fault_count):
                if not words[column_index]:
                    continue
                raw_probability = (
                    overridden[column_index]
                    if column_index in overridden
                    else float(self.priors[column_index])
                )
                clamped_probability = min(max(raw_probability, 1e-12), 1.0 - 1e-12)
                lines.append(f"error({clamped_probability!r}) {words[column_index]}")
        if self.detector_count > 0:
            lines.append(f"detector D{self.detector_count - 1}")
        return lines

    def to_correlated_dem(
        self,
        *,
        weights_override: np.ndarray | None = None,
    ) -> stim.DetectorErrorModel:
        """Build a Stim DEM preserving `^`-separator hyperedge correlations."""
        check_csc = self.check_matrix.tocsc()
        words = [
            " ".join(
                [
                    *(
                        f"D{int(row_index)}"
                        for row_index in check_csc.indices[
                            check_csc.indptr[column_index] : check_csc.indptr[column_index + 1]
                        ]
                    ),
                    f"L{column_index}",
                ]
            )
            for column_index in range(self.fault_count)
        ]
        return stim.DetectorErrorModel("\n".join(self._emit_dem_lines(words, weights_override)))

    def to_correlated_seam_dem(
        self,
        *,
        weights_override: np.ndarray | None = None,
    ) -> tuple[stim.DetectorErrorModel, tuple[int, ...], tuple[int, ...]]:
        """Build a compact correlated Stim DEM carrying ONLY owned & virtual seam observables.

        Returns `(dem, left_seam_detector_ids, right_seam_detector_ids)`.
        """
        right_ids = self.right_seam_detector_ids
        left_ids = self.left_seam_detector_ids
        observable_count = self.observable_count
        right_observable_by_detector = {
            global_detector_id: observable_count + index
            for index, global_detector_id in enumerate(right_ids)
        }
        left_observable_by_detector = {
            global_detector_id: observable_count + len(right_ids) + index
            for index, global_detector_id in enumerate(left_ids)
        }

        check_csc = self.check_matrix.tocsc()
        words: list[str] = []
        for column_index in range(self.fault_count):
            rows = check_csc.indices[
                check_csc.indptr[column_index] : check_csc.indptr[column_index + 1]
            ]
            tokens = [f"D{int(row_index)}" for row_index in rows]
            if self.fault_is_owned[column_index]:
                for observable_index in range(observable_count):
                    if self.owned_observable_matrix[observable_index, column_index]:
                        tokens.append(f"L{observable_index}")
                if column_index < len(self.owned_seam_detectors):
                    for global_detector_id in self.owned_seam_detectors[column_index]:
                        right_virtual_observable = right_observable_by_detector.get(
                            global_detector_id
                        )
                        if right_virtual_observable is not None:
                            tokens.append(f"L{right_virtual_observable}")
                        else:
                            left_virtual_observable = left_observable_by_detector.get(
                                global_detector_id
                            )
                            if left_virtual_observable is not None:
                                tokens.append(f"L{left_virtual_observable}")
            words.append(" ".join(tokens))

        lines = self._emit_dem_lines(words, weights_override)
        total_virtual_observables = observable_count + len(right_ids) + len(left_ids)
        if total_virtual_observables > 0:
            # Pad to >= 65 observables so PyMatching takes the wide-bitset tie-breaking
            # path matching `decode_to_edges_array` across all distances (0-diff).
            lines.append(f"logical_observable L{max(total_virtual_observables - 1, 64)}")
        return stim.DetectorErrorModel("\n".join(lines)), left_ids, right_ids

    def extract_seam_flips(self, selected_edges: np.ndarray | None) -> dict[str, frozenset[int]]:
        """Extract exact mod-2 `{'left': ..., 'right': ...}` seam detector flip sets."""
        if selected_edges is None or not self.owned_seam_detectors:
            return {"left": frozenset(), "right": frozenset()}
        left_pool = set(self.left_seam_detector_ids)
        right_pool = set(self.right_seam_detector_ids)
        left_parity: set[int] = set()
        right_parity: set[int] = set()
        for raw_column in np.flatnonzero(selected_edges):
            column_index = int(raw_column)
            if column_index < len(self.owned_seam_detectors) and self.fault_is_owned[column_index]:
                for global_detector_id in self.owned_seam_detectors[column_index]:
                    if global_detector_id in right_pool:
                        right_parity.symmetric_difference_update((global_detector_id,))
                    elif global_detector_id in left_pool:
                        left_parity.symmetric_difference_update((global_detector_id,))
                    else:
                        right_parity.symmetric_difference_update((global_detector_id,))
        return {"left": frozenset(left_parity), "right": frozenset(right_parity)}

    @staticmethod
    def apply_seam_flips(
        seam_flips: dict[str, frozenset[int]] | None,
        residual_detectors: np.ndarray,
    ) -> int:
        """XOR pre-extracted global seam detector flips directly into `residual_detectors`."""
        if not seam_flips or residual_detectors.size == 0:
            return 0
        flip_count = 0
        residual_size = int(residual_detectors.size)
        for detector_ids in seam_flips.values():
            for global_detector_id in detector_ids:
                detector_index = int(global_detector_id)
                if 0 <= detector_index < residual_size:
                    residual_detectors[detector_index] ^= 1
                    flip_count += 1
        return flip_count

    def submodel_for_detectors(
        self, local_detector_indices: Sequence[int]
    ) -> tuple[WindowErrorModel, np.ndarray]:
        """Crop this window model to a subset of local detector indices.

        Retains every fault column touching at least one detector in
        `local_detector_indices`, re-indexing local rows to `0..k-1`.
        Returns `(sub_model, kept_parent_fault_cols)`.
        """
        kept_detectors = sorted(
            {
                int(detector_index)
                for detector_index in local_detector_indices
                if 0 <= int(detector_index) < self.detector_count
            }
        )
        detector_remap = np.full(self.detector_count, -1, dtype=np.int32)
        for new_row, old_row in enumerate(kept_detectors):
            detector_remap[old_row] = new_row

        check_csc = self.check_matrix.tocsc()
        rows: list[int] = []
        cols: list[int] = []
        kept_columns: list[int] = []
        column_remap: dict[int, int] = {}
        graphlike = True
        endpoint_a_list: list[int] = []
        endpoint_b_list: list[int] = []

        for old_column in range(self.fault_count):
            old_rows = check_csc.indices[
                check_csc.indptr[old_column] : check_csc.indptr[old_column + 1]
            ]
            mapped_rows = [
                int(detector_remap[int(row_index)])
                for row_index in old_rows
                if detector_remap[int(row_index)] >= 0
            ]
            if not mapped_rows:
                continue
            mapped_rows.sort()
            new_column = len(kept_columns)
            kept_columns.append(old_column)
            column_remap[old_column] = new_column
            for new_row in mapped_rows:
                rows.append(new_row)
                cols.append(new_column)
            if len(mapped_rows) == 1:
                endpoint_a_list.append(mapped_rows[0])
                endpoint_b_list.append(-1)
            elif len(mapped_rows) == 2:
                endpoint_a_list.append(mapped_rows[0])
                endpoint_b_list.append(mapped_rows[1])
            else:
                graphlike = False
                endpoint_a_list.append(mapped_rows[0])
                endpoint_b_list.append(mapped_rows[1])

        kept_columns_array = np.asarray(kept_columns, dtype=np.int32)
        sub_detector_count = len(kept_detectors)
        sub_fault_count = len(kept_columns)
        sub_check = scipy.sparse.csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(sub_detector_count, sub_fault_count),
            dtype=np.uint8,
        )
        sub_seam = tuple(
            self.owned_seam_detectors[column_index]
            if column_index < len(self.owned_seam_detectors)
            else ()
            for column_index in kept_columns
        )
        sub_past_mask = (
            self.past_seam_fault_mask[kept_columns_array].copy()
            if self.past_seam_fault_mask is not None
            else None
        )
        sub_coordinates = (
            self.detector_coordinates[kept_detectors].copy()
            if self.detector_coordinates is not None
            else None
        )
        parent_correlated = self._get_correlated_errors()
        sub_correlated: list[tuple[float, tuple[int, ...]]] = []
        if parent_correlated:
            for probability, column_tuple in parent_correlated:
                mapped_columns = tuple(
                    sorted(
                        {
                            column_remap[column_index]
                            for column_index in column_tuple
                            if column_index in column_remap
                        }
                    )
                )
                if mapped_columns:
                    sub_correlated.append((probability, mapped_columns))

        sub_global_ids = self.global_detector_ids[kept_detectors].copy()
        sub_global_set = {int(global_detector_id) for global_detector_id in sub_global_ids}
        sub_model = WindowErrorModel(
            detector_count=sub_detector_count,
            observable_count=self.observable_count,
            fault_count=sub_fault_count,
            round_start=self.round_start,
            round_end=self.round_end,
            commit_start=self.commit_start,
            commit_end=self.commit_end,
            global_detector_ids=sub_global_ids,
            check_matrix=sub_check,
            observable_matrix=self.observable_matrix[:, kept_columns_array].copy(),
            owned_observable_matrix=self.owned_observable_matrix[:, kept_columns_array].copy(),
            fault_is_owned=self.fault_is_owned[kept_columns_array].copy(),
            buffer_boundary_edges=self.buffer_boundary_edges[kept_columns_array].copy(),
            priors=self.priors[kept_columns_array].copy(),
            weights=self.weights[kept_columns_array].copy(),
            endpoint_a=np.asarray(endpoint_a_list, dtype=np.int32),
            endpoint_b=np.asarray(endpoint_b_list, dtype=np.int32),
            is_graphlike=graphlike,
            owned_seam_detectors=sub_seam,
            correlated_errors=tuple(sub_correlated),
            past_seam_fault_mask=sub_past_mask,
            pin_past_face=self.pin_past_face,
            pin_future_face=self.pin_future_face,
            include_right_seam_slice=self.include_right_seam_slice,
            left_seam_detector_ids=tuple(
                detector_id
                for detector_id in self.left_seam_detector_ids
                if detector_id in sub_global_set
            ),
            right_seam_detector_ids=tuple(
                detector_id
                for detector_id in self.right_seam_detector_ids
                if detector_id in sub_global_set
            ),
            detector_coordinates=sub_coordinates,
        )
        return sub_model, kept_columns_array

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
        residual_size = int(residual_detectors.size)
        flip_count = 0
        for raw_column in np.flatnonzero(selected_edges):
            column_index = int(raw_column)
            if column_index < len(self.owned_seam_detectors) and self.fault_is_owned[column_index]:
                for global_detector_id in self.owned_seam_detectors[column_index]:
                    if 0 <= global_detector_id < residual_size:
                        residual_detectors[global_detector_id] ^= 1
                        flip_count += 1
        return flip_count

    def apply_overlay(self, overlay: EdgeWeightOverlay | None) -> np.ndarray:
        """Return effective edge weights with per-shot erasure/leakage overlay."""
        if overlay is None or (not overlay.zero_weight_edges and not overlay.edge_weight_overrides):
            return self.weights
        effective_weights = self.weights.copy()
        for edge_index in overlay.zero_weight_edges:
            if 0 <= edge_index < self.fault_count:
                effective_weights[edge_index] = 0.0
        for edge_index, new_weight in overlay.edge_weight_overrides:
            if 0 <= edge_index < self.fault_count:
                float_weight = float(new_weight)
                if not math.isfinite(float_weight):
                    raise ValueError(
                        f"non-finite edge weight override at edge {edge_index}: {new_weight!r}"
                    )
                effective_weights[edge_index] = float_weight
        return effective_weights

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
        step_float = float(weight_step)
        max_ticks = 1 << 40  # keeps 2 * ticks safely below int64_t overflow in cluster_gap.c

        def _quantize_scalar(weight_float: float, step_num: int, step_den: int) -> int:
            if not math.isfinite(weight_float):
                raise ValueError(f"edge weight must be finite, got {weight_float!r}")
            if weight_float <= 0.0:
                return 0
            weight_num, weight_den = weight_float.as_integer_ratio()
            numerator = weight_num * step_den
            denominator = weight_den * step_num
            whole, remainder = divmod(numerator, denominator)
            ticks = whole + (1 if 2 * remainder >= denominator else 0)
            return 2 * min(max_ticks, max(1, ticks))

        base = self._half_ticks_cache.get(step_float)
        if base is None:
            step_num, step_den = step_float.as_integer_ratio()
            base_lengths = np.empty(self.weights.shape[0], dtype=np.int64)
            for index, weight_value in enumerate(self.weights):
                base_lengths[index] = _quantize_scalar(float(weight_value), step_num, step_den)
            base_lengths.setflags(write=False)
            self._half_ticks_cache[step_float] = base_lengths
            base = base_lengths

        if not has_overlay:
            return base

        # Fast O(|overlay|) path: copy cached base lengths and update only touched edges
        assert overlay is not None
        quantized_lengths = base.copy()
        step_num, step_den = step_float.as_integer_ratio()
        for edge_index in overlay.zero_weight_edges:
            if 0 <= edge_index < self.fault_count:
                quantized_lengths[edge_index] = 0
        for edge_index, new_weight in overlay.edge_weight_overrides:
            if 0 <= edge_index < self.fault_count:
                quantized_lengths[edge_index] = _quantize_scalar(
                    float(new_weight), step_num, step_den
                )
        return quantized_lengths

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
        self.detector_coordinates, self.detector_rounds = _extract_detector_coords_and_rounds(
            circuit,
            fold_final_layer=fold_final_layer,
            round_count=round_count,
        )
        self.round_count = int(self.detector_rounds.max()) + 1 if self.detector_count else 0
        self._detector_rounds_list: list[int] = self.detector_rounds.tolist()
        self._round_detector_indices: list[tuple[int, ...]] = []
        detectors_by_round: list[list[int]] = [[] for _ in range(self.round_count)]
        for detector_id, round_index in enumerate(self._detector_rounds_list):
            if 0 <= round_index < self.round_count:
                detectors_by_round[round_index].append(detector_id)
        self._round_detector_indices = [tuple(ids) for ids in detectors_by_round]
        self.faults, self.hyperedges = _parse_dem_faults(self.dem, self.detector_rounds)
        # Pre-index faults and hyperedges by round_min for O(window) slicing on large d
        self._faults_by_round_min: list[list[FaultMechanism]] = [
            [] for _ in range(self.round_count)
        ]
        max_fault_span = 0
        for fault in self.faults:
            if 0 <= fault.round_min < self.round_count:
                self._faults_by_round_min[fault.round_min].append(fault)
            span = fault.round_max - fault.round_min
            if span > max_fault_span:
                max_fault_span = span
        self._max_fault_span = max_fault_span

        self._hyperedges_by_round_min: list[list[tuple[float, tuple[FaultMechanism, ...]]]] = [
            [] for _ in range(self.round_count)
        ]
        max_hyperedge_span = 0
        for hyperedge_entry in self.hyperedges:
            components = hyperedge_entry[1]
            round_low = min(component.round_min for component in components)
            round_high = max(component.round_max for component in components)
            if 0 <= round_low < self.round_count:
                self._hyperedges_by_round_min[round_low].append(hyperedge_entry)
            span = round_high - round_low
            if span > max_hyperedge_span:
                max_hyperedge_span = span
        self._max_hyper_span = max_hyperedge_span
        self._window_cache: dict[
            tuple[int, int, int, int, bool, bool, bool, bool], WindowErrorModel
        ] = {}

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
        if 0 <= round_idx < len(self._round_detector_indices):
            return self._round_detector_indices[round_idx]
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
        include_right_seam_slice: bool = False,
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
        When `include_right_seam_slice` is True, builds a right-seam-pinned box:
        detectors in `[round_start, round_end]` (including boundary slice
        `t == round_end`) are included, cut faults straddling
        `round_end - 1 -> round_end` are kept and owned, while intra-slice faults
        wholly inside `t == round_end` and faults extending past `round_end` are
        omitted.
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
        right_seam_pinned = bool(include_right_seam_slice)
        key = (
            round_start,
            round_end,
            commit_start,
            commit_end,
            pin_past,
            bool(pin_future_face),
            bool(own_past_seam),
            right_seam_pinned,
        )
        cached = self._window_cache.get(key)
        if cached is not None:
            return cached

        if right_seam_pinned and round_end < self.round_count:
            global_detectors = np.nonzero(
                (self.detector_rounds >= round_start) & (self.detector_rounds <= round_end)
            )[0].astype(np.int32)
        else:
            global_detectors = np.nonzero(
                (self.detector_rounds >= round_start) & (self.detector_rounds < round_end)
            )[0].astype(np.int32)
        detector_to_local = [-1] * self.detector_count
        for local_index, global_detector_id in enumerate(global_detectors.tolist()):
            detector_to_local[global_detector_id] = local_index
        detector_rounds = self._detector_rounds_list
        right_seam_local = (
            tuple(
                local_index
                for local_index, global_detector_id in enumerate(global_detectors.tolist())
                if detector_rounds[global_detector_id] == round_end
            )
            if (right_seam_pinned and round_end < self.round_count)
            else ()
        )

        # Merge distinct faults that collapse onto the same
        # (local_detectors, observables, owned, seam_detectors, is_past_seam) key.
        merged: dict[
            tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool], list
        ] = {}

        def _fault_merge_key(
            fault: FaultMechanism,
        ) -> tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool] | None:
            if pin_past and fault.round_min < round_start:
                return None
            if right_seam_pinned:
                if fault.round_min >= round_end or fault.round_max > round_end:
                    return None
            elif pin_future_face and fault.round_max >= round_end:
                return None
            fault_detectors = fault.detectors
            if len(fault_detectors) == 2:
                local_first = detector_to_local[fault_detectors[0]]
                local_second = detector_to_local[fault_detectors[1]]
                if local_first >= 0:
                    if local_second >= 0:
                        local_detectors: tuple[int, ...] = (
                            (local_first, local_second)
                            if local_first <= local_second
                            else (local_second, local_first)
                        )
                    else:
                        local_detectors = (local_first,)
                elif local_second >= 0:
                    local_detectors = (local_second,)
                else:
                    return None
            elif len(fault_detectors) == 1:
                local_first = detector_to_local[fault_detectors[0]]
                if local_first < 0:
                    return None
                local_detectors = (local_first,)
            else:
                mapped_detectors = [
                    detector_to_local[detector_id]
                    for detector_id in fault_detectors
                    if detector_to_local[detector_id] >= 0
                ]
                if not mapped_detectors:
                    return None
                mapped_detectors.sort()
                local_detectors = tuple(mapped_detectors)

            if own_past_seam:
                is_past_seam = fault.round_min < commit_start <= fault.round_max
                owned = (commit_start <= fault.round_min < commit_end) or is_past_seam
            else:
                is_past_seam = False
                owned = commit_start <= fault.round_min < commit_end
            observables = fault.observables if owned else ()
            if owned:
                if right_seam_pinned:
                    if own_past_seam and fault.round_min < commit_start:
                        seam_detectors = tuple(
                            sorted(
                                detector_id
                                for detector_id in fault_detectors
                                if detector_rounds[detector_id] < commit_start
                            )
                        )
                    else:
                        seam_detectors = ()
                elif own_past_seam:
                    if fault.round_max >= commit_end or fault.round_min < commit_start:
                        seam_detectors = tuple(
                            sorted(
                                detector_id
                                for detector_id in fault_detectors
                                if detector_rounds[detector_id] >= commit_end
                                or detector_rounds[detector_id] < commit_start
                            )
                        )
                    else:
                        seam_detectors = ()
                elif fault.round_max >= commit_end:
                    seam_detectors = tuple(
                        sorted(
                            detector_id
                            for detector_id in fault_detectors
                            if detector_rounds[detector_id] >= commit_end
                        )
                    )
                else:
                    seam_detectors = ()
            else:
                seam_detectors = ()
            return (local_detectors, observables, owned, seam_detectors, is_past_seam)

        min_round_start = (
            max(0, round_start) if pin_past else max(0, round_start - self._max_fault_span)
        )
        min_round_end = min(self.round_count, round_end)
        for round_bucket in range(min_round_start, min_round_end):
            for fault in self._faults_by_round_min[round_bucket]:
                if fault.round_max < round_start:
                    continue
                merge_key = _fault_merge_key(fault)
                if merge_key is None:
                    continue
                crosses_buffer = ((not right_seam_pinned) and fault.round_max >= round_end) or (
                    (not pin_past) and fault.round_min < round_start
                )
                entry = merged.get(merge_key)
                if entry is None:
                    merged[merge_key] = [fault.probability, crosses_buffer]
                else:
                    old_probability = entry[0]
                    new_probability = fault.probability
                    entry[0] = old_probability * (1.0 - new_probability) + new_probability * (
                        1.0 - old_probability
                    )
                    if crosses_buffer:
                        entry[1] = True

        column_by_merge_key = {merge_key: column for column, merge_key in enumerate(merged)}
        hyper_min_round_start = max(0, round_start - self._max_hyper_span)
        hyper_min_round_end = min(self.round_count, round_end)

        def _build_correlated_errors(
            bound_column_by_key: dict[
                tuple[tuple[int, ...], tuple[int, ...], bool, tuple[int, ...], bool], int
            ] = column_by_merge_key,
            bound_start_round: int = hyper_min_round_start,
            bound_end_round: int = hyper_min_round_end,
        ) -> tuple[tuple[float, tuple[int, ...]], ...]:
            correlated_merged: dict[tuple[int, ...], float] = {}
            for round_bucket in range(bound_start_round, bound_end_round):
                for hyperedge_probability, components in self._hyperedges_by_round_min[
                    round_bucket
                ]:
                    column_list: list[int] = []
                    for component in components:
                        merge_key = _fault_merge_key(component)
                        if merge_key is not None:
                            column_index = bound_column_by_key.get(merge_key)
                            if column_index is not None:
                                column_list.append(column_index)
                    if not column_list:
                        continue
                    column_key = tuple(sorted(set(column_list)))
                    old_probability = correlated_merged.get(column_key)
                    if old_probability is None:
                        correlated_merged[column_key] = hyperedge_probability
                    else:
                        correlated_merged[column_key] = old_probability * (
                            1.0 - hyperedge_probability
                        ) + hyperedge_probability * (1.0 - old_probability)
            return tuple(
                (probability, column_key) for column_key, probability in correlated_merged.items()
            )

        detector_count = len(global_detectors)
        fault_count = len(merged)
        rows: list[int] = []
        cols: list[int] = []
        observable_matrix = np.zeros((self.observable_count, fault_count), dtype=np.uint8)
        owned_observable_matrix = np.zeros((self.observable_count, fault_count), dtype=np.uint8)
        owned_mask = np.zeros(fault_count, dtype=bool)
        past_seam_mask = np.zeros(fault_count, dtype=np.uint8) if own_past_seam else None
        buffer_boundary_edges = np.zeros(fault_count, dtype=np.uint8)
        priors = np.zeros(fault_count, dtype=np.float64)
        weights = np.zeros(fault_count, dtype=np.float64)
        endpoint_a = np.full(fault_count, -1, dtype=np.int32)
        endpoint_b = np.full(fault_count, -1, dtype=np.int32)
        seam_table: list[tuple[int, ...]] = []
        graphlike = True

        for column, (
            (local_detectors, observables, owned, seam_detectors, is_past_seam),
            (probability, crosses_buffer),
        ) in enumerate(merged.items()):
            for row_index in local_detectors:
                rows.append(row_index)
                cols.append(column)
            if len(local_detectors) == 1:
                endpoint_a[column] = local_detectors[0]
                endpoint_b[column] = -1
            elif len(local_detectors) == 2:
                endpoint_a[column] = local_detectors[0]
                endpoint_b[column] = local_detectors[1]
            else:
                graphlike = False
                endpoint_a[column] = local_detectors[0]
                endpoint_b[column] = local_detectors[1]
            clamped_probability = min(max(probability, 1e-12), 1.0 - 1e-12)
            priors[column] = clamped_probability
            weights[column] = math.log((1.0 - clamped_probability) / clamped_probability)
            owned_mask[column] = owned
            if past_seam_mask is not None and is_past_seam:
                past_seam_mask[column] = 1
            seam_table.append(seam_detectors)
            if crosses_buffer and len(local_detectors) == 1:
                buffer_boundary_edges[column] = 1
            for observable_index in observables:
                if 0 <= observable_index < self.observable_count:
                    observable_matrix[observable_index, column] = 1
                    if owned:
                        owned_observable_matrix[observable_index, column] = 1

        data = np.ones(len(rows), dtype=np.uint8)
        check = scipy.sparse.csc_matrix(
            (data, (rows, cols)), shape=(detector_count, fault_count), dtype=np.uint8
        )
        left_seam_set: set[int] = set()
        right_seam_set: set[int] = set()
        for column, seam_detectors in enumerate(seam_table):
            if owned_mask[column] and seam_detectors:
                for global_detector_id in seam_detectors:
                    if detector_rounds[global_detector_id] < commit_start:
                        left_seam_set.add(global_detector_id)
                    elif detector_rounds[global_detector_id] >= commit_end:
                        right_seam_set.add(global_detector_id)
        if right_seam_pinned:
            for local_index in right_seam_local:
                right_seam_set.add(int(global_detectors[local_index]))
        window_coordinates = self.detector_coordinates[global_detectors].copy()
        window_coordinates.setflags(write=False)
        window_model = WindowErrorModel(
            detector_count=detector_count,
            observable_count=self.observable_count,
            fault_count=fault_count,
            round_start=round_start,
            round_end=round_end,
            commit_start=commit_start,
            commit_end=commit_end,
            global_detector_ids=global_detectors,
            check_matrix=check,
            observable_matrix=observable_matrix,
            owned_observable_matrix=owned_observable_matrix,
            fault_is_owned=owned_mask,
            buffer_boundary_edges=buffer_boundary_edges,
            priors=priors,
            weights=weights,
            endpoint_a=endpoint_a,
            endpoint_b=endpoint_b,
            is_graphlike=graphlike,
            owned_seam_detectors=tuple(seam_table),
            correlated_errors=(),
            past_seam_fault_mask=past_seam_mask,
            pin_past_face=pin_past,
            pin_future_face=bool(pin_future_face),
            include_right_seam_slice=right_seam_pinned,
            left_seam_detector_ids=tuple(sorted(left_seam_set)),
            right_seam_detector_ids=tuple(sorted(right_seam_set)),
            detector_coordinates=window_coordinates,
            _corr_builder=_build_correlated_errors,
        )
        self._window_cache[key] = window_model
        return window_model


def _extract_detector_coords_and_rounds(
    circuit: stim.Circuit,
    *,
    fold_final_layer: bool = False,
    round_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(detector_coordinates, integer_rounds)` for every DETECTOR in `circuit`."""
    coords = circuit.get_detector_coordinates()
    detector_count = circuit.num_detectors
    coord_dim = max((len(coordinate) for coordinate in coords.values()), default=1)
    coordinate_array = np.zeros((detector_count, coord_dim), dtype=np.float64)
    raw_timestamps = np.zeros(detector_count, dtype=np.float64)
    for detector_index in range(detector_count):
        coordinate = coords.get(detector_index)
        if coordinate:
            coordinate_array[detector_index, : len(coordinate)] = coordinate
            raw_timestamps[detector_index] = float(coordinate[-1])
    coordinate_array.setflags(write=False)
    unique_timestamps = np.unique(raw_timestamps)
    round_by_timestamp = {
        float(timestamp): round_index for round_index, timestamp in enumerate(unique_timestamps)
    }
    rounds = np.array(
        [round_by_timestamp[float(timestamp)] for timestamp in raw_timestamps], dtype=np.int32
    )
    if round_count is not None:
        if round_count < 1:
            raise ValueError(f"round_count must be >= 1, got {round_count!r}")
        if len(unique_timestamps) > round_count + 1:
            raise ValueError(
                f"circuit has {len(unique_timestamps)} detector layers, exceeding round_count + 1 "
                f"({round_count + 1})"
            )
        rounds = np.minimum(rounds, round_count - 1)
    elif fold_final_layer and len(unique_timestamps) >= 2:
        rounds = np.minimum(rounds, len(unique_timestamps) - 2)
    return coordinate_array, rounds


def _parse_dem_faults(
    dem: stim.DetectorErrorModel, detector_rounds: np.ndarray
) -> tuple[tuple[FaultMechanism, ...], tuple[tuple[float, tuple[FaultMechanism, ...]], ...]]:
    """Flatten a Stim DEM into decomposed graphlike faults & preserved `^` hyperedges."""
    faults: list[FaultMechanism] = []
    hyperedges: list[tuple[float, tuple[FaultMechanism, ...]]] = []
    flat = dem.flattened()
    for instruction in flat:
        if instruction.type != "error":
            continue
        probability = float(instruction.args_copy()[0])
        if probability <= 0.0:
            continue
        # Split on separator targets (^) while preserving component grouping
        component_detectors: list[int] = []
        component_observables: list[int] = []
        instruction_components: list[FaultMechanism] = []

        def _flush(
            detector_list: list[int],
            observable_list: list[int],
            bound_probability: float = probability,
            out_components: list[FaultMechanism] = instruction_components,
        ) -> None:
            if not detector_list:
                return
            rounds = [int(detector_rounds[detector_id]) for detector_id in detector_list]
            mechanism = FaultMechanism(
                probability=bound_probability,
                detectors=tuple(sorted(set(detector_list))),
                observables=tuple(sorted(set(observable_list))),
                round_min=min(rounds),
                round_max=max(rounds),
            )
            faults.append(mechanism)
            out_components.append(mechanism)

        for target in instruction.targets_copy():
            if target.is_separator():
                _flush(component_detectors, component_observables)
                component_detectors = []
                component_observables = []
            elif target.is_relative_detector_id():
                component_detectors.append(int(target.val))
            elif target.is_logical_observable_id():
                component_observables.append(int(target.val))
        _flush(component_detectors, component_observables)
        if instruction_components:
            hyperedges.append((probability, tuple(instruction_components)))
    return tuple(faults), tuple(hyperedges)


class TimingCatalog:
    """Zero-Stim lightweight catalog for timing/queueing trace evaluation in `System`.

    Drives all real `ShotRunner` / `WindowExecutor` / `DecodeHierarchy` / `DecoderPool` /
    `Channel` / `RoundRetention` / `PauliFrame` paths without constructing or slicing a
    circuit-level DEM sparse check matrix.
    """

    def __init__(
        self,
        *,
        round_count: int,
        distance: int = 3,
        bits_per_round: int | None = None,
        observable_count: int = 1,
        batch_timing_rounds: bool = True,
    ) -> None:
        if round_count <= 0:
            raise ValueError(f"round_count must be > 0, got {round_count!r}")
        if distance <= 0:
            raise ValueError(f"distance must be > 0, got {distance!r}")
        self.round_count = int(round_count)
        self.distance = int(distance)
        self.bits_per_round = (
            int(bits_per_round)
            if bits_per_round is not None
            else max(1, self.distance * self.distance - 1)
        )
        if self.bits_per_round <= 0:
            raise ValueError(f"bits_per_round must be >= 1, got {self.bits_per_round!r}")
        self.detector_count = 0
        self.observable_count = max(1, int(observable_count))
        self.batch_timing_rounds = bool(batch_timing_rounds)
        self.detector_coordinates = np.zeros((0, 3), dtype=np.float64)
        self.detector_coordinates.setflags(write=False)
        self._window_cache: dict[
            tuple[int, int, int, int, bool, bool, bool, bool], WindowErrorModel
        ] = {}

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_window_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._window_cache = {}

    @property
    def num_rounds(self) -> int:
        """Total QPU rounds in this timing trace."""
        return self.round_count

    @property
    def num_observables(self) -> int:
        """Logical observable count."""
        return self.observable_count

    def round_detector_indices(self, round_idx: int) -> tuple[int, ...]:
        """Timing-only catalog has no Stim detectors."""
        del round_idx
        return ()

    def slice_window(
        self,
        round_start: int,
        round_end: int,
        commit_start: int | None = None,
        commit_end: int | None = None,
        *,
        pin_past_face: bool | None = None,
        pin_future_face: bool = False,
        own_past_seam: bool = False,
        include_right_seam_slice: bool = False,
    ) -> WindowErrorModel:
        """Return a cached lightweight `WindowErrorModel` with exact round/seam metadata."""
        effective_commit_start = round_start if commit_start is None else commit_start
        effective_commit_end = round_end if commit_end is None else commit_end
        pin_past = (
            bool(pin_past_face)
            if pin_past_face is not None
            else (round_start > 0 and round_start == effective_commit_start)
        )
        right_pinned = bool(include_right_seam_slice)
        key = (
            round_start,
            round_end,
            effective_commit_start,
            effective_commit_end,
            pin_past,
            bool(pin_future_face),
            bool(own_past_seam),
            right_pinned,
        )
        cached = self._window_cache.get(key)
        if cached is not None:
            return cached
        empty_csc = scipy.sparse.csc_matrix((0, 0), dtype=np.uint8)
        empty_observables = np.zeros((self.observable_count, 0), dtype=np.uint8)
        empty_uint8 = np.zeros(0, dtype=np.uint8)
        empty_float64 = np.zeros(0, dtype=np.float64)
        empty_int32 = np.zeros(0, dtype=np.int32)
        left_ids = (
            (effective_commit_start,) if (own_past_seam and effective_commit_start > 0) else ()
        )
        right_ids = (effective_commit_end,) if (effective_commit_end < self.round_count) else ()
        window_model = WindowErrorModel(
            detector_count=0,
            observable_count=self.observable_count,
            fault_count=0,
            round_start=round_start,
            round_end=round_end,
            commit_start=effective_commit_start,
            commit_end=effective_commit_end,
            global_detector_ids=empty_int32,
            check_matrix=empty_csc,
            observable_matrix=empty_observables,
            owned_observable_matrix=empty_observables,
            fault_is_owned=np.zeros(0, dtype=bool),
            buffer_boundary_edges=empty_uint8,
            priors=empty_float64,
            weights=empty_float64,
            endpoint_a=empty_int32,
            endpoint_b=empty_int32,
            is_graphlike=True,
            owned_seam_detectors=(),
            correlated_errors=(),
            past_seam_fault_mask=None,
            pin_past_face=pin_past,
            pin_future_face=bool(pin_future_face),
            include_right_seam_slice=right_pinned,
            left_seam_detector_ids=left_ids,
            right_seam_detector_ids=right_ids,
            detector_coordinates=self.detector_coordinates,
        )
        self._window_cache[key] = window_model
        return window_model
