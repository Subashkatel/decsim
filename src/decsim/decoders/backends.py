"""Lazy-loading QEC decoder backends, PipelineDecoder (GARI++), and NeuralProxy.

All heavy optional libraries (pymatching, ldpc, beliefmatching, relay_bp,
tesseract_decoder) are imported lazily on first decode so `import decsim` stays
sub-millisecond and never triggers eager matplotlib/scipy bloat.
"""

from __future__ import annotations

import collections
import importlib
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from decsim.decoders.union_find import decode_union_find_checked

if TYPE_CHECKING:
    from decsim.workloads.dem import WindowErrorModel
from decsim.core.engine import ns_to_ticks
from decsim.core.interfaces import DecodeJob, DecodeResult, EdgeWeightOverlay, SoftConfidence


class _ModelLruCache:
    """Bounded content-digest LRU cache immune to CPython GC `id(model)` reuse."""

    def __init__(self, maxsize: int = 256) -> None:
        self._maxsize = max(1, int(maxsize))
        self._store: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def __getstate__(self) -> dict[str, Any]:
        # Drop non-picklable C++ matcher objects (PyMatching, LDPC, Tesseract) on pickle
        return {"_maxsize": self._maxsize}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._maxsize = int(state.get("_maxsize", 256))
        self._store = collections.OrderedDict()

    def get(self, model: WindowErrorModel) -> Any | None:
        key = model.content_digest()
        cached_value = self._store.get(key)
        if cached_value is not None:
            self._store.move_to_end(key)
        return cached_value

    def put(self, model: WindowErrorModel, value: Any) -> None:
        key = model.content_digest()
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._maxsize:
            self._store.popitem(last=False)


def _owned_flips(model: WindowErrorModel, selected: np.ndarray) -> tuple[int, ...]:
    if model.observable_count == 0:
        return ()
    flips = (model.owned_observable_matrix @ selected) % 2
    return tuple(int(bit) for bit in flips)


class UnionFindDecoder:
    """Weighted (or unweighted Helios) C Union-Find decoder (1709.06218; 2301.08419)."""

    name = "union_find"

    def __init__(self, *, weight_step: float = 0.5, uniform_weights: bool = False) -> None:
        if weight_step <= 0:
            raise ValueError(f"weight_step must be > 0, got {weight_step}")
        self.weight_step = float(weight_step)
        self.uniform_weights = bool(uniform_weights)

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using compiled union_find.c and attach ClusterGrowthEvidence."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("UnionFindDecoder requires job.window_model")
        overlay = job.weight_overlay
        if job.prior_weights is not None:
            prior_weights = np.asarray(job.prior_weights, dtype=np.float64)
            overrides = tuple(
                (int(index), max(0.0, float(prior_weights[index])))
                for index in range(min(prior_weights.size, model.fault_count))
            )
            overlay = EdgeWeightOverlay(edge_weight_overrides=overrides)
        selected, evidence, c_converged = decode_union_find_checked(
            model,
            job.syndrome,
            weight_step=self.weight_step,
            overlay=overlay,
            uniform_weights=self.uniform_weights and job.prior_weights is None,
            check_residual=bool(model.is_graphlike),
        )
        if c_converged is None:
            syndrome_uint8 = np.asarray(job.syndrome, dtype=np.uint8)
            residual = (syndrome_uint8 ^ ((model.check_matrix @ selected) % 2)) & 1
            converged = not bool(residual.any())
        else:
            converged = c_converged
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=converged,
            cluster_evidence=evidence,
        )


class PyMatchingDecoder:
    """Minimum-Weight Perfect Matching via PyMatching (Sparse Blossom 2303.15933).

    Supports both plain decoding and forced-logical-class solves (Gidney
    2312.04522; Lee 2510.05795) using `model.owned_observable_row(0)` so
    unowned buffer faults never leak into complementary-gap calculations.
    """

    name = "pymatching"

    def __init__(self, *, correlated: bool = False) -> None:
        self.correlated = correlated
        self._cache = _ModelLruCache()
        self._corr_delegate: CorrelatedPyMatchingDecoder | None = (
            CorrelatedPyMatchingDecoder() if correlated else None
        )

    def _compile(
        self, model: WindowErrorModel, weights: np.ndarray
    ) -> tuple[Any, Any | None, np.ndarray]:
        pymatching_module = importlib.import_module("pymatching")
        check = model.check_matrix.copy()
        plain = pymatching_module.Matching.from_check_matrix(
            check,
            weights=weights,
            error_probabilities=model.priors,
            merge_strategy="smallest-weight",
        )
        # Build forced-class matching graph if single owned observable stays graphlike
        forced = None
        owned_row = model.owned_observable_row(0)
        if model.observable_count == 1 and owned_row.any():
            column_weights = np.asarray(check.sum(axis=0)).ravel()
            if int((column_weights + owned_row).max(initial=0)) <= 2:
                import scipy.sparse

                extended_check = scipy.sparse.vstack(
                    [check, scipy.sparse.csc_matrix(owned_row.reshape(1, -1))],
                    format="csc",
                )
                forced = pymatching_module.Matching.from_check_matrix(
                    extended_check,
                    weights=weights,
                    error_probabilities=model.priors,
                    merge_strategy="smallest-weight",
                )
        return plain, forced, owned_row

    def _weights_for(self, model: WindowErrorModel) -> np.ndarray:
        return model.weights

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode one window (plain or pinned to `job.forced_logical_class`)."""
        if self._corr_delegate is not None and job.forced_logical_class is None:
            return self._corr_delegate.decode(job)
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("PyMatchingDecoder requires job.window_model")
        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        use_custom_weights = job.weight_overlay is not None or job.prior_weights is not None
        if use_custom_weights:
            weights = (
                np.asarray(job.prior_weights, dtype=np.float64)
                if job.prior_weights is not None
                else model.apply_overlay(job.weight_overlay)
            )
            plain, forced, _ = self._compile(model, weights)
        else:
            entry = self._cache.get(model)
            if entry is None:
                entry = self._compile(model, self._weights_for(model))
                self._cache.put(model, entry)
            plain, forced, _ = entry

        if job.forced_logical_class is not None:
            if forced is None:
                selected = plain.decode(syndrome)
                return DecodeResult(
                    logical_flips=_owned_flips(model, selected),
                    physical_edges=selected,
                    forced_class_weight=None,
                )
            pinned = np.concatenate(
                [syndrome, np.array([int(job.forced_logical_class)], dtype=np.uint8)]
            )
            try:
                selected, weight = forced.decode(pinned, return_weight=True)
                return DecodeResult(
                    logical_flips=_owned_flips(model, selected),
                    physical_edges=selected,
                    forced_class_weight=float(weight),
                )
            except ValueError:
                return DecodeResult(
                    logical_flips=(int(job.forced_logical_class),),
                    physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
                    converged=False,
                    forced_class_weight=math.inf,
                )

        try:
            selected, weight = plain.decode(syndrome, return_weight=True)
            return DecodeResult(
                logical_flips=_owned_flips(model, selected),
                physical_edges=selected,
                converged=True,
                forced_class_weight=float(weight),
            )
        except ValueError:
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(model.observable_count)),
                physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
                converged=False,
            )


class UnweightedPyMatchingDecoder(PyMatchingDecoder):
    """Weight-oblivious MWPM baseline: uniform unit weight (1.0) on every edge."""

    name = "unweighted_pymatching"

    def _weights_for(self, model: WindowErrorModel) -> np.ndarray:
        return np.ones(model.fault_count, dtype=np.float64)


class CorrelatedPyMatchingDecoder:
    """Two-pass Fowler correlated MWPM via PyMatching `enable_correlations=True`.

    Preserves Stim DEM `^`-separator hyperedge correlation pairs in
    `WindowErrorModel.to_correlated_dem()` (Fowler arXiv:1310.0863): pass 1
    matches on marginal graphlike weights, reweights correlated partner edges
    given pass-1 matches, and pass 2 re-matches to suppress Y-error/hook-error
    logical failures on circuit-level `SD6`/`SI1000` noise.
    """

    name = "correlated_pymatching"

    def __init__(self, *, seam_observable_mode: bool = False) -> None:
        self.seam_observable_mode = bool(seam_observable_mode)
        self._cache = _ModelLruCache()
        self._forced_fallback = PyMatchingDecoder()

    def _compile(
        self,
        model: WindowErrorModel,
        *,
        weights_override: np.ndarray | None = None,
    ) -> Any:
        pymatching_module = importlib.import_module("pymatching")
        dem = model.to_correlated_dem(weights_override=weights_override)
        return pymatching_module.Matching.from_detector_error_model(dem, enable_correlations=True)

    def _compile_seam(
        self,
        model: WindowErrorModel,
        *,
        weights_override: np.ndarray | None = None,
    ) -> tuple[Any, tuple[int, ...], tuple[int, ...]]:
        pymatching_module = importlib.import_module("pymatching")
        dem, left_ids, right_ids = model.to_correlated_seam_dem(weights_override=weights_override)
        matcher = pymatching_module.Matching.from_detector_error_model(
            dem, enable_correlations=True
        )
        return matcher, left_ids, right_ids

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Run two-pass correlated MWPM on `job.window_model` (honoring overlays & priors)."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("CorrelatedPyMatchingDecoder requires job.window_model")
        if model.detector_count == 0 or model.fault_count == 0:
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(model.observable_count)),
                physical_edges=None
                if self.seam_observable_mode
                else np.zeros(model.fault_count, dtype=np.uint8),
                converged=True,
                forced_class_weight=0.0,
                seam_flips={"left": frozenset(), "right": frozenset()}
                if self.seam_observable_mode
                else None,
            )
        if job.forced_logical_class is not None:
            return self._forced_fallback.decode(job)

        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        has_overlay = job.weight_overlay is not None and bool(
            job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
        )
        use_custom_weights = job.prior_weights is not None or has_overlay

        if self.seam_observable_mode:
            if use_custom_weights:
                effective_weights = (
                    np.asarray(job.prior_weights, dtype=np.float64)
                    if job.prior_weights is not None
                    else model.apply_overlay(job.weight_overlay)
                )
                matcher, left_ids, right_ids = self._compile_seam(
                    model, weights_override=effective_weights
                )
            else:
                cached_seam = self._cache.get(model)
                if cached_seam is None:
                    cached_seam = self._compile_seam(model)
                    self._cache.put(model, cached_seam)
                matcher, left_ids, right_ids = cached_seam
            try:
                prediction, weight = matcher.decode(
                    syndrome, return_weight=True, enable_correlations=True
                )
            except ValueError:
                return DecodeResult(
                    logical_flips=tuple(0 for _ in range(model.observable_count)),
                    physical_edges=None,
                    converged=False,
                    seam_flips={"left": frozenset(), "right": frozenset()},
                )
            observable_count = model.observable_count
            prediction_array = np.asarray(prediction, dtype=np.uint8).ravel()
            flips = tuple(
                int(prediction_array[index]) & 1 if index < prediction_array.size else 0
                for index in range(observable_count)
            )
            right_count = len(right_ids)
            right_set = frozenset(
                right_ids[offset]
                for offset in range(right_count)
                if (observable_count + offset) < prediction_array.size
                and (int(prediction_array[observable_count + offset]) & 1)
            )
            left_offset = observable_count + right_count
            left_set = frozenset(
                left_ids[offset]
                for offset in range(len(left_ids))
                if (left_offset + offset) < prediction_array.size
                and (int(prediction_array[left_offset + offset]) & 1)
            )
            return DecodeResult(
                logical_flips=flips,
                physical_edges=None,
                converged=True,
                forced_class_weight=float(weight),
                seam_flips={"left": left_set, "right": right_set},
            )
        effective_weights = (
            np.asarray(job.prior_weights, dtype=np.float64)
            if job.prior_weights is not None
            else model.apply_overlay(job.weight_overlay)
        )
        if use_custom_weights:
            matcher = self._compile(model, weights_override=effective_weights)
        else:
            matcher = self._cache.get(model)
            if matcher is None:
                matcher = self._compile(model)
                self._cache.put(model, matcher)

        try:
            prediction = matcher.decode(syndrome, enable_correlations=True)
        except ValueError:
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(model.observable_count)),
                physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
                converged=False,
            )
        selected = np.zeros(model.fault_count, dtype=np.uint8)
        copy_count = min(len(prediction), model.fault_count)
        selected[:copy_count] = np.asarray(prediction[:copy_count], dtype=np.uint8)
        weight = (
            float(np.dot(selected, effective_weights))
            if effective_weights.size == selected.size
            else 0.0
        )
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=True,
            forced_class_weight=weight,
        )


def _effective_channel_probs(model: WindowErrorModel, job: DecodeJob) -> np.ndarray | None:
    """Convert job.prior_weights or job.weight_overlay into channel probabilities."""
    if job.prior_weights is not None:
        clamped_weights = np.clip(np.asarray(job.prior_weights, dtype=np.float64), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(clamped_weights)), 1e-12, 1.0 - 1e-12)
    if job.weight_overlay is not None and (
        job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
    ):
        clamped_weights = np.clip(model.apply_overlay(job.weight_overlay), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(clamped_weights)), 1e-12, 1.0 - 1e-12)
    return None


def _empty_window_result(model: WindowErrorModel, syndrome: np.ndarray) -> DecodeResult:
    """Return trivial DecodeResult for empty (0-detector or 0-fault) window models."""
    return DecodeResult(
        logical_flips=tuple(0 for _ in range(model.observable_count)),
        physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
        converged=not bool(syndrome.any()),
    )


class _LdpcBpDecoderBase:
    """Shared base for `ldpc`-backed BP+OSD and BP+LSD decoders."""

    name = "ldpc_bp"

    def __init__(self, *, max_iter: int, bp_method: str) -> None:
        if max_iter <= 0:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        self.max_iter = int(max_iter)
        self.bp_method = str(bp_method)
        self._cache = _ModelLruCache()

    def _build(self, model: WindowErrorModel, error_channel: list[float]) -> Any:
        raise NotImplementedError

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using lazy-imported `ldpc`, guarding 0-fault windows and checking H@e == s."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError(f"{type(self).__name__} requires job.window_model")
        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syndrome)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            decoder = self._build(model, custom_probs.tolist())
        else:
            decoder = self._cache.get(model)
            if decoder is None:
                safe_priors = np.clip(model.priors, 1e-12, 1.0 - 1e-12).tolist()
                decoder = self._build(model, safe_priors)
                self._cache.put(model, decoder)
        selected = np.asarray(decoder.decode(syndrome), dtype=np.uint8)
        # In `ldpc >= 2`, `decoder.converge` reflects BP-only convergence BEFORE OSD/LSD.
        # Verify actual syndrome satisfaction H @ e == s (mod 2).
        residual = (syndrome ^ ((model.check_matrix @ selected) % 2)) & 1
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=not bool(residual.any()),
        )


class BPOSDDecoder(_LdpcBpDecoderBase):
    """Belief Propagation + Ordered Statistics Decoding via `ldpc` (Panteleev 1904.02703)."""

    name = "bp_osd"

    def __init__(
        self,
        *,
        max_iter: int = 20,
        bp_method: str = "minimum_sum",
        osd_method: str = "osd_cs",
        osd_order: int = 2,
    ) -> None:
        if osd_order < 0:
            raise ValueError(f"osd_order must be >= 0, got {osd_order!r}")
        super().__init__(max_iter=max_iter, bp_method=bp_method)
        self.osd_method = str(osd_method)
        self.osd_order = int(osd_order)

    def _build(self, model: WindowErrorModel, error_channel: list[float]) -> Any:
        try:
            ldpc_module = importlib.import_module("ldpc.bposd_decoder")
        except ImportError as exc:
            raise ImportError(
                "BPOSDDecoder requires optional `ldpc>=2.0` (`pip install '.[ldpc]'`)"
            ) from exc
        return ldpc_module.BpOsdDecoder(
            model.check_matrix,
            error_channel=error_channel,
            max_iter=self.max_iter,
            bp_method=self.bp_method,
            osd_method=self.osd_method,
            osd_order=self.osd_order,
        )


class BPLSDDecoder(_LdpcBpDecoderBase):
    """Belief Propagation + Localized Statistics Decoding via `ldpc` (Hillmann 2406.18655)."""

    name = "bp_lsd"

    def __init__(
        self,
        *,
        max_iter: int = 30,
        bp_method: str = "minimum_sum",
        ms_scaling_factor: float = 0.625,
        lsd_method: str = "lsd_cs",
        lsd_order: int = 0,
    ) -> None:
        if lsd_order < 0:
            raise ValueError(f"lsd_order must be >= 0, got {lsd_order!r}")
        if ms_scaling_factor < 0.0:
            raise ValueError(f"ms_scaling_factor must be >= 0, got {ms_scaling_factor!r}")
        super().__init__(max_iter=max_iter, bp_method=bp_method)
        self.ms_scaling_factor = float(ms_scaling_factor)
        self.lsd_method = str(lsd_method)
        self.lsd_order = int(lsd_order)

    def _build(self, model: WindowErrorModel, error_channel: list[float]) -> Any:
        try:
            ldpc_module = importlib.import_module("ldpc.bplsd_decoder")
        except ImportError as exc:
            raise ImportError(
                "BPLSDDecoder requires optional `ldpc>=2.0` (`pip install '.[ldpc]'`)"
            ) from exc
        return ldpc_module.BpLsdDecoder(
            model.check_matrix,
            error_channel=error_channel,
            max_iter=self.max_iter,
            bp_method=self.bp_method,
            ms_scaling_factor=self.ms_scaling_factor,
            lsd_method=self.lsd_method,
            lsd_order=self.lsd_order,
        )


class BeliefMatchingDecoder:
    """Belief-Propagation-guided MWPM (Higgott et al., PRX 13, 031007, 2023)."""

    name = "belief_matching"

    def __init__(self, *, max_bp_iters: int = 10) -> None:
        self.max_bp_iters = max_bp_iters
        self._bp_cache = _ModelLruCache()
        self._mwpm = PyMatchingDecoder()

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Run BP to get posterior LLRs, then steer MWPM edge weights (honoring overlays)."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("BeliefMatchingDecoder requires job.window_model")
        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syndrome)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            bp_module = importlib.import_module("ldpc.bp_decoder")
            bp_decoder = bp_module.BpDecoder(
                model.check_matrix,
                error_channel=custom_probs.tolist(),
                max_iter=self.max_bp_iters,
                bp_method="minimum_sum",
            )
        else:
            bp_decoder = self._bp_cache.get(model)
            if bp_decoder is None:
                bp_module = importlib.import_module("ldpc.bp_decoder")
                bp_decoder = bp_module.BpDecoder(
                    model.check_matrix,
                    error_channel=np.clip(model.priors, 1e-12, 1.0 - 1e-12).tolist(),
                    max_iter=self.max_bp_iters,
                    bp_method="minimum_sum",
                )
                self._bp_cache.put(model, bp_decoder)
        selected = np.asarray(bp_decoder.decode(syndrome), dtype=np.uint8)
        if bool(getattr(bp_decoder, "converge", False)):
            return DecodeResult(
                logical_flips=_owned_flips(model, selected),
                physical_edges=selected,
                converged=True,
            )
        if not model.is_graphlike:
            # PyMatching fallback requires graphlike (<=2 detectors/fault) check matrices.
            return DecodeResult(
                logical_flips=_owned_flips(model, selected),
                physical_edges=selected,
                converged=False,
            )
        llrs = np.asarray(getattr(bp_decoder, "log_prob_ratios", model.weights), dtype=np.float64)
        # Preserve negative LLRs (p > 0.5 posterior beliefs) supported natively by PyMatching
        steered_weights = np.clip(llrs, -100.0, 100.0)
        steered_job = DecodeJob(
            stream_id=job.stream_id,
            window_id=job.window_id,
            syndrome=syndrome,
            num_rounds=job.num_rounds,
            window_model=model,
            prior_weights=steered_weights,
            forced_logical_class=job.forced_logical_class,
        )
        return self._mwpm.decode(steered_job)


class RelayBPDecoder:
    """Optional IBM Relay-BP backend (arXiv:2506.01779; falls back clearly if absent)."""

    name = "relay_bp"

    def __init__(self, *, pre_iter: int = 80, num_sets: int = 60) -> None:
        self.pre_iter = pre_iter
        self.num_sets = num_sets
        self._cache = _ModelLruCache()

    def _build_decoder(
        self, relay_bp_module: Any, model: WindowErrorModel, priors: np.ndarray
    ) -> Any:
        return relay_bp_module.RelayDecoderF64(
            model.check_matrix.tocsr(),
            error_priors=np.clip(priors, 1e-12, 0.5),
            pre_iter=self.pre_iter,
            num_sets=self.num_sets,
        )

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `relay_bp` package with LRU caching and convergence check."""
        try:
            relay_bp_module = importlib.import_module("relay_bp")
        except ImportError as exc:
            raise ImportError(
                "RelayBPDecoder requires optional `relay-bp` (`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("RelayBPDecoder requires job.window_model")
        syndrome = np.asarray(job.syndrome, dtype=np.uint8) & np.uint8(1)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syndrome)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            decoder = self._build_decoder(relay_bp_module, model, custom_probs)
        else:
            decoder = self._cache.get(model)
            if decoder is None:
                decoder = self._build_decoder(relay_bp_module, model, model.priors)
                self._cache.put(model, decoder)
        selected = np.asarray(decoder.decode(syndrome), dtype=np.uint8)
        residual = (model.check_matrix @ selected) % 2
        converged = bool(np.array_equal(residual, syndrome))
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=converged,
        )


class TesseractDecoder:
    """Optional Google Tesseract search decoder (arXiv:2503.10988)."""

    name = "tesseract"

    def __init__(self, *, det_beam: int = 15, pqlimit: int = 200_000) -> None:
        self.det_beam = det_beam
        self.pqlimit = pqlimit
        self._cache = _ModelLruCache()

    def _compile_dem(self, model: WindowErrorModel, priors: np.ndarray | None = None) -> Any:
        import stim

        prior_array = model.priors if priors is None else priors
        dem = stim.DetectorErrorModel()
        check_csc = model.check_matrix.tocsc()
        for column in range(model.fault_count):
            detector_indices = check_csc.indices[
                check_csc.indptr[column] : check_csc.indptr[column + 1]
            ]
            observable_indices = np.flatnonzero(model.owned_observable_matrix[:, column])
            targets = [
                stim.target_relative_detector_id(int(detector_id))
                for detector_id in detector_indices
            ]
            targets.extend(
                stim.target_logical_observable_id(int(observable_id))
                for observable_id in observable_indices
            )
            if targets:
                probability = min(max(float(prior_array[column]), 1e-12), 0.499999)
                dem.append("error", probability, targets)
        return dem

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `tesseract_decoder` package."""
        try:
            tesseract_module = importlib.import_module("tesseract_decoder.tesseract")
        except ImportError as exc:
            raise ImportError(
                "TesseractDecoder requires optional `tesseract-decoder` "
                "(`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("TesseractDecoder requires job.window_model")
        syndrome = np.asarray(job.syndrome, dtype=bool)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syndrome)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            config = tesseract_module.TesseractConfig(
                dem=self._compile_dem(model, custom_probs),
                det_beam=self.det_beam,
                pqlimit=self.pqlimit,
            )
            decoder = config.compile_decoder()
        else:
            decoder = self._cache.get(model)
            if decoder is None:
                config = tesseract_module.TesseractConfig(
                    dem=self._compile_dem(model),
                    det_beam=self.det_beam,
                    pqlimit=self.pqlimit,
                )
                decoder = config.compile_decoder()
                self._cache.put(model, decoder)
        raw_output = decoder.decode(syndrome)
        if isinstance(raw_output, (int, np.integer)):
            prediction_mask = int(raw_output)
            flips = tuple(
                (prediction_mask >> bit_index) & 1 for bit_index in range(model.observable_count)
            )
        else:
            raw_array = np.asarray(raw_output, dtype=np.uint8).ravel()
            flips = tuple(
                int(raw_array[bit_index]) & 1 if bit_index < raw_array.size else 0
                for bit_index in range(model.observable_count)
            )
        return DecodeResult(logical_flips=flips, converged=True)


class ReplayDecoder:
    """Deterministic trace-replay decoder returning recorded flips & latencies."""

    name = "replay"

    def __init__(
        self,
        records: dict[tuple[Any, int], tuple[tuple[int, ...], int]],
        *,
        default_ticks: int = 0,
    ) -> None:
        self._records = dict(records)
        self._default_ticks = default_ticks
        self._used_keys: set[tuple[Any, int]] = set()

    @property
    def unused_keys(self) -> tuple[tuple[Any, int], ...]:
        """Record keys never queried during replay."""
        return tuple(
            record_key for record_key in self._records if record_key not in self._used_keys
        )

    @property
    def unused_row_count(self) -> int:
        """Number of loaded records never consumed during replay."""
        return len(self._records) - len(self._used_keys)

    def reset_stats(self) -> None:
        """Reset consumed-key tracking for idempotent runs."""
        self._used_keys.clear()

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Look up recorded (logical_flips, service_ticks) for (stream_id, window_id)."""
        key = (job.stream_id, job.window_id)
        if key in self._records:
            self._used_keys.add(key)
            flips, ticks = self._records[key]
        else:
            flips, ticks = ((0,), self._default_ticks)
        return DecodeResult(
            logical_flips=flips,
            service_ticks=ticks,
            converged=True,
        )


class PipelineDecoder:
    """Composable multi-stage decoder combinator (GARI 2605.01035; pre-decoders).

    Chains stage 1 -> stage 2 (or arbitrary stages): if stage `k` does not
    converge or signals `escalated=True`, forwards `residual_syndrome` (XORing
    stage logical flips) and/or `updated_weights` (prior steering) to stage `k+1`,
    charging inter-stage transfer ticks.
    """

    name = "pipeline"

    def __init__(
        self,
        stages: Sequence[Any],
        *,
        inter_stage_transfer_ns: float = 0.0,
    ) -> None:
        if len(stages) < 2:
            raise ValueError("PipelineDecoder requires at least 2 stages")
        self.stages = tuple(stages)
        self.transfer_ticks = ns_to_ticks(inter_stage_transfer_ns)

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Execute stages sequentially, combining partial/residual logical flips."""
        current_job = job
        total_flips: list[int] | None = None
        total_ticks = 0
        last_result: DecodeResult | None = None

        for stage_index, stage in enumerate(self.stages):
            stage_result = stage.decode(current_job)
            last_result = stage_result
            total_ticks += stage_result.service_ticks
            is_last = stage_index + 1 >= len(self.stages)
            solved = stage_result.converged and not stage_result.escalated
            passed_residual = stage_result.residual_syndrome is not None and not np.array_equal(
                stage_result.residual_syndrome, current_job.syndrome
            )
            # Only accumulate flips when stage solved, is final, or emitted a true residual.
            # On a failed non-residual fallback, discard stage's failed guess so downstream
            # re-decodes the unmodified syndrome cleanly without corrupting parity.
            if stage_result.logical_flips and (solved or is_last or passed_residual):
                if total_flips is None:
                    total_flips = list(stage_result.logical_flips)
                else:
                    total_flips = [
                        (accumulated_bit ^ stage_bit)
                        for accumulated_bit, stage_bit in zip(
                            total_flips, stage_result.logical_flips, strict=True
                        )
                    ]
            if solved:
                return DecodeResult(
                    logical_flips=tuple(total_flips or ()),
                    physical_edges=stage_result.physical_edges,
                    converged=True,
                    confidence=stage_result.confidence,
                    cluster_evidence=stage_result.cluster_evidence,
                    service_ticks=total_ticks,
                    tier_name=stage_result.tier_name,
                    seam_flips=stage_result.seam_flips,
                    metadata=stage_result.metadata,
                )
            if not is_last:
                total_ticks += self.transfer_ticks
                next_syndrome = (
                    stage_result.residual_syndrome if passed_residual else current_job.syndrome
                )
                current_job = DecodeJob(
                    stream_id=current_job.stream_id,
                    window_id=current_job.window_id,
                    syndrome=next_syndrome,
                    num_rounds=current_job.num_rounds,
                    window_model=current_job.window_model,
                    prior_weights=(
                        stage_result.updated_weights
                        if stage_result.updated_weights is not None
                        else current_job.prior_weights
                    ),
                    weight_overlay=current_job.weight_overlay,
                    forced_logical_class=current_job.forced_logical_class,
                )

        assert last_result is not None
        return DecodeResult(
            logical_flips=tuple(total_flips or ()),
            physical_edges=last_result.physical_edges,
            converged=last_result.converged,
            confidence=last_result.confidence,
            service_ticks=total_ticks,
            seam_flips=last_result.seam_flips,
            metadata=last_result.metadata,
        )


class NeuralProxyDecoder:
    """Zero-ML-dependency neural decoder proxy (2601.09921; 2605.12046).

    Emits logical-bit-only outputs (no physical edges -> merge-free XOR across
    parallel windows as in Zhang et al. 2601.09921) with deterministic
    syndrome-independent FPGA/TPU latency (Yan et al. 2605.12046) and optional
    custom inference callback or underlying reference decoder.
    """

    name = "neural_proxy"

    def __init__(
        self,
        *,
        latency_ns: float = 770.0,
        inner_oracle: Any | None = None,
        infer_fn: Callable[[DecodeJob], tuple[tuple[int, ...], float]] | None = None,
    ) -> None:
        self.latency_ticks = ns_to_ticks(latency_ns)
        self._inner = inner_oracle
        self._infer_callback = infer_fn

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Return logical-bit-only prediction with deterministic latency."""
        if self._infer_callback is not None:
            flips, score = self._infer_callback(job)
            return DecodeResult(
                logical_flips=flips,
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=score, method="neural_margin"),
                service_ticks=self.latency_ticks,
            )
        if self._inner is not None:
            reference_result = self._inner.decode(job)
            return DecodeResult(
                logical_flips=reference_result.logical_flips,
                physical_edges=None,
                converged=reference_result.converged,
                confidence=reference_result.confidence
                or SoftConfidence(score=10.0, method="neural_margin"),
                service_ticks=self.latency_ticks,
            )
        observable_count = job.window_model.observable_count if job.window_model else 1
        return DecodeResult(
            logical_flips=tuple(0 for _ in range(observable_count)),
            physical_edges=None,
            converged=True,
            confidence=SoftConfidence(score=10.0, method="neural_margin"),
            service_ticks=self.latency_ticks,
        )


def _member_error_weight(result: DecodeResult, model: WindowErrorModel | None) -> float:
    """Log-odds weight of a member's selected physical error set (smaller = more likely)."""
    if not result.converged:
        return math.inf
    if result.physical_edges is not None and model is not None:
        if result.physical_edges.size == model.weights.size:
            return float(np.dot(result.physical_edges.astype(np.float64), model.weights))
    if result.forced_class_weight is not None and math.isfinite(result.forced_class_weight):
        return float(result.forced_class_weight)
    return 0.0


class Vote:
    """Harmony / Coset Ensemble majority-vote pooling (ties -> earliest listed member)."""

    name = "vote"

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the earliest member matching the majority logical prediction."""
        del model
        counts: dict[tuple[int, ...], int] = {}
        first_index_by_prediction: dict[tuple[int, ...], int] = {}
        for member_index, member_result in enumerate(results):
            prediction = member_result.logical_flips
            counts[prediction] = counts.get(prediction, 0) + 1
            if prediction not in first_index_by_prediction:
                first_index_by_prediction[prediction] = member_index
        best_prediction = max(
            counts,
            key=lambda prediction: (counts[prediction], -first_index_by_prediction[prediction]),
        )
        chosen = results[first_index_by_prediction[best_prediction]]
        max_ticks = max((member_result.service_ticks for member_result in results), default=0)
        return chosen, max_ticks


class MostLikely:
    """Harmony most-likely pooling: pick member with smallest log-odds error weight."""

    name = "most_likely"

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the converged member with minimum log-odds error weight."""
        weights = [_member_error_weight(member_result, model) for member_result in results]
        best_index = min(
            range(len(results)), key=lambda member_index: (weights[member_index], member_index)
        )
        max_ticks = max((member_result.service_ticks for member_result in results), default=0)
        return results[best_index], max_ticks


class SumLikelihood:
    """Harmony sum-likelihood pooling over logical outcome equivalence classes."""

    name = "sum_likelihood"

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the most likely member within the highest summed-likelihood class."""
        weights = [_member_error_weight(member_result, model) for member_result in results]
        finite_weights = [weight for weight in weights if math.isfinite(weight)]
        shift = min(finite_weights) if finite_weights else 0.0
        scores: dict[tuple[int, ...], float] = {}
        indices_by_prediction: dict[tuple[int, ...], list[int]] = {}
        for member_index, (member_result, weight) in enumerate(zip(results, weights, strict=True)):
            likelihood = math.exp(-(weight - shift)) if math.isfinite(weight) else 0.0
            scores[member_result.logical_flips] = (
                scores.get(member_result.logical_flips, 0.0) + likelihood
            )
            indices_by_prediction.setdefault(member_result.logical_flips, []).append(member_index)
        best_prediction = max(scores, key=lambda prediction: scores[prediction])
        best_index = min(
            indices_by_prediction[best_prediction],
            key=lambda member_index: (weights[member_index], member_index),
        )
        max_ticks = max((member_result.service_ticks for member_result in results), default=0)
        return results[best_index], max_ticks


class FirstConverged:
    """VibeLSD stop rule: wait for the first `count` converged members, then pick most likely."""

    name = "first_converged"

    def __init__(self, count: int = 1) -> None:
        if count < 1:
            raise ValueError(f"FirstConverged count must be >= 1, got {count!r}")
        self.count = count

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the most likely among the earliest `count` converged members."""
        weights = [_member_error_weight(member_result, model) for member_result in results]
        order = sorted(
            range(len(results)),
            key=lambda member_index: (results[member_index].service_ticks, member_index),
        )
        converged_indices = [
            member_index for member_index in order if results[member_index].converged
        ]
        if len(converged_indices) >= self.count:
            earliest_converged = converged_indices[: self.count]
            best_index = min(
                earliest_converged,
                key=lambda member_index: (weights[member_index], member_index),
            )
            ticks = results[earliest_converged[-1]].service_ticks
            return results[best_index], ticks
        candidate_pool = converged_indices if converged_indices else list(range(len(results)))
        best_index = min(
            candidate_pool, key=lambda member_index: (weights[member_index], member_index)
        )
        max_ticks = max((member_result.service_ticks for member_result in results), default=0)
        return results[best_index], max_ticks


class EnsembleDecoder:
    """Parallel decoder ensemble (Harmony 2401.12434; VibeLSD 2508.15743).

    Runs all `decoders` on each window, combines their outputs with `Vote`,
    `MostLikely`, `SumLikelihood`, or `FirstConverged`, attaches ensemble
    consensus agreement as `SoftConfidence(method="ensemble_agreement")`, and
    optionally invokes `dissent_decoder` whenever members disagree.
    """

    name = "ensemble"

    def __init__(
        self,
        decoders: Sequence[Any],
        *,
        pooling: Any = "most_likely",
        dissent_decoder: Any | None = None,
    ) -> None:
        if len(decoders) < 2:
            raise ValueError(f"EnsembleDecoder requires at least 2 decoders, got {len(decoders)}")
        self.decoders = tuple(decoders)
        if isinstance(pooling, str):
            pool_map: dict[str, Any] = {
                "vote": Vote(),
                "most_likely": MostLikely(),
                "sum_likelihood": SumLikelihood(),
                "first_converged": FirstConverged(count=1),
            }
            if pooling not in pool_map:
                raise ValueError(f"unknown pooling {pooling!r}; expected one of {sorted(pool_map)}")
            self.pooling = pool_map[pooling]
        else:
            self.pooling = pooling
        self.dissent_decoder = dissent_decoder

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Run all ensemble members and pool into one consensus-annotated DecodeResult."""
        results = [decoder.decode(job) for decoder in self.decoders]
        chosen, pooled_ticks = self.pooling.select(results, job.window_model)

        # Consensus agreement fraction in [0, 1] for hierarchical escalation
        counts: dict[tuple[int, ...], int] = {}
        for member_result in results:
            counts[member_result.logical_flips] = counts.get(member_result.logical_flips, 0) + 1
        majority_count = max(counts.values())
        agreement = majority_count / len(results)
        confidence = SoftConfidence(score=agreement, method="ensemble_agreement")

        if self.dissent_decoder is not None and agreement < 1.0:
            dissent_result = self.dissent_decoder.decode(job)
            total_ticks = max(
                (member_result.service_ticks for member_result in results), default=0
            ) + (dissent_result.service_ticks)
            return DecodeResult(
                logical_flips=dissent_result.logical_flips,
                physical_edges=dissent_result.physical_edges,
                converged=dissent_result.converged,
                confidence=confidence,
                service_ticks=total_ticks,
                forced_class_weight=dissent_result.forced_class_weight,
                seam_flips=dissent_result.seam_flips,
                metadata=dissent_result.metadata,
            )

        return DecodeResult(
            logical_flips=chosen.logical_flips,
            physical_edges=chosen.physical_edges,
            converged=chosen.converged,
            confidence=confidence,
            service_ticks=pooled_ticks,
            cluster_evidence=chosen.cluster_evidence,
            forced_class_weight=chosen.forced_class_weight,
            seam_flips=chosen.seam_flips,
            metadata=chosen.metadata,
        )
