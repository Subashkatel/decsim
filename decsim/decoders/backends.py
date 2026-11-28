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
from typing import Any

import numpy as np
import scipy.sparse

from decsim.decoders.union_find.binding import decode_union_find_checked
from decsim.dem.model import WindowErrorModel
from decsim.engine import ns_to_ticks
from decsim.interfaces import DecodeJob, DecodeResult, EdgeWeightOverlay, SoftConfidence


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
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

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
    return tuple(int(x) for x in flips)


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
            pw = np.asarray(job.prior_weights, dtype=np.float64)
            overrides = tuple(
                (int(i), max(0.0, float(pw[i]))) for i in range(min(pw.size, model.fault_count))
            )
            overlay = EdgeWeightOverlay(edge_weight_overrides=overrides)
        selected, evidence, c_conv = decode_union_find_checked(
            model,
            job.syndrome,
            weight_step=self.weight_step,
            overlay=overlay,
            uniform_weights=self.uniform_weights and job.prior_weights is None,
            check_residual=bool(model.is_graphlike),
        )
        if c_conv is None:
            syn_u8 = np.asarray(job.syndrome, dtype=np.uint8)
            residual = (syn_u8 ^ ((model.check_matrix @ selected) % 2)) & 1
            converged = not bool(residual.any())
        else:
            converged = c_conv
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
        pm = importlib.import_module("pymatching")
        check = model.check_matrix.copy()
        plain = pm.Matching.from_check_matrix(
            check,
            weights=weights,
            error_probabilities=model.priors,
            merge_strategy="smallest-weight",
        )
        # Build forced-class matching graph if single owned observable stays graphlike
        forced = None
        owned_row = model.owned_observable_row(0)
        if model.observable_count == 1 and owned_row.any():
            col_w = np.asarray(check.sum(axis=0)).ravel()
            if int((col_w + owned_row).max(initial=0)) <= 2:
                ext_check = scipy.sparse.vstack(
                    [check, scipy.sparse.csc_matrix(owned_row.reshape(1, -1))],
                    format="csc",
                )
                forced = pm.Matching.from_check_matrix(
                    ext_check,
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
        syn = np.asarray(job.syndrome, dtype=np.uint8)
        use_custom_w = job.weight_overlay is not None or job.prior_weights is not None
        if use_custom_w:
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
                selected = plain.decode(syn)
                return DecodeResult(
                    logical_flips=_owned_flips(model, selected),
                    physical_edges=selected,
                    forced_class_weight=None,
                )
            pinned = np.concatenate(
                [syn, np.array([int(job.forced_logical_class)], dtype=np.uint8)]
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
            selected, weight = plain.decode(syn, return_weight=True)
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
        pm = importlib.import_module("pymatching")
        dem = model.to_correlated_dem(weights_override=weights_override)
        return pm.Matching.from_detector_error_model(dem, enable_correlations=True)

    def _compile_seam(
        self,
        model: WindowErrorModel,
        *,
        weights_override: np.ndarray | None = None,
    ) -> tuple[Any, tuple[int, ...], tuple[int, ...]]:
        pm = importlib.import_module("pymatching")
        dem, left_ids, right_ids = model.to_correlated_seam_dem(weights_override=weights_override)
        matcher = pm.Matching.from_detector_error_model(dem, enable_correlations=True)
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

        syn = np.asarray(job.syndrome, dtype=np.uint8)
        has_overlay = job.weight_overlay is not None and bool(
            job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
        )
        use_custom_w = job.prior_weights is not None or has_overlay

        if self.seam_observable_mode:
            if use_custom_w:
                eff_w = (
                    np.asarray(job.prior_weights, dtype=np.float64)
                    if job.prior_weights is not None
                    else model.apply_overlay(job.weight_overlay)
                )
                matcher, left_ids, right_ids = self._compile_seam(model, weights_override=eff_w)
            else:
                cached_seam = self._cache.get(model)
                if cached_seam is None:
                    cached_seam = self._compile_seam(model)
                    self._cache.put(model, cached_seam)
                matcher, left_ids, right_ids = cached_seam
            try:
                pred, weight = matcher.decode(syn, return_weight=True, enable_correlations=True)
            except ValueError:
                return DecodeResult(
                    logical_flips=tuple(0 for _ in range(model.observable_count)),
                    physical_edges=None,
                    converged=False,
                    seam_flips={"left": frozenset(), "right": frozenset()},
                )
            n_obs = model.observable_count
            pred_arr = np.asarray(pred, dtype=np.uint8).ravel()
            flips = tuple(int(pred_arr[i]) & 1 if i < pred_arr.size else 0 for i in range(n_obs))
            r_len = len(right_ids)
            right_set = frozenset(
                right_ids[j]
                for j in range(r_len)
                if (n_obs + j) < pred_arr.size and (int(pred_arr[n_obs + j]) & 1)
            )
            l_off = n_obs + r_len
            left_set = frozenset(
                left_ids[j]
                for j in range(len(left_ids))
                if (l_off + j) < pred_arr.size and (int(pred_arr[l_off + j]) & 1)
            )
            return DecodeResult(
                logical_flips=flips,
                physical_edges=None,
                converged=True,
                forced_class_weight=float(weight),
                seam_flips={"left": left_set, "right": right_set},
            )
        eff_w = (
            np.asarray(job.prior_weights, dtype=np.float64)
            if job.prior_weights is not None
            else model.apply_overlay(job.weight_overlay)
        )
        if use_custom_w:
            matcher = self._compile(model, weights_override=eff_w)
        else:
            matcher = self._cache.get(model)
            if matcher is None:
                matcher = self._compile(model)
                self._cache.put(model, matcher)

        try:
            pred = matcher.decode(syn, enable_correlations=True)
        except ValueError:
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(model.observable_count)),
                physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
                converged=False,
            )
        selected = np.zeros(model.fault_count, dtype=np.uint8)
        n_copy = min(len(pred), model.fault_count)
        selected[:n_copy] = np.asarray(pred[:n_copy], dtype=np.uint8)
        weight = float(np.dot(selected, eff_w)) if eff_w.size == selected.size else 0.0
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=True,
            forced_class_weight=weight,
        )


def _effective_channel_probs(model: WindowErrorModel, job: DecodeJob) -> np.ndarray | None:
    """Convert job.prior_weights or job.weight_overlay into channel probabilities."""
    if job.prior_weights is not None:
        w = np.clip(np.asarray(job.prior_weights, dtype=np.float64), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(w)), 1e-12, 1.0 - 1e-12)
    if job.weight_overlay is not None and (
        job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
    ):
        w = np.clip(model.apply_overlay(job.weight_overlay), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(w)), 1e-12, 1.0 - 1e-12)
    return None


def _empty_window_result(model: WindowErrorModel, syn: np.ndarray) -> DecodeResult:
    """Return trivial DecodeResult for empty (0-detector or 0-fault) window models."""
    return DecodeResult(
        logical_flips=tuple(0 for _ in range(model.observable_count)),
        physical_edges=np.zeros(model.fault_count, dtype=np.uint8),
        converged=not bool(syn.any()),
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
        syn = np.asarray(job.syndrome, dtype=np.uint8)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syn)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            dec = self._build(model, custom_probs.tolist())
        else:
            dec = self._cache.get(model)
            if dec is None:
                safe_priors = np.clip(model.priors, 1e-12, 1.0 - 1e-12).tolist()
                dec = self._build(model, safe_priors)
                self._cache.put(model, dec)
        selected = np.asarray(dec.decode(syn), dtype=np.uint8)
        # In `ldpc >= 2`, `dec.converge` reflects BP-only convergence BEFORE OSD/LSD.
        # Verify actual syndrome satisfaction H @ e == s (mod 2).
        residual = (syn ^ ((model.check_matrix @ selected) % 2)) & 1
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
            ldpc_mod = importlib.import_module("ldpc.bposd_decoder")
        except ImportError as exc:
            raise ImportError(
                "BPOSDDecoder requires optional `ldpc>=2.0` (`pip install '.[ldpc]'`)"
            ) from exc
        return ldpc_mod.BpOsdDecoder(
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
            ldpc_mod = importlib.import_module("ldpc.bplsd_decoder")
        except ImportError as exc:
            raise ImportError(
                "BPLSDDecoder requires optional `ldpc>=2.0` (`pip install '.[ldpc]'`)"
            ) from exc
        return ldpc_mod.BpLsdDecoder(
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
        syn = np.asarray(job.syndrome, dtype=np.uint8)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syn)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            bp_mod = importlib.import_module("ldpc.bp_decoder")
            bp = bp_mod.BpDecoder(
                model.check_matrix,
                error_channel=custom_probs.tolist(),
                max_iter=self.max_bp_iters,
                bp_method="minimum_sum",
            )
        else:
            bp = self._bp_cache.get(model)
            if bp is None:
                bp_mod = importlib.import_module("ldpc.bp_decoder")
                bp = bp_mod.BpDecoder(
                    model.check_matrix,
                    error_channel=np.clip(model.priors, 1e-12, 1.0 - 1e-12).tolist(),
                    max_iter=self.max_bp_iters,
                    bp_method="minimum_sum",
                )
                self._bp_cache.put(model, bp)
        selected = np.asarray(bp.decode(syn), dtype=np.uint8)
        if bool(getattr(bp, "converge", False)):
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
        llrs = np.asarray(getattr(bp, "log_prob_ratios", model.weights), dtype=np.float64)
        # Preserve negative LLRs (p > 0.5 posterior beliefs) supported natively by PyMatching
        steered_w = np.clip(llrs, -100.0, 100.0)
        steered_job = DecodeJob(
            stream_id=job.stream_id,
            window_id=job.window_id,
            syndrome=syn,
            num_rounds=job.num_rounds,
            window_model=model,
            prior_weights=steered_w,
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

    def _build_decoder(self, rb: Any, model: WindowErrorModel, priors: np.ndarray) -> Any:
        return rb.RelayDecoderF64(
            model.check_matrix.tocsr(),
            error_priors=np.clip(priors, 1e-12, 0.5),
            pre_iter=self.pre_iter,
            num_sets=self.num_sets,
        )

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `relay_bp` package with LRU caching and convergence check."""
        try:
            rb = importlib.import_module("relay_bp")
        except ImportError as exc:
            raise ImportError(
                "RelayBPDecoder requires optional `relay-bp` (`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("RelayBPDecoder requires job.window_model")
        syn = np.asarray(job.syndrome, dtype=np.uint8) & np.uint8(1)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syn)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            dec = self._build_decoder(rb, model, custom_probs)
        else:
            dec = self._cache.get(model)
            if dec is None:
                dec = self._build_decoder(rb, model, model.priors)
                self._cache.put(model, dec)
        selected = np.asarray(dec.decode(syn), dtype=np.uint8)
        residual = (model.check_matrix @ selected) % 2
        converged = bool(np.array_equal(residual, syn))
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

        p_arr = model.priors if priors is None else priors
        dem = stim.DetectorErrorModel()
        h = model.check_matrix.tocsc()
        for col in range(model.fault_count):
            dets = h.indices[h.indptr[col] : h.indptr[col + 1]]
            obs = np.flatnonzero(model.owned_observable_matrix[:, col])
            targets = [stim.target_relative_detector_id(int(d)) for d in dets]
            targets.extend(stim.target_logical_observable_id(int(o)) for o in obs)
            if targets:
                p_val = min(max(float(p_arr[col]), 1e-12), 0.499999)
                dem.append("error", p_val, targets)
        return dem

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `tesseract_decoder` package."""
        try:
            td = importlib.import_module("tesseract_decoder.tesseract")
        except ImportError as exc:
            raise ImportError(
                "TesseractDecoder requires optional `tesseract-decoder` "
                "(`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("TesseractDecoder requires job.window_model")
        syn = np.asarray(job.syndrome, dtype=bool)
        if model.detector_count == 0 or model.fault_count == 0:
            return _empty_window_result(model, syn)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            cfg = td.TesseractConfig(
                dem=self._compile_dem(model, custom_probs),
                det_beam=self.det_beam,
                pqlimit=self.pqlimit,
            )
            dec = cfg.compile_decoder()
        else:
            dec = self._cache.get(model)
            if dec is None:
                cfg = td.TesseractConfig(
                    dem=self._compile_dem(model),
                    det_beam=self.det_beam,
                    pqlimit=self.pqlimit,
                )
                dec = cfg.compile_decoder()
                self._cache.put(model, dec)
        raw = dec.decode(syn)
        if isinstance(raw, (int, np.integer)):
            pred_mask = int(raw)
            flips = tuple((pred_mask >> i) & 1 for i in range(model.observable_count))
        else:
            arr = np.asarray(raw, dtype=np.uint8).ravel()
            flips = tuple(
                int(arr[i]) & 1 if i < arr.size else 0 for i in range(model.observable_count)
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
        return tuple(k for k in self._records if k not in self._used_keys)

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
        last_res: DecodeResult | None = None

        for idx, stage in enumerate(self.stages):
            res = stage.decode(current_job)
            last_res = res
            total_ticks += res.service_ticks
            is_last = idx + 1 >= len(self.stages)
            solved = res.converged and not res.escalated
            passed_residual = res.residual_syndrome is not None and not np.array_equal(
                res.residual_syndrome, current_job.syndrome
            )
            # Only accumulate flips when stage solved, is final, or emitted a true residual!
            # On a failed non-residual fallback, discard stage's failed guess so downstream
            # re-decodes the unmodified syndrome cleanly without corrupting parity.
            if res.logical_flips and (solved or is_last or passed_residual):
                if total_flips is None:
                    total_flips = list(res.logical_flips)
                else:
                    total_flips = [
                        (a ^ b) for a, b in zip(total_flips, res.logical_flips, strict=True)
                    ]
            if solved:
                return DecodeResult(
                    logical_flips=tuple(total_flips or ()),
                    physical_edges=res.physical_edges,
                    converged=True,
                    confidence=res.confidence,
                    cluster_evidence=res.cluster_evidence,
                    service_ticks=total_ticks,
                    tier_name=res.tier_name,
                    seam_flips=res.seam_flips,
                    metadata=res.metadata,
                )
            if not is_last:
                total_ticks += self.transfer_ticks
                next_syn = res.residual_syndrome if passed_residual else current_job.syndrome
                current_job = DecodeJob(
                    stream_id=current_job.stream_id,
                    window_id=current_job.window_id,
                    syndrome=next_syn,
                    num_rounds=current_job.num_rounds,
                    window_model=current_job.window_model,
                    prior_weights=(
                        res.updated_weights
                        if res.updated_weights is not None
                        else current_job.prior_weights
                    ),
                    weight_overlay=current_job.weight_overlay,
                    forced_logical_class=current_job.forced_logical_class,
                )

        assert last_res is not None
        return DecodeResult(
            logical_flips=tuple(total_flips or ()),
            physical_edges=last_res.physical_edges,
            converged=last_res.converged,
            confidence=last_res.confidence,
            service_ticks=total_ticks,
            seam_flips=last_res.seam_flips,
            metadata=last_res.metadata,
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
        self._infer_fn = infer_fn

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Return logical-bit-only prediction with deterministic latency."""
        if self._infer_fn is not None:
            flips, score = self._infer_fn(job)
            return DecodeResult(
                logical_flips=flips,
                physical_edges=None,
                converged=True,
                confidence=SoftConfidence(score=score, method="neural_margin"),
                service_ticks=self.latency_ticks,
            )
        if self._inner is not None:
            ref = self._inner.decode(job)
            return DecodeResult(
                logical_flips=ref.logical_flips,
                physical_edges=None,
                converged=ref.converged,
                confidence=ref.confidence or SoftConfidence(score=10.0, method="neural_margin"),
                service_ticks=self.latency_ticks,
            )
        n_obs = job.window_model.observable_count if job.window_model else 1
        return DecodeResult(
            logical_flips=tuple(0 for _ in range(n_obs)),
            physical_edges=None,
            converged=True,
            confidence=SoftConfidence(score=10.0, method="neural_margin"),
            service_ticks=self.latency_ticks,
        )


def _member_error_weight(res: DecodeResult, model: WindowErrorModel | None) -> float:
    """Log-odds weight of a member's selected physical error set (smaller = more likely)."""
    if not res.converged:
        return math.inf
    if res.physical_edges is not None and model is not None:
        if res.physical_edges.size == model.weights.size:
            return float(np.dot(res.physical_edges.astype(np.float64), model.weights))
    if res.forced_class_weight is not None and math.isfinite(res.forced_class_weight):
        return float(res.forced_class_weight)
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
        first_idx: dict[tuple[int, ...], int] = {}
        for idx, res in enumerate(results):
            pred = res.logical_flips
            counts[pred] = counts.get(pred, 0) + 1
            if pred not in first_idx:
                first_idx[pred] = idx
        best_pred = max(counts, key=lambda p: (counts[p], -first_idx[p]))
        chosen = results[first_idx[best_pred]]
        max_ticks = max((r.service_ticks for r in results), default=0)
        return chosen, max_ticks


class MostLikely:
    """Harmony most-likely pooling: pick member with smallest log-odds error weight."""

    name = "most_likely"

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the converged member with minimum log-odds error weight."""
        weights = [_member_error_weight(r, model) for r in results]
        best_i = min(range(len(results)), key=lambda i: (weights[i], i))
        max_ticks = max((r.service_ticks for r in results), default=0)
        return results[best_i], max_ticks


class SumLikelihood:
    """Harmony sum-likelihood pooling over logical outcome equivalence classes."""

    name = "sum_likelihood"

    def select(
        self, results: Sequence[DecodeResult], model: WindowErrorModel | None
    ) -> tuple[DecodeResult, int]:
        """Return the most likely member within the highest summed-likelihood class."""
        weights = [_member_error_weight(r, model) for r in results]
        finite_w = [w for w in weights if math.isfinite(w)]
        shift = min(finite_w) if finite_w else 0.0
        scores: dict[tuple[int, ...], float] = {}
        by_pred: dict[tuple[int, ...], list[int]] = {}
        for idx, (res, w) in enumerate(zip(results, weights, strict=True)):
            like = math.exp(-(w - shift)) if math.isfinite(w) else 0.0
            scores[res.logical_flips] = scores.get(res.logical_flips, 0.0) + like
            by_pred.setdefault(res.logical_flips, []).append(idx)
        best_pred = max(scores, key=lambda p: scores[p])
        best_i = min(by_pred[best_pred], key=lambda i: (weights[i], i))
        max_ticks = max((r.service_ticks for r in results), default=0)
        return results[best_i], max_ticks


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
        weights = [_member_error_weight(r, model) for r in results]
        order = sorted(range(len(results)), key=lambda i: (results[i].service_ticks, i))
        conv = [i for i in order if results[i].converged]
        if len(conv) >= self.count:
            first = conv[: self.count]
            best_i = min(first, key=lambda i: (weights[i], i))
            ticks = results[first[-1]].service_ticks
            return results[best_i], ticks
        pool = conv if conv else list(range(len(results)))
        best_i = min(pool, key=lambda i: (weights[i], i))
        max_ticks = max((r.service_ticks for r in results), default=0)
        return results[best_i], max_ticks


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
        results = [dec.decode(job) for dec in self.decoders]
        chosen, pooled_ticks = self.pooling.select(results, job.window_model)

        # Consensus agreement fraction in [0, 1] for hierarchical escalation
        counts: dict[tuple[int, ...], int] = {}
        for r in results:
            counts[r.logical_flips] = counts.get(r.logical_flips, 0) + 1
        majority_count = max(counts.values())
        agreement = majority_count / len(results)
        conf = SoftConfidence(score=agreement, method="ensemble_agreement")

        if self.dissent_decoder is not None and agreement < 1.0:
            dissent_res = self.dissent_decoder.decode(job)
            total_ticks = max((r.service_ticks for r in results), default=0) + (
                dissent_res.service_ticks
            )
            return DecodeResult(
                logical_flips=dissent_res.logical_flips,
                physical_edges=dissent_res.physical_edges,
                converged=dissent_res.converged,
                confidence=conf,
                service_ticks=total_ticks,
                forced_class_weight=dissent_res.forced_class_weight,
                seam_flips=dissent_res.seam_flips,
                metadata=dissent_res.metadata,
            )

        return DecodeResult(
            logical_flips=chosen.logical_flips,
            physical_edges=chosen.physical_edges,
            converged=chosen.converged,
            confidence=conf,
            service_ticks=pooled_ticks,
            cluster_evidence=chosen.cluster_evidence,
            forced_class_weight=chosen.forced_class_weight,
            seam_flips=chosen.seam_flips,
            metadata=chosen.metadata,
        )
