"""Lazy-loading QEC decoder backends, PipelineDecoder (GARI++), and NeuralProxy.

All heavy optional libraries (pymatching, ldpc, beliefmatching, relay_bp,
tesseract_decoder) are imported lazily on first decode so `import decsim` stays
sub-millisecond and never triggers eager matplotlib/scipy bloat.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.sparse

from decsim.decoders.union_find.binding import decode_union_find
from decsim.dem.model import WindowErrorModel
from decsim.engine import ns_to_ticks
from decsim.interfaces import DecodeJob, DecodeResult, EdgeWeightOverlay, SoftConfidence


def _owned_flips(model: WindowErrorModel, selected: np.ndarray) -> tuple[int, ...]:
    if model.observable_count == 0:
        return ()
    flips = (model.owned_observable_matrix @ selected) % 2
    return tuple(int(x) for x in flips)


class UnionFindDecoder:
    """Weighted C Union-Find decoder (Delfosse & Nickerson 1709.06218; Helios)."""

    name = "union_find"

    def __init__(self, *, weight_step: float = 0.5) -> None:
        if weight_step <= 0:
            raise ValueError(f"weight_step must be > 0, got {weight_step}")
        self.weight_step = float(weight_step)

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
        selected, evidence = decode_union_find(
            model,
            job.syndrome,
            weight_step=self.weight_step,
            overlay=overlay,
        )
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=True,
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
        self._cache: dict[int, tuple[Any, Any | None, np.ndarray]] = {}

    def _compile(self, model: WindowErrorModel, weights: np.ndarray):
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

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode one window (plain or pinned to `job.forced_logical_class`)."""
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
            key = id(model)
            entry = self._cache.get(key)
            if entry is None:
                entry = self._compile(model, model.weights)
                self._cache[key] = entry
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


def _effective_channel_probs(model: WindowErrorModel, job: DecodeJob) -> np.ndarray | None:
    """Convert job.prior_weights or job.weight_overlay into channel probabilities."""
    if job.prior_weights is not None:
        w = np.clip(np.asarray(job.prior_weights, dtype=np.float64), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(w)), 1e-12, 0.5)
    if job.weight_overlay is not None and (
        job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
    ):
        w = np.clip(model.apply_overlay(job.weight_overlay), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(w)), 1e-12, 0.5)
    return None


class BPOSDDecoder:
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
        self.max_iter = max_iter
        self.bp_method = bp_method
        self.osd_method = osd_method
        self.osd_order = osd_order
        self._cache: dict[int, Any] = {}

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using lazy-imported `ldpc.BpOsdDecoder`, honoring overlays & priors."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("BPOSDDecoder requires job.window_model")
        syn = np.asarray(job.syndrome, dtype=np.uint8)
        custom_probs = _effective_channel_probs(model, job)
        if custom_probs is not None:
            ldpc_mod = importlib.import_module("ldpc.bposd_decoder")
            dec = ldpc_mod.BpOsdDecoder(
                model.check_matrix,
                error_channel=custom_probs.tolist(),
                max_iter=self.max_iter,
                bp_method=self.bp_method,
                osd_method=self.osd_method,
                osd_order=self.osd_order,
            )
        else:
            key = id(model)
            dec = self._cache.get(key)
            if dec is None:
                ldpc_mod = importlib.import_module("ldpc.bposd_decoder")
                dec = ldpc_mod.BpOsdDecoder(
                    model.check_matrix,
                    error_channel=model.priors.tolist(),
                    max_iter=self.max_iter,
                    bp_method=self.bp_method,
                    osd_method=self.osd_method,
                    osd_order=self.osd_order,
                )
                self._cache[key] = dec
        selected = np.asarray(dec.decode(syn), dtype=np.uint8)
        converged = bool(getattr(dec, "converge", True))
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=converged,
        )


class BeliefMatchingDecoder:
    """Belief-Propagation-guided MWPM (Higgott et al., PRX 13, 031007, 2023)."""

    name = "belief_matching"

    def __init__(self, *, max_bp_iters: int = 10) -> None:
        self.max_bp_iters = max_bp_iters
        self._bp_cache: dict[int, Any] = {}
        self._mwpm = PyMatchingDecoder()

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Run BP to get posterior LLRs, then steer MWPM edge weights (honoring overlays)."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("BeliefMatchingDecoder requires job.window_model")
        syn = np.asarray(job.syndrome, dtype=np.uint8)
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
            key = id(model)
            bp = self._bp_cache.get(key)
            if bp is None:
                bp_mod = importlib.import_module("ldpc.bp_decoder")
                bp = bp_mod.BpDecoder(
                    model.check_matrix,
                    error_channel=model.priors.tolist(),
                    max_iter=self.max_bp_iters,
                    bp_method="minimum_sum",
                )
                self._bp_cache[key] = bp
        selected = np.asarray(bp.decode(syn), dtype=np.uint8)
        if bool(getattr(bp, "converge", False)):
            return DecodeResult(
                logical_flips=_owned_flips(model, selected),
                physical_edges=selected,
                converged=True,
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

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `relay_bp` package."""
        try:
            rb = importlib.import_module("relay_bp")
        except ImportError as exc:
            raise ImportError(
                "RelayBPDecoder requires optional `relay-bp` (`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("RelayBPDecoder requires job.window_model")
        dec = rb.RelayDecoderF64(
            model.check_matrix.tocsr(),
            error_priors=model.priors,
            pre_iter=self.pre_iter,
            num_sets=self.num_sets,
        )
        selected = np.asarray(dec.decode(np.asarray(job.syndrome, dtype=np.uint8)), dtype=np.uint8)
        return DecodeResult(
            logical_flips=_owned_flips(model, selected),
            physical_edges=selected,
            converged=True,
        )


class TesseractDecoder:
    """Optional Google Tesseract search decoder (arXiv:2503.10988)."""

    name = "tesseract"

    def __init__(self, *, det_beam: int = 15, pqlimit: int = 200_000) -> None:
        self.det_beam = det_beam
        self.pqlimit = pqlimit
        self._cache: dict[int, Any] = {}

    def _compile_dem(self, model: WindowErrorModel) -> Any:
        import stim

        dem = stim.DetectorErrorModel()
        h = model.check_matrix.tocsc()
        for col in range(model.fault_count):
            dets = h.indices[h.indptr[col] : h.indptr[col + 1]]
            obs = np.flatnonzero(model.owned_observable_matrix[:, col])
            targets = [stim.target_relative_detector_id(int(d)) for d in dets]
            targets.extend(stim.target_logical_observable_id(int(o)) for o in obs)
            if targets:
                dem.append("error", float(model.priors[col]), targets)
        return dem

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode using optional `tesseract_decoder` package."""
        try:
            td = importlib.import_module("tesseract_decoder")
        except ImportError as exc:
            raise ImportError(
                "TesseractDecoder requires optional `tesseract-decoder` "
                "(`pip install '.[bb-decoders]'`)"
            ) from exc
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("TesseractDecoder requires job.window_model")
        key = id(model)
        dec = self._cache.get(key)
        if dec is None:
            cfg = td.TesseractConfig(
                dem=self._compile_dem(model),
                det_beam=self.det_beam,
                pqlimit=self.pqlimit,
            )
            dec = cfg.compile_decoder()
            self._cache[key] = dec
        syn = np.asarray(job.syndrome, dtype=bool)
        pred_mask = int(dec.decode(syn))
        flips = tuple((pred_mask >> i) & 1 for i in range(model.observable_count))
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

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Look up recorded (logical_flips, service_ticks) for (stream_id, window_id)."""
        flips, ticks = self._records.get(
            (job.stream_id, job.window_id), ((0,), self._default_ticks)
        )
        return DecodeResult(
            logical_flips=flips,
            service_ticks=ticks,
            converged=True,
        )


class PipelineDecoder:
    """Composable multi-stage decoder combinator (GARI++ 2611.12833; pre-decoders).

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
