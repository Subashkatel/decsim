"""Soft-output and confidence estimators for hierarchical QEC decoding.

Implements:
- ComplementaryGap (Gidney 2312.04522; Toshio 2510.25222; Lee 2510.05795)
- ClusterGap (Meister 2405.07433 C walk + Mishima 2605.14637 window-aware STCG)
- ExtraClusterGap (Kishi 2602.03336 Alg. 1 & Theorems 1-2 C extra growth)
- ClusterQNorm (Lee 2510.05795; ADaPT 2605.01149 O(1)-in-k alpha-norm Q)
- ArgumentReweight (Xie 2601.17757 decoder-agnostic 2-pass reliability check)
- OracleConfidence (ideal/differ/needed limit-study oracle)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from decsim.core.engine import FRIDGE_CLOCK_250MHZ, Clock, us_to_ticks
from decsim.core.interfaces import DecodeJob, DecodeResult, SoftConfidence
from decsim.decoders.timing import HeliosFpgaCycleModel
from decsim.decoders.union_find import cluster_gap_c, extra_cluster_growth_c


class ComplementaryGap:
    """Forced-logical-class complementary gap |w(1) - w(0)| (Gidney 2312.04522)."""

    method = "complementary_gap"

    def __init__(
        self,
        decoder: Any,
        *,
        walk_us: float = 0.0,
    ) -> None:
        self.decoder = decoder
        self.walk_ticks = us_to_ticks(walk_us)

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Run forced solves for logical classes 0 and 1 and compute |w1 - w0|."""
        del result
        weights: list[float] = []
        for cls in (0, 1):
            forced_job = DecodeJob(
                stream_id=job.stream_id,
                window_id=job.window_id,
                syndrome=job.syndrome,
                num_rounds=job.num_rounds,
                window_model=job.window_model,
                forced_logical_class=cls,
                weight_overlay=job.weight_overlay,
                prior_weights=job.prior_weights,
            )
            res = self.decoder.decode(forced_job)
            if res.forced_class_weight is None:
                return SoftConfidence(score=0.0, method=self.method, compute_ticks=self.walk_ticks)
            weights.append(res.forced_class_weight)
        w_min = min(weights)
        if math.isinf(w_min):
            return SoftConfidence(score=0.0, method=self.method, compute_ticks=self.walk_ticks)
        w_max = max(weights)
        return SoftConfidence(
            score=w_max - w_min,
            method=self.method,
            decoded_weight=w_min,
            complementary_weight=w_max,
            compute_ticks=self.walk_ticks,
        )


class ClusterGap:
    """Meister (2405.07433) cluster gap + Mishima (2605.14637) window-aware STCG."""

    method = "cluster_gap"

    def __init__(
        self,
        *,
        window_aware: bool = False,
        walk_us: float = 0.0,
    ) -> None:
        self.window_aware = window_aware
        self.walk_ticks = us_to_ticks(walk_us)

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Walk the Union-Find quotient graph in C (cluster_gap.c)."""
        del job
        ev = result.cluster_evidence
        if ev is None or not result.converged:
            return SoftConfidence(score=0.0, method=self.method, compute_ticks=self.walk_ticks)
        gap = cluster_gap_c(ev, closes_buffer_boundary=self.window_aware)
        return SoftConfidence(
            score=gap,
            method="window_aware_cluster_gap" if self.window_aware else self.method,
            compute_ticks=self.walk_ticks,
        )


def extra_growth_limit_ticks(growth_limit_nats: float, weight_step: float) -> int:
    """Ticks to reach growth limit; ceil preserves Kishi (2602.03336) Theorem 2."""
    if growth_limit_nats < 0:
        raise ValueError(f"growth_limit_nats must be >= 0, got {growth_limit_nats}")
    if weight_step <= 0:
        raise ValueError(f"weight_step must be > 0, got {weight_step}")
    return int(math.ceil(growth_limit_nats / weight_step))


class ExtraClusterGap:
    """Kishi et al. (2602.03336) Algorithm 1 extra-cluster growth confidence."""

    method = "extra_cluster_gap"

    def __init__(
        self,
        *,
        growth_limit_nats: float,
        timing: HeliosFpgaCycleModel | None = None,
        clock: Clock = FRIDGE_CLOCK_250MHZ,
    ) -> None:
        self.growth_limit_nats = float(growth_limit_nats)
        self.timing = timing or HeliosFpgaCycleModel(clock=clock)

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Continue UF growth in C up to limit; charge exact Helios extra cycles."""
        del job
        ev = result.cluster_evidence
        if ev is None or not result.converged:
            return SoftConfidence(score=0.0, method=self.method)
        limit_ticks = extra_growth_limit_ticks(self.growth_limit_nats, ev.weight_step)
        gap, extra_steps = extra_cluster_growth_c(ev, limit_ticks)
        cycles = self.timing.extra_growth_cycles(extra_steps)
        return SoftConfidence(
            score=gap,
            method=self.method,
            compute_ticks=self.timing.clock.cycles_to_ticks(cycles),
        )


class ClusterQNorm:
    """Cluster LLR alpha-norm Q (Lee 2510.05795; ADaPT 2605.01149).

    Scales as O(1) in logical qubit count k (avoiding 2^k complementary-gap
    blowup on multi-logical-qubit qLDPC/BB codes). Lower Q means higher
    confidence; returns `score = 1 / (1 + Q)` in (0, 1] so higher = more
    confident consistently across all ConfidenceSignal implementations.
    """

    method = "cluster_q_norm"

    def __init__(self, *, alpha: float = 2.0, compute_us: float = 0.0) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.compute_ticks = us_to_ticks(compute_us)

    def raw_q(self, job: DecodeJob, result: DecodeResult) -> float:
        """Compute scale-invariant cluster alpha-norm Q >= 0."""
        model = job.window_model
        edges = result.physical_edges
        if model is None or edges is None or not np.any(edges):
            return 0.0
        eff_w = (
            np.asarray(job.prior_weights, dtype=np.float64)
            if job.prior_weights is not None
            else model.apply_overlay(job.weight_overlay)
        )
        selected_w = np.maximum(0.0, eff_w[edges.astype(bool)])
        max_w = float(np.max(eff_w)) if eff_w.size > 0 else 0.0
        if max_w <= 0:
            return 0.0
        return float((np.sum(selected_w**self.alpha) ** (1.0 / self.alpha)) / max_w)

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Return confidence score `1 / (1 + Q)` in (0, 1] (higher = more confident)."""
        q = self.raw_q(job, result)
        return SoftConfidence(
            score=1.0 / (1.0 + q),
            method=self.method,
            compute_ticks=self.compute_ticks,
        )


class ArgumentReweight:
    """Decoder-agnostic 2-pass prior-reweighting check (Xie et al. 2601.17757).

    Re-runs the decoder after non-uniformly penalizing the edges selected by
    pass 1 (multiplying selected-edge weights by `1 / beta` > 1 so competing
    low-margin logical paths can flip pass 2's decision). Agrees (`+inf`) if
    logical flips stay invariant, disagrees (`0.0`) when the solution sits near
    a decision boundary.
    """

    method = "argument_reweight"

    def __init__(
        self,
        decoder: Any,
        *,
        beta: float = 0.5,
    ) -> None:
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta!r}")
        self.decoder = decoder
        self.beta = float(beta)

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Penalize pass-1 selected edges (or non-uniformly warp weights) & re-decode."""
        model = job.window_model
        if model is None:
            return SoftConfidence(score=1.0, method=self.method)
        base_w = (
            np.asarray(job.prior_weights, dtype=np.float64).copy()
            if job.prior_weights is not None
            else model.apply_overlay(job.weight_overlay).copy()
        )
        if result.physical_edges is not None and np.any(result.physical_edges):
            mask = result.physical_edges.astype(bool)
            # Non-uniformly penalize pass-1 edges so competing logical classes can overtake
            base_w[mask] = base_w[mask] / self.beta
        else:
            # Non-linear power warp when decoder omits physical edges
            base_w = np.power(np.maximum(base_w, 1e-6), self.beta)
        alt_job = DecodeJob(
            stream_id=job.stream_id,
            window_id=job.window_id,
            syndrome=job.syndrome,
            num_rounds=job.num_rounds,
            window_model=model,
            prior_weights=base_w,
        )
        alt_res = self.decoder.decode(alt_job)
        agree = alt_res.logical_flips == result.logical_flips
        return SoftConfidence(
            score=float("inf") if agree else 0.0,
            method=self.method,
            compute_ticks=alt_res.service_ticks,
        )


class OracleConfidence:
    """Limit-study oracle comparing L1 flips against a reference decoder or truth."""

    method = "oracle"

    def __init__(
        self,
        *,
        reference_decoder: Any | None = None,
        true_flips_by_window: dict[tuple[Any, int], tuple[int, ...]] | None = None,
    ) -> None:
        self.reference_decoder = reference_decoder
        self.true_flips_by_window = true_flips_by_window or {}

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Return +inf if L1 matches reference/truth, else 0.0."""
        key = (job.stream_id, job.window_id)
        if key in self.true_flips_by_window:
            ok = result.logical_flips == self.true_flips_by_window[key]
            return SoftConfidence(score=math.inf if ok else 0.0, method=self.method)
        if self.reference_decoder is not None:
            ref = self.reference_decoder.decode(job)
            ok = result.logical_flips == ref.logical_flips
            return SoftConfidence(score=math.inf if ok else 0.0, method=self.method)
        return SoftConfidence(score=math.inf, method=self.method)
