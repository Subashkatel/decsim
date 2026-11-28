"""Delfosse's Lazy Decoder (arXiv:2001.11427 Algorithm 1 & Theorem 1).

A single-pass, locally parallel hard-decision L1 pre-decoder that resolves
isolated bulk pairs and unambiguous boundary half-edges. By Theorem 1 of
arXiv:2001.11427, whenever it succeeds (no lit vertex has lit degree >= 2,
no equal-weight observable tie, no zero-weight erasure ambiguity, and at most
1 isolated boundary singleton), it provably returns an optimal fault set.
Otherwise it signals escalation (`all_or_fallback`) or leaves ambiguous
singletons lit in `residual_syndrome` (`emit_residual_on_fail=True`).
"""

from __future__ import annotations

import numpy as np

from decsim.core.interfaces import DecodeJob, DecodeResult, SoftConfidence
from decsim.workloads.dem import WindowErrorModel


class LazyDecoder:
    """Delfosse (2001.11427) Algorithm 1 lazy pre-decoder / L1 decoder."""

    name = "lazy"

    def __init__(self, *, emit_residual_on_fail: bool = False) -> None:
        self.emit_residual_on_fail = emit_residual_on_fail

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Run Algorithm 1; mark `escalated=True` when unable to resolve locally."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("LazyDecoder requires job.window_model")
        syn_orig = np.asarray(job.syndrome, dtype=np.uint8)
        n_edge = model.fault_count
        selected = np.zeros(n_edge, dtype=np.uint8)

        lit_nodes = np.flatnonzero(syn_orig)
        if lit_nodes.size == 0:
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(model.observable_count)),
                physical_edges=selected,
                residual_syndrome=np.zeros_like(syn_orig),
                converged=True,
                confidence=SoftConfidence(score=float("inf"), method="lazy_exact"),
                escalated=False,
            )

        weights = (
            np.asarray(job.prior_weights, dtype=np.float64)
            if job.prior_weights is not None
            else model.apply_overlay(job.weight_overlay)
        )
        ep_a = model.endpoint_a
        ep_b = model.endpoint_b
        obs_mat = model.owned_observable_matrix

        # Escalate if zero-weight erasure overlay is active (2-hop 0-weight paths possible)
        has_zero_erasure = bool(
            job.weight_overlay is not None and len(job.weight_overlay.zero_weight_edges) > 0
        )

        best_bnd_edge: dict[int, int] = {}
        best_bnd_weight: dict[int, float] = {}
        best_pair_edge: dict[tuple[int, int], int] = {}
        best_pair_weight: dict[tuple[int, int], float] = {}
        lit_neighbors: dict[int, set[int]] = {int(u): set() for u in lit_nodes}
        ambiguous = has_zero_erasure

        for e in range(n_edge):
            u, v = int(ep_a[e]), int(ep_b[e])
            if u < 0:
                continue
            w = float(weights[e])
            if v < 0:
                if syn_orig[u]:
                    prev_w = best_bnd_weight.get(u)
                    if prev_w is None or w < prev_w - 1e-12:
                        best_bnd_weight[u] = w
                        best_bnd_edge[u] = e
                    elif abs(w - prev_w) <= 1e-12 and model.observable_count > 0:
                        if not np.array_equal(obs_mat[:, e], obs_mat[:, best_bnd_edge[u]]):
                            ambiguous = True
            elif syn_orig[u] and syn_orig[v]:
                a, b = (u, v) if u < v else (v, u)
                lit_neighbors[a].add(b)
                lit_neighbors[b].add(a)
                prev_w = best_pair_weight.get((a, b))
                if prev_w is None or w < prev_w - 1e-12:
                    best_pair_weight[(a, b)] = w
                    best_pair_edge[(a, b)] = e
                elif abs(w - prev_w) <= 1e-12 and model.observable_count > 0:
                    if not np.array_equal(obs_mat[:, e], obs_mat[:, best_pair_edge[(a, b)]]):
                        ambiguous = True

        for nbrs in lit_neighbors.values():
            if len(nbrs) >= 2:
                ambiguous = True
                break

        syn = syn_orig.copy()
        if not ambiguous:
            # Step 1: match isolated adjacent pairs {a, b} (deg_G_S == 1 each)
            for (a, b), e_idx in best_pair_edge.items():
                if not (syn[a] and syn[b]):
                    continue
                pair_w = best_pair_weight[(a, b)]
                if a in best_bnd_weight and b in best_bnd_weight:
                    if best_bnd_weight[a] + best_bnd_weight[b] <= pair_w + 1e-12:
                        ambiguous = True
                        break
                selected[e_idx] = 1
                syn[a] = 0
                syn[b] = 0

        if not ambiguous:
            # Step 2: check isolated singletons BEFORE mutating `selected`/`syn`
            # so ambiguous singletons (>= 2) stay lit in `residual_syndrome`!
            remaining_lit = [int(u) for u in lit_nodes if syn[int(u)]]
            if len(remaining_lit) >= 2:
                ambiguous = True
            elif len(remaining_lit) == 1:
                ui = remaining_lit[0]
                e_bnd = best_bnd_edge.get(ui)
                if e_bnd is None:
                    ambiguous = True
                else:
                    selected[e_bnd] = 1
                    syn[ui] = 0

        succeeded = (not ambiguous) and (not syn.any())
        if succeeded:
            obs = _logical_flips(model, selected)
            return DecodeResult(
                logical_flips=obs,
                physical_edges=selected,
                residual_syndrome=np.zeros_like(syn_orig),
                converged=True,
                confidence=SoftConfidence(score=float("inf"), method="lazy_exact"),
                escalated=False,
            )

        if self.emit_residual_on_fail:
            obs = _logical_flips(model, selected)
            return DecodeResult(
                logical_flips=obs,
                physical_edges=selected,
                residual_syndrome=syn,
                converged=False,
                confidence=SoftConfidence(score=0.0, method="lazy_residual"),
                escalated=True,
            )

        return DecodeResult(
            logical_flips=tuple(0 for _ in range(model.observable_count)),
            physical_edges=None,
            residual_syndrome=syn_orig,
            converged=False,
            confidence=SoftConfidence(score=0.0, method="lazy_fallback"),
            escalated=True,
        )

    def predecode(self, job: DecodeJob) -> DecodeResult:
        """PreDecoder protocol alias for `decode`."""
        return self.decode(job)


def _logical_flips(model: WindowErrorModel, selected: np.ndarray) -> tuple[int, ...]:
    if model.observable_count == 0:
        return ()
    flips = (model.owned_observable_matrix @ selected) % 2
    return tuple(int(x) for x in flips)
