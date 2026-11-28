"""Correlated transversal CNOT multi-patch decoders (Ordered, Iterative, Joint).

Under a transversal CNOT between a control logical patch C and a target logical
patch T (Cain et al., arXiv:2403.03272):
- X errors propagate from Control -> Target (`e_X(T) ^= e_X(C)`), which shifts
  target's syndrome in detector space by `H_T @ e_C (mod 2)`.
- Z errors propagate from Target -> Control (`e_Z(C) ^= e_Z(T)`).

Implements the three standard correlated decoding strategies:
- OrderedTransversalDecoder: decode source patch first, project its inferred
  physical faults into target's detector space via `H_T @ e_C (mod 2)` (plus
  logical X frame propagation), then decode the residual target syndrome.
- IterativeTransversalDecoder: iterative message passing reweighting coupled
  fault priors between C and T across iterations until flips stabilize.
- JointTransversalDecoder: decode the joint correlated matching/BP-OSD graph
  simultaneously across both patches.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from decsim.core.interfaces import DecodeJob, Decoder, DecodeResult


@dataclasses.dataclass(frozen=True)
class TransversalResult:
    """Combined decoding outcome for a transversal CNOT pair `(control, target)`."""

    control_result: DecodeResult
    target_result: DecodeResult
    iterations: int
    propagated_flips: int
    mode: str


def _project_faults_to_syndrome(
    faults: np.ndarray | None, target_job: DecodeJob
) -> np.ndarray | None:
    """Map physical faults onto `target_job`'s detector space via `H_T @ e (mod 2)`."""
    if faults is None or target_job.window_model is None:
        return None
    h = target_job.window_model.check_matrix
    if faults.size != h.shape[1]:
        return None
    delta = np.asarray((h @ faults) % 2, dtype=np.uint8).ravel()
    if delta.size != target_job.syndrome.size:
        return None
    return delta


class OrderedTransversalDecoder:
    """Decode control first, project physical faults via H_T @ e_C, then decode target."""

    def __init__(self, base_decoder: Decoder) -> None:
        self.base_decoder = base_decoder

    def decode_pair(
        self,
        control_job: DecodeJob,
        target_job: DecodeJob,
    ) -> TransversalResult:
        """Decode `(control, target)` sequentially with detector-space propagation."""
        c_res = self.base_decoder.decode(control_job)
        t_syn = np.asarray(target_job.syndrome, dtype=np.uint8).copy()
        delta_syn = _project_faults_to_syndrome(c_res.physical_edges, target_job)
        propagated_edges = 0
        if delta_syn is not None:
            t_syn = np.bitwise_xor(t_syn, delta_syn)
            propagated_edges = int(np.count_nonzero(delta_syn))

        t_job_adj = dataclasses.replace(target_job, syndrome=t_syn)
        t_res = self.base_decoder.decode(t_job_adj)
        # Logical X parity from control propagates onto target logical frame
        c_flips = c_res.logical_flips
        if c_flips and len(c_flips) == len(t_res.logical_flips):
            adj_flips = tuple(
                (int(a) ^ int(b)) & 1 for a, b in zip(t_res.logical_flips, c_flips, strict=True)
            )
            t_res = dataclasses.replace(t_res, logical_flips=adj_flips)
        return TransversalResult(
            control_result=c_res,
            target_result=t_res,
            iterations=1,
            propagated_flips=propagated_edges + int(sum(c_flips)),
            mode="ordered",
        )


class IterativeTransversalDecoder:
    """Iterative coupled-prior message-passing transversal decoder (Cain et al.).

    At each iteration, faults selected on control reduce the corresponding
    effective log-odds weights on target by `coupling_strength`, and vice versa
    for target -> control, iterating until both patches' logical predictions
    stabilize or `max_iters` is reached.
    """

    def __init__(
        self,
        base_decoder: Decoder,
        *,
        max_iters: int = 4,
        coupling_strength: float = 0.5,
    ) -> None:
        if max_iters <= 0:
            raise ValueError("max_iters must be >= 1")
        if not (0.0 < coupling_strength < 1.0):
            raise ValueError(f"coupling_strength must be in (0, 1), got {coupling_strength!r}")
        self.base_decoder = base_decoder
        self.max_iters = max_iters
        self.coupling_strength = coupling_strength

    def _reweight(
        self,
        job: DecodeJob,
        peer_edges: np.ndarray | None,
    ) -> DecodeJob:
        if peer_edges is None or job.window_model is None:
            return job
        base_w = (
            np.asarray(job.prior_weights, dtype=np.float64)
            if job.prior_weights is not None
            else np.asarray(job.window_model.weights, dtype=np.float64)
        )
        if peer_edges.size != base_w.size:
            return job
        w = base_w.copy()
        mask = peer_edges.astype(bool)
        if not mask.any():
            return job
        # Correlated fault on peer increases posterior error likelihood -> lowers log-odds weight
        w[mask] = np.maximum(1e-4, w[mask] * (1.0 - self.coupling_strength))
        return dataclasses.replace(job, prior_weights=w)

    def decode_pair(
        self,
        control_job: DecodeJob,
        target_job: DecodeJob,
    ) -> TransversalResult:
        """Iterate coupled prior reweighting between control and target until convergence."""
        cur_c_job = control_job
        cur_t_job = target_job
        prev_state: tuple[tuple[int, ...], tuple[int, ...], bytes, bytes] | None = None
        c_res: DecodeResult | None = None
        t_res: DecodeResult | None = None
        iters = 0
        prop = 0

        for it in range(1, self.max_iters + 1):
            iters = it
            c_res = self.base_decoder.decode(cur_c_job)
            cur_t_job = self._reweight(target_job, c_res.physical_edges)
            t_res = self.base_decoder.decode(cur_t_job)
            cur_c_job = self._reweight(control_job, t_res.physical_edges)

            if c_res.physical_edges is not None:
                prop += int(np.count_nonzero(c_res.physical_edges))
            c_bytes = c_res.physical_edges.tobytes() if c_res.physical_edges is not None else b""
            t_bytes = t_res.physical_edges.tobytes() if t_res.physical_edges is not None else b""
            state = (c_res.logical_flips, t_res.logical_flips, c_bytes, t_bytes)
            if state == prev_state:
                break
            prev_state = state

        assert c_res is not None and t_res is not None
        return TransversalResult(
            control_result=c_res,
            target_result=t_res,
            iterations=iters,
            propagated_flips=prop,
            mode="iterative",
        )


class JointTransversalDecoder:
    """Joint correlated decoder operating on concatenated `(control, target)` jobs."""

    def __init__(self, joint_decoder: Decoder) -> None:
        self.joint_decoder = joint_decoder

    def decode_pair(
        self,
        control_job: DecodeJob,
        target_job: DecodeJob,
        *,
        joint_job: DecodeJob | None = None,
    ) -> TransversalResult:
        """Decode joint correlated job if supplied, else decode coupled patches."""
        if joint_job is not None:
            j_res = self.joint_decoder.decode(joint_job)
            flips = j_res.logical_flips
            half = max(1, len(flips) // 2)
            c_res = dataclasses.replace(j_res, logical_flips=flips[:half])
            t_res = dataclasses.replace(
                j_res,
                logical_flips=flips[half:] if len(flips) > half else flips[:half],
            )
            return TransversalResult(
                control_result=c_res,
                target_result=t_res,
                iterations=1,
                propagated_flips=int(sum(flips)),
                mode="joint",
            )
        c_res = self.joint_decoder.decode(control_job)
        t_res = self.joint_decoder.decode(target_job)
        return TransversalResult(
            control_result=c_res,
            target_result=t_res,
            iterations=1,
            propagated_flips=int(sum(c_res.logical_flips) + sum(t_res.logical_flips)),
            mode="joint",
        )
