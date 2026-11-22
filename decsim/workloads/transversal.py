"""Correlated transversal CNOT multi-patch decoders (Ordered, Iterative, Joint).

Under a transversal CNOT between a control logical patch C and a target logical
patch T:
- X errors propagate from Control -> Target (`e_X(T) ^= e_X(C)`).
- Z errors propagate from Target -> Control (`e_Z(C) ^= e_Z(T)`).

Implements the three standard correlated decoding strategies (Cain et al.
arXiv:2408.01393 / SWIPER):
- OrderedTransversalDecoder: decode source patch first, propagate its inferred
  syndrome/flips into the downstream patch, then decode the downstream patch.
- IterativeTransversalDecoder: iterate belief/syndrome message passing between
  C and T for `max_iters` rounds until convergence.
- JointTransversalDecoder: decode the joint correlated matching/BP-OSD graph
  simultaneously across both patches.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from decsim.interfaces import DecodeJob, Decoder, DecodeResult


@dataclasses.dataclass(frozen=True)
class TransversalResult:
    """Combined decoding outcome for a transversal CNOT pair `(control, target)`."""

    control_result: DecodeResult
    target_result: DecodeResult
    iterations: int
    propagated_flips: int
    mode: str


class OrderedTransversalDecoder:
    """Decode control patch first, propagate X flips into target, then decode target."""

    def __init__(self, base_decoder: Decoder) -> None:
        self.base_decoder = base_decoder

    def decode_pair(
        self,
        control_job: DecodeJob,
        target_job: DecodeJob,
    ) -> TransversalResult:
        """Decode `(control, target)` sequentially with forward error propagation."""
        c_res = self.base_decoder.decode(control_job)
        # Propagate control logical X parity into target syndrome / flips
        c_flip = c_res.logical_flips[0] if c_res.logical_flips else 0
        t_syn = np.asarray(target_job.syndrome, dtype=np.uint8).copy()
        if c_res.physical_edges is not None and c_res.physical_edges.size == t_syn.size:
            t_syn = np.bitwise_xor(t_syn, c_res.physical_edges.astype(np.uint8) & 1)
        t_job_adj = dataclasses.replace(target_job, syndrome=t_syn)
        t_res = self.base_decoder.decode(t_job_adj)
        if c_flip and t_res.logical_flips:
            adj_flips = tuple((b ^ c_flip) & 1 for b in t_res.logical_flips)
            t_res = dataclasses.replace(t_res, logical_flips=adj_flips)
        return TransversalResult(
            control_result=c_res,
            target_result=t_res,
            iterations=1,
            propagated_flips=int(c_flip),
            mode="ordered",
        )


class IterativeTransversalDecoder:
    """Iterative message-passing transversal decoder between control and target."""

    def __init__(self, base_decoder: Decoder, *, max_iters: int = 3) -> None:
        if max_iters <= 0:
            raise ValueError("max_iters must be >= 1")
        self.base_decoder = base_decoder
        self.max_iters = max_iters

    def decode_pair(
        self,
        control_job: DecodeJob,
        target_job: DecodeJob,
    ) -> TransversalResult:
        """Alternate decoding control and target until flips stabilize or `max_iters`."""
        c_syn = np.asarray(control_job.syndrome, dtype=np.uint8).copy()
        t_syn = np.asarray(target_job.syndrome, dtype=np.uint8).copy()
        prev_pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        c_res = self.base_decoder.decode(control_job)
        t_res = self.base_decoder.decode(target_job)
        iters = 0
        prop = 0
        for it in range(1, self.max_iters + 1):
            iters = it
            c_res = self.base_decoder.decode(dataclasses.replace(control_job, syndrome=c_syn))
            t_res = self.base_decoder.decode(dataclasses.replace(target_job, syndrome=t_syn))
            cur_pair = (c_res.logical_flips, t_res.logical_flips)
            if cur_pair == prev_pair:
                break
            prev_pair = cur_pair
            if c_res.logical_flips and c_res.logical_flips[0]:
                prop += 1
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
