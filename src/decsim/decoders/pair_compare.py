"""Riverlane Collision Clustering serial pair-compare timing model (Barber et al. 2309.05558).

Ports the exact defect-stack pair-comparison loop (`chips_of`, `passes_of`) and
13-coefficient `PairCompareCount` timing model calibrated to the 77 cases of
Riverlane's Zenodo FPGA dataset (`10.5281/zenodo.11621877`, `fpga_accuracy_data.csv`,
`d = 3..23`, `p = 0.001..0.009`).

Each connected component (X and Z decoding graph) runs on its own parallel chip;
the decode latency is the ceiling of the slower chip's cycle count on `clock`.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import Any

import numpy as np

from decsim.core.engine import Clock
from decsim.core.interfaces import (
    ClusterGrowthEvidence,
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    StageCycles,
)

_NO_BOUNDARY = np.iinfo(np.int64).max
_KEPT_GRAPH_LIMIT = 64
_CHIPS_BY_KEY: collections.OrderedDict[tuple[int, bytes, bytes, bytes], tuple[Chip, ...]] = (
    collections.OrderedDict()
)


@dataclasses.dataclass(frozen=True)
class Chip:
    """One connected component of a decoding graph with all-pairs shortest paths."""

    detectors: np.ndarray
    between: np.ndarray
    to_boundary: np.ndarray


@dataclasses.dataclass(frozen=True)
class PairComparePass:
    """Operation counts recorded during one Grow + Match + Union pass."""

    entry_count: int
    root_step_count: int
    grown_entry_count: int
    boundary_hit_count: int
    compared_pair_count: int
    first_collision_count: int


@dataclasses.dataclass
class _Stack:
    root: np.ndarray
    depth: np.ndarray
    is_odd: np.ndarray
    touches: np.ndarray
    radius: np.ndarray
    has_collided: np.ndarray


def _shortest_edges(
    detectors_a: np.ndarray,
    detectors_b: np.ndarray,
    lengths: np.ndarray,
    count: int,
) -> Any:
    import scipy.sparse

    if detectors_a.size == 0:
        return scipy.sparse.csr_matrix((count, count), dtype=np.float64)
    low = np.minimum(detectors_a, detectors_b).astype(np.int64)
    high = np.maximum(detectors_a, detectors_b).astype(np.int64)
    pair = low * count + high
    order = np.lexsort((lengths, pair))
    pair_s = pair[order]
    is_shortest = np.ones(len(pair_s), dtype=bool)
    is_shortest[1:] = pair_s[1:] != pair_s[:-1]
    rows = low[order][is_shortest]
    cols = high[order][is_shortest]
    vals = lengths[order][is_shortest].astype(np.float64)
    return scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(count, count))


def _chip_of(
    shortest: Any,
    boundary_edge: np.ndarray,
    detectors: np.ndarray,
) -> Chip:
    import scipy.sparse.csgraph

    part = shortest[detectors][:, detectors]
    paths = scipy.sparse.csgraph.dijkstra(part, directed=False)
    through = paths + boundary_edge[detectors][None, :]
    nearest = through.min(axis=1)
    to_boundary = np.full(len(detectors), _NO_BOUNDARY, dtype=np.int64)
    has_boundary = np.isfinite(nearest)
    to_boundary[has_boundary] = nearest[has_boundary].astype(np.int64)
    between = paths.astype(np.int32)
    return Chip(detectors=detectors, between=between, to_boundary=to_boundary)


def chips_of_evidence(evidence: ClusterGrowthEvidence) -> tuple[Chip, ...]:
    """Compute (and LRU-cache) connected-component shortest-path `Chip`s for `evidence`."""
    import scipy.sparse.csgraph

    ea = np.asarray(evidence.endpoint_a, dtype=np.int32)
    eb = np.asarray(evidence.endpoint_b, dtype=np.int32)
    lens = np.asarray(evidence.length_half_ticks, dtype=np.int64)
    key = (int(evidence.detector_count), ea.tobytes(), eb.tobytes(), lens.tobytes())
    cached = _CHIPS_BY_KEY.get(key)
    if cached is not None:
        _CHIPS_BY_KEY.move_to_end(key)
        return cached

    count = int(evidence.detector_count)
    joins_two = eb >= 0
    shortest = _shortest_edges(ea[joins_two], eb[joins_two], lens[joins_two], count)
    boundary_edge = np.full(count, np.inf, dtype=np.float64)
    if np.any(~joins_two):
        np.minimum.at(boundary_edge, ea[~joins_two], lens[~joins_two])
    part_count, part = scipy.sparse.csgraph.connected_components(shortest, directed=False)
    chips = tuple(
        _chip_of(shortest, boundary_edge, np.flatnonzero(part == p_idx))
        for p_idx in range(part_count)
    )
    _CHIPS_BY_KEY[key] = chips
    if len(_CHIPS_BY_KEY) > _KEPT_GRAPH_LIMIT:
        _CHIPS_BY_KEY.popitem(last=False)
    return chips


def _first_collisions(stack: _Stack, pair_reach: np.ndarray) -> tuple[list[int], list[int]]:
    reach_sum = stack.radius[:, None] + stack.radius[None, :]
    meets = reach_sum >= pair_reach
    collides = np.triu(meets, 1)
    is_first = collides & ~stack.has_collided
    stack.has_collided |= collides
    firsts, seconds = np.nonzero(is_first)
    return firsts.tolist(), seconds.tolist()


def _join(stack: _Stack, first: int, second: int) -> None:
    kept = int(stack.root[first])
    dropped = int(stack.root[second])
    if kept == dropped:
        return
    moved = stack.root == dropped
    stack.depth[moved] += 1
    stack.root[moved] = kept
    stack.is_odd[kept] ^= stack.is_odd[dropped]
    stack.touches[kept] |= stack.touches[dropped]


def passes_of(chip: Chip, defects: np.ndarray) -> tuple[list[PairComparePass], np.ndarray]:
    """Run Barber et al. (2309.05558) Grow/Match/Union passes on one `Chip`."""
    pair_reach = chip.between[np.ix_(defects, defects)]
    boundary_reach = chip.to_boundary[defects]
    entry_count = len(defects)
    stack = _Stack(
        root=np.arange(entry_count, dtype=np.int64),
        depth=np.zeros(entry_count, dtype=np.int64),
        is_odd=np.ones(entry_count, dtype=bool),
        touches=np.zeros(entry_count, dtype=bool),
        radius=np.zeros(entry_count, dtype=np.int64),
        has_collided=np.zeros((entry_count, entry_count), dtype=bool),
    )
    passes: list[PairComparePass] = []
    finite_b = boundary_reach[boundary_reach < _NO_BOUNDARY]
    max_reach = int(np.max(finite_b)) if finite_b.size else 0
    if pair_reach.size:
        finite_p = pair_reach[pair_reach < _NO_BOUNDARY]
        if finite_p.size:
            max_reach = max(max_reach, int(np.max(finite_p)))
    max_passes = max(entry_count + 2, max_reach + 2)
    while len(passes) < max_passes:
        grows = stack.is_odd[stack.root] & ~stack.touches[stack.root]
        grown_count = int(np.count_nonzero(grows))
        root_steps = int(stack.depth.sum())
        if grown_count == 0:
            passes.append(
                PairComparePass(
                    entry_count=entry_count,
                    root_step_count=root_steps,
                    grown_entry_count=0,
                    boundary_hit_count=0,
                    compared_pair_count=0,
                    first_collision_count=0,
                )
            )
            return passes, stack.root
        stack.radius[grows] += 1
        reaches = grows & (stack.radius >= boundary_reach)
        if np.any(reaches):
            stack.touches[stack.root[reaches]] = True
        firsts, seconds = _first_collisions(stack, pair_reach)
        for first, second in zip(firsts, seconds, strict=True):
            _join(stack, first, second)
        passes.append(
            PairComparePass(
                entry_count=entry_count,
                root_step_count=root_steps,
                grown_entry_count=grown_count,
                boundary_hit_count=int(np.count_nonzero(reaches)),
                compared_pair_count=entry_count * (entry_count - 1) // 2,
                first_collision_count=len(firsts),
            )
        )
    return passes, stack.root


@dataclasses.dataclass(frozen=True)
class PairCompareCount:
    """13-parameter Riverlane Collision Clustering timing model (Barber et al. 2309.05558).

    Executes the exact defect-stack `passes_of()` loop per connected component
    and prices every Init, Grow, Match, and Union operation on `clock`.
    """

    clock: Clock
    syndrome_word_bits: int
    load_cycles: float
    load_cycles_per_word: float
    load_cycles_per_defect: float
    grow_cycles_per_pass: float
    grow_cycles_per_entry: float
    grow_cycles_per_grown_entry: float
    grow_cycles_per_root_step: float
    grow_cycles_per_boundary_hit: float
    match_cycles_per_step: float
    match_cycles_per_pair: float
    match_cycles_per_first_collision: float
    match_cycles_per_boundary_hit: float
    union_cycles_per_step: float
    evidence: EvidenceTag = EvidenceTag.POST_LAYOUT_ESTIMATE

    def __post_init__(self) -> None:
        if self.syndrome_word_bits <= 0:
            raise ValueError(f"syndrome_word_bits must be > 0, got {self.syndrome_word_bits!r}")
        for f in dataclasses.fields(self):
            if f.name in ("clock", "syndrome_word_bits", "evidence"):
                continue
            val = getattr(self, f.name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"PairCompareCount.{f.name} must be finite >= 0, got {val!r}")

    @classmethod
    def riverlane_2ghz_asic(cls, *, clock_mhz: float = 2000.0) -> PairCompareCount:
        """Preset with the 13 Zenodo-fitted coefficients from `jobs/weak_rule.sh` (2 GHz 12 nm)."""
        return cls(
            clock=Clock(mhz=clock_mhz, name=f"cc_pair_compare_{int(clock_mhz)}mhz"),
            syndrome_word_bits=32,
            load_cycles=8.756,
            load_cycles_per_word=1.055,
            load_cycles_per_defect=22.14,
            grow_cycles_per_pass=0.0986,
            grow_cycles_per_entry=7.316,
            grow_cycles_per_grown_entry=0.4987,
            grow_cycles_per_root_step=1.114,
            grow_cycles_per_boundary_hit=5.579,
            match_cycles_per_step=5.185,
            match_cycles_per_pair=0.9959,
            match_cycles_per_first_collision=12.83,
            match_cycles_per_boundary_hit=8.225,
            union_cycles_per_step=1.422,
            evidence=EvidenceTag.POST_LAYOUT_ESTIMATE,
        )

    def _load_cycles(self, defect_count: int, detector_count: int) -> float:
        word_count = math.ceil(detector_count / self.syndrome_word_bits)
        return (
            self.load_cycles
            + self.load_cycles_per_word * word_count
            + self.load_cycles_per_defect * defect_count
        )

    def _pass_cycles(self, one_pass: PairComparePass) -> float:
        cycles = (
            self.grow_cycles_per_pass
            + self.grow_cycles_per_entry * one_pass.entry_count
            + self.grow_cycles_per_grown_entry * one_pass.grown_entry_count
            + self.grow_cycles_per_root_step * one_pass.root_step_count
            + self.grow_cycles_per_boundary_hit * one_pass.boundary_hit_count
        )
        if one_pass.grown_entry_count == 0:
            return cycles
        cycles += (
            self.match_cycles_per_step
            + self.union_cycles_per_step
            + self.match_cycles_per_pair * one_pass.compared_pair_count
            + self.match_cycles_per_first_collision * one_pass.first_collision_count
            + self.match_cycles_per_boundary_hit * one_pass.boundary_hit_count
        )
        return cycles

    def chip_cycles(self, evidence: ClusterGrowthEvidence) -> list[float]:
        """Return fractional cycle counts for each parallel connected-component chip."""
        chips = chips_of_evidence(evidence)
        fired = np.asarray(evidence.residual_syndrome, dtype=bool)
        out: list[float] = []
        for chip in chips:
            defects = np.flatnonzero(fired[chip.detectors])
            passes, _ = passes_of(chip, defects)
            c = self._load_cycles(len(defects), len(chip.detectors))
            for one_pass in passes:
                c += self._pass_cycles(one_pass)
            out.append(c)
        return out

    def decode_cycles(self, evidence: ClusterGrowthEvidence) -> int:
        """Ceiling of the slowest parallel chip's cycle count."""
        cycles = self.chip_cycles(evidence)
        if not cycles:
            return 0
        return int(math.ceil(max(cycles)))

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Evaluate `PairCompareCount` cycles from Union-Find `cluster_evidence`."""
        del job
        ev = result.cluster_evidence
        if ev is None:
            raise ValueError("PairCompareCount requires DecodeResult.cluster_evidence (UnionFind)")
        compute = self.decode_cycles(ev)
        conf_cycles = (
            max(0, int(round(result.confidence.compute_ticks / self.clock.period_ticks)))
            if result.confidence is not None and result.confidence.compute_ticks > 0
            else 0
        )
        return StageCycles(
            compute=compute,
            confidence=conf_cycles,
            clock=self.clock,
            evidence=self.evidence,
        )
