"""Decoupled hardware cycle-count and latency timing models.

Separates *what* decoding algorithm runs from *how fast* a given hardware
architecture executes it. Any TimingModel can wrap any Decoder, and every
model carries an explicit EvidenceTag (Tang et al. arXiv:2611.16271 Sec. V-F).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable

from decsim.engine import (
    FRIDGE_CLOCK_250MHZ,
    ROOM_CLOCK_1GHZ,
    Clock,
    ns_to_ticks,
    us_to_ticks,
)
from decsim.interfaces import (
    ClusterGrowthEvidence,
    DecodeJob,
    DecodeResult,
    EvidenceTag,
    GrowthStep,
    StageCycles,
)


class FixedLatency:
    """Constant latency timing model (for analytical sweeps or neural FPGA)."""

    def __init__(
        self,
        *,
        latency_us: float | None = None,
        latency_ns: float | None = None,
        cycles: int | None = None,
        clock: Clock = ROOM_CLOCK_1GHZ,
        evidence: EvidenceTag = EvidenceTag.ANALYTICAL,
    ) -> None:
        self.evidence = evidence
        self.clock = clock
        if cycles is not None:
            self._cycles = int(cycles)
            self._ticks = clock.cycles_to_ticks(self._cycles)
        elif latency_ns is not None:
            self._ticks = ns_to_ticks(latency_ns)
            self._cycles = max(0, int(round(self._ticks / clock.period_ticks)))
        elif latency_us is not None:
            self._ticks = us_to_ticks(latency_us)
            self._cycles = max(0, int(round(self._ticks / clock.period_ticks)))
        else:
            raise ValueError("specify one of latency_us, latency_ns, or cycles")

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return constant configured stage cycles."""
        del job, result
        return StageCycles(
            compute=self._cycles,
            clock=self.clock,
            evidence=self.evidence,
        )


class HeliosFpgaCycleModel:
    """RTL-traced Helios FPGA Union-Find cycle model (Liyanage et al. 2301.08419v2).

    Formula verified against Helios_scalable_QEC RTL (control_node_single_FPGA.v,
    processing_unit_single_FPGA_v2.v, neighbor_link_internal_v2.v):
        cycles = 1 + setup_cycles + setup_per_vertex * V + setup_per_edge * E
                 + (2 + delay_cycles) * max(1, sum_s growth_ticks_s)
                 + sum_s max(step_changes(s), ceil(cycles_per_edge * edges_s * ticks_s))
                 + delay_cycles + 2 + 2 * forest_depth

    Note: Distinct from Quantinuum's Helios trapped-ion QPU (2511.05465).
    """

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def __init__(
        self,
        *,
        clock: Clock = FRIDGE_CLOCK_250MHZ,
        delay_cycles: int = 3,
        cycles_per_edge: float = 0.0,
        setup_cycles: int = 0,
        setup_cycles_per_vertex: int = 0,
        setup_cycles_per_edge: int = 0,
        fetch_cycles_per_round: int = 0,
    ) -> None:
        self.clock = clock
        self.delay_cycles = delay_cycles
        self.cycles_per_edge = cycles_per_edge
        self.setup_cycles = setup_cycles
        self.setup_cycles_per_vertex = setup_cycles_per_vertex
        self.setup_cycles_per_edge = setup_cycles_per_edge
        self.fetch_cycles_per_round = fetch_cycles_per_round

    def _step_work(self, step: GrowthStep) -> int:
        if step.fusion_kind == 0:
            changes = 0
        elif step.fusion_kind == 1:
            changes = step.hop_count
        else:
            changes = 1 + 2 * step.hop_count
        spread = (
            math.ceil(self.cycles_per_edge * step.edge_count * step.growth_ticks)
            if self.cycles_per_edge > 0
            else 0
        )
        return max(changes, spread)

    def decode_cycles(self, evidence: ClusterGrowthEvidence) -> int:
        """Exact Helios RTL cycle count for one Union-Find decode."""
        total_growth = max(1, sum(s.growth_ticks for s in evidence.steps))
        step_sum = sum(self._step_work(s) for s in evidence.steps)
        setup = (
            self.setup_cycles
            + self.setup_cycles_per_vertex * evidence.detector_count
            + self.setup_cycles_per_edge * evidence.edge_count
        )
        grow_merge = (2 + self.delay_cycles) * total_growth + step_sum
        peel = self.delay_cycles + 2 + 2 * evidence.forest_depth
        return 1 + setup + grow_merge + peel

    def extra_growth_cycles(self, extra_steps: tuple[GrowthStep, ...]) -> int:
        """Cycle count for Kishi (2602.03336) Algorithm 1 extra-cluster growth."""
        total_ticks = sum(s.growth_ticks for s in extra_steps)
        if total_ticks == 0:
            return 1
        step_sum = sum(self._step_work(s) for s in extra_steps)
        return (2 + self.delay_cycles + 1) * total_ticks + step_sum

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return Helios cycle breakdown (falls back to setup+peel if no UF evidence)."""
        fetch = self.fetch_cycles_per_round * job.num_rounds
        ev = result.cluster_evidence
        if ev is None:
            compute = 1 + self.setup_cycles + 2 + self.delay_cycles
        else:
            compute = self.decode_cycles(ev)
        conf_cycles = (
            max(0, int(round(result.confidence.compute_ticks / self.clock.period_ticks)))
            if result.confidence is not None and result.confidence.compute_ticks > 0
            else 0
        )
        return StageCycles(
            fetch=fetch,
            compute=compute,
            confidence=conf_cycles,
            clock=self.clock,
            evidence=self.evidence,
        )


class CollisionClusteringModel:
    """Riverlane Collision Clustering FPGA/ASIC timing model (Barber et al. 2309.05558).

    FPGA measured anchor: 810 ns/round @ d=21 (401 MHz VU3P).
    ASIC post-layout estimate: 240 ns/round @ d=23 (2 GHz 12 nm, ~7.85 mW).
    """

    def __init__(
        self,
        *,
        target: str = "asic",
        base_cycles: int = 8,
        cycles_per_defect_power: float = 1.2,
        defect_coeff: float = 1.8,
    ) -> None:
        if target == "asic":
            self.clock = Clock(mhz=2000.0, name="cc_asic_2ghz")
            self.evidence = EvidenceTag.POST_LAYOUT_ESTIMATE
        elif target == "fpga":
            self.clock = Clock(mhz=401.0, name="cc_fpga_401mhz")
            self.evidence = EvidenceTag.MEASURED_FPGA
        else:
            raise ValueError(f"target must be 'asic' or 'fpga', got {target!r}")
        self.base_cycles = base_cycles
        self.cycles_per_defect_power = cycles_per_defect_power
        self.defect_coeff = defect_coeff

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Estimate N^1.2 collision-clustering cycles from syndrome defect weight."""
        del result
        w = job.defect_weight
        compute = self.base_cycles + int(
            math.ceil(self.defect_coeff * (w**self.cycles_per_defect_power))
        )
        return StageCycles(
            compute=compute,
            clock=self.clock,
            evidence=self.evidence,
        )


class ChmSramSpillModel:
    """DART-Q Composite Hardware Model with SRAM-fit spill (arXiv:2605.09142 Eqs. 8-14).

    Models compute time S_cmp = S_base + alpha * defect_weight combined with
    off-chip memory spill S_mem = I * rho_rw * max(0, B_state - B_sram) / bandwidth
    under either SUM (pessimistic) or MAX (pipelined overlap) composition.
    """

    evidence = EvidenceTag.ANALYTICAL

    def __init__(
        self,
        *,
        base_us: float = 0.5,
        alpha_us_per_defect: float = 0.05,
        sram_bytes: int = 4096,
        state_bytes_fn: Callable[[DecodeJob], int] | None = None,
        iterations: int = 10,
        rw_factor: float = 2.0,
        offchip_bandwidth_gbps: float = 64.0,
        overlap_mode: str = "max",
        clock: Clock = ROOM_CLOCK_1GHZ,
    ) -> None:
        if overlap_mode not in ("sum", "max"):
            raise ValueError(f"overlap_mode must be 'sum' or 'max', got {overlap_mode!r}")
        self.base_us = base_us
        self.alpha_us_per_defect = alpha_us_per_defect
        self.sram_bytes = sram_bytes
        self.state_bytes_fn = state_bytes_fn
        self.iterations = iterations
        self.rw_factor = rw_factor
        self.offchip_bandwidth_gbps = offchip_bandwidth_gbps
        self.overlap_mode = overlap_mode
        self.clock = clock

    def spill_ticks(self, state_bytes: int) -> int:
        """Compute off-chip SRAM-spill transfer ticks (DART-Q Eqs. 8-10)."""
        excess = max(0, state_bytes - self.sram_bytes)
        if excess == 0:
            return 0
        vol_bytes = self.iterations * self.rw_factor * excess
        # offchip_bandwidth_gbps is GB/s (= bytes / ns)
        spill_ns = vol_bytes / self.offchip_bandwidth_gbps
        return ns_to_ticks(spill_ns)

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return compute cycles + off-chip SRAM spill ticks."""
        del result
        cmp_us = self.base_us + self.alpha_us_per_defect * job.defect_weight
        cmp_ticks = us_to_ticks(cmp_us)
        cmp_cycles = max(1, int(round(cmp_ticks / self.clock.period_ticks)))
        state_b = (
            self.state_bytes_fn(job)
            if self.state_bytes_fn is not None
            else job.metadata.get("state_bytes", 0)
        )
        mem_ticks = self.spill_ticks(int(state_b))
        return StageCycles(
            compute=cmp_cycles,
            memory_spill_ticks=mem_ticks,
            overlap_memory=(self.overlap_mode == "max"),
            clock=self.clock,
            evidence=self.evidence,
        )


class GpuKernelPipeline:
    """GPU RX -> Dispatch -> Decode -> TX kernel pipeline with jitter (2510.25213)."""

    evidence = EvidenceTag.MEASURED_CLASSICAL_LOOP

    def __init__(
        self,
        *,
        rx_us: float = 0.3,
        dispatch_us: float = 0.2,
        decode_us: float = 4.0,
        tx_us: float = 0.3,
        jitter_ns: float = 159.0,  # Backline GPU spread (2611.16271 Sec. V-C)
        seed: int = 0,
        clock: Clock = ROOM_CLOCK_1GHZ,
    ) -> None:
        self.rx_us = rx_us
        self.dispatch_us = dispatch_us
        self.decode_us = decode_us
        self.tx_us = tx_us
        self.jitter_ns = jitter_ns
        self._rng = random.Random(seed)
        self.clock = clock

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return RX/fetch, dispatch+decode, and TX/writeback cycles with jitter."""
        del job, result
        jit_ns = max(0.0, self._rng.gauss(0.0, self.jitter_ns)) if self.jitter_ns > 0 else 0.0
        p = self.clock.period_ticks
        fetch = max(0, int(round(us_to_ticks(self.rx_us) / p)))
        comp = max(
            1,
            int(round((us_to_ticks(self.dispatch_us + self.decode_us) + ns_to_ticks(jit_ns)) / p)),
        )
        wb = max(0, int(round(us_to_ticks(self.tx_us) / p)))
        return StageCycles(
            fetch=fetch,
            compute=comp,
            writeback=wb,
            clock=self.clock,
            evidence=self.evidence,
        )


class LookupTableTiming:
    """Empirical / RTL lookup-table timing keyed by (num_rounds, defect_weight)."""

    def __init__(
        self,
        table_ns: dict[tuple[int, int], float],
        *,
        default_ns: float = 500.0,
        clock: Clock = ROOM_CLOCK_1GHZ,
        evidence: EvidenceTag = EvidenceTag.MEASURED_FPGA,
    ) -> None:
        self.table_ns = dict(table_ns)
        self.default_ns = default_ns
        self.clock = clock
        self.evidence = evidence

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Look up measured latency by (num_rounds, defect_weight)."""
        del result
        ns = self.table_ns.get((job.num_rounds, job.defect_weight), self.default_ns)
        cycles = max(1, int(round(ns_to_ticks(ns) / self.clock.period_ticks)))
        return StageCycles(compute=cycles, clock=self.clock, evidence=self.evidence)


class MeasuredHostTiming:
    """Measures host wall-clock execution time around a decode call."""

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def __init__(self, *, clock: Clock = ROOM_CLOCK_1GHZ) -> None:
        self.clock = clock
        self._last_ns: float = 0.0

    def time_call(self, fn: Callable[[], DecodeResult]) -> DecodeResult:
        """Invoke `fn`, record wall-clock ns, and return its result."""
        t0 = time.perf_counter_ns()
        res = fn()
        self._last_ns = float(time.perf_counter_ns() - t0)
        return res

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Convert the last measured host call duration into clock cycles."""
        del job, result
        cycles = max(1, int(round(ns_to_ticks(self._last_ns) / self.clock.period_ticks)))
        return StageCycles(compute=cycles, clock=self.clock, evidence=self.evidence)
