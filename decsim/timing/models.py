"""Decoupled hardware cycle-count and latency timing models.

Separates *what* decoding algorithm runs from *how fast* a given hardware
architecture executes it. Any TimingModel can wrap any Decoder, and every
model carries an explicit EvidenceTag (Tang et al. arXiv:2611.16271 Sec. V-F).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from decsim.engine import (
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
    """RTL-traced Helios FPGA Union-Find cycle model (Liyanage et al. 2301.08419; 2406.08491).

    Formula verified against Helios_scalable_QEC RTL (control_node_single_FPGA.v,
    processing_unit_single_FPGA_v2.v, neighbor_link_internal_v2.v):
        cycles = 1 + setup_cycles + setup_per_vertex * V + setup_per_edge * E
                 + (2 + delay_cycles) * max(1, sum_s growth_ticks_s)
                 + sum_s max(step_changes(s), ceil(cycles_per_edge * edges_s * ticks_s))
                 + delay_cycles + 2 + 2 * forest_depth

    Default clock is Helios's uniform 100 MHz Xilinx VCU129 evaluation clock
    (2301.08419 Sec. V / 2406.08491 Sec. V-E), reproducing unweighted phenom
    p=1e-3 latency of ~24.5 ns/rnd (d=5) down to ~11.5-15 ns/rnd (d=13..21).
    Note: Distinct from Quantinuum's Helios trapped-ion QPU (2511.05465).
    """

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        delay_cycles: int = 3,
        cycles_per_edge: float = 0.0,
        setup_cycles: int = 0,
        setup_cycles_per_vertex: int = 0,
        setup_cycles_per_edge: int = 0,
        fetch_cycles_per_round: int = 0,
    ) -> None:
        self.clock = clock if clock is not None else Clock(mhz=100.0, name="helios_fpga_100mhz")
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
            changes = max(1, step.hop_count)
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

    Calibrated directly to the 100M-shot Riverlane Zenodo FPGA dataset
    (`10.5281/zenodo.11621878`, `fpga_accuracy_data.csv`, `d=3..23`, `p=1e-3..5e-3`):
        cycles(w_eff) = base_cycles + linear_coeff * w_eff + quad_coeff * w_eff^2
    modeling the three hardware stages (`gg_init` + `gg_grow` linear in defect
    weight `w_eff`, and pairwise Cluster-Stack `gg_merge` quadratic in `w_eff`).

    - `bases=2` (default): assumes two parallel X/Z CC engines on a dual-basis
      Stim circuit (`w_eff = defect_weight / 2`).
    - `bases=1`: single-basis circuits (e.g., Riverlane Zenodo `.stim` files).
    - FPGA measured anchor: ~810-840 ns/rnd @ d=21, p=1e-3 (401 MHz XCVU3P).
    - ASIC post-layout anchor: ~240 ns/rnd @ d=23, p=1e-3 (2 GHz 12 nm, 7.85 mW).
    """

    def __init__(
        self,
        *,
        target: str = "asic",
        bases: int = 2,
        base_cycles: float = 10.5,
        linear_coeff: float = 48.13,
        quad_coeff: float = 1.184,
    ) -> None:
        if target == "asic":
            self.clock = Clock(mhz=2000.0, name="cc_asic_2ghz")
            self.evidence = EvidenceTag.POST_LAYOUT_ESTIMATE
        elif target == "fpga":
            self.clock = Clock(mhz=401.0, name="cc_fpga_401mhz")
            self.evidence = EvidenceTag.MEASURED_FPGA
        else:
            raise ValueError(f"target must be 'asic' or 'fpga', got {target!r}")
        if bases <= 0:
            raise ValueError(f"bases must be >= 1, got {bases!r}")
        self.bases = bases
        self.base_cycles = float(base_cycles)
        self.linear_coeff = float(linear_coeff)
        self.quad_coeff = float(quad_coeff)

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Estimate Zenodo-calibrated CC cycles from per-basis defect weight."""
        del result
        w_eff = job.defect_weight / self.bases
        compute = max(
            1,
            int(
                math.ceil(
                    self.base_cycles + self.linear_coeff * w_eff + self.quad_coeff * (w_eff**2)
                )
            ),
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
    """Analytical GPU RX -> Dispatch -> Decode -> TX kernel pipeline with batch scaling."""

    evidence = EvidenceTag.ANALYTICAL

    def __init__(
        self,
        *,
        rx_us: float = 0.3,
        dispatch_us: float = 0.2,
        decode_us: float = 4.0,
        tx_us: float = 0.3,
        jitter_ns: float = 159.0,  # Backline GPU spread (2611.16271 Sec. V-C)
        batch_decode_slope: float = 0.15,
        batch_transfer_slope: float = 0.20,
        seed: int = 0,
        clock: Clock = ROOM_CLOCK_1GHZ,
    ) -> None:
        if batch_decode_slope < 0.0 or batch_transfer_slope < 0.0:
            raise ValueError("batch_decode_slope and batch_transfer_slope must be >= 0")
        self.rx_us = rx_us
        self.dispatch_us = dispatch_us
        self.decode_us = decode_us
        self.tx_us = tx_us
        self.jitter_ns = jitter_ns
        self.batch_decode_slope = float(batch_decode_slope)
        self.batch_transfer_slope = float(batch_transfer_slope)
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self.clock = clock

    def reset_stats(self) -> None:
        """Reseed GPU jitter RNG for idempotent runs."""
        self._rng = random.Random(self._seed)

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return RX/fetch, dispatch+decode, and TX/writeback cycles with jitter."""
        return self.estimate_batch((job,), (result,))

    def estimate_batch(
        self,
        jobs: Sequence[DecodeJob],
        results: Sequence[DecodeResult],
    ) -> StageCycles:
        """Return batch-amortized RX, single dispatch + sublinear decode, and TX cycles."""
        del results
        b = max(1, len(jobs))
        jit_ns = max(0.0, self._rng.gauss(0.0, self.jitter_ns)) if self.jitter_ns > 0 else 0.0
        p = self.clock.period_ticks
        rx_total = self.rx_us * (1.0 + self.batch_transfer_slope * (b - 1))
        dec_total = self.decode_us * (1.0 + self.batch_decode_slope * (b - 1))
        tx_total = self.tx_us * (1.0 + self.batch_transfer_slope * (b - 1))
        fetch = max(0, int(round(us_to_ticks(rx_total) / p)))
        comp = max(
            1,
            int(round((us_to_ticks(self.dispatch_us + dec_total) + ns_to_ticks(jit_ns)) / p)),
        )
        wb = max(0, int(round(us_to_ticks(tx_total) / p)))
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
    """Measures host execution time around a decode call (wall clock & thread CPU time).

    Supports `clock_mode="perf_counter"` (default wall clock) and
    `clock_mode="thread_cputime"` (`time.thread_time_ns()` = `CLOCK_THREAD_CPUTIME_ID`
    on Linux, immune to OS preemption / co-tenant scheduling jitter). Always records
    both `last_thread_cputime_ns` and `last_wall_ns` so callers can diagnose OS jitter.
    """

    def __init__(
        self,
        *,
        clock: Clock = ROOM_CLOCK_1GHZ,
        clock_mode: Literal["perf_counter", "thread_cputime"] = "perf_counter",
        scale: float = 1.0,
        evidence: EvidenceTag = EvidenceTag.SIMULATED_CYCLE_MODEL,
        record_samples: bool = False,
    ) -> None:
        if clock_mode not in ("perf_counter", "thread_cputime"):
            raise ValueError(
                f"clock_mode must be 'perf_counter' or 'thread_cputime', got {clock_mode!r}"
            )
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {scale!r}")
        self.clock = clock
        self.clock_mode: Literal["perf_counter", "thread_cputime"] = clock_mode
        self.scale = float(scale)
        self.evidence = evidence
        self.record_samples = bool(record_samples)
        self._last_ns: float = 0.0
        self.last_thread_cputime_ns: float = 0.0
        self.last_wall_ns: float = 0.0
        self.samples_ns: list[tuple[float, float]] = []

    def reset_stats(self) -> None:
        """Clear recorded host timing samples and last measurements."""
        self._last_ns = 0.0
        self.last_thread_cputime_ns = 0.0
        self.last_wall_ns = 0.0
        self.samples_ns.clear()

    def time_call(self, fn: Callable[[], DecodeResult]) -> DecodeResult:
        """Invoke `fn`, record both thread CPU ns and wall-clock ns, and return result."""
        t0_wall = time.perf_counter_ns()
        t0_cpu = time.thread_time_ns()
        res = fn()
        t1_cpu = time.thread_time_ns()
        t1_wall = time.perf_counter_ns()
        self.last_thread_cputime_ns = float(max(0, t1_cpu - t0_cpu))
        self.last_wall_ns = float(max(0, t1_wall - t0_wall))
        self._last_ns = (
            self.last_thread_cputime_ns
            if self.clock_mode == "thread_cputime"
            else self.last_wall_ns
        )
        if self.record_samples:
            self.samples_ns.append((self.last_thread_cputime_ns, self.last_wall_ns))
        return res

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Convert the last measured host call duration into clock cycles."""
        del job, result
        scaled_ns = self._last_ns * self.scale
        cycles = max(1, int(round(ns_to_ticks(scaled_ns) / self.clock.period_ticks)))
        return StageCycles(compute=cycles, clock=self.clock, evidence=self.evidence)


_PS_CLOCK = Clock(mhz=1_000_000.0, name="ps_1thz")


class EmpiricalDistributionTiming:
    """Calibrated empirical latency distribution sampler with deterministic RNG & scale.

    Samples service times (in microseconds) from pre-measured empirical trace arrays
    keyed by geometry/escalation/defect strata, scaled linearly by `scale` (e.g., for
    `0.05x..5.0x` hardware speed sensitivity sweeps). Raises `KeyError` on missing
    keys unless `default_us` is explicitly provided (zero silent fallback).
    """

    def __init__(
        self,
        distributions_us: dict[Any, Sequence[float]],
        *,
        key_fn: Callable[[DecodeJob, DecodeResult], Any] | None = None,
        default_us: float | None = None,
        scale: float = 1.0,
        seed: int = 0,
        clock: Clock = _PS_CLOCK,
        evidence: EvidenceTag = EvidenceTag.MEASURED_CLASSICAL_LOOP,
    ) -> None:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {scale!r}")
        if default_us is not None and (not math.isfinite(default_us) or default_us < 0.0):
            raise ValueError(f"default_us must be finite and >= 0, got {default_us!r}")
        if not distributions_us and default_us is None:
            raise ValueError("distributions_us must be non-empty when default_us is None")
        validated: dict[Any, np.ndarray] = {}
        for k, vals in distributions_us.items():
            arr = np.asarray(vals, dtype=np.float64).ravel()
            if arr.size == 0:
                raise ValueError(f"empirical distribution for key {k!r} must be non-empty")
            if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
                raise ValueError(f"empirical distribution for key {k!r} contains invalid values")
            arr.setflags(write=False)
            validated[k] = arr
        self._distributions = validated
        self.key_fn = key_fn
        self.default_us = default_us
        self.scale = float(scale)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.clock = clock
        self.evidence = evidence

    def __copy__(self) -> EmpiricalDistributionTiming:
        clone = EmpiricalDistributionTiming.__new__(EmpiricalDistributionTiming)
        clone._distributions = self._distributions
        clone.key_fn = self.key_fn
        clone.default_us = self.default_us
        clone.scale = self.scale
        clone._seed = self._seed
        clone._rng = np.random.default_rng(self._seed)
        clone.clock = self.clock
        clone.evidence = self.evidence
        return clone

    def reset_stats(self) -> None:
        """Reseed the deterministic sampling RNG for reproducible runs."""
        self._rng = np.random.default_rng(self._seed)

    def _resolve_key(self, job: DecodeJob, result: DecodeResult) -> Any:
        if self.key_fn is not None:
            return self.key_fn(job, result)
        if "timing_key" in job.metadata:
            return job.metadata["timing_key"]
        if "geometry" in job.metadata:
            esc = bool(result.escalated or job.metadata.get("escalated", False))
            return (job.metadata["geometry"], esc)
        return (job.num_rounds, bool(result.escalated))

    def sample_us(self, key: Any) -> float:
        """Draw one scaled empirical latency sample in microseconds for `key`."""
        arr = self._distributions.get(key)
        if arr is None:
            if self.default_us is not None:
                return self.default_us * self.scale
            raise KeyError(
                f"EmpiricalDistributionTiming: no empirical samples for key {key!r}; "
                f"available keys: {sorted(self._distributions, key=repr)}"
            )
        idx = int(self._rng.integers(0, arr.size))
        return float(arr[idx]) * self.scale

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Draw one empirical latency sample for `(job, result)` and return `StageCycles`."""
        key = self._resolve_key(job, result)
        us = self.sample_us(key)
        cycles = max(0, int(round(us_to_ticks(us) / self.clock.period_ticks)))
        return StageCycles(compute=cycles, clock=self.clock, evidence=self.evidence)


class DetectionEventTime:
    """Empirical power-law timing model in detection events (Higgott & Gidney 2303.15933).

    Computes:
        `latency_us = scale * (intercept_us + coefficient_us * (events ** exponent))`

    Matches `decsim` v1's `detection_event_time.DetectionEventTime` and `strong_rule.sh`
    (Correlated PyMatching 2.4 measured per distance on a named CPU core) with 1 ps
    tick resolution by default.
    """

    def __init__(
        self,
        *,
        intercept_us: float,
        coefficient_us: float,
        exponent: float = 1.0,
        scale: float = 1.0,
        source: str = "measured",
        clock: Clock = _PS_CLOCK,
        evidence: EvidenceTag = EvidenceTag.MEASURED_CLASSICAL_LOOP,
    ) -> None:
        if not math.isfinite(intercept_us) or intercept_us < 0.0:
            raise ValueError(f"intercept_us must be finite >= 0, got {intercept_us!r}")
        if not math.isfinite(coefficient_us) or coefficient_us < 0.0:
            raise ValueError(f"coefficient_us must be finite >= 0, got {coefficient_us!r}")
        if not math.isfinite(exponent) or exponent <= 0.0:
            raise ValueError(f"exponent must be finite > 0, got {exponent!r}")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be finite > 0, got {scale!r}")
        self.intercept_us = float(intercept_us)
        self.coefficient_us = float(coefficient_us)
        self.exponent = float(exponent)
        self.scale = float(scale)
        self.source = str(source)
        self.clock = clock
        self.evidence = evidence

    @classmethod
    def epyc_9654_correlated(cls, distance: int) -> DetectionEventTime:
        """Preset from `jobs/strong_rule.sh` (AMD EPYC 9654, PyMatching 2.4 correlated)."""
        table: dict[int, tuple[float, float, float]] = {
            5: (0.1069, 0.34874, 1.2729),
            7: (0.2617, 0.22580, 1.3545),
            9: (0.5822, 0.27690, 1.3120),
            11: (1.0146, 0.14137, 1.3960),
        }
        if distance not in table:
            raise ValueError(f"No EPYC 9654 preset for distance={distance!r}; have {sorted(table)}")
        b, c, e = table[distance]
        return cls(
            intercept_us=b,
            coefficient_us=c,
            exponent=e,
            scale=1.0,
            source=f"EPYC 9654 PyMatching 2.4 correlated (d={distance})",
        )

    def latency_us(self, events: int) -> float:
        """Return model latency in microseconds for `events` detection events."""
        n = max(0, int(events))
        return self.scale * (self.intercept_us + self.coefficient_us * (n**self.exponent))

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Price `job` from its syndrome defect weight (`events`)."""
        del result
        us = self.latency_us(job.defect_weight)
        cycles = max(0, int(round(us_to_ticks(us) / self.clock.period_ticks)))
        return StageCycles(compute=cycles, clock=self.clock, evidence=self.evidence)
