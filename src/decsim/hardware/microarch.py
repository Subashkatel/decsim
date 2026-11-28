"""Composable DecoderChip microarchitecture builder and TechLibrary estimators.

Allows researchers to construct cycle-accurate, hardware-grounded decoder chips
from modular stages:
- InputStage: N-slot ping-pong input buffer (A/B/N) + optional embedded EventFormer
- PredecoderStage: PinballPredecoder (9-stage LP/HP DVFS), PromatchPredecoder, LazyPredecoder
- MemoryModel: RegisterFile, PortedSRAM, HashedBankMemory (22-bank conflict-free + RAW hazards)
- ComputeCore: algorithmic Decoder + TimingModel + II/pipe-depth/timeout semantics
- InterconnectModel: MeshInterconnect, ConvergecastTree, RadixCrossbar
- TechLibrary: FPGA (VU9P/VU19P) & ASIC (7nm/28nm/cryo-CMOS 4K) footprint + 4K budget check

Crucially, `DecoderChip` implements the `Decoder` Protocol directly, so it plugs
into any `Tier` in a `DecodeHierarchy` AND into standalone `DecoderBench`.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from decsim.core.engine import FRIDGE_CLOCK_250MHZ, Clock
from decsim.core.interfaces import (
    DecodeJob,
    Decoder,
    DecodeResult,
    EvidenceTag,
    HardwareFootprint,
    StageCycles,
    ThermalDomain,
    TimingModel,
)
from decsim.decoders.lazy import LazyDecoder
from decsim.hardware.controller import EventFormer


@dataclasses.dataclass
class InputStage:
    """N-slot input syndrome buffer (e.g. A/B ping-pong) + optional EventFormer."""

    num_slots: int = 2
    fetch_cycles_per_round: int = 1
    embedded_event_former: EventFormer | None = None

    def fetch_cycles(self, job: DecodeJob) -> int:
        """Cycles to stream `job` rounds into an active input slot."""
        base = max(1, self.fetch_cycles_per_round * max(1, job.num_rounds))
        if self.embedded_event_former is not None:
            base += 1
        return base


class PinballPredecoder:
    """Pinball 9-stage LP/HP DVFS cryo-CMOS pre-decoder (`arXiv:2512.09807`, 22 nm FDSOI 4 K).

    Calibrated to `2512.09807` Sec. V–VI:
    - LP mode: 12.5 MHz @ 0.48 V + body bias (~0.025 mW, 22.2x power reduction;
      9 pipeline stages = 720 ns < 800 ns cycle budget).
    - HP mode: 100 MHz @ 0.80 V (0.04–0.56 mW for d=3..21, < 0.05 mm^2 area).
    Resolves sparse isolated patterns locally via `LazyDecoder` and escalates
    complex patterns to the chip's main ComputeCore.
    """

    name = "pinball_dvfs"

    def __init__(
        self,
        *,
        pipeline_stages: int = 9,
        hp_defect_threshold: int = 4,
        lp_clock: Clock | None = None,
        hp_clock: Clock | None = None,
        lp_mw: float = 0.025,
        hp_mw: float = 0.56,
    ) -> None:
        self.pipeline_stages = max(1, pipeline_stages)
        self.hp_defect_threshold = hp_defect_threshold
        self.lp_clock = lp_clock or Clock(mhz=12.5, name="pinball_lp_12.5mhz")
        self.hp_clock = hp_clock or Clock(mhz=100.0, name="pinball_hp_100mhz")
        self.lp_mw = lp_mw
        self.hp_mw = hp_mw
        self._lazy = LazyDecoder()
        self.lp_invocations: int = 0
        self.hp_invocations: int = 0
        self.local_resolves: int = 0

    def reset_stats(self) -> None:
        """Reset DVFS invocation and local-resolve counters."""
        self.lp_invocations = 0
        self.hp_invocations = 0
        self.local_resolves = 0

    def predecode(self, job: DecodeJob) -> DecodeResult:
        """Run Pinball DVFS pre-decode and return `DecodeResult` with `StageCycles`."""
        is_hp = job.defect_weight > self.hp_defect_threshold
        if is_hp:
            self.hp_invocations += 1
            clk = self.hp_clock
            mw = self.hp_mw
        else:
            self.lp_invocations += 1
            clk = self.lp_clock
            mw = self.lp_mw
        res = self._lazy.decode(job)
        if not res.escalated and res.converged:
            self.local_resolves += 1
        stages = StageCycles(
            compute=self.pipeline_stages,
            writeback=1,
            clock=clk,
            evidence=EvidenceTag.SIMULATED_CYCLE_MODEL,
        )
        ticks = stages.total_ticks()
        return dataclasses.replace(
            res,
            service_ticks=ticks,
            stage_cycles=stages,
            energy_pj=mw * (ticks / 1_000.0),
            tier_name=self.name,
        )


class PromatchPredecoder:
    """Fast local Promatch-style weight-1/2 pattern matcher pre-decoder."""

    name = "promatch"

    def __init__(
        self,
        *,
        match_cycles: int = 3,
        max_local_defects: int = 4,
        clock: Clock | None = None,
        power_mw: float = 5.0,
    ) -> None:
        self.match_cycles = max(1, match_cycles)
        self.max_local_defects = max_local_defects
        self.clock = clock or FRIDGE_CLOCK_250MHZ
        self.power_mw = power_mw
        self._lazy = LazyDecoder()
        self.local_resolves: int = 0

    def reset_stats(self) -> None:
        """Reset local-resolve counter."""
        self.local_resolves = 0

    def predecode(self, job: DecodeJob) -> DecodeResult:
        """Resolve sparse patterns locally in `match_cycles`, else signal escalation."""
        stages = StageCycles(
            compute=self.match_cycles,
            writeback=1,
            clock=self.clock,
            evidence=EvidenceTag.SIMULATED_CYCLE_MODEL,
        )
        ticks = stages.total_ticks()
        energy = self.power_mw * (ticks / 1_000.0)
        if job.defect_weight > self.max_local_defects:
            n_obs = job.window_model.observable_count if job.window_model is not None else 1
            return DecodeResult(
                logical_flips=tuple(0 for _ in range(n_obs)),
                converged=False,
                escalated=True,
                service_ticks=ticks,
                stage_cycles=stages,
                energy_pj=energy,
                tier_name=self.name,
            )
        res = self._lazy.decode(job)
        if not res.escalated and res.converged:
            self.local_resolves += 1
        return dataclasses.replace(
            res,
            service_ticks=ticks,
            stage_cycles=stages,
            energy_pj=energy,
            tier_name=self.name,
        )


class LazyPredecoder:
    """Hardware wrapper around Delfosse `LazyDecoder` satisfying `PreDecoder`."""

    name = "lazy_hw"

    def __init__(
        self,
        *,
        cycles: int = 2,
        power_mw: float = 4.0,
        clock: Clock | None = None,
    ) -> None:
        self.cycles = max(1, cycles)
        self.power_mw = power_mw
        self.clock = clock or FRIDGE_CLOCK_250MHZ
        self._lazy = LazyDecoder()
        self.local_resolves: int = 0

    def reset_stats(self) -> None:
        """Reset local-resolve counter."""
        self.local_resolves = 0

    def predecode(self, job: DecodeJob) -> DecodeResult:
        """Run hardware Lazy pre-decode and return `DecodeResult` with `StageCycles`."""
        res = self._lazy.decode(job)
        if not res.escalated and res.converged:
            self.local_resolves += 1
        stages = StageCycles(
            compute=self.cycles,
            writeback=1,
            clock=self.clock,
            evidence=EvidenceTag.SIMULATED_CYCLE_MODEL,
        )
        ticks = stages.total_ticks()
        return dataclasses.replace(
            res,
            service_ticks=ticks,
            stage_cycles=stages,
            energy_pj=self.power_mw * (ticks / 1_000.0),
            tier_name=self.name,
        )


# ---------------------------------------------------------------------------
# On-Chip Memory Models (Bank Conflicts & RAW Hazards)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MemoryAccessCost:
    """Cycle overhead returned by an on-chip MemoryModel."""

    access_cycles: int
    bank_conflict_cycles: int
    raw_hazard_cycles: int


class RegisterFile:
    """Multi-ported register file with zero bank conflicts (small footprint)."""

    def __init__(
        self,
        *,
        read_ports: int = 2,
        write_ports: int = 1,
        capacity_bits: int = 4096,
        access_cycles: int = 1,
    ) -> None:
        self.read_ports = max(1, read_ports)
        self.write_ports = max(1, write_ports)
        self.capacity_bits = capacity_bits
        self.access_cycles = max(1, access_cycles)

    def estimate_access(self, addresses: Sequence[int]) -> MemoryAccessCost:
        """Compute register-file access cycles for `addresses`."""
        n = len(addresses)
        if n == 0:
            return MemoryAccessCost(0, 0, 0)
        cycles = math.ceil(n / self.read_ports) * self.access_cycles
        return MemoryAccessCost(cycles, 0, 0)


class PortedSRAM:
    """Banked ported SRAM modeling both bank conflicts and RAW pipeline hazards."""

    def __init__(
        self,
        *,
        num_banks: int = 4,
        ports_per_bank: int = 1,
        capacity_bits: int = 262_144,
        access_cycles: int = 1,
        raw_hazard_cycles: int = 1,
    ) -> None:
        if num_banks <= 0 or ports_per_bank <= 0:
            raise ValueError("num_banks and ports_per_bank must be >= 1")
        self.num_banks = num_banks
        self.ports_per_bank = ports_per_bank
        self.capacity_bits = capacity_bits
        self.access_cycles = max(1, access_cycles)
        self.raw_hazard_cycles = max(0, raw_hazard_cycles)

    def estimate_access(self, addresses: Sequence[int]) -> MemoryAccessCost:
        """Estimate bank conflicts & back-to-back RAW hazards for `addresses`."""
        if not addresses:
            return MemoryAccessCost(0, 0, 0)
        counts: dict[int, int] = {}
        raw_hazards = 0
        prev_addr: int | None = None
        for addr in addresses:
            bank = int(addr) % self.num_banks
            counts[bank] = counts.get(bank, 0) + 1
            if prev_addr is not None and abs(int(addr) - prev_addr) <= 1:
                raw_hazards += 1
            prev_addr = int(addr)
        conflicts = sum(max(0, c - self.ports_per_bank) for c in counts.values())
        return MemoryAccessCost(
            access_cycles=self.access_cycles,
            bank_conflict_cycles=conflicts * self.access_cycles,
            raw_hazard_cycles=raw_hazards * self.raw_hazard_cycles,
        )


class HashedBankMemory:
    """22-bank (configurable) conflict-free hashed SRAM with XOR-folding hash.

    Reduces stride-induced bank conflicts compared to naive modulo banking on
    3D surface-code detector grids while still accounting for residual hash
    collisions and read-after-write hazards.
    """

    def __init__(
        self,
        *,
        num_banks: int = 22,
        ports_per_bank: int = 1,
        capacity_bits: int = 524_288,
        access_cycles: int = 1,
        raw_hazard_cycles: int = 1,
    ) -> None:
        if num_banks <= 0:
            raise ValueError("num_banks must be >= 1")
        self.num_banks = num_banks
        self.ports_per_bank = max(1, ports_per_bank)
        self.capacity_bits = capacity_bits
        self.access_cycles = max(1, access_cycles)
        self.raw_hazard_cycles = max(0, raw_hazard_cycles)

    def bank_for(self, addr: int) -> int:
        """XOR-folded prime-stride bank hash reducing 2D/3D stencil conflicts."""
        x = int(addr)
        folded = x ^ (x >> 4) ^ ((x * 7) >> 2)
        return folded % self.num_banks

    def estimate_access(self, addresses: Sequence[int]) -> MemoryAccessCost:
        """Compute hashed-bank conflicts and RAW hazards for `addresses`."""
        if not addresses:
            return MemoryAccessCost(0, 0, 0)
        counts: dict[int, int] = {}
        raw_hazards = 0
        prev_bank: int | None = None
        for addr in addresses:
            b = self.bank_for(addr)
            counts[b] = counts.get(b, 0) + 1
            if prev_bank is not None and b == prev_bank:
                raw_hazards += 1
            prev_bank = b
        conflicts = sum(max(0, c - self.ports_per_bank) for c in counts.values())
        return MemoryAccessCost(
            access_cycles=self.access_cycles,
            bank_conflict_cycles=conflicts * self.access_cycles,
            raw_hazard_cycles=raw_hazards * self.raw_hazard_cycles,
        )


# ---------------------------------------------------------------------------
# On-Chip Interconnect Models
# ---------------------------------------------------------------------------


class MeshInterconnect:
    """On-chip 2D PE-mesh interconnect (e.g. distributed UF PE array)."""

    def __init__(self, *, width: int = 5, height: int = 5, hop_cycles: int = 1) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.hop_cycles = max(1, hop_cycles)

    def sync_cycles(self, active_nodes: int) -> int:
        """Diameter/traversal cycles across active PEs."""
        if active_nodes <= 1:
            return 0
        span = min(self.width + self.height - 2, max(1, int(math.sqrt(active_nodes))))
        return span * self.hop_cycles


class ConvergecastTree:
    """Helios-style global convergence / parity-reduction tree (`ceil(log_r N)`)."""

    def __init__(self, *, num_leaves: int = 64, radix: int = 4, hop_cycles: int = 1) -> None:
        self.num_leaves = max(1, num_leaves)
        self.radix = max(2, radix)
        self.hop_cycles = max(1, hop_cycles)

    def sync_cycles(self, active_nodes: int) -> int:
        """Tree reduction depth cycles."""
        if active_nodes <= 0:
            return 0
        levels = max(1, int(math.ceil(math.log(max(2, self.num_leaves), self.radix))))
        return levels * self.hop_cycles


class RadixCrossbar:
    """On-chip crossbar with arbitration cycles scaling with contention."""

    def __init__(self, *, ports: int = 16, arbitration_cycles: int = 1) -> None:
        self.ports = max(1, ports)
        self.arbitration_cycles = max(1, arbitration_cycles)

    def sync_cycles(self, active_nodes: int) -> int:
        """Arbitration + crossbar traversal cycles."""
        if active_nodes <= 0:
            return 0
        rounds = max(1, math.ceil(active_nodes / self.ports))
        return rounds * self.arbitration_cycles


# ---------------------------------------------------------------------------
# ComputeCore, TechLibrary, and Composable DecoderChip
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ComputeCore:
    """Algorithmic core + timing model + pipeline/timeout semantics."""

    decoder: Decoder
    timing: TimingModel | None = None
    ii_cycles: int = 1
    pipe_depth: int = 4
    timeout_cycles: int | None = None
    timeout_policy: str = "abort_escalate"  # "abort_escalate" | "emit_best"


class TechLibrary:
    """Calibrated FPGA & ASIC resource, area, power, and 4K-budget estimator."""

    _PROFILES: dict[str, dict[str, float]] = {
        "xilinx_vu9p": {
            "luts_per_pe": 140.0,
            "ffs_per_pe": 110.0,
            "mw_per_pe": 0.45,
            "static_mw": 2500.0,
            "fmax_mhz": 250.0,
            "area_per_pe_mm2": 0.0,
        },
        "xilinx_vu19p": {
            "luts_per_pe": 135.0,
            "ffs_per_pe": 105.0,
            "mw_per_pe": 0.42,
            "static_mw": 3500.0,
            "fmax_mhz": 275.0,
            "area_per_pe_mm2": 0.0,
        },
        "asic_28nm": {
            "luts_per_pe": 0.0,
            "ffs_per_pe": 90.0,
            "mw_per_pe": 0.08,
            "static_mw": 25.0,
            "fmax_mhz": 800.0,
            "area_per_pe_mm2": 0.0045,
        },
        "asic_12nm": {
            # Calibrated to Riverlane CC 12 nm FinFET Table II (2309.05558):
            # 2000 MHz, 0.064 mm^2 & 7.85 mW (7.72 dyn + 0.13 leak) at d=23
            "luts_per_pe": 0.0,
            "ffs_per_pe": 30.0,
            "mw_per_pe": 0.0145,
            "static_mw": 0.13,
            "fmax_mhz": 2000.0,
            "area_per_pe_mm2": 0.00012,
        },
        "asic_7nm": {
            "luts_per_pe": 0.0,
            "ffs_per_pe": 90.0,
            "mw_per_pe": 0.025,
            "static_mw": 10.0,
            "fmax_mhz": 1200.0,
            "area_per_pe_mm2": 0.0009,
        },
        "cryo_cmos_4k": {
            # Calibrated to Pinball 22 nm FDSOI 4 K (2512.09807):
            # 100 MHz HP / 12.5 MHz LP, <0.05 mm^2 & 0.04-0.56 mW (d=3..21)
            "luts_per_pe": 0.0,
            "ffs_per_pe": 40.0,
            "mw_per_pe": 0.0012,
            "static_mw": 0.02,
            "fmax_mhz": 100.0,
            "area_per_pe_mm2": 0.00011,
        },
    }

    @classmethod
    def estimate_footprint(
        cls,
        *,
        tech: str = "xilinx_vu9p",
        num_pes: int = 25,
        sram_kb: float = 64.0,
        thermal_stage: str = "300K",
    ) -> HardwareFootprint:
        """Compute a HardwareFootprint for `num_pes` + `sram_kb` on `tech`."""
        if tech not in cls._PROFILES:
            raise ValueError(f"unknown tech {tech!r}; choose from {sorted(cls._PROFILES)}")
        p = cls._PROFILES[tech]
        luts = int(round(num_pes * p["luts_per_pe"]))
        ffs = int(round(num_pes * p["ffs_per_pe"]))
        dyn_mw = num_pes * p["mw_per_pe"] + 0.04 * sram_kb
        area = num_pes * p["area_per_pe_mm2"] + (
            0.0015 * sram_kb if tech.startswith(("asic", "cryo")) else 0.0
        )
        ev = (
            EvidenceTag.SYNTHESIS_ESTIMATE
            if tech.startswith("xilinx")
            else EvidenceTag.POST_LAYOUT_ESTIMATE
        )
        return HardwareFootprint(
            luts=luts,
            ffs=ffs,
            bram_kb=sram_kb,
            area_mm2=area,
            dynamic_mw=dyn_mw,
            static_mw=p["static_mw"],
            fmax_mhz=p["fmax_mhz"],
            thermal_stage="4K" if tech == "cryo_cmos_4k" else thermal_stage,
            evidence=ev,
        )

    @staticmethod
    def is_4k_feasible(footprint: HardwareFootprint, *, budget_mw: float = 1500.0) -> bool:
        """Return True iff `footprint.total_mw <= budget_mw` for 4K dilution fridge."""
        return footprint.total_mw <= budget_mw


class DecoderChip:
    """Composable hardware decoder chip implementing the `Decoder` Protocol."""

    def __init__(
        self,
        *,
        name: str = "decoder_chip",
        input_stage: InputStage | None = None,
        predecoder: Any = None,
        memory: RegisterFile | PortedSRAM | HashedBankMemory | None = None,
        core: ComputeCore,
        interconnect: MeshInterconnect | ConvergecastTree | RadixCrossbar | None = None,
        clock: Clock | None = None,
        footprint: HardwareFootprint | None = None,
        thermal_domain: ThermalDomain | None = None,
    ) -> None:
        self.name = name
        self.input_stage = input_stage if input_stage is not None else InputStage()
        self.predecoder = predecoder
        self.memory = memory if memory is not None else HashedBankMemory()
        self.core = core
        self.interconnect = interconnect if interconnect is not None else ConvergecastTree()
        self.clock = clock if clock is not None else FRIDGE_CLOCK_250MHZ
        if footprint is not None:
            self.footprint = footprint
        else:
            mem_kb = max(1.0, float(getattr(self.memory, "capacity_bits", 0)) / 8192.0)
            self.footprint = TechLibrary.estimate_footprint(sram_kb=mem_kb)
        self.thermal_domain = thermal_domain or ThermalDomain(stage=self.footprint.thermal_stage)
        self.total_decodes: int = 0
        self.predecoder_hits: int = 0
        self.timeouts: int = 0
        self._prev_compute_cycles: int = 0

    def reset_pipeline(self) -> None:
        """Reset inter-window ping-pong pipeline state between independent shots."""
        self._prev_compute_cycles = 0

    def reset_stats(self) -> None:
        """Reset chip decode/hit/timeout counters and predecoder stats."""
        self.reset_pipeline()
        self.total_decodes = 0
        self.predecoder_hits = 0
        self.timeouts = 0
        if self.predecoder is not None and hasattr(self.predecoder, "reset_stats"):
            self.predecoder.reset_stats()
        if self.core.timing is not None and hasattr(self.core.timing, "reset_stats"):
            self.core.timing.reset_stats()

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Execute full microarchitectural pipeline and return `DecodeResult` + `StageCycles`."""
        self.total_decodes += 1
        raw_fetch_c = self.input_stage.fetch_cycles(job)
        # Double/N-buffered A/B ping-pong hides input fetch behind prior compute
        if self.input_stage.num_slots >= 2 and self._prev_compute_cycles > 0:
            fetch_c = max(0, raw_fetch_c - self._prev_compute_cycles)
        else:
            fetch_c = raw_fetch_c
        active_clock = self.clock
        active_mw = self.footprint.total_mw

        # Stage 1: optional PreDecoder fast path (supports built-in & custom PreDecoder!)
        if self.predecoder is not None:
            pre_res = self.predecoder.predecode(job)
            pre_sc = pre_res.stage_cycles
            pre_cycles = pre_sc.compute if pre_sc is not None else 1
            pre_clk = (
                pre_sc.clock if (pre_sc is not None and pre_sc.clock is not None) else active_clock
            )
            if not pre_res.escalated and pre_res.converged:
                self.predecoder_hits += 1
                self._prev_compute_cycles = pre_cycles
                stages = StageCycles(
                    fetch=fetch_c,
                    compute=pre_cycles,
                    writeback=1,
                    clock=pre_clk,
                    evidence=EvidenceTag.SIMULATED_CYCLE_MODEL,
                )
                ticks = stages.total_ticks()
                energy_pj = (
                    pre_res.energy_pj if pre_res.energy_pj > 0.0 else active_mw * (ticks / 1_000.0)
                )
                return dataclasses.replace(
                    pre_res,
                    service_ticks=ticks,
                    stage_cycles=stages,
                    tier_name=self.name,
                    energy_pj=energy_pj,
                )
            # Predecoder miss: charge predecode check time converted into main chip clock
            pre_ticks = pre_clk.cycles_to_ticks(pre_cycles)
            fetch_c += max(1, int(math.ceil(pre_ticks / active_clock.period_ticks)))

        # Stage 2: on-chip memory access cost (bank conflicts & RAW hazards)
        lit_addrs = [int(i) for i in np.flatnonzero(job.syndrome)]
        mem_cost = self.memory.estimate_access(lit_addrs)

        # Stage 3: main compute core + decoupled timing model (respects core.timing.clock!)
        if self.core.timing is not None and hasattr(self.core.timing, "time_call"):
            core_res = self.core.timing.time_call(lambda: self.core.decoder.decode(job))
        else:
            core_res = self.core.decoder.decode(job)
        overlap_mem = False
        extra_wb_c = 0
        if self.core.timing is not None:
            base_stages = self.core.timing.estimate(job, core_res)
            src_clk = base_stages.clock if base_stages.clock is not None else active_clock
            if src_clk.period_ticks != active_clock.period_ticks:
                base_comp_c = int(
                    math.ceil(
                        src_clk.cycles_to_ticks(base_stages.compute) / active_clock.period_ticks
                    )
                )
                conf_c = int(
                    math.ceil(
                        src_clk.cycles_to_ticks(base_stages.confidence) / active_clock.period_ticks
                    )
                )
                extra_fetch_c = int(
                    math.ceil(
                        src_clk.cycles_to_ticks(base_stages.fetch) / active_clock.period_ticks
                    )
                )
                extra_wb_c = int(
                    math.ceil(
                        src_clk.cycles_to_ticks(base_stages.writeback) / active_clock.period_ticks
                    )
                )
            else:
                base_comp_c = base_stages.compute
                conf_c = base_stages.confidence
                extra_fetch_c = base_stages.fetch
                extra_wb_c = base_stages.writeback
            fetch_c += extra_fetch_c
            compute_c = max(self.core.ii_cycles, base_comp_c + self.core.pipe_depth)
            spill_t = base_stages.memory_spill_ticks
            overlap_mem = base_stages.overlap_memory
            ev = base_stages.evidence
        else:
            compute_c = self.core.pipe_depth + max(1, len(lit_addrs) * self.core.ii_cycles)
            conf_c = 0
            spill_t = 0
            ev = EvidenceTag.SIMULATED_CYCLE_MODEL

        # Stage 4: on-chip interconnect sync + writeback (respecting RegisterFile write_ports)
        sync_c = self.interconnect.sync_cycles(len(lit_addrs))
        rf_wb = (
            math.ceil(max(1, len(lit_addrs)) / self.memory.write_ports) * self.memory.access_cycles
            if isinstance(self.memory, RegisterFile)
            else 1
        )
        writeback_c = rf_wb + sync_c + extra_wb_c
        comp_total = compute_c + mem_cost.access_cycles
        bank_c = mem_cost.bank_conflict_cycles
        raw_c = mem_cost.raw_hazard_cycles

        total_c = fetch_c + comp_total + conf_c + writeback_c + bank_c + raw_c
        pre_timeout_ticks = StageCycles(
            fetch=fetch_c,
            compute=comp_total,
            confidence=conf_c,
            writeback=writeback_c,
            bank_conflict_cycles=bank_c,
            raw_hazard_cycles=raw_c,
            memory_spill_ticks=spill_t,
            overlap_memory=overlap_mem,
            clock=active_clock,
            evidence=ev,
        ).total_ticks()
        timed_out = False
        escalated = core_res.escalated
        if self.core.timeout_cycles is not None:
            cap_ticks = active_clock.cycles_to_ticks(max(0, self.core.timeout_cycles))
            if total_c > self.core.timeout_cycles or pre_timeout_ticks > cap_ticks:
                timed_out = True
                self.timeouts += 1
                # Strictly cap total_cycles <= timeout_cycles AND total_ticks <= cap_ticks
                cap = max(0, self.core.timeout_cycles)
                fetch_c = min(fetch_c, cap)
                rem = cap - fetch_c
                writeback_c = min(writeback_c, rem)
                rem -= writeback_c
                conf_c = min(conf_c, rem)
                rem -= conf_c
                bank_c = min(bank_c, rem)
                rem -= bank_c
                raw_c = min(raw_c, rem)
                rem -= raw_c
                comp_total = min(comp_total, rem)
                non_spill_ticks = active_clock.cycles_to_ticks(
                    fetch_c + comp_total + conf_c + writeback_c + bank_c + raw_c
                )
                if overlap_mem:
                    spill_t = min(spill_t, cap_ticks)
                else:
                    spill_t = min(spill_t, max(0, cap_ticks - non_spill_ticks))
                if self.core.timeout_policy == "abort_escalate":
                    escalated = True

        self._prev_compute_cycles = comp_total
        stages = StageCycles(
            fetch=fetch_c,
            compute=comp_total,
            confidence=conf_c,
            writeback=writeback_c,
            bank_conflict_cycles=bank_c,
            raw_hazard_cycles=raw_c,
            memory_spill_ticks=spill_t,
            overlap_memory=overlap_mem,
            clock=active_clock,
            evidence=ev,
        )
        ticks = stages.total_ticks()
        # Energy (pJ) = Power (mW) * time (ns)
        energy_pj = active_mw * (ticks / 1_000.0)
        return dataclasses.replace(
            core_res,
            service_ticks=ticks,
            stage_cycles=stages,
            timed_out=timed_out,
            escalated=escalated,
            tier_name=self.name,
            energy_pj=energy_pj,
        )
