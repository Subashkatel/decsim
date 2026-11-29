"""Multi-zone heterogeneous QPU with cross-modality clocks, erasures, and idling noise.

Supports:
- Cross-modality round timing models:
  - PeriodicClock: superconducting (~1.0 us) & spin (~10 us)
  - ShuttlingTransportClock: neutral-atom optical tweezer transport (~0.5-2 ms)
  - QccdLayerClock: trapped-ion QCCD (e.g. Quantinuum HeliosQccdQpu — explicitly
    distinct from HeliosFpgaCycleModel!)
- Multi-zone QPU (memory / compute / magic_factory zones) with SI1000 & SD6
  noise, cosmic-ray burst injection, heralded erasure/atom-loss sideband
  (`EdgeWeightOverlay`), and closed-loop stall-induced idling decoherence.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from decsim.core.engine import ticks_to_us, us_to_ticks
from decsim.core.interfaces import EdgeWeightOverlay, EvidenceTag, SyndromePacket
from decsim.hardware.factories import InfiniteFactory, MagicStateOutcome


@functools.lru_cache(maxsize=128)
def _qpu_accepted_kwargs(func: Any) -> tuple[frozenset[str], bool]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return frozenset(), False
    names: set[str] = set()
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(param.name)
    return frozenset(names), has_var_kw


def invoke_apply_stall(
    qpu: Any,
    stall_ticks: int,
    *,
    zone_name: str | None = None,
    distance: int | None = None,
    physical_error_rate: float | None = None,
    noise_model: str | None = None,
    patch_id: Any = None,
    stall_start_tick: int = 0,
    reason: str = "barrier",
) -> bool:
    """Invoke `qpu.apply_stall` passing only kwargs accepted by its signature."""
    fn = qpu.apply_stall
    key_fn = getattr(fn, "__func__", fn)
    accepted, has_var_kw = _qpu_accepted_kwargs(key_fn)
    all_kwargs = {
        "zone_name": zone_name,
        "distance": distance,
        "physical_error_rate": physical_error_rate,
        "noise_model": noise_model,
        "patch_id": patch_id,
        "stall_start_tick": stall_start_tick,
        "reason": reason,
    }
    if has_var_kw:
        return bool(fn(stall_ticks, **all_kwargs))
    return bool(fn(stall_ticks, **{k: v for k, v in all_kwargs.items() if k in accepted}))


class PeriodicClock:
    """Fixed-period stabilizer round clock (superconducting, spin qubits)."""

    def __init__(self, *, round_us: float = 1.0, name: str = "periodic") -> None:
        if round_us <= 0:
            raise ValueError(f"round_us must be > 0, got {round_us!r}")
        self.round_us = round_us
        self.round_ticks = us_to_ticks(round_us)
        self.name = name

    def round_duration_ticks(self, round_idx: int) -> int:
        """Duration of stabilizer round `round_idx` in ticks."""
        del round_idx
        return self.round_ticks


class ShuttlingTransportClock:
    """Neutral-atom QEC round clock including tweezer shuttling & readout."""

    def __init__(
        self,
        *,
        gate_us: float = 40.0,
        transport_us: float = 350.0,
        readout_us: float = 500.0,
        moves_per_round: int = 2,
        rearrangement_interval: int = 10,
        rearrangement_us: float = 1500.0,
    ) -> None:
        self.gate_us = gate_us
        self.transport_us = transport_us
        self.readout_us = readout_us
        self.moves_per_round = moves_per_round
        self.rearrangement_interval = rearrangement_interval
        self.rearrangement_us = rearrangement_us
        self.name = "neutral_atom_shuttling"

    def round_duration_ticks(self, round_idx: int) -> int:
        """Round duration including periodic atom-loss rearrangement overhead."""
        us = self.gate_us + self.moves_per_round * self.transport_us + self.readout_us
        if (
            self.rearrangement_interval > 0
            and round_idx > 0
            and round_idx % self.rearrangement_interval == 0
        ):
            us += self.rearrangement_us
        return us_to_ticks(us)


class QccdLayerClock:
    """Trapped-ion QCCD layer clock (e.g., Quantinuum HeliosQccdQpu)."""

    def __init__(
        self,
        *,
        ion_transport_us: float = 200.0,
        split_merge_us: float = 160.0,
        gate_us: float = 50.0,
        readout_us: float = 300.0,
        zones_traversed: int = 2,
    ) -> None:
        self.ion_transport_us = ion_transport_us
        self.split_merge_us = split_merge_us
        self.gate_us = gate_us
        self.readout_us = readout_us
        self.zones_traversed = zones_traversed
        self.name = "qccd_layer"

    def round_duration_ticks(self, round_idx: int) -> int:
        """Duration of one QCCD stabilizer round in ticks."""
        del round_idx
        us = (
            self.zones_traversed * (self.ion_transport_us + self.split_merge_us)
            + self.gate_us
            + self.readout_us
        )
        return us_to_ticks(us)


@dataclasses.dataclass
class Zone:
    """One physical zone inside a heterogeneous QPU (e.g. compute, memory, factory)."""

    name: str
    modality: str = "superconducting"
    round_clock: Any = dataclasses.field(default_factory=lambda: PeriodicClock(round_us=1.0))
    distance: int = 5
    base_error_rate: float = 1e-3
    noise_model: str = "si1000"
    idling_rate_per_us: float = 1e-4
    erasure_rate: float = 0.0
    burst_prob: float = 0.0
    burst_error_multiplier: float = 5.0
    evidence: EvidenceTag = EvidenceTag.ANALYTICAL

    def __post_init__(self) -> None:
        if self.erasure_rate < 0.0 or self.erasure_rate > 1.0:
            raise ValueError(f"erasure_rate must be in [0, 1], got {self.erasure_rate!r}")
        if self.erasure_rate > 0.0:
            raise NotImplementedError(
                "Synthetic detector-level Zone.erasure_rate > 0 is disabled because random "
                "uncoupled zero-weight overlays corrupt decoding accuracy. Sample true heralded "
                "erasures in a Stim circuit and supply their edge indices via EdgeWeightOverlay."
            )


class QPU:
    """Multi-zone QPU model with erasure sideband, bursts, and stall idling noise."""

    def __init__(
        self,
        *,
        zones: dict[str, Zone] | None = None,
        magic_factory: Any = None,
        seed: int = 0,
        name: str = "qpu",
    ) -> None:
        self.zones: dict[str, Zone] = (
            dict(zones) if zones is not None else {"compute": Zone(name="compute")}
        )
        self.magic_factory = magic_factory if magic_factory is not None else InfiniteFactory()
        self.name = name
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._magic_error_rng = np.random.default_rng(
            np.random.SeedSequence([self._seed, 0x4D414749])
        )
        self.total_stall_ticks: int = 0
        self.stall_induced_flips: int = 0
        self.burst_rounds_injected: int = 0
        self.erasure_events: int = 0
        self.magic_state_errors: int = 0
        self.magic_state_rejections: int = 0

    def reset_stats(self, *, seed: int | None = None) -> None:
        """Reset cumulative QPU telemetry counters & RNG stream at the start of a new run."""
        eff_seed = self._seed if seed is None else int(seed)
        self._rng = np.random.default_rng(eff_seed)
        self._magic_error_rng = np.random.default_rng(
            np.random.SeedSequence([eff_seed, 0x4D414749])
        )
        self.total_stall_ticks = 0
        self.stall_induced_flips = 0
        self.burst_rounds_injected = 0
        self.erasure_events = 0
        self.magic_state_errors = 0
        self.magic_state_rejections = 0
        if hasattr(self.magic_factory, "reset_stats"):
            self.magic_factory.reset_stats()

    def nominal_round_ticks(self, zone_name: str | None = None) -> int:
        """Return nominal single-round duration in ticks for `zone_name`."""
        return int(self.get_zone(zone_name).round_clock.round_duration_ticks(0))

    def evidence_by_component(self) -> dict[str, EvidenceTag]:
        """Return provenance tags keyed by QPU zone component name."""
        out: dict[str, EvidenceTag] = {}
        for z_name, z_obj in self.zones.items():
            if hasattr(z_obj, "evidence"):
                out[f"qpu:zone:{z_name}"] = z_obj.evidence
        return out

    def sample_round_burst_faults(
        self,
        round_faults: Sequence[Any],
        *,
        zone_name: str | None = None,
    ) -> Sequence[int]:
        """Sample catalog fault indices fired by a cosmic-ray / TLS burst on one round."""
        zone = self.get_zone(zone_name)
        if zone.burst_prob <= 0.0 or float(self._rng.random()) >= zone.burst_prob:
            return ()
        self.burst_rounds_injected += 1
        if not round_faults:
            return ()
        multiplier = max(0.0, float(zone.burst_error_multiplier))
        probabilities = np.array(
            [min(0.45, fault.probability * multiplier) for fault in round_faults],
            dtype=np.float64,
        )
        return tuple(
            int(i) for i in np.flatnonzero(self._rng.random(len(round_faults)) < probabilities)
        )

    def sample_magic_error(self, outcome: MagicStateOutcome) -> bool:
        """Return True if a consumed magic state injects a logical T-state error."""
        if outcome.error_injected is not None:
            flip = bool(outcome.error_injected)
        else:
            p_err = float(outcome.output_error_rate)
            if p_err <= 0.0:
                return False
            if p_err >= 1.0:
                flip = True
            else:
                flip = float(self._magic_error_rng.random()) < p_err
        if flip:
            self.magic_state_errors += 1
        return flip

    def get_zone(self, zone_name: str | None = None) -> Zone:
        """Return named zone or the first/default zone."""
        if zone_name is not None and zone_name in self.zones:
            return self.zones[zone_name]
        return next(iter(self.zones.values()))

    def round_timestamps(
        self,
        num_rounds: int,
        *,
        zone_name: str | None = None,
        start_tick: int = 0,
    ) -> list[int]:
        """Generate completion timestamps for `num_rounds` rounds in `zone_name`."""
        zone = self.get_zone(zone_name)
        t = start_tick
        out: list[int] = []
        for r in range(num_rounds):
            t += zone.round_clock.round_duration_ticks(r)
            out.append(t)
        return out

    def stall_idling_error_prob(
        self,
        stall_ticks: int,
        *,
        zone_name: str | None = None,
        distance: int | None = None,
        physical_error_rate: float | None = None,
        noise_model: str | None = None,
    ) -> float:
        """Compute idling error probability during a barrier stall.

        When `distance >= 3`, models the stalled logical patch running
        `n_rounds = stall_us / round_us` idle QEC cycles with code-suppressed
        per-round logical error rate `p_L_round = min(0.5, A * (p_eff / p_th)^((d+1)/2))`.
        When `physical_error_rate` is supplied (from `workload.p`), uses
        high-shot Stim-fitted constants (`SI1000`: `A=0.011, p_th=0.0083`,
        `SD6`/default: `A=0.018, p_th=0.0089`, matching Stim across `d=3..7`
        and `p=0.001..0.005` within `0.92-1.09x`); otherwise falls back to
        `zone.idling_rate_per_us`.
        """
        if stall_ticks <= 0:
            return 0.0
        zone = self.get_zone(zone_name)
        stall_us = ticks_to_us(stall_ticks)
        if distance is None or distance < 3:
            return -math.expm1(-zone.idling_rate_per_us * stall_us)
        round_us = max(1e-6, ticks_to_us(zone.round_clock.round_duration_ticks(0)))
        n_rounds = stall_us / round_us
        if physical_error_rate is not None and physical_error_rate > 0.0:
            nm = (noise_model or zone.noise_model or "si1000").lower()
            if "si1000" in nm:
                prefactor, p_th = 0.011, 0.0083
            else:
                prefactor, p_th = 0.018, 0.0089
            p_eff = float(physical_error_rate)
        else:
            if zone.idling_rate_per_us <= 0.0:
                return 0.0
            p_th = 0.01
            p_eff = -math.expm1(-zone.idling_rate_per_us * round_us)
            prefactor = 0.1
        p_l_round = min(0.5, prefactor * ((p_eff / p_th) ** (0.5 * (int(distance) + 1))))
        if p_l_round <= 0.0:
            return 0.0
        if p_l_round >= 0.5:
            return 0.5
        return 0.5 * (1.0 - (1.0 - 2.0 * p_l_round) ** n_rounds)

    def apply_stall(
        self,
        stall_ticks: int,
        *,
        zone_name: str | None = None,
        distance: int | None = None,
        physical_error_rate: float | None = None,
        noise_model: str | None = None,
        patch_id: Any = None,
        stall_start_tick: int = 0,
        reason: str = "barrier",
    ) -> bool:
        """Record a QPU barrier stall; return True if idling noise triggers a flip."""
        del patch_id, stall_start_tick, reason
        if stall_ticks <= 0:
            return False
        self.total_stall_ticks += stall_ticks
        p_idle = self.stall_idling_error_prob(
            stall_ticks,
            zone_name=zone_name,
            distance=distance,
            physical_error_rate=physical_error_rate,
            noise_model=noise_model,
        )
        if float(self._rng.random()) < p_idle:
            self.stall_induced_flips += 1
            return True
        return False

    def sample_erasure_flags(
        self, num_detectors: int, *, zone_name: str | None = None
    ) -> tuple[int, ...]:
        """Sample heralded erasure / atom-loss indices for one syndrome round."""
        zone = self.get_zone(zone_name)
        if zone.erasure_rate <= 0.0 or num_detectors <= 0:
            return ()
        mask = self._rng.random(num_detectors) < zone.erasure_rate
        flags = tuple(int(i) for i in np.flatnonzero(mask))
        self.erasure_events += len(flags)
        return flags

    @staticmethod
    def build_erasure_overlay(
        erasure_flags: tuple[int, ...],
        num_edges: int,
    ) -> EdgeWeightOverlay | None:
        """Convert heralded erasure indices into a zero-rebuild EdgeWeightOverlay."""
        if not erasure_flags or num_edges <= 0:
            return None
        valid = tuple(sorted({e for e in erasure_flags if 0 <= e < num_edges}))
        if not valid:
            return None
        return EdgeWeightOverlay(zero_weight_edges=valid)

    def emit_round_packet(
        self,
        *,
        block_id: Any,
        round_idx: int,
        t_ready_ticks: int,
        detectors: np.ndarray,
        zone_name: str | None = None,
        is_final_round: bool = False,
        skip_burst: bool = False,
    ) -> SyndromePacket:
        """Package one QPU round with optional cosmic-ray burst & erasure sideband."""
        zone = self.get_zone(zone_name)
        dets = np.asarray(detectors, dtype=np.uint8)
        if not skip_burst and zone.burst_prob > 0.0 and float(self._rng.random()) < zone.burst_prob:
            self.burst_rounds_injected += 1
            burst_p = min(0.45, zone.base_error_rate * zone.burst_error_multiplier)
            flips = np.asarray(self._rng.random(dets.shape) < burst_p, dtype=np.uint8)
            dets = dets ^ flips
        erasures = self.sample_erasure_flags(int(dets.size), zone_name=zone_name)
        return SyndromePacket(
            block_id=block_id,
            round_idx=round_idx,
            t_ready_ticks=t_ready_ticks,
            detectors=dets,
            size_bits=int(dets.size),
            erasure_flags=erasures,
            is_final_round=is_final_round,
        )


def SuperconductingQpu(
    *,
    distance: int = 5,
    round_us: float = 1.0,
    base_error_rate: float = 1e-3,
    noise_model: str = "si1000",
    seed: int = 0,
) -> QPU:
    """Superconducting transmon QPU preset (Google/IBM-style ~1.0 us rounds)."""
    return QPU(
        zones={
            "compute": Zone(
                name="compute",
                modality="superconducting",
                round_clock=PeriodicClock(round_us=round_us, name="sc_periodic"),
                distance=distance,
                base_error_rate=base_error_rate,
                noise_model=noise_model,
                idling_rate_per_us=2e-4,
                evidence=EvidenceTag.ANALYTICAL,
            )
        },
        seed=seed,
        name="superconducting_qpu",
    )


def SpinQubitQpu(
    *,
    distance: int = 5,
    round_us: float = 10.0,
    base_error_rate: float = 1e-3,
    seed: int = 0,
) -> QPU:
    """Silicon spin-qubit QPU preset (~10 us stabilizer rounds)."""
    return QPU(
        zones={
            "compute": Zone(
                name="compute",
                modality="spin",
                round_clock=PeriodicClock(round_us=round_us, name="spin_periodic"),
                distance=distance,
                base_error_rate=base_error_rate,
                noise_model="si1000",
                idling_rate_per_us=2e-5,
                evidence=EvidenceTag.ANALYTICAL,
            )
        },
        seed=seed,
        name="spin_qubit_qpu",
    )


def NeutralAtomQpu(
    *,
    distance: int = 5,
    base_error_rate: float = 1e-3,
    erasure_rate: float = 0.0,
    seed: int = 0,
) -> QPU:
    """Neutral-atom tweezer QPU preset (shuttling transport clock; erasure_rate=0 default)."""
    return QPU(
        zones={
            "compute": Zone(
                name="compute",
                modality="neutral_atom",
                round_clock=ShuttlingTransportClock(),
                distance=distance,
                base_error_rate=base_error_rate,
                noise_model="sd6",
                idling_rate_per_us=1e-6,
                erasure_rate=erasure_rate,
                evidence=EvidenceTag.ANALYTICAL,
            )
        },
        seed=seed,
        name="neutral_atom_qpu",
    )


def HeliosQccdQpu(
    *,
    distance: int = 5,
    base_error_rate: float = 1e-3,
    seed: int = 0,
) -> QPU:
    """Quantinuum Helios trapped-ion QCCD processor preset (distinct from Helios FPGA!)."""
    return QPU(
        zones={
            "compute": Zone(
                name="compute",
                modality="trapped_ion_qccd",
                round_clock=QccdLayerClock(),
                distance=distance,
                base_error_rate=base_error_rate,
                noise_model="sd6",
                idling_rate_per_us=5e-7,
                evidence=EvidenceTag.ANALYTICAL,
            )
        },
        seed=seed,
        name="helios_qccd_qpu",
    )
