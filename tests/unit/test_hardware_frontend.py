"""Regression tests for Phase 4 (P4) QPU, MagicStateFactory, Controller, PauliFrame, Link seams."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np

import decsim as ds
from decsim.core.engine import Engine, us_to_ticks
from decsim.core.interfaces import (
    ControllerProtocol,
    DecodeJob,
    DecodeResult,
    MagicStateFactoryProtocol,
    PauliFrameProtocol,
    QPUProtocol,
    SyndromePacket,
)
from decsim.decoders.backends import PyMatchingDecoder
from decsim.decoders.timing import FixedLatency
from decsim.hardware.controller import Controller, RoundPacker
from decsim.hardware.factories import MagicStateOutcome
from decsim.hardware.qpu import QPU
from decsim.transport.channels import Channel, CreditChannel
from decsim.workloads.circuits import surface_code_memory
from decsim.workloads.workloads import from_stim


class _CustomPauliFrame:
    """Minimal custom PauliFrame proving ShotRunner never erases or reads _port_free."""

    def __init__(self, *, num_observables: int = 1) -> None:
        self.num_observables = num_observables
        self.commits: int = 0
        self._frames: dict[object, list[int]] = {}
        self._violated: set[object] = set()

    def spawn_for_shot(self, num_observables: int) -> _CustomPauliFrame:
        child = _CustomPauliFrame(num_observables=num_observables)
        self._last_child = child
        return child

    def commit(
        self,
        patch_id: object,
        window_id: Hashable,
        flips: Sequence[int],
        now: int,
        *,
        provisional: bool = False,
    ) -> int:
        del window_id, provisional
        self.commits += 1
        vec = self._frames.setdefault(patch_id, [0] * max(self.num_observables, len(flips)))
        for idx, bit in enumerate(flips):
            vec[idx] ^= int(bit) & 1
        return now + 10_000

    def apply_repair_delta(
        self, patch_id: object, window_id: Hashable, delta: Sequence[int], now: int
    ) -> tuple[int, bool]:
        del window_id
        vec = self._frames.setdefault(patch_id, [0] * max(self.num_observables, len(delta)))
        for idx, bit in enumerate(delta):
            vec[idx] ^= int(bit) & 1
        return now + 10_000, False

    def reset_window(self, patch_id: object, window_id: Hashable) -> None:
        del patch_id, window_id

    def cross_non_clifford_barrier(
        self,
        patch_id: object,
        up_to_window_id: int,
        *,
        window_ids: Sequence[int] | None = None,
        stall_ticks: int = 0,
    ) -> bool:
        del patch_id, up_to_window_id, window_ids, stall_ticks
        return True

    def get_frame(self, patch_id: object) -> tuple[int, ...]:
        return tuple(self._frames.get(patch_id, [0] * self.num_observables))

    def is_patch_violated(self, patch_id: object) -> bool:
        return patch_id in self._violated


def test_custom_pauli_frame_runs_end_to_end_and_satisfies_protocol() -> None:
    frame = _CustomPauliFrame()
    assert isinstance(frame, PauliFrameProtocol)
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    wl = from_stim(circ, name="d3_r6", distance=3, p=0.005)
    sys_obj = ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0))
            ]
        ),
        pauli_frame=frame,
    )
    rep = sys_obj.run(wl, shots=4, seed=1)
    assert rep.num_shots == 4
    assert frame._last_child.commits > 0


def test_multi_round_packing_on_credit_channel_and_async_pulse_gen() -> None:
    class _BatchPacker(RoundPacker):
        def __init__(self, batch_rounds: int = 2) -> None:
            super().__init__()
            self.batch_rounds = batch_rounds
            self._count = 0

        def reset_for_shot(self) -> None:
            self._count = 0

        def pack(
            self,
            packet: SyndromePacket,
            now: int,
            *,
            deadline_ticks: int | None = None,
        ):
            self._count += 1
            if not packet.is_final_round and (self._count % self.batch_rounds) != 0:
                return None, max(now, packet.t_ready_ticks) + self.pack_latency_ticks
            return super().pack(packet, now, deadline_ticks=deadline_ticks)

    class _AsyncPulseGen:
        def __init__(self) -> None:
            self._engine: Engine | None = None
            self.feedback_kinds: list[str] = []

        def attach_engine(self, engine: Engine) -> None:
            self._engine = engine

        def issue_feedback(self, now: int) -> int:
            return now + 150_000

        def issue_feedback_async(
            self,
            now: int,
            on_landed: Callable[[int], None],
            *,
            feedback_kind: str = "pauli_flip",
        ) -> None:
            self.feedback_kinds.append(feedback_kind)
            assert self._engine is not None
            landed = now + 150_000
            self._engine.schedule_at(landed, lambda: on_landed(landed))

    pulse = _AsyncPulseGen()
    ctrl = Controller(packer=_BatchPacker(batch_rounds=2), pulse_gen=pulse)
    assert isinstance(ctrl, ControllerProtocol)
    link = CreditChannel(Channel(latency_ticks=50_000, bandwidth_bps=10e9), credits=2)
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    wl = from_stim(circ, name="d3_r6_bar", distance=3, p=0.005, t_barrier_rounds=(2,))
    sys_obj = ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.8))
            ]
        ),
        controller=ctrl,
        uplink=link,
        barrier_mode="stall",
    )
    rep = sys_obj.run(wl, shots=3, seed=5)
    assert rep.num_shots == 3
    # Credit conservation: credits must never exceed max_credits after multi-round packing!
    assert link.available_credits == link.max_credits
    assert "t_barrier_feedforward" in pulse.feedback_kinds


def test_magic_factory_infidelity_and_rejection_affect_ler() -> None:
    class _NoisyFactory:
        def __init__(self, *, accepted: bool, error_injected: bool) -> None:
            self.accepted = accepted
            self.error_injected = error_injected
            self.seen_lags: list[int] = []

        def request_state(
            self,
            now: int,
            *,
            patch_id: Any = None,
            decoder_lag_ticks: int = 0,
        ) -> MagicStateOutcome:
            del patch_id
            self.seen_lags.append(decoder_lag_ticks)
            return MagicStateOutcome(
                ready_tick=now,
                wait_ticks=0,
                output_error_rate=0.0,
                accepted=self.accepted,
                error_injected=self.error_injected,
                complementary_gap=1.25,
                source_id="test_cultivator",
            )

    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.0)
    wl = from_stim(circ, name="noiseless_bar", distance=3, p=0.0, t_barrier_rounds=(2,))

    # 1. Rejected magic state -> 100% failure even on noiseless circuit
    f_rej = _NoisyFactory(accepted=False, error_injected=False)
    assert isinstance(f_rej, MagicStateFactoryProtocol)
    qpu_rej = QPU(magic_factory=f_rej)
    sys_rej = ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        qpu=qpu_rej,
        barrier_mode="stall",
    )
    rep_rej = sys_rej.run(wl, shots=5, seed=0)
    assert rep_rej.logical_errors == 5
    assert qpu_rej.magic_state_rejections == 5
    assert len(f_rej.seen_lags) == 5

    # 2. Accepted magic state with deterministic error_injected=True -> 100% failure
    f_err = _NoisyFactory(accepted=True, error_injected=True)
    qpu_err = QPU(magic_factory=f_err)
    sys_err = ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        qpu=qpu_err,
        barrier_mode="stall",
    )
    rep_err = sys_err.run(wl, shots=5, seed=0)
    assert rep_err.logical_errors == 5
    assert qpu_err.magic_state_errors == 5


def test_custom_dynamic_qpu_sideband_and_cryo_link_telemetry() -> None:
    seen_round_meta: list[dict[int, dict[str, Any]]] = []

    class _SidebandDecoder:
        name = "sideband_spy"

        def __init__(self) -> None:
            self._inner = PyMatchingDecoder()

        def decode(self, job: DecodeJob) -> DecodeResult:
            if "round_metadata" in job.metadata:
                seen_round_meta.append(job.metadata["round_metadata"])
            return self._inner.decode(job)

    class _DynamicQPU:
        name = "neutral_atom_custom"

        def round_timestamps(
            self, num_rounds: int, *, zone_name: str | None = None, start_tick: int = 0
        ) -> list[int]:
            del zone_name
            return [start_tick + (r + 1) * us_to_ticks(1.0) for r in range(num_rounds)]

        def nominal_round_ticks(self, zone_name: str | None = None) -> int:
            del zone_name
            return us_to_ticks(1.0)

        def next_round_tick(
            self, round_idx: int, now: int, *, zone_name: str | None = None, patch_id: Any = None
        ) -> int:
            del zone_name, patch_id
            # Every 3rd round takes 2 us (e.g. atom reload pause)
            step = us_to_ticks(2.0 if round_idx % 3 == 2 else 1.0)
            return now + step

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
            del zone_name, skip_burst
            return SyndromePacket(
                block_id=block_id,
                round_idx=round_idx,
                t_ready_ticks=t_ready_ticks,
                detectors=detectors,
                is_final_round=is_final_round,
                metadata={"site_conf": 0.99, "round": round_idx},
            )

        def apply_stall(self, stall_ticks: int, *, reason: str = "barrier") -> bool:
            del stall_ticks, reason
            return False

    class _CryoLink(Channel):
        def telemetry_by_stage(self) -> dict[str, dict[str, float]]:
            return {
                "4K": {
                    "energy_pj": self.stats.total_energy_pj,
                    "static_mw": 250.0,
                    "budget_mw": 1500.0,
                }
            }

    qpu = _DynamicQPU()
    assert isinstance(qpu, QPUProtocol)
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    wl = from_stim(circ, name="d3_r6_dyn", distance=3, p=0.005)
    sys_obj = ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(name="L1", decoder=_SidebandDecoder(), timing=FixedLatency(latency_us=0.5))
            ]
        ),
        qpu=qpu,
        uplink=_CryoLink(latency_ticks=50_000, bandwidth_bps=10e9, energy_pj_per_bit=0.5),
    )
    rep = sys_obj.run(wl, shots=2, seed=0)
    assert rep.num_shots == 2
    assert len(seen_round_meta) > 0
    assert rep.thermal_summary.stage_mw["4K"] >= 250.0
    assert rep.thermal_summary.link_stage_mw["4K"] > 250.0
    assert rep.thermal_summary.stage_budgets_mw["4K"] == 1500.0
    assert "neutral_atom_custom" in ds.observe.to_mermaid(sys_obj, rep)
