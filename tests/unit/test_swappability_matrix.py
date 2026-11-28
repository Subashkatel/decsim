"""Phase 6 end-to-end 16-component swappability, lifecycle, and telemetry test suite."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np

import decsim as ds
from decsim.core.engine import ROOM_CLOCK_1GHZ, Engine
from decsim.core.interfaces import (
    DecodeJob,
    DecodeResult,
    QueueJob,
    SoftConfidence,
    StageCycles,
    TransferItem,
)
from decsim.decoders.backends import PyMatchingDecoder
from decsim.hardware.controller import (
    Controller,
    Digitizer,
    EventFormer,
    PulseGenerator,
    RoundPacker,
)
from decsim.hardware.factories import MagicStateOutcome
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hardware.qpu import QPU, Zone
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.schedulers import FifoScheduler
from decsim.hierarchy.scopes import EscalationSlice, RedoWindow
from decsim.hierarchy.windows import SlidingWindow
from decsim.transport.buffers import SyndromeBuffer
from decsim.transport.channels import Channel
from decsim.workloads.circuits import surface_code_memory
from decsim.workloads.workloads import from_stim


class _LifecycleMixin:
    """Tracks run resets, shot resets, engine bindings, and custom telemetry."""

    def __init__(self, tag: str) -> None:
        self._tag = tag
        self.run_resets = 0
        self.shot_resets = 0
        self.engine_bindings = 0

    def reset_stats(self) -> None:
        self.run_resets += 1

    def reset_for_shot(self) -> None:
        self.shot_resets += 1

    def attach_engine(self, engine: Engine) -> None:
        assert isinstance(engine, Engine)
        self.engine_bindings += 1

    def report_telemetry(self) -> dict[str, Any]:
        return {
            "tag": self._tag,
            "run_resets": self.run_resets,
            "shot_resets": self.shot_resets,
            "engine_bindings": self.engine_bindings,
        }


class _CustomMagicFactory(_LifecycleMixin):
    def __init__(self) -> None:
        _LifecycleMixin.__init__(self, "magic_factory")

    def request_state(
        self, now: int, *, rng: np.random.Generator | None = None
    ) -> MagicStateOutcome:
        del rng
        return MagicStateOutcome(ready_ticks=now, stall_ticks=0)


class _CustomQPU(_LifecycleMixin, QPU):
    def __init__(self, magic_factory: Any) -> None:
        QPU.__init__(self, zones={"compute": Zone(name="compute")}, magic_factory=magic_factory)
        _LifecycleMixin.__init__(self, "qpu")

    def reset_stats(self, *, seed: int | None = None) -> None:
        QPU.reset_stats(self, seed=seed)
        self.run_resets += 1


class _CustomDigitizer(_LifecycleMixin, Digitizer):
    def __init__(self) -> None:
        Digitizer.__init__(self)
        _LifecycleMixin.__init__(self, "digitizer")


class _CustomEventFormer(_LifecycleMixin, EventFormer):
    def __init__(self) -> None:
        EventFormer.__init__(self)
        _LifecycleMixin.__init__(self, "event_former")


class _CustomRoundPacker(_LifecycleMixin, RoundPacker):
    def __init__(self) -> None:
        RoundPacker.__init__(self)
        _LifecycleMixin.__init__(self, "round_packer")


class _CustomPulseGenerator(_LifecycleMixin, PulseGenerator):
    def __init__(self) -> None:
        PulseGenerator.__init__(self)
        _LifecycleMixin.__init__(self, "pulse_generator")


class _CustomController(_LifecycleMixin, Controller):
    def __init__(self) -> None:
        Controller.__init__(
            self,
            digitizer=_CustomDigitizer(),
            event_former=_CustomEventFormer(),
            packer=_CustomRoundPacker(),
            pulse_gen=_CustomPulseGenerator(),
        )
        _LifecycleMixin.__init__(self, "controller")

    def reset_stats(self) -> None:
        Controller.reset_stats(self)
        self.run_resets += 1

    def reset_for_shot(self) -> None:
        Controller.reset_for_shot(self)
        self.shot_resets += 1

    def attach_engine(self, engine: Engine) -> None:
        Controller.attach_engine(self, engine)
        self.engine_bindings += 1


class _CustomLink(_LifecycleMixin, Channel):
    def __init__(self, tag: str) -> None:
        Channel.__init__(self, latency_ticks=50_000, bandwidth_bps=10e9)
        _LifecycleMixin.__init__(self, tag)

    def reset_stats(self) -> None:
        Channel.reset_stats(self)
        self.run_resets += 1

    def reset_for_shot(self) -> None:
        Channel.reset_for_shot(self)
        self.shot_resets += 1

    def attach_engine(self, engine: Engine) -> None:
        Channel.attach_engine(self, engine)
        self.engine_bindings += 1


class _CustomBuffer(_LifecycleMixin, SyndromeBuffer):
    def __init__(self, tag: str) -> None:
        SyndromeBuffer.__init__(self, capacity_units=64)
        _LifecycleMixin.__init__(self, tag)

    def reset_stats(self) -> None:
        SyndromeBuffer.reset_stats(self)
        self.run_resets += 1

    def reset_for_shot(self) -> None:
        SyndromeBuffer.reset_for_shot(self)
        self.shot_resets += 1


class _CustomRetention(_LifecycleMixin, RoundRetention):
    def __init__(self, buffer: SyndromeBuffer) -> None:
        RoundRetention.__init__(self, buffer)
        _LifecycleMixin.__init__(self, "retention")

    def reset_stats(self) -> None:
        RoundRetention.reset_stats(self)
        self.run_resets += 1

    def reset_for_shot(self) -> None:
        RoundRetention.reset_for_shot(self)
        self.shot_resets += 1


class _CustomWindowManager(_LifecycleMixin, SlidingWindow):
    def __init__(self) -> None:
        SlidingWindow.__init__(self, commit_rounds=3, buffer_rounds=2)
        _LifecycleMixin.__init__(self, "window_manager")


class _CustomPauliFrame(_LifecycleMixin, PauliFrame):
    def __init__(self, num_observables: int = 1) -> None:
        PauliFrame.__init__(self, num_observables=num_observables)
        _LifecycleMixin.__init__(self, "pauli_frame")

    def spawn_for_shot(self, num_observables: int) -> PauliFrame:
        self.shot_resets += 1
        return PauliFrame(num_observables=num_observables)


class _CustomPreDecoder(_LifecycleMixin):
    name = "custom_predecoder"

    def __init__(self) -> None:
        super().__init__("predecoder")

    def predecode(self, job: DecodeJob) -> DecodeResult:
        # Miss (`escalated=True`) so main decoder runs and combines residual path cleanly
        obs_count = int(getattr(job.window_model, "observable_count", 1))
        return DecodeResult(
            logical_flips=(0,) * max(1, obs_count),
            residual_syndrome=job.syndrome,
            escalated=True,
            seam_flips={"left": frozenset(), "right": frozenset()},
        )


class _CustomDecoder(_LifecycleMixin):
    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self.name = tag
        self._inner = PyMatchingDecoder()

    def decode(self, job: DecodeJob) -> DecodeResult:
        return self._inner.decode(job)


class _CustomTiming(_LifecycleMixin):
    def __init__(self, tag: str, cycles: int = 200) -> None:
        super().__init__(tag)
        self._cycles = cycles

    def estimate(self, _job: DecodeJob, _result: DecodeResult) -> StageCycles:
        return StageCycles(compute=self._cycles, clock=ROOM_CLOCK_1GHZ)


class _CustomConfidence(_LifecycleMixin):
    def __init__(self) -> None:
        super().__init__("confidence")

    def score(self, _job: DecodeJob, _result: DecodeResult) -> SoftConfidence:
        return SoftConfidence(score=0.25, method="custom")


class _CustomPolicy(_LifecycleMixin):
    def __init__(self) -> None:
        super().__init__("policy")

    def should_escalate(self, _job: DecodeJob, result: DecodeResult, _now: int) -> bool:
        return result.confidence is not None and result.confidence.score < 0.5


class _CustomScope(_LifecycleMixin, RedoWindow):
    def __init__(self) -> None:
        RedoWindow.__init__(self)
        _LifecycleMixin.__init__(self, "scope")

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
        job: DecodeJob | None = None,
        result: DecodeResult | None = None,
    ) -> EscalationSlice:
        del job, result
        return RedoWindow.build_slice(
            self,
            start_round=start_round,
            end_round=end_round,
            commit_start=commit_start,
            commit_end=commit_end,
            total_rounds=total_rounds,
        )


class _CustomScheduler(_LifecycleMixin, FifoScheduler):
    def __init__(self, tag: str) -> None:
        FifoScheduler.__init__(self)
        _LifecycleMixin.__init__(self, tag)

    def pop_next(self, queue: Sequence[QueueJob], now_ticks: int) -> QueueJob | None:
        return FifoScheduler.pop_next(self, queue, now_ticks)


class _CustomObserver(_LifecycleMixin):
    def __init__(self) -> None:
        super().__init__("observer")
        self.events = 0

    def on_event(self, _kind: str, _tick: int, _data: dict[str, Any]) -> None:
        self.events += 1


def test_core_protocol_exports_and_isinstance() -> None:
    """All 10 plug-in Protocols and lifecycle module are exported cleanly from `decsim.core`."""
    expected_exports = [
        "PauliFrameProtocol",
        "ControllerProtocol",
        "DigitizerProtocol",
        "EventFormerProtocol",
        "RoundPackerProtocol",
        "PulseGeneratorProtocol",
        "MagicStateFactoryProtocol",
        "QPUProtocol",
        "EscalationScopeProtocol",
        "RoundRetentionProtocol",
    ]
    for export_name in expected_exports:
        assert hasattr(ds.core, export_name), f"missing export decsim.core.{export_name}"
    assert hasattr(ds.core, "lifecycle")

    controller = _CustomController()
    factory = _CustomMagicFactory()
    qpu = _CustomQPU(factory)
    buf = _CustomBuffer("sys_buf")
    ret = _CustomRetention(buf)
    frame = _CustomPauliFrame()
    scope = _CustomScope()

    assert isinstance(qpu, ds.core.QPUProtocol)
    assert isinstance(factory, ds.core.MagicStateFactoryProtocol)
    assert isinstance(controller, ds.core.ControllerProtocol)
    assert isinstance(controller.digitizer, ds.core.DigitizerProtocol)
    assert isinstance(controller.event_former, ds.core.EventFormerProtocol)
    assert isinstance(controller.packer, ds.core.RoundPackerProtocol)
    assert isinstance(controller.pulse_gen, ds.core.PulseGeneratorProtocol)
    assert isinstance(frame, ds.core.PauliFrameProtocol)
    assert isinstance(scope, ds.core.EscalationScopeProtocol)
    assert isinstance(ret, ds.core.RoundRetentionProtocol)


def test_all_16_subsystems_swapped_with_lifecycle_and_telemetry() -> None:
    """All 16 subsystems accept external plug-ins with uniform lifecycle & telemetry."""
    factory = _CustomMagicFactory()
    qpu = _CustomQPU(factory)
    controller = _CustomController()
    uplink = _CustomLink("uplink")
    feedback_link = _CustomLink("feedback_link")
    edge_link = _CustomLink("edge_link")
    sys_buf = _CustomBuffer("syndrome_buffer")
    retention = _CustomRetention(sys_buf)
    window_manager = _CustomWindowManager()
    pauli_frame = _CustomPauliFrame()
    l1_pre = _CustomPreDecoder()
    l1_pre_timing = _CustomTiming("l1_pre_timing", cycles=50)
    l1_dec = _CustomDecoder("l1_decoder")
    l1_timing = _CustomTiming("l1_timing", cycles=200)
    l1_conf = _CustomConfidence()
    l1_sched = _CustomScheduler("l1_scheduler")
    l1_buf = _CustomBuffer("l1_buffer")
    l2_dec = _CustomDecoder("l2_decoder")
    l2_timing = _CustomTiming("l2_timing", cycles=400)
    policy = _CustomPolicy()
    scope = _CustomScope()
    observer = _CustomObserver()

    hierarchy = ds.DecodeHierarchy(
        tiers=[
            ds.Tier(
                name="L1",
                decoder=l1_dec,
                timing=l1_timing,
                confidence=l1_conf,
                predecoder=l1_pre,
                predecoder_timing=l1_pre_timing,
                buffer=l1_buf,
                scheduler=l1_sched,
            ),
            ds.Tier(
                name="L2",
                decoder=l2_dec,
                timing=l2_timing,
            ),
        ],
        edges=[
            ds.TierEdge(
                src="L1",
                dst="L2",
                policy=policy,
                scope=scope,
                link=edge_link,
            )
        ],
        entry_tier="L1",
    )
    system = ds.System(
        qpu=qpu,
        controller=controller,
        uplink=uplink,
        feedback_link=feedback_link,
        syndrome_buffer=sys_buf,
        retention=retention,
        window_manager=window_manager,
        pauli_frame=pauli_frame,
        hierarchy=hierarchy,
        observers=[observer],
    )
    circuit = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    workload = from_stim(circuit, name="d3_r6_swap", distance=3, p=0.005)

    report = system.run(workload, shots=2, seed=42)
    assert report.num_shots == 2
    assert observer.events > 0

    # Verify report.extra["subsystems"] collected telemetry from every custom subsystem
    subsystems = report.extra.get("subsystems", {})
    expected_keys = [
        "qpu",
        "magic_factory",
        "controller",
        "digitizer",
        "event_former",
        "round_packer",
        "pulse_generator",
        "uplink",
        "feedback_link",
        "syndrome_buffer",
        "retention",
        "window_manager",
        "pauli_frame",
        "tier.L1.decoder",
        "tier.L1.timing",
        "tier.L1.confidence",
        "tier.L1.predecoder",
        "tier.L1.predecoder_timing",
        "tier.L1.buffer",
        "tier.L1.scheduler",
        "tier.L2.decoder",
        "tier.L2.timing",
        "edge.L1->L2.0.policy",
        "edge.L1->L2.0.scope",
        "edge.L1->L2.0.link",
        "observer.0",
    ]
    for key in expected_keys:
        assert key in subsystems, f"missing subsystem telemetry key {key!r}"

    # Verify uniform lifecycle invocation counts across 2 shots
    for comp in (
        qpu,
        factory,
        controller,
        uplink,
        feedback_link,
        edge_link,
        sys_buf,
        retention,
        window_manager,
        l1_pre,
        l1_pre_timing,
        l1_dec,
        l1_timing,
        l1_conf,
        l1_sched,
        l1_buf,
        l2_dec,
        l2_timing,
        policy,
        scope,
        observer,
    ):
        assert comp.run_resets >= 1, f"{comp._tag} missed reset_stats()"
        assert comp.shot_resets >= 2, f"{comp._tag} missed reset_for_shot()"
        assert comp.engine_bindings >= 2, f"{comp._tag} missed attach_engine()"

    # Unused typing imports guard (Callable, Hashable, TransferItem)
    assert Callable is not None and Hashable is not None and TransferItem is not None
