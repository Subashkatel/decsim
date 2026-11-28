"""QEC hardware models: QPU, magic factories, controller, Pauli frame, and chip microarch."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.hardware.controller import (
        Controller,
        Digitizer,
        EventFormer,
        PulseGenerator,
        RoundPacker,
        invoke_send_feedback,
        invoke_send_feedback_async,
    )
    from decsim.hardware.factories import (
        Distillation15To1,
        GapPricedCultivator,
        InfiniteFactory,
        MagicStateOutcome,
        MultiLevelDistillation,
        invoke_request_state,
    )
    from decsim.hardware.microarch import (
        ComputeCore,
        ConvergecastTree,
        DecoderChip,
        HashedBankMemory,
        InputStage,
        LazyPredecoder,
        MemoryAccessCost,
        MeshInterconnect,
        PinballPredecoder,
        PortedSRAM,
        PromatchPredecoder,
        RadixCrossbar,
        RegisterFile,
        TechLibrary,
    )
    from decsim.hardware.pauli_frame import PauliFrame, PauliFrameStats
    from decsim.hardware.qpu import (
        QPU,
        HeliosQccdQpu,
        NeutralAtomQpu,
        PeriodicClock,
        QccdLayerClock,
        ShuttlingTransportClock,
        SpinQubitQpu,
        SuperconductingQpu,
        Zone,
        invoke_apply_stall,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ComputeCore": ("decsim.hardware.microarch", "ComputeCore"),
    "Controller": ("decsim.hardware.controller", "Controller"),
    "ConvergecastTree": ("decsim.hardware.microarch", "ConvergecastTree"),
    "DecoderChip": ("decsim.hardware.microarch", "DecoderChip"),
    "Digitizer": ("decsim.hardware.controller", "Digitizer"),
    "Distillation15To1": ("decsim.hardware.factories", "Distillation15To1"),
    "EventFormer": ("decsim.hardware.controller", "EventFormer"),
    "GapPricedCultivator": ("decsim.hardware.factories", "GapPricedCultivator"),
    "HashedBankMemory": ("decsim.hardware.microarch", "HashedBankMemory"),
    "HeliosQccdQpu": ("decsim.hardware.qpu", "HeliosQccdQpu"),
    "InfiniteFactory": ("decsim.hardware.factories", "InfiniteFactory"),
    "InputStage": ("decsim.hardware.microarch", "InputStage"),
    "LazyPredecoder": ("decsim.hardware.microarch", "LazyPredecoder"),
    "MagicStateOutcome": ("decsim.hardware.factories", "MagicStateOutcome"),
    "MemoryAccessCost": ("decsim.hardware.microarch", "MemoryAccessCost"),
    "MeshInterconnect": ("decsim.hardware.microarch", "MeshInterconnect"),
    "MultiLevelDistillation": ("decsim.hardware.factories", "MultiLevelDistillation"),
    "NeutralAtomQpu": ("decsim.hardware.qpu", "NeutralAtomQpu"),
    "PauliFrame": ("decsim.hardware.pauli_frame", "PauliFrame"),
    "PauliFrameStats": ("decsim.hardware.pauli_frame", "PauliFrameStats"),
    "PeriodicClock": ("decsim.hardware.qpu", "PeriodicClock"),
    "PinballPredecoder": ("decsim.hardware.microarch", "PinballPredecoder"),
    "PortedSRAM": ("decsim.hardware.microarch", "PortedSRAM"),
    "PromatchPredecoder": ("decsim.hardware.microarch", "PromatchPredecoder"),
    "PulseGenerator": ("decsim.hardware.controller", "PulseGenerator"),
    "QPU": ("decsim.hardware.qpu", "QPU"),
    "QccdLayerClock": ("decsim.hardware.qpu", "QccdLayerClock"),
    "RadixCrossbar": ("decsim.hardware.microarch", "RadixCrossbar"),
    "RegisterFile": ("decsim.hardware.microarch", "RegisterFile"),
    "RoundPacker": ("decsim.hardware.controller", "RoundPacker"),
    "ShuttlingTransportClock": ("decsim.hardware.qpu", "ShuttlingTransportClock"),
    "SpinQubitQpu": ("decsim.hardware.qpu", "SpinQubitQpu"),
    "SuperconductingQpu": ("decsim.hardware.qpu", "SuperconductingQpu"),
    "TechLibrary": ("decsim.hardware.microarch", "TechLibrary"),
    "Zone": ("decsim.hardware.qpu", "Zone"),
    "invoke_apply_stall": ("decsim.hardware.qpu", "invoke_apply_stall"),
    "invoke_request_state": ("decsim.hardware.factories", "invoke_request_state"),
    "invoke_send_feedback": ("decsim.hardware.controller", "invoke_send_feedback"),
    "invoke_send_feedback_async": ("decsim.hardware.controller", "invoke_send_feedback_async"),
}

__all__ = [
    "ComputeCore",
    "Controller",
    "ConvergecastTree",
    "DecoderChip",
    "Digitizer",
    "Distillation15To1",
    "EventFormer",
    "GapPricedCultivator",
    "HashedBankMemory",
    "HeliosQccdQpu",
    "InfiniteFactory",
    "InputStage",
    "LazyPredecoder",
    "MagicStateOutcome",
    "MemoryAccessCost",
    "MeshInterconnect",
    "MultiLevelDistillation",
    "NeutralAtomQpu",
    "PauliFrame",
    "PauliFrameStats",
    "PeriodicClock",
    "PinballPredecoder",
    "PortedSRAM",
    "PromatchPredecoder",
    "PulseGenerator",
    "QPU",
    "QccdLayerClock",
    "RadixCrossbar",
    "RegisterFile",
    "RoundPacker",
    "ShuttlingTransportClock",
    "SpinQubitQpu",
    "SuperconductingQpu",
    "TechLibrary",
    "Zone",
    "invoke_apply_stall",
    "invoke_request_state",
    "invoke_send_feedback",
    "invoke_send_feedback_async",
]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name)
    obj = mod if not attr_name else getattr(mod, attr_name)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
