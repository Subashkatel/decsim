"""Closed-loop simulation runner, window executors, and top-level System orchestrator."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.execution.shot_runner import ShotRunner
    from decsim.execution.shot_state import (
        AbsorbingPatchState,
        HeldDoubleWindow,
        NonBlockingSlidingPatchState,
        NonBlockingSlidingTotals,
        PatchRunState,
        ShotMetrics,
        SpeculationTotals,
        SpeculativePatchState,
        StalledRound,
    )
    from decsim.execution.system import (
        System,
        Task,
        _erased_detectors_to_edges,
        _sys_buf_has_room,
        _sys_buf_occupancy,
        collect,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AbsorbingPatchState": ("decsim.execution.shot_state", "AbsorbingPatchState"),
    "HeldDoubleWindow": ("decsim.execution.shot_state", "HeldDoubleWindow"),
    "NonBlockingSlidingPatchState": ("decsim.execution.shot_state", "NonBlockingSlidingPatchState"),
    "NonBlockingSlidingTotals": ("decsim.execution.shot_state", "NonBlockingSlidingTotals"),
    "PatchRunState": ("decsim.execution.shot_state", "PatchRunState"),
    "ShotMetrics": ("decsim.execution.shot_state", "ShotMetrics"),
    "ShotRunner": ("decsim.execution.shot_runner", "ShotRunner"),
    "SpeculationTotals": ("decsim.execution.shot_state", "SpeculationTotals"),
    "SpeculativePatchState": ("decsim.execution.shot_state", "SpeculativePatchState"),
    "StalledRound": ("decsim.execution.shot_state", "StalledRound"),
    "System": ("decsim.execution.system", "System"),
    "Task": ("decsim.execution.system", "Task"),
    "_erased_detectors_to_edges": ("decsim.execution.system", "_erased_detectors_to_edges"),
    "_sys_buf_has_room": ("decsim.execution.system", "_sys_buf_has_room"),
    "_sys_buf_occupancy": ("decsim.execution.system", "_sys_buf_occupancy"),
    "collect": ("decsim.execution.system", "collect"),
}

__all__ = [
    "AbsorbingPatchState",
    "HeldDoubleWindow",
    "NonBlockingSlidingPatchState",
    "NonBlockingSlidingTotals",
    "PatchRunState",
    "ShotMetrics",
    "ShotRunner",
    "SpeculationTotals",
    "SpeculativePatchState",
    "StalledRound",
    "System",
    "Task",
    "_erased_detectors_to_edges",
    "_sys_buf_has_room",
    "_sys_buf_occupancy",
    "collect",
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
