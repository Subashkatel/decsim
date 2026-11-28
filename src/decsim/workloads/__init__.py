"""Detector error models, circuits, QEC workloads, transversal gates, and Sinter/trace interop."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.workloads.adapters import (
        HardwareTraceDecoder,
        SinterDecoderAdapter,
        SubprocessDecoder,
    )
    from decsim.workloads.circuits import (
        color_code_memory,
        repetition_code_memory,
        surface_code_memory,
    )
    from decsim.workloads.dem import (
        FaultCatalog,
        FaultMechanism,
        TimingCatalog,
        WindowErrorModel,
        compute_stim_chunk_shots,
    )
    from decsim.workloads.traces import TraceBundle, export_trace_bundle, load_trace_bundle
    from decsim.workloads.transversal import (
        IterativeTransversalDecoder,
        JointTransversalDecoder,
        OrderedTransversalDecoder,
        TransversalResult,
    )
    from decsim.workloads.workloads import (
        PatchStream,
        Workload,
        bivariate_bicycle_memory,
        color_code_workload,
        from_lightstim,
        from_stim,
        lattice_surgery_program,
        mismatched_workload,
        multi_patch_circuits,
        multi_patch_memory,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FaultCatalog": ("decsim.workloads.dem", "FaultCatalog"),
    "FaultMechanism": ("decsim.workloads.dem", "FaultMechanism"),
    "HardwareTraceDecoder": ("decsim.workloads.adapters", "HardwareTraceDecoder"),
    "IterativeTransversalDecoder": ("decsim.workloads.transversal", "IterativeTransversalDecoder"),
    "JointTransversalDecoder": ("decsim.workloads.transversal", "JointTransversalDecoder"),
    "OrderedTransversalDecoder": ("decsim.workloads.transversal", "OrderedTransversalDecoder"),
    "PatchStream": ("decsim.workloads.workloads", "PatchStream"),
    "SinterDecoderAdapter": ("decsim.workloads.adapters", "SinterDecoderAdapter"),
    "SubprocessDecoder": ("decsim.workloads.adapters", "SubprocessDecoder"),
    "TimingCatalog": ("decsim.workloads.dem", "TimingCatalog"),
    "TraceBundle": ("decsim.workloads.traces", "TraceBundle"),
    "TransversalResult": ("decsim.workloads.transversal", "TransversalResult"),
    "WindowErrorModel": ("decsim.workloads.dem", "WindowErrorModel"),
    "Workload": ("decsim.workloads.workloads", "Workload"),
    "bivariate_bicycle_memory": ("decsim.workloads.workloads", "bivariate_bicycle_memory"),
    "color_code_memory": ("decsim.workloads.circuits", "color_code_memory"),
    "color_code_workload": ("decsim.workloads.workloads", "color_code_workload"),
    "compute_stim_chunk_shots": ("decsim.workloads.dem", "compute_stim_chunk_shots"),
    "export_trace_bundle": ("decsim.workloads.traces", "export_trace_bundle"),
    "from_lightstim": ("decsim.workloads.workloads", "from_lightstim"),
    "from_stim": ("decsim.workloads.workloads", "from_stim"),
    "lattice_surgery_program": ("decsim.workloads.workloads", "lattice_surgery_program"),
    "load_trace_bundle": ("decsim.workloads.traces", "load_trace_bundle"),
    "mismatched_workload": ("decsim.workloads.workloads", "mismatched_workload"),
    "multi_patch_circuits": ("decsim.workloads.workloads", "multi_patch_circuits"),
    "multi_patch_memory": ("decsim.workloads.workloads", "multi_patch_memory"),
    "repetition_code_memory": ("decsim.workloads.circuits", "repetition_code_memory"),
    "surface_code_memory": ("decsim.workloads.circuits", "surface_code_memory"),
}

__all__ = [
    "FaultCatalog",
    "FaultMechanism",
    "HardwareTraceDecoder",
    "IterativeTransversalDecoder",
    "JointTransversalDecoder",
    "OrderedTransversalDecoder",
    "PatchStream",
    "SinterDecoderAdapter",
    "SubprocessDecoder",
    "TimingCatalog",
    "TraceBundle",
    "TransversalResult",
    "WindowErrorModel",
    "Workload",
    "bivariate_bicycle_memory",
    "color_code_memory",
    "color_code_workload",
    "compute_stim_chunk_shots",
    "export_trace_bundle",
    "from_lightstim",
    "from_stim",
    "lattice_surgery_program",
    "load_trace_bundle",
    "mismatched_workload",
    "multi_patch_circuits",
    "multi_patch_memory",
    "repetition_code_memory",
    "surface_code_memory",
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
