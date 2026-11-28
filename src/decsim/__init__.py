"""decsim — Discrete-event simulator for real-time hierarchical QEC decoding systems.

Uses PEP 562 lazy attribute loading with globals() caching and static TYPE_CHECKING
imports so `import decsim` stays sub-5ms and never eagerly loads heavy optional libraries.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "3.0.0"

if TYPE_CHECKING:
    from decsim.core.engine import Clock, Engine
    from decsim.core.interfaces import (
        DecodeJob,
        DecodeResult,
        EvidenceTag,
        SoftConfidence,
        StageCycles,
        TierContract,
        WindowSpec,
    )
    from decsim.execution.system import System, Task, collect
    from decsim.hierarchy.hierarchy import CommitStage, DecodeHierarchy, Tier, TierEdge
    from decsim.hierarchy.pool import DecoderPool
    from decsim.observe.metrics import (
        ShotReport,
        audit_evidence,
        compare_to_baseline,
        format_csv,
        format_latex_table,
        format_summary_table,
        pareto_frontier,
    )
    from decsim.observe.perfetto import PerfettoTraceObserver

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Clock": ("decsim.core.engine", "Clock"),
    "CommitStage": ("decsim.hierarchy.hierarchy", "CommitStage"),
    "DecodeHierarchy": ("decsim.hierarchy.hierarchy", "DecodeHierarchy"),
    "DecodeJob": ("decsim.core.interfaces", "DecodeJob"),
    "DecodeResult": ("decsim.core.interfaces", "DecodeResult"),
    "DecoderPool": ("decsim.hierarchy.pool", "DecoderPool"),
    "Engine": ("decsim.core.engine", "Engine"),
    "EvidenceTag": ("decsim.core.interfaces", "EvidenceTag"),
    "PerfettoTraceObserver": ("decsim.observe.perfetto", "PerfettoTraceObserver"),
    "ShotReport": ("decsim.observe.metrics", "ShotReport"),
    "SoftConfidence": ("decsim.core.interfaces", "SoftConfidence"),
    "StageCycles": ("decsim.core.interfaces", "StageCycles"),
    "System": ("decsim.execution.system", "System"),
    "Task": ("decsim.execution.system", "Task"),
    "Tier": ("decsim.hierarchy.hierarchy", "Tier"),
    "TierContract": ("decsim.core.interfaces", "TierContract"),
    "TierEdge": ("decsim.hierarchy.hierarchy", "TierEdge"),
    "WindowSpec": ("decsim.core.interfaces", "WindowSpec"),
    "audit_evidence": ("decsim.observe.metrics", "audit_evidence"),
    "benchmarks": ("decsim.benchmarks", ""),
    "collect": ("decsim.execution.system", "collect"),
    "compare_to_baseline": ("decsim.observe.metrics", "compare_to_baseline"),
    "core": ("decsim.core", ""),
    "decoders": ("decsim.decoders", ""),
    "execution": ("decsim.execution", ""),
    "format_csv": ("decsim.observe.metrics", "format_csv"),
    "format_latex_table": ("decsim.observe.metrics", "format_latex_table"),
    "format_summary_table": ("decsim.observe.metrics", "format_summary_table"),
    "hardware": ("decsim.hardware", ""),
    "hierarchy": ("decsim.hierarchy", ""),
    "observe": ("decsim.observe", ""),
    "pareto_frontier": ("decsim.observe.metrics", "pareto_frontier"),
    "transport": ("decsim.transport", ""),
    "workloads": ("decsim.workloads", ""),
}

__all__ = [
    "__version__",
    "Clock",
    "CommitStage",
    "DecodeHierarchy",
    "DecodeJob",
    "DecodeResult",
    "DecoderPool",
    "Engine",
    "EvidenceTag",
    "PerfettoTraceObserver",
    "ShotReport",
    "SoftConfidence",
    "StageCycles",
    "System",
    "Task",
    "Tier",
    "TierContract",
    "TierEdge",
    "WindowSpec",
    "audit_evidence",
    "benchmarks",
    "collect",
    "compare_to_baseline",
    "core",
    "decoders",
    "execution",
    "format_csv",
    "format_latex_table",
    "format_summary_table",
    "hardware",
    "hierarchy",
    "observe",
    "pareto_frontier",
    "transport",
    "workloads",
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
