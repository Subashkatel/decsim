"""Windowing, retention, schedulers, escalation policies, DecoderPool, and DecodeHierarchy."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.hierarchy.aimd import AimdController, AimdThreshold, jain_fairness_index
    from decsim.hierarchy.escalation import (
        DeadlinePolicy,
        FixedThreshold,
        KeepEntry,
        KeepTable,
        OnlineThreshold,
        decibels_to_nats,
        nats_to_decibels,
    )
    from decsim.hierarchy.hierarchy import CommitStage, DecodeHierarchy, HierarchyOutcome, TierEdge
    from decsim.hierarchy.pool import (
        AsyncJobMeta,
        DecoderPool,
        Tier,
        TierExecutionRecord,
        combine_residual_results,
    )
    from decsim.hierarchy.retention import RetentionMode, RoundRetention
    from decsim.hierarchy.schedulers import (
        FifoScheduler,
        LongestUndecoded,
        MostCritical,
        NonPreemptiveEDF,
        PreemptiveScheduler,
        RoundRobin,
        ShallowSpeculationsFirst,
        TriageDualMode,
        WorkStealingScheduler,
    )
    from decsim.hierarchy.scopes import (
        ClusterHaloScope,
        DoubleWindow,
        EscalationSlice,
        RedoWindow,
        invoke_build_slice,
    )
    from decsim.hierarchy.windows import (
        AdaptiveWindow,
        NonBlockingSlidingWindow,
        ParallelWindow,
        SlidingWindow,
        SpeculativeRecord,
        SpeculativeVerifier,
        SpeculativeWindow,
        VerificationOutcome,
        WindowSpec,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdaptiveWindow": ("decsim.hierarchy.windows", "AdaptiveWindow"),
    "AimdController": ("decsim.hierarchy.aimd", "AimdController"),
    "AimdThreshold": ("decsim.hierarchy.aimd", "AimdThreshold"),
    "AsyncJobMeta": ("decsim.hierarchy.pool", "AsyncJobMeta"),
    "ClusterHaloScope": ("decsim.hierarchy.scopes", "ClusterHaloScope"),
    "CommitStage": ("decsim.hierarchy.hierarchy", "CommitStage"),
    "DeadlinePolicy": ("decsim.hierarchy.escalation", "DeadlinePolicy"),
    "DecodeHierarchy": ("decsim.hierarchy.hierarchy", "DecodeHierarchy"),
    "DecoderPool": ("decsim.hierarchy.pool", "DecoderPool"),
    "DoubleWindow": ("decsim.hierarchy.scopes", "DoubleWindow"),
    "EscalationSlice": ("decsim.hierarchy.scopes", "EscalationSlice"),
    "FifoScheduler": ("decsim.hierarchy.schedulers", "FifoScheduler"),
    "FixedThreshold": ("decsim.hierarchy.escalation", "FixedThreshold"),
    "HierarchyOutcome": ("decsim.hierarchy.hierarchy", "HierarchyOutcome"),
    "KeepEntry": ("decsim.hierarchy.escalation", "KeepEntry"),
    "KeepTable": ("decsim.hierarchy.escalation", "KeepTable"),
    "LongestUndecoded": ("decsim.hierarchy.schedulers", "LongestUndecoded"),
    "MostCritical": ("decsim.hierarchy.schedulers", "MostCritical"),
    "NonBlockingSlidingWindow": ("decsim.hierarchy.windows", "NonBlockingSlidingWindow"),
    "NonPreemptiveEDF": ("decsim.hierarchy.schedulers", "NonPreemptiveEDF"),
    "OnlineThreshold": ("decsim.hierarchy.escalation", "OnlineThreshold"),
    "ParallelWindow": ("decsim.hierarchy.windows", "ParallelWindow"),
    "PreemptiveScheduler": ("decsim.hierarchy.schedulers", "PreemptiveScheduler"),
    "RedoWindow": ("decsim.hierarchy.scopes", "RedoWindow"),
    "RetentionMode": ("decsim.hierarchy.retention", "RetentionMode"),
    "RoundRetention": ("decsim.hierarchy.retention", "RoundRetention"),
    "RoundRobin": ("decsim.hierarchy.schedulers", "RoundRobin"),
    "ShallowSpeculationsFirst": ("decsim.hierarchy.schedulers", "ShallowSpeculationsFirst"),
    "SlidingWindow": ("decsim.hierarchy.windows", "SlidingWindow"),
    "SpeculativeRecord": ("decsim.hierarchy.windows", "SpeculativeRecord"),
    "SpeculativeVerifier": ("decsim.hierarchy.windows", "SpeculativeVerifier"),
    "SpeculativeWindow": ("decsim.hierarchy.windows", "SpeculativeWindow"),
    "Tier": ("decsim.hierarchy.pool", "Tier"),
    "TierEdge": ("decsim.hierarchy.hierarchy", "TierEdge"),
    "TierExecutionRecord": ("decsim.hierarchy.pool", "TierExecutionRecord"),
    "TriageDualMode": ("decsim.hierarchy.schedulers", "TriageDualMode"),
    "VerificationOutcome": ("decsim.hierarchy.windows", "VerificationOutcome"),
    "WindowSpec": ("decsim.hierarchy.windows", "WindowSpec"),
    "WorkStealingScheduler": ("decsim.hierarchy.schedulers", "WorkStealingScheduler"),
    "combine_residual_results": ("decsim.hierarchy.pool", "combine_residual_results"),
    "decibels_to_nats": ("decsim.hierarchy.escalation", "decibels_to_nats"),
    "invoke_build_slice": ("decsim.hierarchy.scopes", "invoke_build_slice"),
    "jain_fairness_index": ("decsim.hierarchy.aimd", "jain_fairness_index"),
    "nats_to_decibels": ("decsim.hierarchy.escalation", "nats_to_decibels"),
}

__all__ = [
    "AdaptiveWindow",
    "AimdController",
    "AimdThreshold",
    "AsyncJobMeta",
    "ClusterHaloScope",
    "CommitStage",
    "DeadlinePolicy",
    "DecodeHierarchy",
    "DecoderPool",
    "DoubleWindow",
    "EscalationSlice",
    "FifoScheduler",
    "FixedThreshold",
    "HierarchyOutcome",
    "KeepEntry",
    "KeepTable",
    "LongestUndecoded",
    "MostCritical",
    "NonBlockingSlidingWindow",
    "NonPreemptiveEDF",
    "OnlineThreshold",
    "ParallelWindow",
    "PreemptiveScheduler",
    "RedoWindow",
    "RetentionMode",
    "RoundRetention",
    "RoundRobin",
    "ShallowSpeculationsFirst",
    "SlidingWindow",
    "SpeculativeRecord",
    "SpeculativeVerifier",
    "SpeculativeWindow",
    "Tier",
    "TierEdge",
    "TierExecutionRecord",
    "TriageDualMode",
    "VerificationOutcome",
    "WindowSpec",
    "WorkStealingScheduler",
    "combine_residual_results",
    "decibels_to_nats",
    "invoke_build_slice",
    "jain_fairness_index",
    "nats_to_decibels",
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
