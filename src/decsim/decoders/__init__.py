"""QEC decoder backends, C11 Union-Find, confidence signals, and hardware timing models."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.decoders.backends import (
        BeliefMatchingDecoder,
        BPLSDDecoder,
        BPOSDDecoder,
        CorrelatedPyMatchingDecoder,
        EnsembleDecoder,
        FirstConverged,
        MostLikely,
        NeuralProxyDecoder,
        PipelineDecoder,
        PyMatchingDecoder,
        RelayBPDecoder,
        ReplayDecoder,
        SumLikelihood,
        TesseractDecoder,
        UnionFindDecoder,
        UnweightedPyMatchingDecoder,
        Vote,
    )
    from decsim.decoders.confidence import (
        ArgumentReweight,
        ClusterGap,
        ClusterQNorm,
        ComplementaryGap,
        ExtraClusterGap,
        OracleConfidence,
        extra_growth_limit_ticks,
    )
    from decsim.decoders.lazy import LazyDecoder
    from decsim.decoders.pair_compare import (
        Chip,
        PairCompareCount,
        PairComparePass,
        chips_of_evidence,
        passes_of,
    )
    from decsim.decoders.timing import (
        ChmSramSpillModel,
        CollisionClusteringModel,
        DetectionEventTime,
        EmpiricalDistributionTiming,
        FixedLatency,
        GpuKernelPipeline,
        HeliosFpgaCycleModel,
        LookupTableTiming,
        MeasuredHostTiming,
    )
    from decsim.decoders.union_find import (
        cluster_gap_c,
        decode_union_find,
        decode_union_find_checked,
        extra_cluster_growth_c,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ArgumentReweight": ("decsim.decoders.confidence", "ArgumentReweight"),
    "BPLSDDecoder": ("decsim.decoders.backends", "BPLSDDecoder"),
    "BPOSDDecoder": ("decsim.decoders.backends", "BPOSDDecoder"),
    "BeliefMatchingDecoder": ("decsim.decoders.backends", "BeliefMatchingDecoder"),
    "Chip": ("decsim.decoders.pair_compare", "Chip"),
    "ChmSramSpillModel": ("decsim.decoders.timing", "ChmSramSpillModel"),
    "ClusterGap": ("decsim.decoders.confidence", "ClusterGap"),
    "ClusterQNorm": ("decsim.decoders.confidence", "ClusterQNorm"),
    "CollisionClusteringModel": ("decsim.decoders.timing", "CollisionClusteringModel"),
    "ComplementaryGap": ("decsim.decoders.confidence", "ComplementaryGap"),
    "CorrelatedPyMatchingDecoder": ("decsim.decoders.backends", "CorrelatedPyMatchingDecoder"),
    "DetectionEventTime": ("decsim.decoders.timing", "DetectionEventTime"),
    "EmpiricalDistributionTiming": ("decsim.decoders.timing", "EmpiricalDistributionTiming"),
    "EnsembleDecoder": ("decsim.decoders.backends", "EnsembleDecoder"),
    "ExtraClusterGap": ("decsim.decoders.confidence", "ExtraClusterGap"),
    "FirstConverged": ("decsim.decoders.backends", "FirstConverged"),
    "FixedLatency": ("decsim.decoders.timing", "FixedLatency"),
    "GpuKernelPipeline": ("decsim.decoders.timing", "GpuKernelPipeline"),
    "HeliosFpgaCycleModel": ("decsim.decoders.timing", "HeliosFpgaCycleModel"),
    "LazyDecoder": ("decsim.decoders.lazy", "LazyDecoder"),
    "LookupTableTiming": ("decsim.decoders.timing", "LookupTableTiming"),
    "MeasuredHostTiming": ("decsim.decoders.timing", "MeasuredHostTiming"),
    "MostLikely": ("decsim.decoders.backends", "MostLikely"),
    "NeuralProxyDecoder": ("decsim.decoders.backends", "NeuralProxyDecoder"),
    "OracleConfidence": ("decsim.decoders.confidence", "OracleConfidence"),
    "PairCompareCount": ("decsim.decoders.pair_compare", "PairCompareCount"),
    "PairComparePass": ("decsim.decoders.pair_compare", "PairComparePass"),
    "PipelineDecoder": ("decsim.decoders.backends", "PipelineDecoder"),
    "PyMatchingDecoder": ("decsim.decoders.backends", "PyMatchingDecoder"),
    "RelayBPDecoder": ("decsim.decoders.backends", "RelayBPDecoder"),
    "ReplayDecoder": ("decsim.decoders.backends", "ReplayDecoder"),
    "SumLikelihood": ("decsim.decoders.backends", "SumLikelihood"),
    "TesseractDecoder": ("decsim.decoders.backends", "TesseractDecoder"),
    "UnionFindDecoder": ("decsim.decoders.backends", "UnionFindDecoder"),
    "UnweightedPyMatchingDecoder": ("decsim.decoders.backends", "UnweightedPyMatchingDecoder"),
    "Vote": ("decsim.decoders.backends", "Vote"),
    "chips_of_evidence": ("decsim.decoders.pair_compare", "chips_of_evidence"),
    "cluster_gap_c": ("decsim.decoders.union_find", "cluster_gap_c"),
    "decode_union_find": ("decsim.decoders.union_find", "decode_union_find"),
    "decode_union_find_checked": ("decsim.decoders.union_find", "decode_union_find_checked"),
    "extra_cluster_growth_c": ("decsim.decoders.union_find", "extra_cluster_growth_c"),
    "extra_growth_limit_ticks": ("decsim.decoders.confidence", "extra_growth_limit_ticks"),
    "passes_of": ("decsim.decoders.pair_compare", "passes_of"),
}

__all__ = [
    "ArgumentReweight",
    "BPLSDDecoder",
    "BPOSDDecoder",
    "BeliefMatchingDecoder",
    "Chip",
    "ChmSramSpillModel",
    "ClusterGap",
    "ClusterQNorm",
    "CollisionClusteringModel",
    "ComplementaryGap",
    "CorrelatedPyMatchingDecoder",
    "DetectionEventTime",
    "EmpiricalDistributionTiming",
    "EnsembleDecoder",
    "ExtraClusterGap",
    "FirstConverged",
    "FixedLatency",
    "GpuKernelPipeline",
    "HeliosFpgaCycleModel",
    "LazyDecoder",
    "LookupTableTiming",
    "MeasuredHostTiming",
    "MostLikely",
    "NeuralProxyDecoder",
    "OracleConfidence",
    "PairCompareCount",
    "PairComparePass",
    "PipelineDecoder",
    "PyMatchingDecoder",
    "RelayBPDecoder",
    "ReplayDecoder",
    "SumLikelihood",
    "TesseractDecoder",
    "UnionFindDecoder",
    "UnweightedPyMatchingDecoder",
    "Vote",
    "chips_of_evidence",
    "cluster_gap_c",
    "decode_union_find",
    "decode_union_find_checked",
    "extra_cluster_growth_c",
    "extra_growth_limit_ticks",
    "passes_of",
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
