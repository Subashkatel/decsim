"""QEC benchmark suites, declarative configs, runners, traffic drivers, and micro-benches."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.benchmarks.config import BUILTIN_PRESETS, build_preset, load_system_config
    from decsim.benchmarks.drivers import (
        ArrivalEvent,
        HeavyTailConsumer,
        OnOffBurstDriver,
        PeriodicDriver,
        PoissonDriver,
        RecordedTraceDriver,
        TraceRecorder,
    )
    from decsim.benchmarks.harnesses import (
        BufferBench,
        BufferBenchResult,
        DecoderBench,
        DecoderBenchResult,
        LinkBench,
        LinkBenchResult,
        QueueBench,
        QueueBenchResult,
    )
    from decsim.benchmarks.runner import (
        IsoLerResult,
        collect_streaming,
        find_iso_ler_operating_point,
        load_jsonl_reports,
        merge_shot_reports,
    )
    from decsim.benchmarks.suites import SUITE_VERSION, BenchmarkSuite, get_suite, list_suites

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ArrivalEvent": ("decsim.benchmarks.drivers", "ArrivalEvent"),
    "BUILTIN_PRESETS": ("decsim.benchmarks.config", "BUILTIN_PRESETS"),
    "BenchmarkSuite": ("decsim.benchmarks.suites", "BenchmarkSuite"),
    "BufferBench": ("decsim.benchmarks.harnesses", "BufferBench"),
    "BufferBenchResult": ("decsim.benchmarks.harnesses", "BufferBenchResult"),
    "DecoderBench": ("decsim.benchmarks.harnesses", "DecoderBench"),
    "DecoderBenchResult": ("decsim.benchmarks.harnesses", "DecoderBenchResult"),
    "HeavyTailConsumer": ("decsim.benchmarks.drivers", "HeavyTailConsumer"),
    "IsoLerResult": ("decsim.benchmarks.runner", "IsoLerResult"),
    "LinkBench": ("decsim.benchmarks.harnesses", "LinkBench"),
    "LinkBenchResult": ("decsim.benchmarks.harnesses", "LinkBenchResult"),
    "OnOffBurstDriver": ("decsim.benchmarks.drivers", "OnOffBurstDriver"),
    "PeriodicDriver": ("decsim.benchmarks.drivers", "PeriodicDriver"),
    "PoissonDriver": ("decsim.benchmarks.drivers", "PoissonDriver"),
    "QueueBench": ("decsim.benchmarks.harnesses", "QueueBench"),
    "QueueBenchResult": ("decsim.benchmarks.harnesses", "QueueBenchResult"),
    "RecordedTraceDriver": ("decsim.benchmarks.drivers", "RecordedTraceDriver"),
    "SUITE_VERSION": ("decsim.benchmarks.suites", "SUITE_VERSION"),
    "TraceRecorder": ("decsim.benchmarks.drivers", "TraceRecorder"),
    "build_preset": ("decsim.benchmarks.config", "build_preset"),
    "collect_streaming": ("decsim.benchmarks.runner", "collect_streaming"),
    "find_iso_ler_operating_point": ("decsim.benchmarks.runner", "find_iso_ler_operating_point"),
    "get_suite": ("decsim.benchmarks.suites", "get_suite"),
    "list_suites": ("decsim.benchmarks.suites", "list_suites"),
    "load_jsonl_reports": ("decsim.benchmarks.runner", "load_jsonl_reports"),
    "load_system_config": ("decsim.benchmarks.config", "load_system_config"),
    "merge_shot_reports": ("decsim.benchmarks.runner", "merge_shot_reports"),
}

__all__ = [
    "ArrivalEvent",
    "BUILTIN_PRESETS",
    "BenchmarkSuite",
    "BufferBench",
    "BufferBenchResult",
    "DecoderBench",
    "DecoderBenchResult",
    "HeavyTailConsumer",
    "IsoLerResult",
    "LinkBench",
    "LinkBenchResult",
    "OnOffBurstDriver",
    "PeriodicDriver",
    "PoissonDriver",
    "QueueBench",
    "QueueBenchResult",
    "RecordedTraceDriver",
    "SUITE_VERSION",
    "TraceRecorder",
    "build_preset",
    "collect_streaming",
    "find_iso_ler_operating_point",
    "get_suite",
    "list_suites",
    "load_jsonl_reports",
    "load_system_config",
    "merge_shot_reports",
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
