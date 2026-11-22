"""Canonical benchmark suites, declarative configs, streaming runner & Iso-LER calibrator."""

from decsim.benchmarks.config import BUILTIN_PRESETS, build_preset, load_system_config
from decsim.benchmarks.runner import (
    IsoLerResult,
    collect_streaming,
    find_iso_ler_operating_point,
    load_jsonl_reports,
    merge_shot_reports,
)
from decsim.benchmarks.suites import SUITE_VERSION, BenchmarkSuite, get_suite, list_suites

__all__ = [
    "BUILTIN_PRESETS",
    "SUITE_VERSION",
    "BenchmarkSuite",
    "IsoLerResult",
    "build_preset",
    "collect_streaming",
    "find_iso_ler_operating_point",
    "get_suite",
    "list_suites",
    "load_jsonl_reports",
    "load_system_config",
    "merge_shot_reports",
]
