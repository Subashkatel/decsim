"""C1-C5 reporting, baseline comparisons, Pareto frontiers, and Perfetto tracing."""

from decsim.observe.metrics import (
    ComparisonReport,
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    TierReport,
    compare_to_baseline,
    compute_latency_summary,
    format_summary_table,
    pareto_frontier,
    wilson_ci,
)
from decsim.observe.perfetto import PerfettoTraceObserver

__all__ = [
    "ComparisonReport",
    "LatencyBreakdown",
    "PerfettoTraceObserver",
    "ShotReport",
    "ThermalSummary",
    "TierReport",
    "compare_to_baseline",
    "compute_latency_summary",
    "format_summary_table",
    "pareto_frontier",
    "wilson_ci",
]
