"""C1-C5 reporting, baseline comparisons, Pareto frontiers, Perfetto & topology exporters."""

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
from decsim.observe.topology import to_dot, to_mermaid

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
    "to_dot",
    "to_mermaid",
    "wilson_ci",
]
