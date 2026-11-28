"""C1-C5 reporting, baseline comparisons, Pareto frontiers, Perfetto & topology exporters."""

from decsim.observe.metrics import (
    ComparisonReport,
    EvidenceAudit,
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    TierReport,
    audit_evidence,
    compare_to_baseline,
    compute_ccdf_quantiles,
    compute_latency_summary,
    format_csv,
    format_latex_table,
    format_summary_table,
    mcnemar_exact_pvalue,
    pareto_frontier,
    summarize_reaction_times,
    wilson_ci,
)
from decsim.observe.perfetto import PerfettoTraceObserver
from decsim.observe.topology import to_dot, to_mermaid

__all__ = [
    "ComparisonReport",
    "EvidenceAudit",
    "LatencyBreakdown",
    "PerfettoTraceObserver",
    "ShotReport",
    "ThermalSummary",
    "TierReport",
    "audit_evidence",
    "compare_to_baseline",
    "compute_ccdf_quantiles",
    "compute_latency_summary",
    "format_csv",
    "format_latex_table",
    "format_summary_table",
    "mcnemar_exact_pvalue",
    "pareto_frontier",
    "summarize_reaction_times",
    "to_dot",
    "to_mermaid",
    "wilson_ci",
]
