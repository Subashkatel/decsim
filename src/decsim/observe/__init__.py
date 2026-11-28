"""Metrics, ShotReport, Perfetto traces, topology export, plots, and analytical models."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.observe.analytics import (
        MinServersResult,
        dartq_sram_fit_boundary,
        delfosse_required_units_and_bw,
        effective_qlops,
        erlang_c,
        find_min_servers,
        halfin_whitt_delay_prob,
        halfin_whitt_servers,
        littles_law,
        nvqlink_exponential_backlog,
        nvqlink_min_parallel_decoders,
        peak_qlops,
        precision_normalized_ler,
        swd_kinetics_memory_time,
        whitt_mean_wait,
        whitt_tail_percentile,
    )
    from decsim.observe.metrics import (
        ComparisonReport,
        EvidenceAudit,
        LatencyBreakdown,
        ShotReport,
        StreamingLatencyAccumulator,
        StreamingScalarAccumulator,
        ThermalSummary,
        TierReport,
        audit_evidence,
        compare_to_baseline,
        compute_ccdf_quantiles,
        compute_latency_histogram,
        compute_latency_summary,
        format_csv,
        format_latex_table,
        format_summary_table,
        histogram_bin_key,
        mcnemar_exact_pvalue,
        merge_latency_histograms,
        pareto_frontier,
        quantiles_from_histogram,
        summarize_reaction_times,
        wilson_ci,
    )
    from decsim.observe.perfetto import PerfettoTraceObserver
    from decsim.observe.plots import (
        plot_buffer_sweep,
        plot_chip_cycles,
        plot_latency_breakdown,
        plot_pareto,
        plot_queue_timeline,
        plot_tail_ccdf,
    )
    from decsim.observe.topology import to_dot, to_mermaid

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ComparisonReport": ("decsim.observe.metrics", "ComparisonReport"),
    "EvidenceAudit": ("decsim.observe.metrics", "EvidenceAudit"),
    "LatencyBreakdown": ("decsim.observe.metrics", "LatencyBreakdown"),
    "MinServersResult": ("decsim.observe.analytics", "MinServersResult"),
    "PerfettoTraceObserver": ("decsim.observe.perfetto", "PerfettoTraceObserver"),
    "ShotReport": ("decsim.observe.metrics", "ShotReport"),
    "StreamingLatencyAccumulator": ("decsim.observe.metrics", "StreamingLatencyAccumulator"),
    "StreamingScalarAccumulator": ("decsim.observe.metrics", "StreamingScalarAccumulator"),
    "ThermalSummary": ("decsim.observe.metrics", "ThermalSummary"),
    "TierReport": ("decsim.observe.metrics", "TierReport"),
    "audit_evidence": ("decsim.observe.metrics", "audit_evidence"),
    "compare_to_baseline": ("decsim.observe.metrics", "compare_to_baseline"),
    "compute_ccdf_quantiles": ("decsim.observe.metrics", "compute_ccdf_quantiles"),
    "compute_latency_histogram": ("decsim.observe.metrics", "compute_latency_histogram"),
    "compute_latency_summary": ("decsim.observe.metrics", "compute_latency_summary"),
    "dartq_sram_fit_boundary": ("decsim.observe.analytics", "dartq_sram_fit_boundary"),
    "delfosse_required_units_and_bw": (
        "decsim.observe.analytics",
        "delfosse_required_units_and_bw",
    ),
    "effective_qlops": ("decsim.observe.analytics", "effective_qlops"),
    "erlang_c": ("decsim.observe.analytics", "erlang_c"),
    "find_min_servers": ("decsim.observe.analytics", "find_min_servers"),
    "format_csv": ("decsim.observe.metrics", "format_csv"),
    "format_latex_table": ("decsim.observe.metrics", "format_latex_table"),
    "format_summary_table": ("decsim.observe.metrics", "format_summary_table"),
    "halfin_whitt_delay_prob": ("decsim.observe.analytics", "halfin_whitt_delay_prob"),
    "halfin_whitt_servers": ("decsim.observe.analytics", "halfin_whitt_servers"),
    "histogram_bin_key": ("decsim.observe.metrics", "histogram_bin_key"),
    "littles_law": ("decsim.observe.analytics", "littles_law"),
    "mcnemar_exact_pvalue": ("decsim.observe.metrics", "mcnemar_exact_pvalue"),
    "merge_latency_histograms": ("decsim.observe.metrics", "merge_latency_histograms"),
    "nvqlink_exponential_backlog": ("decsim.observe.analytics", "nvqlink_exponential_backlog"),
    "nvqlink_min_parallel_decoders": ("decsim.observe.analytics", "nvqlink_min_parallel_decoders"),
    "pareto_frontier": ("decsim.observe.metrics", "pareto_frontier"),
    "peak_qlops": ("decsim.observe.analytics", "peak_qlops"),
    "plot_buffer_sweep": ("decsim.observe.plots", "plot_buffer_sweep"),
    "plot_chip_cycles": ("decsim.observe.plots", "plot_chip_cycles"),
    "plot_latency_breakdown": ("decsim.observe.plots", "plot_latency_breakdown"),
    "plot_pareto": ("decsim.observe.plots", "plot_pareto"),
    "plot_queue_timeline": ("decsim.observe.plots", "plot_queue_timeline"),
    "plot_tail_ccdf": ("decsim.observe.plots", "plot_tail_ccdf"),
    "precision_normalized_ler": ("decsim.observe.analytics", "precision_normalized_ler"),
    "quantiles_from_histogram": ("decsim.observe.metrics", "quantiles_from_histogram"),
    "summarize_reaction_times": ("decsim.observe.metrics", "summarize_reaction_times"),
    "swd_kinetics_memory_time": ("decsim.observe.analytics", "swd_kinetics_memory_time"),
    "to_dot": ("decsim.observe.topology", "to_dot"),
    "to_mermaid": ("decsim.observe.topology", "to_mermaid"),
    "whitt_mean_wait": ("decsim.observe.analytics", "whitt_mean_wait"),
    "whitt_tail_percentile": ("decsim.observe.analytics", "whitt_tail_percentile"),
    "wilson_ci": ("decsim.observe.metrics", "wilson_ci"),
}

__all__ = [
    "ComparisonReport",
    "EvidenceAudit",
    "LatencyBreakdown",
    "MinServersResult",
    "PerfettoTraceObserver",
    "ShotReport",
    "StreamingLatencyAccumulator",
    "StreamingScalarAccumulator",
    "ThermalSummary",
    "TierReport",
    "audit_evidence",
    "compare_to_baseline",
    "compute_ccdf_quantiles",
    "compute_latency_histogram",
    "compute_latency_summary",
    "dartq_sram_fit_boundary",
    "delfosse_required_units_and_bw",
    "effective_qlops",
    "erlang_c",
    "find_min_servers",
    "format_csv",
    "format_latex_table",
    "format_summary_table",
    "halfin_whitt_delay_prob",
    "halfin_whitt_servers",
    "histogram_bin_key",
    "littles_law",
    "mcnemar_exact_pvalue",
    "merge_latency_histograms",
    "nvqlink_exponential_backlog",
    "nvqlink_min_parallel_decoders",
    "pareto_frontier",
    "peak_qlops",
    "plot_buffer_sweep",
    "plot_chip_cycles",
    "plot_latency_breakdown",
    "plot_pareto",
    "plot_queue_timeline",
    "plot_tail_ccdf",
    "precision_normalized_ler",
    "quantiles_from_histogram",
    "summarize_reaction_times",
    "swd_kinetics_memory_time",
    "to_dot",
    "to_mermaid",
    "whitt_mean_wait",
    "whitt_tail_percentile",
    "wilson_ci",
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
