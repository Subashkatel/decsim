"""Analytical queueing, QEC scaling, and QLOPS oracle (`decsim.analytics`)."""

from decsim.analytics.models import (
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

__all__ = [
    "MinServersResult",
    "dartq_sram_fit_boundary",
    "delfosse_required_units_and_bw",
    "effective_qlops",
    "erlang_c",
    "find_min_servers",
    "halfin_whitt_delay_prob",
    "halfin_whitt_servers",
    "littles_law",
    "nvqlink_exponential_backlog",
    "nvqlink_min_parallel_decoders",
    "peak_qlops",
    "precision_normalized_ler",
    "swd_kinetics_memory_time",
    "whitt_mean_wait",
    "whitt_tail_percentile",
]
