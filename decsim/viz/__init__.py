"""Optional lazy-loaded visualization & portable HTML dashboard tools (`decsim.viz`)."""

from decsim.viz.dashboard import export_html_dashboard
from decsim.viz.plots import (
    plot_buffer_sweep,
    plot_chip_cycles,
    plot_latency_breakdown,
    plot_pareto,
)

__all__ = [
    "export_html_dashboard",
    "plot_buffer_sweep",
    "plot_chip_cycles",
    "plot_latency_breakdown",
    "plot_pareto",
]
