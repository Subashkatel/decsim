"""Optional lazy-loaded publication plotting helpers (`decsim.viz`).

All functions import `matplotlib` lazily inside the call so importing `decsim`
or `decsim.viz` never loads matplotlib eagerly. For interactive timeline
inspection use `PerfettoTraceObserver` (`ui.perfetto.dev`); for architecture
diagrams use `to_dot()` (Graphviz) or `to_mermaid()`.
"""

from decsim.viz.plots import (
    plot_buffer_sweep,
    plot_chip_cycles,
    plot_latency_breakdown,
    plot_pareto,
    plot_queue_timeline,
    plot_tail_ccdf,
)

__all__ = [
    "plot_buffer_sweep",
    "plot_chip_cycles",
    "plot_latency_breakdown",
    "plot_pareto",
    "plot_queue_timeline",
    "plot_tail_ccdf",
]
