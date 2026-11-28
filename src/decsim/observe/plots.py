"""Paper-ready matplotlib plotting helpers (`decsim.observe.plots`).

All helpers import `matplotlib` lazily inside the function body so importing
`decsim` or even `decsim.observe.plots` never triggers eager matplotlib startup, and
every helper returns `(fig, ax)` for easy customization and saving.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from decsim.observe.metrics import ShotReport, pareto_frontier


def _get_pyplot() -> Any:
    import matplotlib

    if matplotlib.get_backend().lower() not in ("agg", "pdf", "ps", "svg", "cairo"):
        try:
            matplotlib.use("Agg", force=False)
        except Exception:
            pass
    import matplotlib.pyplot as plt

    return plt


def plot_latency_breakdown(
    rows: Sequence[tuple[str, ShotReport]],
    *,
    include_p99: bool = True,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Stacked bar chart of Eq. 1 Mean (and optional Conditional p99) latency breakdown."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6.0, 1.8 * len(rows)), 4.2))
    else:
        fig = ax.figure

    labels: list[str] = []
    bds = []
    for name, rep in rows:
        labels.append(f"{name}\n(Mean)")
        bds.append(rep.breakdown)
        if include_p99:
            labels.append(f"{name}\n(p99)")
            bds.append(rep.p99_breakdown)

    components = [
        ("Readout", [b.readout_us for b in bds], "#4e79a7"),
        ("Link", [b.link_us for b in bds], "#f28e2b"),
        ("Queue/Buf", [b.queue_us for b in bds], "#e15759"),
        ("Decode", [b.decode_us for b in bds], "#76b7b2"),
        ("Feedback", [b.feedback_us for b in bds], "#59a14f"),
        ("T-Stall", [b.stall_us for b in bds], "#b07aa1"),
    ]
    x = list(range(len(labels)))
    bottom = [0.0] * len(labels)
    for comp_name, vals, color in components:
        ax.bar(x, vals, bottom=bottom, label=comp_name, color=color, width=0.6)
        bottom = [b + v for b, v in zip(bottom, vals, strict=True)]

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Latency (us)")
    ax.set_title("Eq. 1 End-to-End Latency Breakdown (Mean vs. Conditional p99)")
    ax.legend(ncol=3, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_pareto(
    rows: Sequence[tuple[str, ShotReport]],
    *,
    x_attr: str = "latency_p99_us",
    y_attr: str = "logical_error_rate",
    show_ci: bool = True,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Scatter plot of `(x_attr, y_attr)` with Wilson 95% CI bars and Pareto frontier."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
    else:
        fig = ax.figure

    xs = [float(getattr(rep, x_attr)) for _, rep in rows]
    ys = [float(getattr(rep, y_attr)) for _, rep in rows]
    if show_ci and y_attr == "logical_error_rate":
        yerr_lo = [max(0.0, rep.logical_error_rate - rep.ler_ci_low) for _, rep in rows]
        yerr_hi = [max(0.0, rep.ler_ci_high - rep.logical_error_rate) for _, rep in rows]
        ax.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            fmt="o",
            color="#4e79a7",
            ecolor="#94a3b8",
            capsize=3,
            zorder=3,
            label="Configurations (95% Wilson CI)",
        )
    else:
        ax.scatter(xs, ys, s=55, color="#4e79a7", zorder=3, label="Configurations")
    for (name, _), x_v, y_v in zip(rows, xs, ys, strict=True):
        ax.annotate(name, (x_v, y_v), xytext=(5, 4), textcoords="offset points", fontsize=8)

    front = pareto_frontier([rep for _, rep in rows], x_attr=x_attr, y_attr=y_attr)
    if front:
        fx = [float(getattr(r, x_attr)) for r in front]
        fy = [float(getattr(r, y_attr)) for r in front]
        ax.plot(fx, fy, "--o", color="#e15759", linewidth=1.6, zorder=4, label="Pareto Frontier")

    ax.set_xlabel(x_attr.replace("_", " "))
    ax.set_ylabel(y_attr.replace("_", " "))
    ax.set_title("Accuracy-Latency Pareto Frontier")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_tail_ccdf(
    rows: Sequence[tuple[str, ShotReport]],
    *,
    deadline_us: float | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Log-scale tail-latency CCDF `P(L_e2e > t)` down to `p99.9+`."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
    else:
        fig = ax.figure

    for name, rep in rows:
        ccdf = rep.extra.get("ccdf")
        if isinstance(ccdf, dict) and ccdf:
            pts = sorted(
                ((float(v), max(1e-5, 1.0 - float(q) / 100.0)) for q, v in ccdf.items()),
                key=lambda item: item[0],
            )
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
        else:
            xs = [rep.latency_p50_us, rep.latency_p99_us, rep.latency_p999_us, rep.latency_max_us]
            ys = [0.5, 0.01, 0.001, 1e-4]
        ax.step(xs, ys, where="post", linewidth=1.8, label=name)

    if deadline_us is not None:
        ax.axvline(
            deadline_us,
            color="#c62828",
            linestyle="--",
            linewidth=1.3,
            label=f"Deadline ({deadline_us:g} us)",
        )
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 1.05)
    ax.set_xlabel("End-to-End Latency L_e2e (us)")
    ax.set_ylabel("Tail Probability P(L_e2e > t)")
    ax.set_title("End-to-End Tail Latency CCDF")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_queue_timeline(
    events: Sequence[dict[str, Any]],
    *,
    counter_name: str = "buffer_occupancy",
    shot_pid: int = 1,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot queue depth or buffer occupancy over time from `PerfettoTraceObserver.events`."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
    else:
        fig = ax.figure

    series: dict[str, tuple[list[float], list[float]]] = {}
    for ev in events:
        if ev.get("ph") != "C" or ev.get("name") != counter_name:
            continue
        if int(ev.get("pid", 1)) != shot_pid:
            continue
        ts = float(ev.get("ts", 0.0))
        args = ev.get("args", {})
        if isinstance(args, dict):
            for k, v in args.items():
                xs, ys = series.setdefault(str(k), ([], []))
                xs.append(ts)
                ys.append(float(v))

    for key, (xs, ys) in sorted(series.items()):
        ax.step(xs, ys, where="post", linewidth=1.6, label=key)
    ax.set_xlabel("Simulation Time (us)")
    ax.set_ylabel(counter_name.replace("_", " "))
    ax.set_title(f"{counter_name.replace('_', ' ').title()} Timeline (Shot {shot_pid})")
    if series:
        ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot_buffer_sweep(
    labels: Sequence[str],
    results: Sequence[Any],
    *,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot drop rate and p99 sojourn latency across `BufferBenchResult` configurations."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
    else:
        fig = ax.figure

    x = list(range(len(labels)))
    p99s = [float(r.p99_sojourn_us) for r in results]
    drops = [100.0 * r.dropped / max(1, r.arrivals) for r in results]

    ax.bar(x, p99s, width=0.55, color="#4e79a7", alpha=0.85, label="p99 Sojourn (us)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("p99 Sojourn (us)", color="#4e79a7")
    ax.set_title("Syndrome Buffer & AQM Sweep")
    ax.grid(axis="y", alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x, drops, "o-", color="#e15759", linewidth=1.8, label="Drop Rate (%)")
    ax2.set_ylabel("Drop Rate (%)", color="#e15759")
    fig.tight_layout()
    return fig, ax


def plot_chip_cycles(
    labels: Sequence[str],
    results: Sequence[Any],
    *,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Compare mean cycles, bank conflicts, and RAW hazards across `DecoderBenchResult`s."""
    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
    else:
        fig = ax.figure

    x = list(range(len(labels)))
    base = [
        max(
            0.0,
            float(r.mean_cycles)
            - float(r.mean_bank_conflict_cycles)
            - float(r.mean_raw_hazard_cycles),
        )
        for r in results
    ]
    banks = [float(r.mean_bank_conflict_cycles) for r in results]
    raws = [float(r.mean_raw_hazard_cycles) for r in results]

    ax.bar(x, base, width=0.55, label="Core + Fetch + WB", color="#76b7b2")
    ax.bar(x, banks, bottom=base, width=0.55, label="Bank Conflicts", color="#e15759")
    ax.bar(
        x,
        raws,
        bottom=[a + b for a, b in zip(base, banks, strict=True)],
        width=0.55,
        label="RAW Hazards",
        color="#f28e2b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8)
    ax.set_ylabel("Mean Clock Cycles")
    ax.set_title("DecoderChip Microarchitecture Cycle Breakdown")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig, ax
