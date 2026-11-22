"""Self-contained portable HTML dashboard exporter (`decsim.viz.dashboard`).

Works completely headless & offline on HPC clusters like Princeton Della:
renders pure inline SVG charts (topology DAG, Eq. 1 Mean vs p99 latency
breakdown, Pareto frontier, and optional buffer/chip sweeps) alongside the
C1-C5 summary table and raw Graphviz DOT / Mermaid sources in one `.html` file.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from decsim.observe.metrics import ShotReport, pareto_frontier
from decsim.observe.topology import to_dot, to_mermaid


def _svg_topology(system: Any, report: ShotReport | None) -> str:
    """Generate a crisp layered inline SVG DAG of QPU -> Buffer -> Tiers -> PauliFrame.

    Supports linear chains, branching fan-outs, and parallel-racing (`race_group`)
    multi-tier hierarchies by computing exact topological column layers from
    `system.hierarchy.edges` instead of chaining tiers linearly.
    """
    hierarchy = system.hierarchy
    tiers = hierarchy.tiers
    edges = hierarchy.edges
    tier_reports = report.tier_reports if report is not None else {}

    # Compute longest-path topological column depth for each tier from entry_tier
    depth: dict[str, int] = {hierarchy.entry_tier: 0}
    changed = True
    while changed:
        changed = False
        for e in edges:
            if e.src in depth:
                cand = depth[e.src] + 1
                if cand > depth.get(e.dst, -1):
                    depth[e.dst] = cand
                    changed = True
    for tname in tiers:
        depth.setdefault(tname, 0)

    max_tier_col = max(depth.values(), default=0)
    # Column assignment: 0=QPU, 1=Buffer, 2..2+max_tier_col=Tiers, last=PauliFrame
    cols: dict[int, list[tuple[str, str, str, str, str]]] = {}
    buf_cap = getattr(system.syndrome_buffer, "capacity_units", "custom")
    cols[0] = [("__QPU__", "QPU", system.qpu.name, "#e8f0fe", "#1a73e8")]
    cols[1] = [("__BUF__", "Buffer", f"cap={buf_cap}", "#eef2f6", "#455a64")]
    for tname, t in tiers.items():
        tr = tier_reports.get(tname)
        sub = (
            f"u={tr.utilization * 100:.0f}% p99={tr.p99_service_us:.1f}us"
            if tr is not None
            else f"x{t.num_units}"
        )
        util = tr.utilization if tr is not None else 0.0
        fill, stroke = (
            ("#fde2e1", "#c62828")
            if util >= 0.75
            else ("#fff4d6", "#ef6c00")
            if util >= 0.40
            else ("#e3f5e8", "#2e7d32")
        )
        cols.setdefault(2 + depth[tname], []).append((tname, tname, sub, fill, stroke))
    pf_col = 3 + max_tier_col
    cols[pf_col] = [("__PF__", "PauliFrame", "commit", "#ede7f6", "#5e35b1")]

    box_w, box_h, col_gap, row_gap = 135, 58, 44, 24
    max_rows = max((len(v) for v in cols.values()), default=1)
    width = 24 + (pf_col + 1) * box_w + pf_col * col_gap
    height = max(104, 36 + max_rows * box_h + max(0, max_rows - 1) * row_gap)

    # Center each column's boxes vertically and record (x, y) coordinates by node id
    coords: dict[str, tuple[float, float]] = {}
    for c_idx, items in cols.items():
        x = 12.0 + c_idx * (box_w + col_gap)
        col_h = len(items) * box_h + max(0, len(items) - 1) * row_gap
        y0 = (height - col_h) / 2.0
        for r_idx, (nid, _t, _s, _f, _st) in enumerate(items):
            coords[nid] = (x, y0 + r_idx * (box_h + row_gap))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'xmlns="http://www.w3.org/2000/svg" style="font-family:system-ui,sans-serif">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#546e7a"/></marker></defs>',
    ]

    def _draw_edge(
        src_id: str, dst_id: str, *, dashed: bool = False, label: str | None = None
    ) -> None:
        x1, y1 = coords[src_id]
        x2, y2 = coords[dst_id]
        sx, sy = x1 + box_w, y1 + box_h / 2.0
        ex, ey = x2 - 2.0, y2 + box_h / 2.0
        dash_attr = ' stroke-dasharray="4,3"' if dashed else ""
        if abs(sy - ey) < 1.0:
            parts.append(
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="#546e7a" stroke-width="1.8"{dash_attr} marker-end="url(#arr)"/>'
            )
        else:
            mx = (sx + ex) / 2.0
            parts.append(
                f'<path d="M {sx:.1f} {sy:.1f} C {mx:.1f} {sy:.1f}, {mx:.1f} {ey:.1f}, '
                f'{ex:.1f} {ey:.1f}" fill="none" stroke="#546e7a" stroke-width="1.8"'
                f'{dash_attr} marker-end="url(#arr)"/>'
            )
        if label:
            lx = (sx + ex) / 2.0
            ly = (sy + ey) / 2.0 - 5.0
            parts.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" '
                f'font-size="9" fill="#475569">{html.escape(label)}</text>'
            )

    # Render real DAG edges first (behind node boxes)
    _draw_edge("__QPU__", "__BUF__")
    _draw_edge("__BUF__", hierarchy.entry_tier)
    out_edges: dict[str, int] = {}
    for e in edges:
        out_edges[e.src] = out_edges.get(e.src, 0) + 1
        lbl = e.race_group if e.race_group else None
        _draw_edge(e.src, e.dst, label=lbl)
    # Connect all leaf tiers (plus non-leaf tiers with dashed provisional commit) to PauliFrame
    for tname in tiers:
        _draw_edge(tname, "__PF__", dashed=(out_edges.get(tname, 0) > 0))

    # Render node boxes on top
    for items in cols.values():
        for nid, title, sub, fill, stroke in items:
            x, y = coords[nid]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="8" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x + box_w / 2:.1f}" y="{y + 24:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="600" fill="#1f2937">{html.escape(title)}</text>'
            )
            parts.append(
                f'<text x="{x + box_w / 2:.1f}" y="{y + 43:.1f}" text-anchor="middle" '
                f'font-size="10.5" fill="#4b5563">{html.escape(sub)}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_latency_bars(rows: Sequence[tuple[str, ShotReport]]) -> str:
    """Pure inline SVG Eq. 1 stacked bar chart (Mean & Conditional p99)."""
    bars: list[tuple[str, Any]] = []
    for name, rep in rows:
        bars.append((f"{name} (Mean)", rep.breakdown))
        bars.append((f"{name} (p99)", rep.p99_breakdown))
    max_total = max((b.total_us for _, b in bars), default=1.0)
    max_total = max(max_total, 1e-6)

    row_h = 28
    left_pad = 190
    bar_w = 420
    width = left_pad + bar_w + 80
    height = 36 + len(bars) * row_h + 24
    palette = [
        ("readout_us", "Readout", "#4e79a7"),
        ("link_us", "Link", "#f28e2b"),
        ("queue_us", "Queue/Buf", "#e15759"),
        ("decode_us", "Decode", "#76b7b2"),
        ("feedback_us", "Feedback", "#59a14f"),
        ("stall_us", "Stall", "#b07aa1"),
    ]
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'xmlns="http://www.w3.org/2000/svg" style="font-family:system-ui,sans-serif">'
    ]
    # Legend
    lx = 12
    for _, lbl, col in palette:
        parts.append(f'<rect x="{lx}" y="6" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 15}" y="15" font-size="11" fill="#374151">{lbl}</text>')
        lx += 88

    for idx, (lbl, bd) in enumerate(bars):
        y = 30 + idx * row_h
        parts.append(
            f'<text x="{left_pad - 8}" y="{y + 14}" text-anchor="end" '
            f'font-size="11" fill="#1f2937">{html.escape(lbl)}</text>'
        )
        cx = float(left_pad)
        for attr, comp_lbl, col in palette:
            val = float(getattr(bd, attr))
            w = (val / max_total) * bar_w
            if w > 0.5:
                parts.append(
                    f'<rect x="{cx:.1f}" y="{y + 2}" width="{w:.1f}" height="17" fill="{col}">'
                    f"<title>{comp_lbl}: {val:.3f} us</title></rect>"
                )
            cx += w
        parts.append(
            f'<text x="{cx + 6:.1f}" y="{y + 14}" font-size="10.5" fill="#4b5563">'
            f"{bd.total_us:.2f} us</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_pareto(rows: Sequence[tuple[str, ShotReport]]) -> str:
    """Pure inline SVG Pareto frontier scatter plot (p99 latency vs LER)."""
    w, h = 520, 220
    pad_l, pad_r, pad_t, pad_b = 56, 24, 20, 36
    xs = [r.latency_p99_us for _, r in rows]
    ys = [r.logical_error_rate for _, r in rows]
    xmax = max(xs, default=1.0) * 1.15 or 1.0
    ymax = max(ys, default=0.1) * 1.2 or 0.1

    def _px(x: float) -> float:
        return pad_l + (x / xmax) * (w - pad_l - pad_r)

    def _py(y: float) -> float:
        return (h - pad_b) - (y / ymax) * (h - pad_t - pad_b)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        'xmlns="http://www.w3.org/2000/svg" style="font-family:system-ui,sans-serif">',
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#9ca3af"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#9ca3af"/>',
        f'<text x="{(pad_l + w - pad_r) / 2:.1f}" y="{h - 6}" text-anchor="middle" '
        'font-size="11" fill="#374151">p99 Latency (us)</text>',
        f'<text x="14" y="{h / 2:.1f}" text-anchor="middle" font-size="11" fill="#374151" '
        f'transform="rotate(-90 14 {h / 2:.1f})">Logical Error Rate</text>',
    ]
    front = pareto_frontier([r for _, r in rows])
    if len(front) >= 2:
        pts = " ".join(
            f"{_px(r.latency_p99_us):.1f},{_py(r.logical_error_rate):.1f}" for r in front
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="#e15759" '
            'stroke-dasharray="5,3" stroke-width="2"/>'
        )
    for name, r in rows:
        cx, cy = _px(r.latency_p99_us), _py(r.logical_error_rate)
        tip = f"{html.escape(name)}: p99={r.latency_p99_us:.2f}us, LER={r.logical_error_rate:.4g}"
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#1a73e8">'
            f"<title>{tip}</title></circle>"
        )
        parts.append(
            f'<text x="{cx + 7:.1f}" y="{cy + 4:.1f}" font-size="10.5" fill="#1f2937">'
            f"{html.escape(name)}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def export_html_dashboard(
    system: Any,
    reports: Sequence[tuple[str, ShotReport]],
    path: str | Path,
    *,
    title: str = "decsim v3 — QEC Architecture Dashboard",
) -> Path:
    """Export a single portable self-contained HTML dashboard (offline & headless-safe)."""
    if not reports:
        raise ValueError("export_html_dashboard requires at least one (label, ShotReport) entry")

    primary_rep = reports[-1][1]
    topo_svg = _svg_topology(system, primary_rep)
    lat_svg = _svg_latency_bars(reports)
    par_svg = _svg_pareto(reports)
    dot_src = to_dot(system, primary_rep)
    mmd_src = to_mermaid(system, primary_rep)

    table_rows = []
    for label, rep in reports:
        tiers = ", ".join(
            f"{k}:{v.escalation_rate * 100:.1f}%esc" for k, v in rep.tier_reports.items()
        )
        budget_badge = "OK" if rep.thermal_summary.within_budget else "OVER"
        table_rows.append(
            "<tr>"
            f"<td><b>{html.escape(label)}</b></td>"
            f"<td>{rep.num_shots}</td>"
            f"<td>{rep.logical_error_rate:.4g} [{rep.ler_ci_low:.3g}, {rep.ler_ci_high:.3g}]</td>"
            f"<td>{rep.latency_mean_us:.2f}</td>"
            f"<td>{rep.latency_p99_us:.2f}</td>"
            f"<td>{rep.buffer_drop_rate * 100:.2f}%</td>"
            f"<td>{rep.effective_qlops:.1f}</td>"
            f"<td>{budget_badge}</td>"
            f"<td>{html.escape(tiers)}</td>"
            "</tr>"
        )

    sub_line = (
        f"Workload: {html.escape(primary_rep.workload_name)} | "
        f"Noise: {html.escape(primary_rep.noise_model)} (p={primary_rep.p}) | "
        f"d={primary_rep.distance}, rounds={primary_rep.rounds}, patches={primary_rep.num_patches}"
    )
    thead = (
        "<tr><th>Config</th><th>Shots</th><th>LER (95% CI)</th><th>Mean (us)</th>"
        "<th>p99 (us)</th><th>Drops</th><th>Eff. QLOPS</th><th>Thermal</th><th>Tiers</th></tr>"
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto;
          max-width: 1080px; color: #1f2937; background: #f8fafc; padding: 0 16px; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #64748b; margin-top: 0; font-size: 14px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
           padding: 18px 20px; margin: 16px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px;
         overflow-x: auto; font-size: 12px; }}
  .grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="sub">{sub_line}</p>

  <div class="card">
    <h2>System Topology &amp; Bottleneck Heatmap</h2>
    {topo_svg}
  </div>

  <div class="card">
    <h2>C1–C5 Benchmark Summary</h2>
    <table>
      <thead>{thead}</thead>
      <tbody>{"".join(table_rows)}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Eq. 1 End-to-End Latency Breakdown (Mean vs. Conditional p99)</h2>
      {lat_svg}
    </div>
    <div class="card">
      <h2>Accuracy vs. Tail Latency Pareto Frontier</h2>
      {par_svg}
    </div>
  </div>

  <div class="card">
    <h2>Exported Topology Sources (Mermaid &amp; Graphviz DOT)</h2>
    <details><summary>Mermaid Flowchart</summary><pre>{html.escape(mmd_src)}</pre></details>
    <details><summary>Graphviz DOT</summary><pre>{html.escape(dot_src)}</pre></details>
  </div>
</body>
</html>
"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
