"""Zero-dependency annotated topology exporters (`to_dot` and `to_mermaid`).

Generates gem5-style Graphviz `.dot` and GitHub/VS Code/Jupyter Mermaid
diagrams of any `System` + optional `ShotReport`, grouping components into
thermal domains (`4K` vs `300K`), color-coding utilization bottlenecks, and
annotating inter-tier escalation edges with contract & escalation rate.
"""

from __future__ import annotations

from typing import Any

from decsim.observe.metrics import ShotReport


def _util_color(util: float) -> tuple[str, str]:
    """Return `(fill_hex, border_hex)` bottleneck heatmap color for utilization."""
    if util >= 0.75:
        return ("#fde2e1", "#c62828")  # Red: bottleneck
    if util >= 0.40:
        return ("#fff4d6", "#ef6c00")  # Amber: warm
    return ("#e3f5e8", "#2e7d32")  # Green: healthy


def _safe_id(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def to_dot(system: Any, report: ShotReport | None = None) -> str:
    """Export a gem5-style Graphviz `.dot` topology with thermal clusters & live stats."""
    hierarchy = system.hierarchy
    tier_reports = report.tier_reports if report is not None else {}

    # Partition tiers by thermal stage (e.g. 4K vs 300K)
    by_stage: dict[str, list[str]] = {}
    for name, tier in hierarchy.tiers.items():
        stage = (
            tier.footprint.thermal_stage
            if tier.footprint is not None
            else tier.thermal_domain.stage
        )
        by_stage.setdefault(stage, []).append(name)

    buf_cap = getattr(system.syndrome_buffer, "capacity_units", "custom")
    buf_pol = getattr(system.syndrome_buffer, "on_full", "custom")
    buf_lbl = f"SyndromeBuffer\\ncap={buf_cap} ({buf_pol})" + (
        f"\\npeak={report.buffer_peak_units}" if report is not None else ""
    )
    lines = [
        "digraph decsim_system {",
        "  rankdir=LR;",
        '  fontname="Helvetica";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9];',
        "",
        f'  QPU [label="QPU ({getattr(system.qpu, "name", type(system.qpu).__name__)})", '
        'fillcolor="#e8f0fe", color="#1a73e8"];',
        '  Controller [label="Controller\\n(ADC / EventFormer / Packer)", '
        'fillcolor="#eef2f6", color="#455a64"];',
        f'  Buffer [label="{buf_lbl}", fillcolor="#eef2f6", color="#455a64"];',
        '  PauliFrame [label="PauliFrame\\n(Commutation-Aware)", '
        'fillcolor="#ede7f6", color="#5e35b1"];',
        "",
    ]

    for stage, tier_names in sorted(by_stage.items()):
        cid = _safe_id(stage)
        stage_mw = report.thermal_summary.stage_mw.get(stage, 0.0) if report is not None else 0.0
        cluster_label = f"Thermal Domain: {stage}" + (
            f" ({stage_mw:.1f} mW)" if stage_mw > 0 else ""
        )
        bg = "#e8f4fd" if "4K" in stage.upper() or "CRYO" in stage.upper() else "#fafafa"
        lines.append(f"  subgraph cluster_{cid} {{")
        lines.append(f'    label="{cluster_label}";')
        lines.append(f'    style="rounded,filled"; fillcolor="{bg}"; color="#90a4ae";')
        for tname in tier_names:
            tier = hierarchy.tiers[tname]
            tr = tier_reports.get(tname)
            dec_name = getattr(tier.decoder, "name", type(tier.decoder).__name__)
            if tr is not None:
                fill, border = _util_color(tr.utilization)
                lbl = (
                    f"{tname} ({dec_name} x{tier.num_units})\\n"
                    f"util={tr.utilization * 100:.1f}% | p99={tr.p99_service_us:.2f}us\\n"
                    f"jobs={tr.jobs_executed} | {tr.total_mw:.1f} mW [{tr.evidence.value}]"
                )
            else:
                fill, border = ("#e3f5e8", "#2e7d32")
                lbl = f"{tname} ({dec_name} x{tier.num_units})"
            lines.append(
                f'    {_safe_id(tname)} [label="{lbl}", fillcolor="{fill}", color="{border}"];'
            )
        lines.append("  }")

    lines.append("")
    uplink_lbl = getattr(system.uplink, "name", "direct") if system.uplink is not None else "direct"
    lines.append("  QPU -> Controller;")
    lines.append(f'  Controller -> Buffer [label="{uplink_lbl}"];')
    lines.append(f"  Buffer -> {_safe_id(hierarchy.entry_tier)};")

    for edge in hierarchy.edges:
        tr_src = tier_reports.get(edge.src)
        esc_str = f"\\nesc={tr_src.escalation_rate * 100:.1f}%" if tr_src is not None else ""
        link_str = f" [{getattr(edge.link, 'name', 'link')}]" if edge.link is not None else ""
        elbl = f"{edge.contract.value}{link_str}{esc_str}"
        lines.append(f'  {_safe_id(edge.src)} -> {_safe_id(edge.dst)} [label="{elbl}"];')

    for tname in hierarchy.tiers:
        lines.append(f"  {_safe_id(tname)} -> PauliFrame [style=dashed];")
    fb_lbl = (
        getattr(system.feedback_link, "name", "pulse_gen")
        if system.feedback_link is not None
        else "pulse_gen"
    )
    lines.append(f'  PauliFrame -> QPU [label="{fb_lbl}", style=dotted];')
    lines.append("}")
    return "\n".join(lines)


def to_mermaid(system: Any, report: ShotReport | None = None) -> str:
    """Export an annotated Mermaid `flowchart LR` for GitHub, VS Code, or Jupyter."""
    hierarchy = system.hierarchy
    tier_reports = report.tier_reports if report is not None else {}

    by_stage: dict[str, list[str]] = {}
    for name, tier in hierarchy.tiers.items():
        stage = (
            tier.footprint.thermal_stage
            if tier.footprint is not None
            else tier.thermal_domain.stage
        )
        by_stage.setdefault(stage, []).append(name)

    buf_cap = getattr(system.syndrome_buffer, "capacity_units", "custom")
    lines = [
        "flowchart LR",
        f'  QPU["QPU ({getattr(system.qpu, "name", type(system.qpu).__name__)})"]',
        '  Controller["Controller (ADC / EventFormer)"]',
        f'  Buffer["SyndromeBuffer (cap={buf_cap}'
        + (f", peak={report.buffer_peak_units}" if report is not None else "")
        + ')"]',
        '  PauliFrame["PauliFrame"]',
    ]

    style_lines: list[str] = []
    for stage, tier_names in sorted(by_stage.items()):
        sg_id = f"SG_{_safe_id(stage)}"
        stage_mw = report.thermal_summary.stage_mw.get(stage, 0.0) if report is not None else 0.0
        sg_title = f"{stage}" + (f" ({stage_mw:.1f} mW)" if stage_mw > 0 else "")
        lines.append(f'  subgraph {sg_id}["{sg_title}"]')
        for tname in tier_names:
            tier = hierarchy.tiers[tname]
            nid = _safe_id(tname)
            dec_name = getattr(tier.decoder, "name", type(tier.decoder).__name__)
            tr = tier_reports.get(tname)
            if tr is not None:
                fill, border = _util_color(tr.utilization)
                lbl = (
                    f"{tname} ({dec_name} x{tier.num_units})<br/>"
                    f"util={tr.utilization * 100:.1f}%, p99={tr.p99_service_us:.2f}us, "
                    f"{tr.total_mw:.1f}mW"
                )
            else:
                fill, border = ("#e3f5e8", "#2e7d32")
                lbl = f"{tname} ({dec_name} x{tier.num_units})"
            lines.append(f'    {nid}["{lbl}"]')
            style_lines.append(f"  style {nid} fill:{fill},stroke:{border},stroke-width:2px")
        lines.append("  end")

    lines.append("  QPU --> Controller --> Buffer --> " + _safe_id(hierarchy.entry_tier))
    for edge in hierarchy.edges:
        tr_src = tier_reports.get(edge.src)
        esc_str = f" ({tr_src.escalation_rate * 100:.1f}% esc)" if tr_src is not None else ""
        lines.append(
            f'  {_safe_id(edge.src)} -->|"{edge.contract.value}{esc_str}"| {_safe_id(edge.dst)}'
        )
    for tname in hierarchy.tiers:
        lines.append(f"  {_safe_id(tname)} -.-> PauliFrame")
    lines.append("  PauliFrame -.-> QPU")
    lines.extend(style_lines)
    return "\n".join(lines)
