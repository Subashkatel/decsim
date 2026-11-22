"""Tests for Perfetto counters/flows/stages, DOT/Mermaid topology, HTML dashboard, and plots."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from decsim import (
    DecodeHierarchy,
    PerfettoTraceObserver,
    System,
    Tier,
    TierEdge,
    to_dot,
    to_mermaid,
)
from decsim.benches import BufferBench, DecoderBench, PeriodicDriver
from decsim.buffers import SyndromeBuffer
from decsim.confidence import ClusterGap
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.escalation import FixedThreshold
from decsim.microarch import (
    ComputeCore,
    DecoderChip,
    HashedBankMemory,
    PinballPredecoder,
    TechLibrary,
)
from decsim.timing import HeliosFpgaCycleModel
from decsim.viz import (
    export_html_dashboard,
    plot_buffer_sweep,
    plot_chip_cycles,
    plot_latency_breakdown,
    plot_pareto,
)
from decsim.workloads import multi_patch_memory


def test_perfetto_counters_causal_flows_and_chip_stage_spans(tmp_path: Path) -> None:
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
    fp_4k = TechLibrary.estimate_footprint(tech="cryo_cmos_4k", num_pes=25)
    chip = DecoderChip(
        name="cryo_l1",
        predecoder=PinballPredecoder(hp_defect_threshold=2),
        memory=HashedBankMemory(num_banks=22),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
        footprint=fp_4k,
    )
    perf = PerfettoTraceObserver()
    sys_obj = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=chip, confidence=ClusterGap(), footprint=fp_4k),
                Tier(name="L2", decoder=PyMatchingDecoder(), num_units=2),
            ],
            edges=[TierEdge(src="L1", dst="L2", policy=FixedThreshold(threshold=3.0))],
        ),
        observers=[perf],
    )
    rep = sys_obj.run(wl, shots=10, seed=1)
    assert rep.num_shots == 10

    out_path = perf.write_json(tmp_path / "trace.json")
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    events = doc["traceEvents"]
    phases = {ev["ph"] for ev in events}
    # Must include spans ('X'), counters ('C'), and causal flow arrows ('s', 'f')
    assert {"X", "C", "s", "f"}.issubset(phases)
    # Must include DecoderChip microarch stage sub-spans (e.g. fetch / compute / writeback)
    stage_cats = {ev.get("cat", "") for ev in events}
    assert any(cat.endswith(":stage") for cat in stage_cats)

    # Also verify QPU & Controller stats reset cleanly across repeated System.run() calls
    pulses_1 = sys_obj.controller.pulse_gen.pulses_emitted
    sys_obj.run(wl, shots=10, seed=1)
    pulses_2 = sys_obj.controller.pulse_gen.pulses_emitted
    assert pulses_1 == pulses_2 and pulses_1 > 0


def test_topology_dot_mermaid_and_html_dashboard(tmp_path: Path) -> None:
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
    fp_4k = TechLibrary.estimate_footprint(tech="cryo_cmos_4k", num_pes=25)
    sys_1t = System.single_tier()
    sys_2t = System.two_tier(l1_threshold=2.0)
    sys_2t.hierarchy.tiers["L1"].footprint = fp_4k

    r1 = sys_1t.run(wl, shots=20, seed=1)
    r2 = sys_2t.run(wl, shots=20, seed=1)

    dot = to_dot(sys_2t, r2)
    mmd = to_mermaid(sys_2t, r2)
    assert "digraph decsim_system" in dot
    assert "cluster_4K" in dot and "cluster_300K" in dot
    assert "L1 -> L2" in dot and "esc=" in dot
    assert "flowchart LR" in mmd
    assert "subgraph SG_4K" in mmd and "L1 -->|" in mmd

    dash_path = export_html_dashboard(
        sys_2t,
        [("1-tier MWPM", r1), ("2-tier L1->L2", r2)],
        tmp_path / "dashboard.html",
    )
    html_text = dash_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<svg" in html_text
    assert "C1–C5 Benchmark Summary" in html_text
    assert "2-tier L1-&gt;L2" in html_text


def test_matplotlib_plot_helpers_return_fig_ax() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
    r1 = System.single_tier().run(wl, shots=15, seed=1)
    r2 = System.two_tier().run(wl, shots=15, seed=1)
    rows = [("1-tier", r1), ("2-tier", r2)]

    fig1, ax1 = plot_latency_breakdown(rows)
    fig2, ax2 = plot_pareto(rows)
    assert fig1 is not None and ax1 is not None
    assert fig2 is not None and ax2 is not None

    b1 = BufferBench(
        buffer=SyndromeBuffer(capacity_units=4, on_full="drop"),
        driver=PeriodicDriver(count=30, period_us=0.5),
        service_us=1.0,
    ).run()
    b2 = BufferBench(
        buffer=SyndromeBuffer(capacity_units=16, on_full="drop"),
        driver=PeriodicDriver(count=30, period_us=0.5),
        service_us=1.0,
    ).run()
    fig3, ax3 = plot_buffer_sweep(["cap=4", "cap=16"], [b1, b2])
    assert fig3 is not None and ax3 is not None

    chip = DecoderChip(
        name="chip",
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
    )
    d1 = DecoderBench(decoder=chip, workload=wl).run(shots=15, seed=1)
    fig4, ax4 = plot_chip_cycles(["chip"], [d1])
    assert fig4 is not None and ax4 is not None
    plt.close("all")


def test_lazy_imports_leave_matplotlib_and_plotly_unloaded() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    code = """
import sys, decsim
import decsim.viz
for mod in ('matplotlib', 'plotly', 'pymatching', 'ldpc', 'scipy', 'stim'):
    assert mod not in sys.modules, f'eagerly imported {mod}'
print('VIZ_LAZY_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "VIZ_LAZY_OK" in proc.stdout
