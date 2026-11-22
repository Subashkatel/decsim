"""End-to-end tests for CLI, external decoder interop, trace replay, streaming & Iso-LER."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from decsim import DecodeHierarchy, System, Task, Tier, audit_evidence
from decsim.benchmarks import (
    collect_streaming,
    find_iso_ler_operating_point,
    get_suite,
    list_suites,
    load_jsonl_reports,
    load_system_config,
)
from decsim.cli import main as cli_main
from decsim.decoders import PyMatchingDecoder
from decsim.interfaces import DecodeJob, EvidenceTag
from decsim.interop import (
    HardwareTraceDecoder,
    SinterDecoderAdapter,
    SubprocessDecoder,
    export_trace_bundle,
    load_trace_bundle,
)
from decsim.observe import ShotReport, format_csv, format_latex_table
from decsim.windows import SlidingWindow
from decsim.workloads import multi_patch_memory


def test_interop_sinter_subprocess_and_trace_replay(tmp_path: Path) -> None:
    """Verify SinterDecoderAdapter, SubprocessDecoder, .b8 trace export & HardwareTraceDecoder."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3, noise_model="sd6")

    # 1. SinterDecoderAdapter wrapping PyMatching's official Sinter decoder
    sinter = pytest.importorskip("sinter")
    pytest.importorskip("pymatching")
    sinter_dec = sinter.BUILT_IN_DECODERS["pymatching"]
    adapter = SinterDecoderAdapter(sinter_dec)
    # Multi-window SlidingWindow MUST loudly reject decoders that omit physical_edges!
    with pytest.raises(ValueError, match="physical_edges"):
        System(hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=adapter)])).run(
            wl, shots=2, seed=1
        )
    # Whole-shot decoding works cleanly without physical_edges:
    sys_sinter = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=adapter)]),
        window_manager=SlidingWindow(commit_rounds=wl.primary_patch.total_rounds, buffer_rounds=0),
    )
    rep_s = sys_sinter.run(wl, shots=10, seed=1)
    assert rep_s.num_shots == 10 and rep_s.latency_mean_us > 0.0

    # 2. SubprocessDecoder over real JSON-lines stdin/stdout pipe (with physical_edges & confidence)
    worker = tmp_path / "echo_decoder.py"
    worker.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    assert 'round_start' in req and 'commit_end' in req\n"
        "    print(json.dumps({'request_id': req['request_id'], 'logical_flips': [0], "
        "'latency_ns': 350.0, 'converged': True, 'confidence': 2.5, 'lit_edges': []}), "
        "flush=True)\n",
        encoding="utf-8",
    )
    with SubprocessDecoder([sys.executable, str(worker)], evidence=EvidenceTag.MEASURED_FPGA) as sd:
        sys_sub = System(hierarchy=DecodeHierarchy(tiers=[Tier(name="HW", decoder=sd)]))
        rep_sub = sys_sub.run(wl, shots=5, seed=1)
        assert rep_sub.num_shots == 5
        assert abs(rep_sub.breakdown.decode_us - 0.35) < 0.05
        assert rep_sub.tier_reports["HW"].evidence is EvidenceTag.MEASURED_FPGA

    # 3. Standard .stim/.dem/.b8 trace export -> offline CSV -> HardwareTraceDecoder closed-loop
    t_dir = export_trace_bundle(wl, tmp_path / "trace_b8", shots=8, seed=7, fmt="b8")
    assert (t_dir / "manifest.json").exists()
    assert (t_dir / "P0" / "circuit.stim").exists()
    assert (t_dir / "P0" / "model.dem").exists()
    assert (t_dir / "P0" / "dets.b8").exists()
    assert (t_dir / "P0" / "obs.b8").exists()

    bundle = load_trace_bundle(t_dir)
    assert bundle.samples["P0"][0].shape[0] == 8

    # Generate offline hardware decode results CSV using PyMatching on each sliding window
    sw = SlidingWindow(commit_rounds=3, buffer_rounds=3)
    plans = sw.plan_windows(bundle.workload.primary_patch.total_rounds)
    pm_dec = PyMatchingDecoder()
    csv_path = tmp_path / "hw_latencies.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "patch_id",
                "shot_id",
                "window_id",
                "logical_flips",
                "latency_ns",
                "converged",
                "lit_edges",
            ]
        )
        dets = bundle.samples["P0"][0]
        for s_idx in range(8):
            for sp in plans:
                wm = bundle.workload.primary_patch.catalog.slice_window(
                    sp.start_round, sp.end_round, sp.commit_start, sp.commit_end
                )
                r = pm_dec.decode(
                    DecodeJob(
                        "P0",
                        sp.window_id,
                        wm.extract_syndrome(dets[s_idx]),
                        sp.num_rounds,
                        wm,
                    )
                )
                lit = (
                    [int(i) for i, b in enumerate(r.physical_edges) if b]
                    if r.physical_edges is not None
                    else []
                )
                w.writerow(
                    ["P0", s_idx, sp.window_id, r.logical_flips[0], 620.0, "true", json.dumps(lit)]
                )

    hw_dec = HardwareTraceDecoder.from_file(csv_path, name="fpga_replay")
    sys_hw = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="FPGA", decoder=hw_dec)]),
        window_manager=sw,
    )
    rep_hw = sys_hw.run(bundle.workload, shots=8, precomputed_samples=bundle.samples)
    assert hw_dec.hits == 8 * len(plans) and hw_dec.misses == 0
    assert abs(rep_hw.breakdown.decode_us - 0.62) < 0.05


def test_canonical_suites_declarative_configs_streaming_and_iso_ler(tmp_path: Path) -> None:
    """Verify locked suites, TOML/JSON configs, JSONL resume, EvidenceAudit & Iso-LER."""
    suites = list_suites()
    assert len(suites) >= 4
    for s in suites:
        wl = s.build_workload(distance=3, rounds=6)
        assert wl.num_patches >= 1
        assert s.build_qpu() is not None

    # Declarative TOML config for a 2-tier hierarchy
    toml_path = tmp_path / "arch.toml"
    toml_path.write_text(
        'name = "toml_2tier"\n'
        "deadline_us = 10.0\n"
        "[window]\n"
        'type = "sliding"\n'
        "commit_rounds = 3\n"
        "buffer_rounds = 3\n"
        "[buffer]\n"
        'type = "syndrome_buffer"\n'
        "capacity_units = 64\n"
        'on_full = "drop"\n'
        "[[tiers]]\n"
        'name = "L1"\n'
        'decoder = "union_find"\n'
        'timing = "helios"\n'
        'confidence = "cluster_gap"\n'
        "[[tiers]]\n"
        'name = "L2"\n'
        'decoder = "pymatching"\n'
        "num_units = 2\n"
        'timing = { type = "fixed", latency_us = 3.0 }\n'
        "[[edges]]\n"
        'src = "L1"\n'
        'dst = "L2"\n'
        'policy = { type = "fixed_threshold", threshold = 2.0 }\n'
        'scope = { type = "double_window", buffer_rounds = 3 }\n'
        'link = "backline_roce"\n',
        encoding="utf-8",
    )
    cfg_name, sys_toml = load_system_config(toml_path)
    assert cfg_name == "toml_2tier"

    # Streaming JSONL checkpoint + resume
    suite = get_suite("sc-sd6")
    wl = suite.build_workload(distance=3, rounds=6, p=5e-3)
    ckpt = tmp_path / "stream.jsonl"
    tasks_1 = [
        Task(
            name="toml_2tier",
            system_factory=lambda: load_system_config(toml_path)[1],
            workload=wl,
            shots=10,
            seed=1,
        )
    ]
    res1 = collect_streaming(tasks_1, save_resume_filepath=ckpt, batch_shots=5)
    assert res1["toml_2tier"].num_shots == 10
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 2

    # Resume to 20 shots: must only append 2 more batches (total 4 lines, 20 shots)!
    tasks_2 = [
        Task(
            name="toml_2tier",
            system_factory=lambda: load_system_config(toml_path)[1],
            workload=wl,
            shots=20,
            seed=1,
        )
    ]
    res2 = collect_streaming(tasks_2, save_resume_filepath=ckpt, batch_shots=5, resume=True)
    assert res2["toml_2tier"].num_shots == 20
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 4

    # Round-trip serialization, EvidenceAudit, LaTeX & CSV export
    rep = res2["toml_2tier"]
    rt = ShotReport.from_dict(rep.to_dict())
    assert rt.num_shots == 20 and rt.logical_errors == rep.logical_errors
    assert "ccdf" in rt.extra and "evidence_audit" in rt.extra
    aud = audit_evidence(rt)
    assert aud.weakest_tag is EvidenceTag.ANALYTICAL  # L2 fixed latency is ANALYTICAL
    assert len(aud.warnings) >= 1
    assert r"\begin{tabular}" in format_latex_table([("toml_2tier", rt)])
    assert "weakest_evidence" in format_csv([("toml_2tier", rt)])

    # Automated Iso-LER calibration
    iso = find_iso_ler_operating_point(
        baseline_factory=lambda: System.single_tier(commit_rounds=3, buffer_rounds=3),
        candidate_factory=lambda tau: System.two_tier(
            l1_threshold=tau, commit_rounds=3, buffer_rounds=3
        ),
        workload=wl,
        thresholds=(1.0, 2.0, 4.0),
        shots=40,
        seed=5,
    )
    assert iso.matched
    assert iso.comparison.ci_overlaps
    assert len(iso.sweep_points) == 3


def test_cli_end_to_end_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise all `decsim` CLI subcommands end-to-end."""
    assert cli_main(["list-suites"]) == 0
    assert "sc-si1000" in capsys.readouterr().out

    out_jsonl = tmp_path / "bench.jsonl"
    perf_json = tmp_path / "perfetto.json"
    dot_file = tmp_path / "topo.dot"
    assert (
        cli_main(
            [
                "bench",
                "--suite",
                "sc-sd6",
                "--preset",
                "single_tier",
                "--preset",
                "two_tier",
                "--distance",
                "3",
                "--rounds",
                "6",
                "--shots",
                "12",
                "--batch-shots",
                "6",
                "--out",
                str(out_jsonl),
                "--perfetto",
                str(perf_json),
                "--dot",
                str(dot_file),
            ]
        )
        == 0
    )
    assert out_jsonl.exists() and perf_json.exists() and dot_file.exists()
    loaded = load_jsonl_reports(out_jsonl)
    assert [name for name, _ in loaded] == ["single_tier", "two_tier"]

    # Compare (Markdown, LaTeX, CSV)
    assert cli_main(["compare", str(out_jsonl), "--baseline", "single_tier"]) == 0
    cmp_out = capsys.readouterr().out
    assert "two_tier vs single_tier" in cmp_out
    assert cli_main(["compare", str(out_jsonl), "--latex"]) == 0
    assert r"\toprule" in capsys.readouterr().out
    assert cli_main(["compare", str(out_jsonl), "--csv"]) == 0
    assert "effective_qlops" in capsys.readouterr().out

    # Iso-LER CLI
    iso_jsonl = tmp_path / "iso.jsonl"
    assert (
        cli_main(
            [
                "iso-ler",
                "--suite",
                "sc-sd6",
                "--distance",
                "3",
                "--rounds",
                "6",
                "--shots",
                "20",
                "--thresholds",
                "1.0,2.5",
                "--out",
                str(iso_jsonl),
            ]
        )
        == 0
    )
    assert iso_jsonl.exists()

    # Topology CLI (DOT + Mermaid)
    mmd_file = tmp_path / "topo.mmd"
    assert (
        cli_main(
            [
                "topology",
                "--preset",
                "three_tier",
                "--format",
                "mermaid",
                "--out",
                str(mmd_file),
            ]
        )
        == 0
    )
    assert "flowchart LR" in mmd_file.read_text(encoding="utf-8")

    # Trace export + replay CLI
    t_dir = tmp_path / "cli_trace"
    assert (
        cli_main(
            [
                "trace",
                "export",
                "--suite",
                "sc-sd6",
                "--distance",
                "3",
                "--rounds",
                "6",
                "--shots",
                "5",
                "--out",
                str(t_dir),
            ]
        )
        == 0
    )
    lat_jsonl = tmp_path / "hw.jsonl"
    lat_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "shot_id": s,
                    "window_id": w,
                    "logical_flips": [0],
                    "latency_ns": 450.0,
                    "lit_edges": [],
                }
            )
            for s in range(5)
            for w in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    rep_jsonl = tmp_path / "replay.jsonl"
    assert (
        cli_main(
            [
                "trace",
                "replay",
                "--trace",
                str(t_dir),
                "--latencies",
                str(lat_jsonl),
                "--out",
                str(rep_jsonl),
            ]
        )
        == 0
    )
    assert rep_jsonl.exists()
    assert cli_main(["validate"]) == 0
    assert "7/7 passed" in capsys.readouterr().out

    # Plot CLI (generates PDF/PNG figures from JSONL)
    pytest.importorskip("matplotlib")
    figs_dir = tmp_path / "figs"
    assert cli_main(["plot", str(out_jsonl), "--out", str(figs_dir), "--format", "png"]) == 0
    assert (figs_dir / "tail_ccdf.png").exists()
    assert (figs_dir / "latency_breakdown.png").exists()
    assert (figs_dir / "pareto_frontier.png").exists()
