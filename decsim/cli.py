"""Command-line interface for `decsim` (`decsim bench`, `compare`, `iso-ler`, `trace`, `plot`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from decsim.benchmarks import (
    BUILTIN_PRESETS,
    build_preset,
    collect_streaming,
    find_iso_ler_operating_point,
    get_suite,
    list_suites,
    load_jsonl_reports,
    load_system_config,
)
from decsim.hierarchy import DecodeHierarchy, Tier
from decsim.interop import HardwareTraceDecoder, export_trace_bundle, load_trace_bundle
from decsim.observe import (
    PerfettoTraceObserver,
    ShotReport,
    audit_evidence,
    compare_to_baseline,
    format_csv,
    format_latex_table,
    format_summary_table,
    to_dot,
    to_mermaid,
)
from decsim.system import System, Task
from decsim.windows import SlidingWindow


def _cmd_list_suites(_args: argparse.Namespace) -> int:
    print("| Suite ID | Version | Distance | Rounds | p | Noise | Patches | Description |")
    print("|---|---|---:|---:|---:|---|---:|---|")
    for s in list_suites():
        print(
            f"| {s.suite_id} | {s.version} | {s.distance} | {s.rounds} | {s.p:g} | "
            f"{s.noise_model} | {s.num_patches} | {s.description} |"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    suite = get_suite(args.suite)
    workload = suite.build_workload(distance=args.distance, rounds=args.rounds, p=args.p)
    deadline_us = args.deadline_us if args.deadline_us is not None else suite.deadline_us
    perfetto_obs = PerfettoTraceObserver() if args.perfetto else None

    tasks: list[Task] = []
    if args.config:
        for cfg_path in args.config:
            name, _ = load_system_config(cfg_path)

            def _make_cfg(
                p: str = cfg_path,
                obs: PerfettoTraceObserver | None = perfetto_obs,
            ) -> System:
                _, sys_obj = load_system_config(
                    p, qpu=suite.build_qpu(seed=args.seed), deadline_us=deadline_us
                )
                if obs is not None:
                    sys_obj.observers.append(obs)
                return sys_obj

            tasks.append(
                Task(
                    name=name,
                    system_factory=_make_cfg,
                    workload=workload,
                    shots=args.shots,
                    seed=args.seed,
                )
            )
    else:
        presets = args.preset or ["single_tier", "two_tier"]
        for preset_name in presets:

            def _make_pre(
                pn: str = preset_name,
                obs: PerfettoTraceObserver | None = perfetto_obs,
            ) -> System:
                sys_obj = build_preset(
                    pn,
                    qpu=suite.build_qpu(seed=args.seed),
                    deadline_us=deadline_us,
                    commit_rounds=args.commit_rounds,
                    buffer_rounds=args.buffer_rounds,
                )
                if obs is not None:
                    sys_obj.observers.append(obs)
                return sys_obj

            tasks.append(
                Task(
                    name=preset_name,
                    system_factory=_make_pre,
                    workload=workload,
                    shots=args.shots,
                    seed=args.seed,
                )
            )

    batch_shots = args.batch_shots if args.batch_shots is not None else min(200, args.shots)
    results = collect_streaming(
        tasks,
        save_resume_filepath=args.out,
        batch_shots=batch_shots,
        max_errors=args.max_errors,
        resume=args.resume,
    )
    rows = [(t.name, results[t.name]) for t in tasks]
    print(format_summary_table(rows))
    for label, rep in rows:
        aud = audit_evidence(rep)
        if aud.warnings:
            print(
                f"\n[Evidence Audit: {label}] weakest={aud.weakest_component} "
                f"({aud.weakest_tag.value})"
            )
            for w in aud.warnings:
                print(f"  - {w}")

    if perfetto_obs is not None and args.perfetto:
        perfetto_obs.write_json(args.perfetto)
        print(f"\nPerfetto trace written: {args.perfetto}")

    if args.dot:
        last_sys = tasks[-1].system_factory()
        Path(args.dot).write_text(to_dot(last_sys, rows[-1][1]), encoding="utf-8")
        print(f"Graphviz DOT written: {args.dot}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    rows: list[tuple[str, ShotReport]] = []
    for path in args.files:
        rows.extend(load_jsonl_reports(path))
    if not rows:
        print("No reports found.", file=sys.stderr)
        return 1

    if args.latex:
        print(format_latex_table(rows))
    elif args.csv:
        print(format_csv(rows))
    else:
        print(format_summary_table(rows))

    base_name = args.baseline or rows[0][0]
    base_match = [r for lbl, r in rows if lbl == base_name]
    if not base_match:
        print(f"Baseline {base_name!r} not found in {[lbl for lbl, _ in rows]}", file=sys.stderr)
        return 1
    base_rep = base_match[0]

    if not args.latex and not args.csv:
        print("\nBaseline Comparisons:")
        for lbl, rep in rows:
            if lbl == base_name:
                continue
            comp = compare_to_baseline(rep, base_rep, candidate_name=lbl, baseline_name=base_name)
            print(f"  {comp.summary}")
    return 0


def _cmd_iso_ler(args: argparse.Namespace) -> int:
    suite = get_suite(args.suite)
    workload = suite.build_workload(distance=args.distance, rounds=args.rounds, p=args.p)
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    res = find_iso_ler_operating_point(
        baseline_factory=lambda: System.single_tier(
            qpu=suite.build_qpu(seed=args.seed),
            deadline_us=suite.deadline_us,
            commit_rounds=args.commit_rounds,
            buffer_rounds=args.buffer_rounds,
        ),
        candidate_factory=lambda tau: System.two_tier(
            l1_threshold=tau,
            qpu=suite.build_qpu(seed=args.seed),
            deadline_us=suite.deadline_us,
            commit_rounds=args.commit_rounds,
            buffer_rounds=args.buffer_rounds,
        ),
        workload=workload,
        thresholds=thresholds,
        shots=args.shots,
        seed=args.seed,
        max_ler_ratio=args.max_ler_ratio,
        candidate_name="two_tier",
        baseline_name="single_tier",
    )
    rows = [("single_tier", res.baseline_report)] + [
        (f"two_tier(tau={t:g})", r) for t, r in res.sweep_points
    ]
    print(format_summary_table(rows))
    status = "MATCHED" if res.matched else "NO_EXACT_MATCH (closest LER)"
    print(f"\nIso-LER Operating Point [{status}]: tau={res.threshold:g}")
    print(f"  {res.comparison.summary}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for lbl, rep in rows:
                fh.write(json.dumps({"name": lbl, "report": rep.to_dict()}) + "\n")
    return 0


def _cmd_trace_export(args: argparse.Namespace) -> int:
    suite = get_suite(args.suite)
    workload = suite.build_workload(distance=args.distance, rounds=args.rounds, p=args.p)
    out = export_trace_bundle(
        workload,
        args.out,
        shots=args.shots,
        seed=args.seed,
        fmt=args.format,
    )
    print(f"Exported trace bundle ({args.shots} shots, format={args.format}) to: {out}")
    return 0


def _cmd_trace_replay(args: argparse.Namespace) -> int:
    bundle = load_trace_bundle(args.trace)
    hw_dec = HardwareTraceDecoder.from_file(args.latencies, name=args.name)
    shots = args.shots if args.shots is not None else int(bundle.manifest["shots"])

    sys_obj = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="HW", decoder=hw_dec)]),
        window_manager=SlidingWindow(
            commit_rounds=args.commit_rounds,
            buffer_rounds=args.buffer_rounds,
        ),
        deadline_us=args.deadline_us,
    )
    rep = sys_obj.run(bundle.workload, shots=shots, precomputed_samples=bundle.samples)
    print(format_summary_table([(args.name, rep)]))
    print(f"\nTrace replay coverage: hits={hw_dec.hits}, misses={hw_dec.misses}")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"name": args.name, "report": rep.to_dict()}) + "\n", encoding="utf-8"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from decsim.viz import plot_latency_breakdown, plot_pareto, plot_tail_ccdf

    rows: list[tuple[str, ShotReport]] = []
    for path in args.files:
        rows.extend(load_jsonl_reports(path))
    if not rows:
        print("No reports found to plot.", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = args.format.lstrip(".")

    fig1, _ = plot_tail_ccdf(rows, deadline_us=args.deadline_us)
    p1 = out_dir / f"tail_ccdf.{ext}"
    fig1.savefig(p1, dpi=200)

    fig2, _ = plot_latency_breakdown(rows)
    p2 = out_dir / f"latency_breakdown.{ext}"
    fig2.savefig(p2, dpi=200)

    fig3, _ = plot_pareto(rows)
    p3 = out_dir / f"pareto_frontier.{ext}"
    fig3.savefig(p3, dpi=200)

    import matplotlib.pyplot as plt

    plt.close("all")
    print(f"Wrote publication figures: {p1}, {p2}, {p3}")
    return 0


def _cmd_topology(args: argparse.Namespace) -> int:
    if args.config:
        _, sys_obj = load_system_config(args.config)
    else:
        sys_obj = build_preset(args.preset)

    rep: ShotReport | None = None
    if args.report:
        loaded = load_jsonl_reports(args.report)
        if loaded:
            rep = loaded[-1][1]

    text = to_mermaid(sys_obj, rep) if args.format == "mermaid" else to_dot(sys_obj, rep)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.format} topology to: {out_p}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `decsim` argument parser."""
    parser = argparse.ArgumentParser(
        prog="decsim",
        description="Discrete-event simulator & benchmark CLI for real-time hierarchical QEC.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-suites", help="List locked canonical benchmark suites.")
    p_list.set_defaults(func=_cmd_list_suites)

    p_bench = sub.add_parser("bench", help="Run a canonical benchmark suite.")
    p_bench.add_argument("--suite", default="sc-si1000", help="Canonical suite ID.")
    p_bench.add_argument(
        "--preset",
        action="append",
        choices=BUILTIN_PRESETS,
        help="Built-in architecture preset (repeatable).",
    )
    p_bench.add_argument(
        "--config",
        action="append",
        help="Declarative .toml/.json/.yaml architecture config (repeatable).",
    )
    p_bench.add_argument("--shots", type=int, default=200)
    p_bench.add_argument("--batch-shots", type=int, default=None)
    p_bench.add_argument("--max-errors", type=int, default=None)
    p_bench.add_argument("--distance", type=int, default=None)
    p_bench.add_argument("--rounds", type=int, default=None)
    p_bench.add_argument("--p", type=float, default=None)
    p_bench.add_argument("--commit-rounds", type=int, default=3)
    p_bench.add_argument("--buffer-rounds", type=int, default=3)
    p_bench.add_argument("--deadline-us", type=float, default=None)
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--out", default=None, help="JSONL checkpoint output filepath.")
    p_bench.add_argument("--resume", action="store_true", help="Resume from existing --out JSONL.")
    p_bench.add_argument("--perfetto", default=None, help="Export Perfetto JSON trace.")
    p_bench.add_argument("--dot", default=None, help="Export Graphviz .dot topology.")
    p_bench.set_defaults(func=_cmd_bench)

    p_cmp = sub.add_parser("compare", help="Compare saved JSONL benchmark reports.")
    p_cmp.add_argument("files", nargs="+", help="One or more JSONL report files.")
    p_cmp.add_argument("--baseline", default=None, help="Config name to use as baseline.")
    p_cmp.add_argument("--latex", action="store_true", help="Emit booktabs LaTeX table.")
    p_cmp.add_argument("--csv", action="store_true", help="Emit RFC-4180 CSV.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_iso = sub.add_parser("iso-ler", help="Calibrate escalation threshold at matched LER.")
    p_iso.add_argument("--suite", default="sc-si1000")
    p_iso.add_argument("--shots", type=int, default=200)
    p_iso.add_argument("--distance", type=int, default=None)
    p_iso.add_argument("--rounds", type=int, default=None)
    p_iso.add_argument("--p", type=float, default=None)
    p_iso.add_argument("--commit-rounds", type=int, default=3)
    p_iso.add_argument("--buffer-rounds", type=int, default=3)
    p_iso.add_argument("--thresholds", default="0.5,1.0,1.5,2.0,3.0,4.0")
    p_iso.add_argument("--max-ler-ratio", type=float, default=1.15)
    p_iso.add_argument("--seed", type=int, default=0)
    p_iso.add_argument("--out", default=None, help="Optional JSONL output for sweep points.")
    p_iso.set_defaults(func=_cmd_iso_ler)

    p_trace = sub.add_parser("trace", help="Export standard .b8 traces or replay hardware traces.")
    t_sub = p_trace.add_subparsers(dest="trace_cmd", required=True)
    p_texp = t_sub.add_parser("export", help="Export .stim/.dem/.b8 trace bundle.")
    p_texp.add_argument("--suite", default="sc-si1000")
    p_texp.add_argument("--shots", type=int, default=500)
    p_texp.add_argument("--distance", type=int, default=None)
    p_texp.add_argument("--rounds", type=int, default=None)
    p_texp.add_argument("--p", type=float, default=None)
    p_texp.add_argument("--format", choices=("b8", "01"), default="b8")
    p_texp.add_argument("--seed", type=int, default=0)
    p_texp.add_argument("--out", required=True, help="Output directory for trace bundle.")
    p_texp.set_defaults(func=_cmd_trace_export)

    p_trep = t_sub.add_parser("replay", help="Replay hardware latencies CSV/JSONL in closed loop.")
    p_trep.add_argument("--trace", required=True, help="Exported trace bundle directory.")
    p_trep.add_argument("--latencies", required=True, help="CSV or JSONL hardware decode results.")
    p_trep.add_argument("--name", default="hw_decoder")
    p_trep.add_argument("--shots", type=int, default=None)
    p_trep.add_argument("--commit-rounds", type=int, default=3)
    p_trep.add_argument("--buffer-rounds", type=int, default=3)
    p_trep.add_argument("--deadline-us", type=float, default=None)
    p_trep.add_argument("--out", default=None, help="Optional JSONL report output.")
    p_trep.set_defaults(func=_cmd_trace_replay)

    p_plot = sub.add_parser("plot", help="Generate publication PDF/PNG/SVG figures from JSONL.")
    p_plot.add_argument("files", nargs="+", help="One or more JSONL report files.")
    p_plot.add_argument("--out", required=True, help="Output directory for figures.")
    p_plot.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    p_plot.add_argument("--deadline-us", type=float, default=None)
    p_plot.set_defaults(func=_cmd_plot)

    p_topo = sub.add_parser("topology", help="Export Graphviz DOT or Mermaid topology diagram.")
    p_topo.add_argument("--preset", choices=BUILTIN_PRESETS, default="two_tier")
    p_topo.add_argument("--config", default=None)
    p_topo.add_argument("--report", default=None, help="Optional JSONL report to annotate stats.")
    p_topo.add_argument("--format", choices=("dot", "mermaid"), default="dot")
    p_topo.add_argument("--out", default=None)
    p_topo.set_defaults(func=_cmd_topology)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `decsim` command-line tool."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
