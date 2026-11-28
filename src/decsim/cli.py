"""CLI for `decsim` (`bench`, `compare`, `iso-ler`, `trace`, `plot`, `topology`, `validate`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.core.interfaces import WindowManagerProtocol
    from decsim.execution.system import System
    from decsim.observe import PerfettoTraceObserver, ShotReport

_PRESET_CHOICES = (
    "single_tier",
    "correlated_1tier",
    "helios_1tier",
    "riverlane_cc_fpga",
    "riverlane_cc_asic",
    "two_tier",
    "three_tier",
    "multi_patch",
)


def _cmd_list_suites(_args: argparse.Namespace) -> int:
    from decsim.benchmarks import list_suites

    print("| Suite ID | Version | Distance | Rounds | p | Noise | Patches | Description |")
    print("|---|---|---:|---:|---:|---|---:|---|")
    for s in list_suites():
        print(
            f"| {s.suite_id} | {s.version} | {s.distance} | {s.rounds} | {s.p:g} | "
            f"{s.noise_model} | {s.num_patches} | {s.description} |"
        )
    return 0


@dataclasses.dataclass(frozen=True)
class _ConfigSystemFactory:
    """Top-level picklable factory loading a declarative config for CLI sweeps."""

    config_path: str
    suite_id: str
    seed: int
    deadline_us: float | None
    observer: PerfettoTraceObserver | None = None

    def __call__(self) -> System:
        from decsim.benchmarks import get_suite, load_system_config

        suite = get_suite(self.suite_id)
        _, sys_obj = load_system_config(
            self.config_path,
            qpu=suite.build_qpu(seed=self.seed),
            deadline_us=self.deadline_us,
        )
        if self.observer is not None:
            sys_obj.observers.append(self.observer)
        return sys_obj


@dataclasses.dataclass(frozen=True)
class _PresetSystemFactory:
    """Top-level picklable factory building a named preset for CLI sweeps."""

    preset_name: str
    suite_id: str
    seed: int
    deadline_us: float | None
    commit_rounds: int
    buffer_rounds: int
    observer: PerfettoTraceObserver | None = None

    def __call__(self) -> System:
        from decsim.benchmarks import build_preset, get_suite

        suite = get_suite(self.suite_id)
        sys_obj = build_preset(
            self.preset_name,
            qpu=suite.build_qpu(seed=self.seed),
            deadline_us=self.deadline_us,
            commit_rounds=self.commit_rounds,
            buffer_rounds=self.buffer_rounds,
        )
        if self.observer is not None:
            sys_obj.observers.append(self.observer)
        return sys_obj


def _cmd_bench(args: argparse.Namespace) -> int:
    from decsim.benchmarks import (
        collect_streaming,
        get_suite,
        load_system_config,
    )
    from decsim.execution.system import Task
    from decsim.observe import (
        PerfettoTraceObserver,
        audit_evidence,
        format_summary_table,
        to_dot,
    )

    suite = get_suite(args.suite)
    workload = suite.build_workload(distance=args.distance, rounds=args.rounds, p=args.p)
    deadline_us = args.deadline_us if args.deadline_us is not None else suite.deadline_us
    perfetto_obs = PerfettoTraceObserver() if args.perfetto else None

    tasks: list[Task] = []
    if args.config:
        for cfg_path in args.config:
            name, _ = load_system_config(cfg_path)
            tasks.append(
                Task(
                    name=name,
                    system_factory=_ConfigSystemFactory(
                        config_path=cfg_path,
                        suite_id=args.suite,
                        seed=args.seed,
                        deadline_us=deadline_us,
                        observer=perfetto_obs,
                    ),
                    workload=workload,
                    shots=args.shots,
                    seed=args.seed,
                )
            )
    else:
        presets = args.preset or ["single_tier", "two_tier"]
        for preset_name in presets:
            tasks.append(
                Task(
                    name=preset_name,
                    system_factory=_PresetSystemFactory(
                        preset_name=preset_name,
                        suite_id=args.suite,
                        seed=args.seed,
                        deadline_us=deadline_us,
                        commit_rounds=args.commit_rounds,
                        buffer_rounds=args.buffer_rounds,
                        observer=perfetto_obs,
                    ),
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
        num_workers=args.workers,
        backend=args.backend,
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
    from decsim.benchmarks import load_jsonl_reports
    from decsim.observe import (
        compare_to_baseline,
        format_csv,
        format_latex_table,
        format_summary_table,
    )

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
    from decsim.benchmarks import find_iso_ler_operating_point, get_suite
    from decsim.execution.system import System
    from decsim.observe import format_summary_table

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
    from decsim.benchmarks import get_suite
    from decsim.workloads import export_trace_bundle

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
    from decsim.execution.system import System
    from decsim.hierarchy import DecodeHierarchy, ParallelWindow, SlidingWindow, Tier
    from decsim.observe import format_summary_table
    from decsim.workloads import HardwareTraceDecoder, load_trace_bundle

    bundle = load_trace_bundle(args.trace)
    hw_dec = HardwareTraceDecoder.from_file(
        args.latencies, name=args.name, strict=not args.no_strict
    )
    shots = args.shots if args.shots is not None else int(bundle.manifest["shots"])
    total_r = bundle.workload.primary_patch.total_rounds
    wm: WindowManagerProtocol
    if args.window_mode == "whole":
        wm = SlidingWindow(commit_rounds=total_r, buffer_rounds=0)
    elif args.window_mode == "parallel":
        wm = ParallelWindow(
            a_rounds=args.commit_rounds,
            b_rounds=args.commit_rounds,
            buffer_rounds=args.buffer_rounds,
        )
    else:
        wm = SlidingWindow(
            commit_rounds=args.commit_rounds,
            buffer_rounds=args.buffer_rounds,
        )

    sys_obj = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="HW", decoder=hw_dec)]),
        window_manager=wm,
        deadline_us=args.deadline_us,
    )
    rep = sys_obj.run(bundle.workload, shots=shots, precomputed_samples=bundle.samples)
    print(format_summary_table([(args.name, rep)]))
    print(
        f"\nTrace replay coverage: hits={hw_dec.hits}, misses={hw_dec.misses}, "
        f"unused={hw_dec.unused_row_count}"
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"name": args.name, "report": rep.to_dict()}) + "\n", encoding="utf-8"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from decsim.benchmarks import load_jsonl_reports
    from decsim.observe.plots import plot_latency_breakdown, plot_pareto, plot_tail_ccdf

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
    from decsim.benchmarks import build_preset, load_jsonl_reports, load_system_config
    from decsim.observe import to_dot, to_mermaid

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


def _brute_force_cluster_gap(ev: object) -> float:
    """Zero-shared-code Dijkstra over the quotient graph (Meister 2405.07433 Def. 9)."""
    import heapq
    import math

    n_det = int(ev.detector_count)  # type: ignore[attr-defined]
    b_node = n_det
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_det + 1)]
    odd_sources: set[int] = set()
    for e in range(int(ev.edge_count)):  # type: ignore[attr-defined]
        u = int(ev.endpoint_a[e])  # type: ignore[attr-defined]
        v = int(ev.endpoint_b[e])  # type: ignore[attr-defined]
        if v < 0:
            v = b_node
        if int(ev.interval_is_closed[e]):  # type: ignore[attr-defined]
            rem = 0
        else:
            rem = max(
                0,
                int(ev.interval_upper_tick[e]) - int(ev.interval_lower_tick[e]),  # type: ignore[attr-defined]
            )
        par = int(ev.logical_parity[e]) & 1  # type: ignore[attr-defined]
        adj[u].append((v, rem, par))
        adj[v].append((u, rem, par))
        if par == 1:
            odd_sources.add(u)
            odd_sources.add(v)

    best = 10**18
    for src in odd_sources:
        dist: dict[tuple[int, int], int] = {(src, 0): 0}
        pq: list[tuple[int, int, int]] = [(0, src, 0)]
        while pq:
            d_cur, u, p_cur = heapq.heappop(pq)
            if d_cur >= best:
                break
            if d_cur > dist.get((u, p_cur), 10**18):
                continue
            if u == src and p_cur == 1:
                best = min(best, d_cur)
                break
            for v, w, ep in adj[u]:
                np_ = p_cur ^ ep
                nd = d_cur + w
                if nd < best and nd < dist.get((v, np_), 10**18):
                    dist[(v, np_)] = nd
                    heapq.heappush(pq, (nd, v, np_))
    if best >= 10**18:
        return math.inf
    return best * 0.5 * float(ev.weight_step)  # type: ignore[attr-defined]


def _cmd_validate(_args: argparse.Namespace) -> int:
    """Run a fast (~5-10s) live self-validation suite and print a PASS/FAIL table."""
    import math
    import time

    import numpy as np

    from decsim.benchmarks import PeriodicDriver, QueueBench
    from decsim.core.engine import us_to_ticks
    from decsim.core.interfaces import DecodeJob, EvidenceTag
    from decsim.decoders import (
        DetectionEventTime,
        FixedLatency,
        HeliosFpgaCycleModel,
        PairCompareCount,
        PyMatchingDecoder,
        UnionFindDecoder,
    )
    from decsim.decoders.union_find import cluster_gap_c, decode_union_find
    from decsim.execution.system import System
    from decsim.observe import audit_evidence
    from decsim.workloads import (
        FaultCatalog,
        SinterDecoderAdapter,
        multi_patch_memory,
        surface_code_memory,
    )

    t_start = time.perf_counter()
    results: list[tuple[str, bool, str]] = []

    # 1. Stim DEM edge-by-edge parity (d=3, d=5)
    try:
        max_w_diff = 0.0
        total_edges = 0
        for d in (3, 5):
            circ = surface_code_memory(distance=d, rounds=d, physical_error_rate=5e-3)
            dem = circ.detector_error_model(decompose_errors=True)
            cat = FaultCatalog(circ)
            wm = cat.full_window()
            dem_edges: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
            for instr in dem.flattened():
                if instr.type != "error":
                    continue
                p_err = float(instr.args_copy()[0])
                for comp in [list(instr.targets_copy())]:
                    segs: list[list[Any]] = [[]]
                    for tok in comp:
                        if tok.is_separator():
                            segs.append([])
                        else:
                            segs[-1].append(tok)
                    for seg in segs:
                        ds = tuple(sorted(t.val for t in seg if t.is_relative_detector_id()))
                        ls = tuple(sorted(t.val for t in seg if t.is_logical_observable_id()))
                        if not ds:
                            continue
                        k = (ds, ls)
                        old = dem_edges.get(k, 0.0)
                        dem_edges[k] = old * (1.0 - p_err) + (1.0 - old) * p_err
            h_csc = wm.check_matrix.tocsc()
            v3_edges: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
            for col in range(wm.fault_count):
                rows = tuple(
                    sorted(int(r) for r in h_csc.indices[h_csc.indptr[col] : h_csc.indptr[col + 1]])
                )
                obs = tuple(
                    i for i in range(wm.observable_count) if int(wm.observable_matrix[i, col]) & 1
                )
                v3_edges[(rows, obs)] = float(wm.weights[col])
            assert set(v3_edges.keys()) == set(dem_edges.keys())
            for k, p_val in dem_edges.items():
                p_c = min(max(p_val, 1e-12), 1.0 - 1e-12)
                w_ref = math.log((1.0 - p_c) / p_c)
                max_w_diff = max(max_w_diff, abs(v3_edges[k] - w_ref))
            total_edges += len(dem_edges)
        ok = max_w_diff < 1e-9
        results.append(
            (
                "Stim DEM edge parity (d=3,5)",
                ok,
                f"{total_edges} edges, max_w_diff={max_w_diff:.2e}",
            )
        )
    except Exception as exc:
        results.append(("Stim DEM edge parity (d=3,5)", False, f"ERROR: {exc}"))

    # 2. Sinter PyMatching parity
    try:
        pm_dec = PyMatchingDecoder()
        diffs = 0
        checked = 0
        try:
            import sinter

            ref_dec = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
            ref_label = "sinter:pymatching"
        except ImportError:
            ref_dec = None
            ref_label = "raw pymatching"
        import pymatching

        for d in (3, 5):
            circ = surface_code_memory(distance=d, rounds=d, physical_error_rate=5e-3)
            cat = FaultCatalog(circ)
            wm = cat.full_window()
            dets, _ = circ.compile_detector_sampler(seed=10 + d).sample(
                shots=40, separate_observables=True
            )
            raw_m = pymatching.Matching.from_detector_error_model(
                circ.detector_error_model(decompose_errors=True)
            )
            for i in range(40):
                syn = dets[i].astype(np.uint8)
                job = DecodeJob("P0", i, syn, d, wm)
                r1 = pm_dec.decode(job)
                if ref_dec is not None:
                    r2 = ref_dec.decode(job)
                    if r1.logical_flips != r2.logical_flips:
                        diffs += 1
                else:
                    pred = tuple(int(x) & 1 for x in raw_m.decode(syn))
                    if r1.logical_flips != pred:
                        diffs += 1
                checked += 1
        results.append(
            (f"PyMatching vs {ref_label}", diffs == 0, f"{diffs}/{checked} flip diffs (d=3,5)")
        )
    except Exception as exc:
        results.append(("PyMatching vs Sinter", False, f"ERROR: {exc}"))

    # 3. Exhaustive d=3 weight-1 Union-Find
    try:
        circ3 = surface_code_memory(distance=3, rounds=3, physical_error_rate=5e-3)
        wm3 = FaultCatalog(circ3).full_window()
        uf = UnionFindDecoder()
        h_csc = wm3.check_matrix.tocsc()
        res_fail = 0
        log_fail = 0
        for col in range(wm3.fault_count):
            syn = np.zeros(wm3.detector_count, dtype=np.uint8)
            for r in h_csc.indices[h_csc.indptr[col] : h_csc.indptr[col + 1]]:
                syn[int(r)] ^= 1
            truth = tuple(
                int(wm3.observable_matrix[o, col]) & 1 for o in range(wm3.observable_count)
            )
            out = uf.decode(DecodeJob("P0", col, syn, 3, wm3))
            assert out.physical_edges is not None
            rem = (syn ^ ((wm3.check_matrix @ out.physical_edges) % 2)) & 1
            if rem.any():
                res_fail += 1
            if out.logical_flips != truth:
                log_fail += 1
        ok = res_fail == 0 and log_fail == 0
        results.append(
            (
                "Exhaustive d=3 weight-1 UF",
                ok,
                f"0/{wm3.fault_count} residual={res_fail}, logical_err={log_fail}",
            )
        )
    except Exception as exc:
        results.append(("Exhaustive d=3 weight-1 UF", False, f"ERROR: {exc}"))

    # 4. Brute-force Meister ClusterGap (Def. 9) at d=3
    try:
        circ3 = surface_code_memory(distance=3, rounds=3, physical_error_rate=8e-3)
        wm3 = FaultCatalog(circ3).full_window()
        dets3, _ = circ3.compile_detector_sampler(seed=42).sample(
            shots=30, separate_observables=True
        )
        max_diff = 0.0
        mism = 0
        for i in range(30):
            _, ev = decode_union_find(wm3, dets3[i].astype(np.uint8), weight_step=1.0)
            c_val = cluster_gap_c(ev, closes_buffer_boundary=False)
            bf_val = _brute_force_cluster_gap(ev)
            if math.isinf(c_val) and math.isinf(bf_val):
                continue
            diff = abs(c_val - bf_val)
            max_diff = max(max_diff, diff)
            if diff > 1e-12:
                mism += 1
        results.append(
            (
                "Brute-force Meister ClusterGap",
                mism == 0,
                f"{mism}/30 mismatches, max_abs_diff={max_diff:.2e}",
            )
        )
    except Exception as exc:
        results.append(("Brute-force Meister ClusterGap", False, f"ERROR: {exc}"))

    # 5. D/D/1 queueing exact identity + Eq. 1 latency breakdown
    try:
        r_over = QueueBench(
            num_servers=1,
            driver=PeriodicDriver(count=20, period_us=2.0),
            service_us=3.0,
        ).run()
        r_under = QueueBench(
            num_servers=1,
            driver=PeriodicDriver(count=20, period_us=2.0),
            service_us=1.5,
        ).run()
        wl_eq = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=3e-3)
        rep_eq = System.single_tier(
            decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)
        ).run(wl_eq, shots=5, seed=0)
        eq1_diff = abs(rep_eq.latency_mean_us - rep_eq.breakdown.total_us)
        ok = (
            abs(r_over.mean_wait_us - 9.5) < 1e-9
            and abs(r_under.mean_wait_us) < 1e-9
            and eq1_diff < 1e-12
        )
        results.append(
            (
                "D/D/1 queueing & Eq. 1 sum",
                ok,
                f"wait={r_over.mean_wait_us:.3f}/9.500 us, under={r_under.mean_wait_us:.3f}, "
                f"eq1_diff={eq1_diff:.1e}",
            )
        )
    except Exception as exc:
        results.append(("D/D/1 queueing & Eq. 1 sum", False, f"ERROR: {exc}"))

    # 6. Helios, Riverlane & DetectionEventTime calibration bounds
    try:
        circ5 = surface_code_memory(distance=5, rounds=5, physical_error_rate=5e-3)
        wm5 = FaultCatalog(circ5).full_window()
        dets5, _ = circ5.compile_detector_sampler(seed=7).sample(
            shots=10, separate_observables=True
        )
        uf = UnionFindDecoder()
        helios = HeliosFpgaCycleModel()
        riverlane = PairCompareCount.riverlane_2ghz_asic()
        det_time = DetectionEventTime.epyc_9654_correlated(5)
        h_cyc: list[int] = []
        r_cyc: list[int] = []
        tick_diffs = 0
        for i in range(10):
            job = DecodeJob("P0", i, dets5[i].astype(np.uint8), 5, wm5)
            res = uf.decode(job)
            h_sc = helios.estimate(job, res)
            r_sc = riverlane.estimate(job, res)
            d_sc = det_time.estimate(job, res)
            h_cyc.append(h_sc.total_cycles)
            r_cyc.append(r_sc.total_cycles)
            expected_ticks = us_to_ticks(det_time.latency_us(job.defect_weight))
            if d_sc.total_ticks() != expected_ticks:
                tick_diffs += 1
        ok = min(h_cyc) > 0 and min(r_cyc) > 0 and tick_diffs == 0
        results.append(
            (
                "Helios / Riverlane / EPYC bounds",
                ok,
                f"helios={min(h_cyc)}..{max(h_cyc)}c, riverlane={min(r_cyc)}..{max(r_cyc)}c, "
                f"det_tick_diffs={tick_diffs}",
            )
        )
    except Exception as exc:
        results.append(("Helios / Riverlane / EPYC bounds", False, f"ERROR: {exc}"))

    # 7. EvidenceTag provenance audit
    try:
        wl_ev = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)
        sys_2t = System.two_tier(commit_rounds=3, buffer_rounds=3)
        rep_2t = sys_2t.run(wl_ev, shots=5, seed=0)
        aud = audit_evidence(rep_2t)
        ok = aud.weakest_tag is EvidenceTag.ANALYTICAL and len(aud.warnings) >= 1
        results.append(
            (
                "EvidenceTag provenance audit",
                ok,
                f"weakest={aud.weakest_component} ({aud.weakest_tag.value}), "
                f"warnings={len(aud.warnings)}",
            )
        )
    except Exception as exc:
        results.append(("EvidenceTag provenance audit", False, f"ERROR: {exc}"))

    elapsed = time.perf_counter() - t_start
    print("| Check | Status | Details |")
    print("|---|---|---|")
    all_ok = True
    for name, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        if not passed:
            all_ok = False
        print(f"| {name} | **{tag}** | {detail} |")
    n_pass = sum(1 for _, p, _ in results if p)
    print(f"\nValidation summary: {n_pass}/{len(results)} passed in {elapsed:.2f}s.")
    return 0 if all_ok else 1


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
        choices=_PRESET_CHOICES,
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
    p_bench.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker count for batch execution (default: 1).",
    )
    p_bench.add_argument(
        "--backend",
        choices=("thread", "process"),
        default="thread",
        help="Worker pool backend when --workers > 1 (default: thread).",
    )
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
    p_trep.add_argument(
        "--window-mode",
        choices=("sliding", "parallel", "whole"),
        default="sliding",
        help="Windowing mode (`whole` or `parallel` if trace omits physical_edges).",
    )
    p_trep.add_argument("--commit-rounds", type=int, default=3)
    p_trep.add_argument("--buffer-rounds", type=int, default=3)
    p_trep.add_argument("--deadline-us", type=float, default=None)
    p_trep.add_argument(
        "--no-strict",
        action="store_true",
        help="Allow missing trace entries to fall back to zero flips instead of raising KeyError.",
    )
    p_trep.add_argument("--out", default=None, help="Optional JSONL report output.")
    p_trep.set_defaults(func=_cmd_trace_replay)

    p_plot = sub.add_parser("plot", help="Generate publication PDF/PNG/SVG figures from JSONL.")
    p_plot.add_argument("files", nargs="+", help="One or more JSONL report files.")
    p_plot.add_argument("--out", required=True, help="Output directory for figures.")
    p_plot.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    p_plot.add_argument("--deadline-us", type=float, default=None)
    p_plot.set_defaults(func=_cmd_plot)

    p_topo = sub.add_parser("topology", help="Export Graphviz DOT or Mermaid topology diagram.")
    p_topo.add_argument("--preset", choices=_PRESET_CHOICES, default="two_tier")
    p_topo.add_argument("--config", default=None)
    p_topo.add_argument("--report", default=None, help="Optional JSONL report to annotate stats.")
    p_topo.add_argument("--format", choices=("dot", "mermaid"), default="dot")
    p_topo.add_argument("--out", default=None)
    p_topo.set_defaults(func=_cmd_topology)

    p_val = sub.add_parser(
        "validate",
        help="Run fast (~1s) self-validation (Stim, Sinter, UF, ClusterGap, D/D/1, Evidence).",
    )
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `decsim` command-line tool."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError, RuntimeError, TimeoutError) as exc:
        print(f"decsim: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
