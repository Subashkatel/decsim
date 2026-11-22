"""Streaming/resumable JSONL collector and automated Iso-LER operating-point calibrator."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from decsim.observe.metrics import (
    ComparisonReport,
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    TierReport,
    audit_evidence,
    compare_to_baseline,
    wilson_ci,
)
from decsim.system import System, Task
from decsim.workloads import Workload


def merge_shot_reports(reports: Sequence[ShotReport]) -> ShotReport:
    """Merge multiple batch `ShotReport`s from the same task into one aggregate report."""
    if not reports:
        raise ValueError("merge_shot_reports requires at least one report")
    if len(reports) == 1:
        return reports[0]

    first = reports[0]
    total_shots = sum(r.num_shots for r in reports)
    total_errs = sum(r.logical_errors for r in reports)
    total_wins = sum(r.total_windows for r in reports)
    ler = total_errs / max(1, total_shots)
    ci_lo, ci_hi = wilson_ci(total_errs, total_shots)
    if ler >= 0.5:
        ler_pr = 0.5
    elif ler <= 0.0:
        ler_pr = 0.0
    else:
        ler_pr = 0.5 * (1.0 - (1.0 - 2.0 * ler) ** (1.0 / max(1, first.rounds)))

    w_sum = float(max(1, total_wins))

    def _wavg(getter: Callable[[ShotReport], float]) -> float:
        return sum(getter(r) * max(1, r.total_windows) for r in reports) / w_sum

    def _merge_bd(attr: str) -> LatencyBreakdown:
        return LatencyBreakdown(
            readout_us=_wavg(lambda r: getattr(r, attr).readout_us),
            link_us=_wavg(lambda r: getattr(r, attr).link_us),
            queue_us=_wavg(lambda r: getattr(r, attr).queue_us),
            decode_us=_wavg(lambda r: getattr(r, attr).decode_us),
            feedback_us=_wavg(lambda r: getattr(r, attr).feedback_us),
            stall_us=_wavg(lambda r: getattr(r, attr).stall_us),
        )

    # Merge per-tier counters
    merged_tiers: dict[str, TierReport] = {}
    for tname in first.tier_reports:
        t_list = [r.tier_reports[tname] for r in reports if tname in r.tier_reports]
        jobs = sum(t.jobs_executed for t in t_list)
        escs = sum(t.escalations_out for t in t_list)
        tos = sum(t.timeouts for t in t_list)
        drops = sum(t.buffer_drops for t in t_list)
        mean_svc = (
            sum(t.mean_service_us * t.jobs_executed for t in t_list) / max(1, jobs)
            if jobs > 0
            else 0.0
        )
        merged_tiers[tname] = TierReport(
            tier_name=tname,
            jobs_executed=jobs,
            escalations_out=escs,
            timeouts=tos,
            buffer_drops=drops,
            mean_service_us=mean_svc,
            p99_service_us=max(t.p99_service_us for t in t_list),
            utilization=sum(
                t.utilization * r.num_shots for t, r in zip(t_list, reports, strict=False)
            )
            / max(1, total_shots),
            thermal_stage=t_list[0].thermal_stage,
            total_mw=t_list[0].total_mw,
            evidence=t_list[0].evidence,
        )

    # Conservative tail-quantile merge across batches
    ccdf_keys = sorted(
        {k for r in reports for k in r.extra.get("ccdf", {})},
        key=lambda x: float(x),
    )
    merged_ccdf: dict[str, float] = {}
    for k in ccdf_keys:
        vals = [float(r.extra["ccdf"][k]) for r in reports if k in r.extra.get("ccdf", {})]
        if vals:
            merged_ccdf[k] = max(vals) if float(k) >= 99.0 else sum(vals) / len(vals)

    agg = ShotReport(
        workload_name=first.workload_name,
        noise_model=first.noise_model,
        p=first.p,
        distance=first.distance,
        rounds=first.rounds,
        num_patches=first.num_patches,
        num_shots=total_shots,
        integration_scope=first.integration_scope,
        logical_errors=total_errs,
        logical_error_rate=ler,
        ler_ci_low=ci_lo,
        ler_ci_high=ci_hi,
        ler_per_round=ler_pr,
        latency_mean_us=_wavg(lambda r: r.latency_mean_us),
        latency_p50_us=_wavg(lambda r: r.latency_p50_us),
        latency_p99_us=max(r.latency_p99_us for r in reports),
        latency_p999_us=max(r.latency_p999_us for r in reports),
        latency_max_us=max(r.latency_max_us for r in reports),
        breakdown=_merge_bd("breakdown"),
        p99_breakdown=_merge_bd("p99_breakdown"),
        deadline_miss_rate=_wavg(lambda r: r.deadline_miss_rate),
        buffer_drop_rate=_wavg(lambda r: r.buffer_drop_rate),
        buffer_peak_units=max(r.buffer_peak_units for r in reports),
        barrier_violations=sum(r.barrier_violations for r in reports),
        total_stall_us=sum(r.total_stall_us for r in reports),
        tier_reports=merged_tiers,
        thermal_summary=ThermalSummary(
            stage_mw=dict(first.thermal_summary.stage_mw),
            stage_budgets_mw=dict(first.thermal_summary.stage_budgets_mw),
        ),
        peak_qlops=first.peak_qlops,
        effective_qlops=sum(r.effective_qlops * r.num_shots for r in reports) / max(1, total_shots),
        effective_rounds_per_sec=sum(r.effective_rounds_per_sec * r.num_shots for r in reports)
        / max(1, total_shots),
        total_windows=total_wins,
        extra={"ccdf": merged_ccdf},
    )
    agg.extra["evidence_audit"] = audit_evidence(agg).to_dict()
    return agg


def load_jsonl_reports(path: str | Path) -> list[tuple[str, ShotReport]]:
    """Load and merge per-config `ShotReport` batches from a JSONL checkpoint file."""
    p = Path(path)
    by_name: dict[str, list[ShotReport]] = {}
    order: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        name = str(rec.get("name", "unnamed"))
        rep_dict = rec["report"] if "report" in rec else rec
        rep = ShotReport.from_dict(rep_dict)
        if name not in by_name:
            by_name[name] = []
            order.append(name)
        by_name[name].append(rep)
    return [(name, merge_shot_reports(by_name[name])) for name in order]


def collect_streaming(
    tasks: Sequence[Task],
    *,
    save_resume_filepath: str | Path | None = None,
    batch_shots: int = 200,
    max_errors: int | None = None,
    resume: bool = True,
) -> dict[str, ShotReport]:
    """Run tasks in checkpointed JSONL batches with resume & `max_errors` early stopping.

    Modelled after `sinter.collect(..., save_resume_filepath=...)`: every completed
    batch is immediately appended to `save_resume_filepath` so long Slurm runs
    survive preemption and resume seamlessly.
    """
    if batch_shots <= 0:
        raise ValueError(f"batch_shots must be >= 1, got {batch_shots!r}")

    existing: dict[str, list[ShotReport]] = {}
    out_path = Path(save_resume_filepath) if save_resume_filepath is not None else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and out_path.exists():
            for raw in out_path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                existing.setdefault(str(rec["name"]), []).append(
                    ShotReport.from_dict(rec["report"])
                )
        elif not resume and out_path.exists():
            out_path.unlink()

    results: dict[str, ShotReport] = {}
    for task in tasks:
        batches = list(existing.get(task.name, ()))
        done_shots = sum(r.num_shots for r in batches)
        done_errs = sum(r.logical_errors for r in batches)
        batch_idx = len(batches)

        while done_shots < task.shots:
            if max_errors is not None and done_errs >= max_errors:
                break
            n_run = min(batch_shots, task.shots - done_shots)
            sys_inst = task.system_factory()
            batch_seed = task.seed + batch_idx * 100_003
            rep = sys_inst.run(task.workload, shots=n_run, seed=batch_seed)
            batches.append(rep)
            done_shots += rep.num_shots
            done_errs += rep.logical_errors
            batch_idx += 1
            if out_path is not None:
                line = json.dumps({"name": task.name, "batch": batch_idx, "report": rep.to_dict()})
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")

        results[task.name] = merge_shot_reports(batches)
    return results


@dataclasses.dataclass(frozen=True)
class IsoLerResult:
    """Operating point returned by `find_iso_ler_operating_point`."""

    matched: bool
    threshold: float
    candidate_report: ShotReport
    baseline_report: ShotReport
    comparison: ComparisonReport
    sweep_points: tuple[tuple[float, ShotReport], ...]


def find_iso_ler_operating_point(
    *,
    baseline_factory: Callable[[], System],
    candidate_factory: Callable[[float], System],
    workload: Workload,
    thresholds: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    shots: int = 200,
    seed: int = 0,
    max_ler_ratio: float = 1.15,
    require_ci_overlap: bool = True,
    candidate_name: str = "cascade",
    baseline_name: str = "baseline",
) -> IsoLerResult:
    """Find the lowest-latency operating threshold matching baseline LER.

    Sweeps `thresholds` (from lowest escalation to highest escalation) on the
    exact same `workload` and `seed` (paired common random numbers) and selects
    the lowest-p99 operating point whose LER statistically matches `baseline`
    (`ci_overlaps` and `ler_ratio <= max_ler_ratio`).
    """
    if not thresholds:
        raise ValueError("thresholds must be non-empty")
    base_rep = baseline_factory().run(workload, shots=shots, seed=seed)

    sweep: list[tuple[float, ShotReport]] = []
    matched_pts: list[tuple[float, ShotReport, ComparisonReport]] = []
    for thr in sorted(thresholds):
        cand_rep = candidate_factory(float(thr)).run(workload, shots=shots, seed=seed)
        comp = compare_to_baseline(
            cand_rep,
            base_rep,
            candidate_name=f"{candidate_name}(tau={thr:g})",
            baseline_name=baseline_name,
        )
        sweep.append((float(thr), cand_rep))
        ok_ratio = (
            cand_rep.logical_error_rate <= base_rep.logical_error_rate
            or comp.ler_ratio <= max_ler_ratio
        )
        ok_ci = comp.ci_overlaps if require_ci_overlap else True
        if ok_ratio and ok_ci:
            matched_pts.append((float(thr), cand_rep, comp))

    if matched_pts:
        # Pick matched-accuracy operating point with lowest p99 latency
        best_thr, best_rep, best_comp = min(
            matched_pts, key=lambda item: (item[1].latency_p99_us, item[1].logical_error_rate)
        )
        return IsoLerResult(
            matched=True,
            threshold=best_thr,
            candidate_report=best_rep,
            baseline_report=base_rep,
            comparison=best_comp,
            sweep_points=tuple(sweep),
        )

    # Fallback: closest LER point, explicitly marked matched=False
    best_thr, best_rep = min(
        sweep, key=lambda item: (item[1].logical_error_rate, item[1].latency_p99_us)
    )
    best_comp = compare_to_baseline(
        best_rep,
        base_rep,
        candidate_name=f"{candidate_name}(tau={best_thr:g})",
        baseline_name=baseline_name,
    )
    return IsoLerResult(
        matched=False,
        threshold=best_thr,
        candidate_report=best_rep,
        baseline_report=base_rep,
        comparison=best_comp,
        sweep_points=tuple(sweep),
    )
