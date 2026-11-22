"""C1-C5 benchmark reporting (arXiv:2611.16271), baseline comparison, and Pareto tools."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from decsim.interfaces import EvidenceTag, IntegrationScope


def wilson_ci(successes: int, trials: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return (max(0.0, center - half), min(1.0, center + half))


@dataclasses.dataclass(frozen=True)
class LatencyBreakdown:
    """Equation-1 end-to-end latency decomposition in microseconds."""

    readout_us: float = 0.0
    link_us: float = 0.0
    queue_us: float = 0.0
    decode_us: float = 0.0
    feedback_us: float = 0.0
    stall_us: float = 0.0

    @property
    def total_us(self) -> float:
        """Exact sum of all latency components (Eq. 1)."""
        return (
            self.readout_us
            + self.link_us
            + self.queue_us
            + self.decode_us
            + self.feedback_us
            + self.stall_us
        )


@dataclasses.dataclass(frozen=True)
class TierReport:
    """C4 per-tier traffic, escalation, utilization, power, and provenance summary."""

    tier_name: str
    jobs_executed: int = 0
    escalations_out: int = 0
    timeouts: int = 0
    buffer_drops: int = 0
    mean_service_us: float = 0.0
    p99_service_us: float = 0.0
    utilization: float = 0.0
    thermal_stage: str = "300K"
    total_mw: float = 0.0
    evidence: EvidenceTag = EvidenceTag.SIMULATED_CYCLE_MODEL

    @property
    def escalation_rate(self) -> float:
        """Fraction of jobs handled by this tier that escalated downstream."""
        if self.jobs_executed == 0:
            return 0.0
        return self.escalations_out / self.jobs_executed


@dataclasses.dataclass(frozen=True)
class ThermalSummary:
    """Aggregate cryogenic/room-temp power budget check by cooling stage."""

    stage_mw: dict[str, float]
    stage_budgets_mw: dict[str, float]

    @property
    def within_budget(self) -> bool:
        """True iff every budgeted stage stays within its mW limit."""
        for stage, budget in self.stage_budgets_mw.items():
            if self.stage_mw.get(stage, 0.0) > budget:
                return False
        return True


@dataclasses.dataclass(frozen=True)
class ShotReport:
    """Complete C1-C5 simulation report (Tang et al. arXiv:2611.16271 Sec. V-F)."""

    # C1: Workload & integration boundary
    workload_name: str
    noise_model: str
    p: float
    distance: int
    rounds: int
    num_patches: int
    num_shots: int
    integration_scope: IntegrationScope = IntegrationScope.LOGICAL_FEED_FORWARD

    # C2: Logical accuracy with Wilson 95% CI
    logical_errors: int = 0
    logical_error_rate: float = 0.0
    ler_ci_low: float = 0.0
    ler_ci_high: float = 1.0
    ler_per_round: float = 0.0

    # C3: Latency distribution, Eq. 1 decomposition & conditional p99 attribution
    latency_mean_us: float = 0.0
    latency_p50_us: float = 0.0
    latency_p99_us: float = 0.0
    latency_p999_us: float = 0.0
    latency_max_us: float = 0.0
    breakdown: LatencyBreakdown = dataclasses.field(default_factory=LatencyBreakdown)
    p99_breakdown: LatencyBreakdown = dataclasses.field(default_factory=LatencyBreakdown)
    deadline_miss_rate: float = 0.0
    buffer_drop_rate: float = 0.0
    buffer_peak_units: int = 0
    barrier_violations: int = 0
    total_stall_us: float = 0.0

    # C4: Per-tier traffic, escalation, footprint & thermal summary
    tier_reports: dict[str, TierReport] = dataclasses.field(default_factory=dict)
    thermal_summary: ThermalSummary = dataclasses.field(
        default_factory=lambda: ThermalSummary(stage_mw={}, stage_budgets_mw={})
    )

    # C5: Throughput & Effective QLOPS
    peak_qlops: float = 0.0
    effective_qlops: float = 0.0
    effective_rounds_per_sec: float = 0.0
    total_windows: int = 0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ComparisonReport:
    """Structured delta comparing a candidate configuration against a baseline."""

    candidate_name: str
    baseline_name: str
    ler_ratio: float
    ler_delta: float
    mean_latency_speedup: float
    p99_latency_speedup: float
    power_ratio: float
    qlops_ratio: float
    summary: str


def compute_latency_summary(
    samples_us: Sequence[float],
    breakdowns: Sequence[LatencyBreakdown],
) -> tuple[float, float, float, float, float, LatencyBreakdown, LatencyBreakdown]:
    """Compute mean/p50/p99/p999/max plus overall and conditional-p99 Eq. 1 breakdowns."""
    if not samples_us:
        zero = LatencyBreakdown()
        return (0.0, 0.0, 0.0, 0.0, 0.0, zero, zero)
    arr = np.asarray(samples_us, dtype=np.float64)
    mean_v = float(np.mean(arr))
    p50_v = float(np.percentile(arr, 50))
    p99_v = float(np.percentile(arr, 99))
    p999_v = float(np.percentile(arr, 99.9))
    max_v = float(np.max(arr))

    def _avg_bd(items: Sequence[LatencyBreakdown]) -> LatencyBreakdown:
        if not items:
            return LatencyBreakdown()
        n = float(len(items))
        return LatencyBreakdown(
            readout_us=sum(b.readout_us for b in items) / n,
            link_us=sum(b.link_us for b in items) / n,
            queue_us=sum(b.queue_us for b in items) / n,
            decode_us=sum(b.decode_us for b in items) / n,
            feedback_us=sum(b.feedback_us for b in items) / n,
            stall_us=sum(b.stall_us for b in items) / n,
        )

    overall_bd = _avg_bd(breakdowns)
    tail_items = [bd for v, bd in zip(samples_us, breakdowns, strict=True) if v >= p99_v]
    p99_bd = _avg_bd(tail_items if tail_items else breakdowns[-1:])
    return (mean_v, p50_v, p99_v, p999_v, max_v, overall_bd, p99_bd)


def compare_to_baseline(
    candidate: ShotReport,
    baseline: ShotReport,
    *,
    candidate_name: str = "candidate",
    baseline_name: str = "baseline",
) -> ComparisonReport:
    """Compare candidate `ShotReport` against a 1-tier or reference baseline."""
    ler_ratio = (
        candidate.logical_error_rate / baseline.logical_error_rate
        if baseline.logical_error_rate > 0
        else (1.0 if candidate.logical_error_rate == 0 else float("inf"))
    )
    ler_delta = candidate.logical_error_rate - baseline.logical_error_rate
    mean_sp = (
        baseline.latency_mean_us / candidate.latency_mean_us
        if candidate.latency_mean_us > 0
        else 1.0
    )
    p99_sp = (
        baseline.latency_p99_us / candidate.latency_p99_us if candidate.latency_p99_us > 0 else 1.0
    )
    cand_mw = sum(candidate.thermal_summary.stage_mw.values())
    base_mw = sum(baseline.thermal_summary.stage_mw.values())
    pwr_ratio = cand_mw / base_mw if base_mw > 0 else 1.0
    qlops_ratio = (
        candidate.effective_qlops / baseline.effective_qlops
        if baseline.effective_qlops > 0
        else 1.0
    )
    summary = (
        f"{candidate_name} vs {baseline_name}: "
        f"LER {candidate.logical_error_rate:.4g} vs {baseline.logical_error_rate:.4g} "
        f"({ler_ratio:.2f}x), p99 {candidate.latency_p99_us:.2f}us vs "
        f"{baseline.latency_p99_us:.2f}us ({p99_sp:.2f}x speedup), "
        f"QLOPS {qlops_ratio:.2f}x"
    )
    return ComparisonReport(
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        ler_ratio=ler_ratio,
        ler_delta=ler_delta,
        mean_latency_speedup=mean_sp,
        p99_latency_speedup=p99_sp,
        power_ratio=pwr_ratio,
        qlops_ratio=qlops_ratio,
        summary=summary,
    )


def pareto_frontier(
    reports: Sequence[ShotReport],
    *,
    x_attr: str = "latency_p99_us",
    y_attr: str = "logical_error_rate",
) -> list[ShotReport]:
    """Return non-dominated reports minimizing `(x_attr, y_attr)`."""
    ordered = sorted(reports, key=lambda r: (getattr(r, x_attr), getattr(r, y_attr)))
    frontier: list[ShotReport] = []
    best_y = float("inf")
    for rep in ordered:
        y = float(getattr(rep, y_attr))
        if y < best_y:
            frontier.append(rep)
            best_y = y
    return frontier


def format_summary_table(
    rows: Sequence[tuple[str, ShotReport]],
) -> str:
    """Format a sequence of `(label, ShotReport)` rows as a Markdown table."""
    header = "| Config | Shots | LER (95% CI) | Mean (us) | p99 (us) | Drops | Eff. QLOPS | Tiers |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---|"
    lines = [header, sep]
    for label, rep in rows:
        tiers = ", ".join(
            f"{k}:{v.escalation_rate * 100:.1f}%esc" for k, v in rep.tier_reports.items()
        )
        lines.append(
            f"| {label} | {rep.num_shots} | "
            f"{rep.logical_error_rate:.4g} [{rep.ler_ci_low:.3g},{rep.ler_ci_high:.3g}] | "
            f"{rep.latency_mean_us:.2f} | {rep.latency_p99_us:.2f} | "
            f"{rep.buffer_drop_rate * 100:.2f}% | {rep.effective_qlops:.1f} | {tiers} |"
        )
    return "\n".join(lines)
