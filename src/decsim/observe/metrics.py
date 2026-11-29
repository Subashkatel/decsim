"""C1-C5 benchmark reporting (arXiv:2611.16271), baseline comparison, and Pareto tools."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from decsim.core.interfaces import EvidenceTag, IntegrationScope


def wilson_ci(successes: int, trials: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if trials <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > trials:
        raise ValueError(f"successes ({successes}) must lie in [0, {trials}]")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for paired discordant counts `(b, c)`.

    Tests the null hypothesis that two decoders have identical error probabilities
    on paired shots (`b` = method A fails & B succeeds, `c` = method A succeeds & B fails).
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be >= 0, got b={b!r}, c={c!r}")
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    if n <= 1000:
        tail_num = sum(math.comb(n, i) for i in range(k + 1))
        pval = 2.0 * float(tail_num) * math.ldexp(1.0, -n)
        return min(1.0, max(0.0, pval))
    log_half_n = -n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1)
    log_terms = [
        log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n for i in range(k + 1)
    ]
    m_log = max(log_terms)
    tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
    return min(1.0, max(0.0, 2.0 * tail))


def summarize_reaction_times(samples_us: Sequence[float]) -> dict[str, Any]:
    """Compute standardized reaction-time summary percentiles for `samples_us`."""
    arr = np.asarray(samples_us, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "count": 0,
            "mean_us": 0.0,
            "p50_us": 0.0,
            "p95_us": 0.0,
            "p99_us": 0.0,
            "p999_us": 0.0,
            "max_us": 0.0,
        }
    return {
        "count": int(finite.size),
        "mean_us": float(finite.mean()),
        "p50_us": float(np.percentile(finite, 50.0)),
        "p95_us": float(np.percentile(finite, 95.0)),
        "p99_us": float(np.percentile(finite, 99.0)),
        "p999_us": float(np.percentile(finite, 99.9)),
        "max_us": float(np.max(finite)),
    }


@dataclasses.dataclass(frozen=True, slots=True)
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
    non_converged: int = 0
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
    active_stage_mw: dict[str, float] = dataclasses.field(default_factory=dict)
    link_stage_mw: dict[str, float] = dataclasses.field(default_factory=dict)
    thermal_model: str = "static"

    @property
    def within_budget(self) -> bool:
        """True iff every budgeted stage stays within its mW limit under `thermal_model`."""
        powers = (
            self.active_stage_mw
            if (self.thermal_model == "activity" and self.active_stage_mw)
            else self.stage_mw
        )
        for stage, budget in self.stage_budgets_mw.items():
            if powers.get(stage, 0.0) > budget:
                return False
        return True

    @property
    def within_active_budget(self) -> bool:
        """True iff every budgeted stage stays within its mW limit under activity+link power."""
        powers = self.active_stage_mw if self.active_stage_mw else self.stage_mw
        for stage, budget in self.stage_budgets_mw.items():
            if powers.get(stage, 0.0) > budget:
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

    # C5: Throughput, backlog stability & Effective QLOPS
    peak_qlops: float = 0.0
    effective_qlops: float = 0.0
    effective_rounds_per_sec: float = 0.0
    total_windows: int = 0
    keeps_up: bool = True
    backlog_slope_us_per_window: float = 0.0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this `ShotReport` to a JSON-safe dictionary."""
        return {
            "workload_name": self.workload_name,
            "noise_model": self.noise_model,
            "p": self.p,
            "distance": self.distance,
            "rounds": self.rounds,
            "num_patches": self.num_patches,
            "num_shots": self.num_shots,
            "integration_scope": self.integration_scope.value,
            "logical_errors": self.logical_errors,
            "logical_error_rate": self.logical_error_rate,
            "ler_ci_low": self.ler_ci_low,
            "ler_ci_high": self.ler_ci_high,
            "ler_per_round": self.ler_per_round,
            "latency_mean_us": self.latency_mean_us,
            "latency_p50_us": self.latency_p50_us,
            "latency_p99_us": self.latency_p99_us,
            "latency_p999_us": self.latency_p999_us,
            "latency_max_us": self.latency_max_us,
            "breakdown": dataclasses.asdict(self.breakdown),
            "p99_breakdown": dataclasses.asdict(self.p99_breakdown),
            "deadline_miss_rate": self.deadline_miss_rate,
            "buffer_drop_rate": self.buffer_drop_rate,
            "buffer_peak_units": self.buffer_peak_units,
            "barrier_violations": self.barrier_violations,
            "total_stall_us": self.total_stall_us,
            "tier_reports": {
                k: {
                    **dataclasses.asdict(v),
                    "evidence": v.evidence.value,
                }
                for k, v in self.tier_reports.items()
            },
            "thermal_summary": {
                "stage_mw": dict(self.thermal_summary.stage_mw),
                "stage_budgets_mw": dict(self.thermal_summary.stage_budgets_mw),
                "active_stage_mw": dict(self.thermal_summary.active_stage_mw),
                "link_stage_mw": dict(self.thermal_summary.link_stage_mw),
                "thermal_model": self.thermal_summary.thermal_model,
            },
            "peak_qlops": self.peak_qlops,
            "effective_qlops": self.effective_qlops,
            "effective_rounds_per_sec": self.effective_rounds_per_sec,
            "total_windows": self.total_windows,
            "keeps_up": self.keeps_up,
            "backlog_slope_us_per_window": self.backlog_slope_us_per_window,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShotReport:
        """Reconstruct a `ShotReport` from a dictionary created by `to_dict()`."""
        bd = LatencyBreakdown(**data.get("breakdown", {}))
        p99_bd = LatencyBreakdown(**data.get("p99_breakdown", {}))
        tiers: dict[str, TierReport] = {}
        for k, raw in data.get("tier_reports", {}).items():
            raw_copy = dict(raw)
            ev_val = raw_copy.get("evidence", EvidenceTag.SIMULATED_CYCLE_MODEL.value)
            raw_copy["evidence"] = (
                ev_val if isinstance(ev_val, EvidenceTag) else EvidenceTag(ev_val)
            )
            tiers[k] = TierReport(**raw_copy)
        th_raw = data.get("thermal_summary", {})
        th = ThermalSummary(
            stage_mw=dict(th_raw.get("stage_mw", {})),
            stage_budgets_mw=dict(th_raw.get("stage_budgets_mw", {})),
            active_stage_mw=dict(th_raw.get("active_stage_mw", {})),
            link_stage_mw=dict(th_raw.get("link_stage_mw", {})),
            thermal_model=str(th_raw.get("thermal_model", "static")),
        )
        scope_raw = data.get("integration_scope", IntegrationScope.LOGICAL_FEED_FORWARD.value)
        scope = (
            scope_raw if isinstance(scope_raw, IntegrationScope) else IntegrationScope(scope_raw)
        )
        return cls(
            workload_name=str(data["workload_name"]),
            noise_model=str(data["noise_model"]),
            p=float(data["p"]),
            distance=int(data["distance"]),
            rounds=int(data["rounds"]),
            num_patches=int(data["num_patches"]),
            num_shots=int(data["num_shots"]),
            integration_scope=scope,
            logical_errors=int(data.get("logical_errors", 0)),
            logical_error_rate=float(data.get("logical_error_rate", 0.0)),
            ler_ci_low=float(data.get("ler_ci_low", 0.0)),
            ler_ci_high=float(data.get("ler_ci_high", 1.0)),
            ler_per_round=float(data.get("ler_per_round", 0.0)),
            latency_mean_us=float(data.get("latency_mean_us", 0.0)),
            latency_p50_us=float(data.get("latency_p50_us", 0.0)),
            latency_p99_us=float(data.get("latency_p99_us", 0.0)),
            latency_p999_us=float(data.get("latency_p999_us", 0.0)),
            latency_max_us=float(data.get("latency_max_us", 0.0)),
            breakdown=bd,
            p99_breakdown=p99_bd,
            deadline_miss_rate=float(data.get("deadline_miss_rate", 0.0)),
            buffer_drop_rate=float(data.get("buffer_drop_rate", 0.0)),
            buffer_peak_units=int(data.get("buffer_peak_units", 0)),
            barrier_violations=int(data.get("barrier_violations", 0)),
            total_stall_us=float(data.get("total_stall_us", 0.0)),
            tier_reports=tiers,
            thermal_summary=th,
            peak_qlops=float(data.get("peak_qlops", 0.0)),
            effective_qlops=float(data.get("effective_qlops", 0.0)),
            effective_rounds_per_sec=float(data.get("effective_rounds_per_sec", 0.0)),
            total_windows=int(data.get("total_windows", 0)),
            keeps_up=bool(data.get("keeps_up", True)),
            backlog_slope_us_per_window=float(data.get("backlog_slope_us_per_window", 0.0)),
            extra=dict(data.get("extra", {})),
        )


_EVIDENCE_RANK: dict[EvidenceTag, int] = {
    EvidenceTag.ANALYTICAL: 0,
    EvidenceTag.SIMULATED_CYCLE_MODEL: 1,
    EvidenceTag.SYNTHESIS_ESTIMATE: 2,
    EvidenceTag.POST_LAYOUT_ESTIMATE: 3,
    EvidenceTag.MEASURED_FPGA: 4,
    EvidenceTag.MEASURED_SILICON: 5,
    EvidenceTag.MEASURED_CLASSICAL_LOOP: 6,
    EvidenceTag.LIVE_QPU_DATA: 7,
}


@dataclasses.dataclass(frozen=True)
class EvidenceAudit:
    """Provenance audit flagging the weakest evidence link in an end-to-end run."""

    weakest_component: str
    weakest_tag: EvidenceTag
    component_tags: dict[str, str]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvidenceAudit to a JSON-safe dict."""
        return {
            "weakest_component": self.weakest_component,
            "weakest_tag": self.weakest_tag.value,
            "component_tags": dict(self.component_tags),
            "warnings": list(self.warnings),
        }


def audit_evidence(
    report: ShotReport,
    *,
    component_evidence: dict[str, EvidenceTag] | None = None,
) -> EvidenceAudit:
    """Audit all tier and link `EvidenceTag`s and flag weakest-link / mixed fidelity."""
    tags: dict[str, EvidenceTag] = {}
    for tname, tr in report.tier_reports.items():
        tags[f"tier:{tname}"] = tr.evidence
    if component_evidence:
        for k, v in component_evidence.items():
            tags[k] = v
    if not tags:
        tags["system"] = EvidenceTag.ANALYTICAL

    weakest_comp = min(tags, key=lambda k: (_EVIDENCE_RANK.get(tags[k], 0), k))
    weakest_tag = tags[weakest_comp]
    strongest_comp = max(tags, key=lambda k: (_EVIDENCE_RANK.get(tags[k], 0), k))
    strongest_tag = tags[strongest_comp]

    warnings: list[str] = []
    if _EVIDENCE_RANK[strongest_tag] - _EVIDENCE_RANK[weakest_tag] >= 3:
        warnings.append(
            f"Mixed evidence fidelity: {strongest_comp} is {strongest_tag.value} "
            f"while {weakest_comp} is {weakest_tag.value}."
        )
    if weakest_tag is EvidenceTag.ANALYTICAL:
        warnings.append(
            f"End-to-end latency includes analytical model(s) ({weakest_comp}); "
            "do not report as silicon or live-QPU measurement."
        )
    return EvidenceAudit(
        weakest_component=weakest_comp,
        weakest_tag=weakest_tag,
        component_tags={k: v.value for k, v in tags.items()},
        warnings=tuple(warnings),
    )


_HIST_BASE = 1.005  # 0.5% relative bin width for exact pooled tail quantiles across batches
_HIST_LOG_BASE = math.log(_HIST_BASE)
_HIST_MIN_US = 1e-6


def histogram_bin_key(value_us: float) -> str | None:
    """Return sparse 0.5% log-histogram bin key for a finite latency value, or None."""
    fx = float(value_us)
    if not math.isfinite(fx):
        return None
    if fx <= 0.0:
        return "zero"
    b = int(math.floor(math.log(max(fx, _HIST_MIN_US)) / _HIST_LOG_BASE))
    return str(b)


def compute_latency_histogram(samples_us: Sequence[float]) -> dict[str, int]:
    """Encode latency samples into a sparse 0.5%-relative-width log histogram for exact merging."""
    bins: dict[str, int] = {}
    for x in samples_us:
        key = histogram_bin_key(x)
        if key is not None:
            bins[key] = bins.get(key, 0) + 1
    return bins


def merge_latency_histograms(hists: Sequence[dict[str, int]]) -> dict[str, int]:
    """Sum sparse log-histogram counts across batches."""
    merged: dict[str, int] = {}
    for h in hists:
        for k, cnt in h.items():
            merged[k] = merged.get(k, 0) + int(cnt)
    return merged


def quantiles_from_histogram(
    hist: dict[str, int],
    percentiles: Sequence[float],
) -> list[float]:
    """Reconstruct pooled quantiles from a sparse 0.5% log-histogram."""
    if not hist:
        return [0.0 for _ in percentiles]
    items: list[tuple[float, int]] = []
    for k, cnt in hist.items():
        c = int(cnt)
        if c <= 0:
            continue
        if k == "zero":
            val = 0.0
        else:
            b = int(k)
            val = math.exp((b + 0.5) * _HIST_LOG_BASE)
        items.append((val, c))
    if not items:
        return [0.0 for _ in percentiles]
    items.sort(key=lambda kv: kv[0])
    total = sum(c for _, c in items)
    if total == 1:
        return [items[0][0] for _ in percentiles]

    def _value_at_rank(rank_0: int) -> float:
        cum = 0
        for val, c in items:
            cum += c
            if cum > rank_0:
                return val
        return items[-1][0]

    out: list[float] = []
    for pct in percentiles:
        p_clamped = min(100.0, max(0.0, float(pct)))
        pos = (p_clamped / 100.0) * (total - 1)
        lo = int(math.floor(pos))
        hi = min(total - 1, lo + 1)
        frac = pos - lo
        v_lo = _value_at_rank(lo)
        if hi == lo or frac <= 0.0:
            out.append(v_lo)
        else:
            v_hi = _value_at_rank(hi)
            out.append(v_lo + frac * (v_hi - v_lo))
    return out


def compute_ccdf_quantiles(samples_us: Sequence[float]) -> dict[str, float]:
    """Compute compact log-spaced latency quantiles for tail CCDF plots."""
    arr = np.asarray(samples_us, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {}
    pcts = (50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.9, 99.95, 99.99)
    vals = np.percentile(finite, pcts)
    out = {f"{p:g}": float(v) for p, v in zip(pcts, vals, strict=True)}
    out["100"] = float(np.max(finite))
    return out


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
    ci_overlaps: bool
    summary: str


def compute_latency_summary(
    samples_us: Sequence[float],
    breakdowns: Sequence[LatencyBreakdown],
) -> tuple[float, float, float, float, float, LatencyBreakdown, LatencyBreakdown]:
    """Compute mean/p50/p99/p999/max plus overall and conditional-p99 Eq. 1 breakdowns."""
    arr = np.asarray(samples_us, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        zero = LatencyBreakdown()
        return (0.0, 0.0, 0.0, 0.0, 0.0, zero, zero)
    mean_v = float(np.mean(finite))
    p50_v = float(np.percentile(finite, 50))
    p99_v = float(np.percentile(finite, 99))
    p999_v = float(np.percentile(finite, 99.9))
    max_v = float(np.max(finite))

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

    finite_bds = [
        bd for v, bd in zip(samples_us, breakdowns, strict=True) if math.isfinite(float(v))
    ]
    overall_bd = _avg_bd(finite_bds)
    tail_items = [
        bd
        for v, bd in zip(samples_us, breakdowns, strict=True)
        if math.isfinite(float(v)) and float(v) >= p99_v
    ]
    p99_bd = _avg_bd(tail_items if tail_items else finite_bds[-1:])
    return (mean_v, p50_v, p99_v, p999_v, max_v, overall_bd, p99_bd)


class StreamingScalarAccumulator:
    """Bounded O(1)-memory scalar latency accumulator (exact below `exact_cap`)."""

    def __init__(self, *, exact_cap: int = 200_000) -> None:
        self.exact_cap = int(exact_cap)
        self.exact_samples: list[float] = []
        self.spilled: bool = False
        self.count: int = 0
        self.sum_us: float = 0.0
        self.min_us: float = math.inf
        self.max_us: float = -math.inf
        self.hist: dict[str, int] = {}

    def clear(self) -> None:
        """Reset all samples and histogram state."""
        self.exact_samples.clear()
        self.spilled = False
        self.count = 0
        self.sum_us = 0.0
        self.min_us = math.inf
        self.max_us = -math.inf
        self.hist.clear()

    def _record_binned(self, value_us: float) -> None:
        key = histogram_bin_key(value_us)
        if key is None:
            return
        fx = float(value_us)
        self.count += 1
        self.sum_us += fx
        if fx < self.min_us:
            self.min_us = fx
        if fx > self.max_us:
            self.max_us = fx
        self.hist[key] = self.hist.get(key, 0) + 1

    def _spill_exact(self) -> None:
        if self.spilled:
            return
        for sample in self.exact_samples:
            self._record_binned(sample)
        self.exact_samples.clear()
        self.spilled = True

    def add(self, value_us: float) -> None:
        """Append one scalar sample, spilling to O(1) log-histogram past `exact_cap`."""
        fx = float(value_us)
        if not self.spilled:
            if len(self.exact_samples) < self.exact_cap:
                self.exact_samples.append(fx)
                return
            self._spill_exact()
        self._record_binned(fx)

    def extend(self, values_us: Sequence[float]) -> None:
        """Append a sequence of scalar samples."""
        for val in values_us:
            self.add(val)

    def mean_and_p99(self) -> tuple[float, float]:
        """Return `(mean_us, p99_us)` exactly below cap or from 0.5% log-histogram above cap."""
        if not self.spilled:
            if not self.exact_samples:
                return 0.0, 0.0
            arr = np.asarray(self.exact_samples, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                return 0.0, 0.0
            return float(np.mean(finite)), float(np.percentile(finite, 99))
        if self.count == 0:
            return 0.0, 0.0
        p99 = quantiles_from_histogram(self.hist, (99.0,))[0]
        return self.sum_us / self.count, float(p99)

    def histogram(self) -> dict[str, int]:
        """Return sparse 0.5% log-histogram covering all finite samples."""
        if not self.spilled:
            return compute_latency_histogram(self.exact_samples)
        return dict(self.hist)

    def summary(self) -> dict[str, float]:
        """Return reaction-time summary dict matching `summarize_reaction_times`."""
        if not self.spilled:
            return summarize_reaction_times(self.exact_samples)
        if self.count == 0:
            return {
                "count": 0.0,
                "mean_us": 0.0,
                "p50_us": 0.0,
                "p95_us": 0.0,
                "p99_us": 0.0,
                "p999_us": 0.0,
                "max_us": 0.0,
            }
        p50, p95, p99, p999 = quantiles_from_histogram(self.hist, (50.0, 95.0, 99.0, 99.9))
        return {
            "count": float(self.count),
            "mean_us": float(self.sum_us / self.count),
            "p50_us": float(p50),
            "p95_us": float(p95),
            "p99_us": float(p99),
            "p999_us": float(p999),
            "max_us": float(self.max_us),
        }


class StreamingLatencyAccumulator:
    """Bounded O(1)-memory latency + Eq. 1 breakdown accumulator (exact below `exact_cap`).

    Below `exact_cap` windows, retains exact lists so all summary metrics, CCDF,
    and `p99_breakdown` are 0-ULP identical to `compute_latency_summary`. Above
    `exact_cap`, spills into exact `min`/`sum`/`max`, 0.5% log-histogram, and
    per-bin 6-component breakdown sums (zero RNG, ~100 KB O(1), safe on constant
    latencies).
    """

    def __init__(self, *, exact_cap: int = 200_000) -> None:
        self.exact_cap = int(exact_cap)
        self.exact_latencies: list[float] = []
        self.exact_breakdowns: list[LatencyBreakdown] = []
        self.spilled: bool = False
        self.count: int = 0
        self.sum_us: float = 0.0
        self.min_us: float = math.inf
        self.max_us: float = -math.inf
        self.hist: dict[str, int] = {}
        self.total_bd_sums: list[float] = [0.0] * 6
        self.bin_bd_sums: dict[str, list[float]] = {}

    def _record_binned(self, value_us: float, breakdown: LatencyBreakdown) -> None:
        key = histogram_bin_key(value_us)
        if key is None:
            return
        fx = float(value_us)
        self.count += 1
        self.sum_us += fx
        if fx < self.min_us:
            self.min_us = fx
        if fx > self.max_us:
            self.max_us = fx
        self.hist[key] = self.hist.get(key, 0) + 1
        comps = (
            breakdown.readout_us,
            breakdown.link_us,
            breakdown.queue_us,
            breakdown.decode_us,
            breakdown.feedback_us,
            breakdown.stall_us,
        )
        for i in range(6):
            self.total_bd_sums[i] += comps[i]
        slot = self.bin_bd_sums.get(key)
        if slot is None:
            self.bin_bd_sums[key] = list(comps)
        else:
            for i in range(6):
                slot[i] += comps[i]

    def _spill_exact(self) -> None:
        if self.spilled:
            return
        for val, bd in zip(self.exact_latencies, self.exact_breakdowns, strict=True):
            self._record_binned(val, bd)
        self.exact_latencies.clear()
        self.exact_breakdowns.clear()
        self.spilled = True

    def add_shot(
        self, latencies_us: Sequence[float], breakdowns: Sequence[LatencyBreakdown]
    ) -> None:
        """Fold one shot's window latencies and breakdowns into the accumulator."""
        if not latencies_us:
            return
        if not self.spilled and len(self.exact_latencies) + len(latencies_us) <= self.exact_cap:
            self.exact_latencies.extend(latencies_us)
            self.exact_breakdowns.extend(breakdowns)
            return
        if not self.spilled:
            self._spill_exact()
        for val, bd in zip(latencies_us, breakdowns, strict=True):
            self._record_binned(val, bd)

    def min_latency_us(self) -> float:
        """Return exact minimum finite window latency in microseconds (0.0 if empty)."""
        if not self.spilled:
            finite = [float(v) for v in self.exact_latencies if math.isfinite(float(v))]
            return min(finite) if finite else 0.0
        return float(self.min_us) if self.count > 0 else 0.0

    def histogram(self) -> dict[str, int]:
        """Return sparse 0.5% log-histogram."""
        if not self.spilled:
            return compute_latency_histogram(self.exact_latencies)
        return dict(self.hist)

    def ccdf_quantiles(self) -> dict[str, float]:
        """Return log-spaced CCDF quantiles (exact below cap, histogram above cap)."""
        if not self.spilled:
            return compute_ccdf_quantiles(self.exact_latencies)
        if self.count == 0:
            return {}
        pcts = (50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.9, 99.95, 99.99)
        vals = quantiles_from_histogram(self.hist, pcts)
        out = {f"{p:g}": float(v) for p, v in zip(pcts, vals, strict=True)}
        out["100"] = float(self.max_us)
        return out

    def summarize(
        self,
    ) -> tuple[float, float, float, float, float, LatencyBreakdown, LatencyBreakdown]:
        """Return `(mean, p50, p99, p999, max, overall_bd, p99_bd)`."""
        if not self.spilled:
            return compute_latency_summary(self.exact_latencies, self.exact_breakdowns)
        if self.count == 0:
            zero = LatencyBreakdown()
            return (0.0, 0.0, 0.0, 0.0, 0.0, zero, zero)
        mean_v = float(self.sum_us / self.count)
        p50_v, p99_v, p999_v = quantiles_from_histogram(self.hist, (50.0, 99.0, 99.9))
        max_v = float(self.max_us)
        n = float(self.count)
        overall_bd = LatencyBreakdown(
            readout_us=self.total_bd_sums[0] / n,
            link_us=self.total_bd_sums[1] / n,
            queue_us=self.total_bd_sums[2] / n,
            decode_us=self.total_bd_sums[3] / n,
            feedback_us=self.total_bd_sums[4] / n,
            stall_us=self.total_bd_sums[5] / n,
        )
        # Exact bin-weighted conditional p99 breakdown across all bins >= p99 rank bin
        ordered_keys = sorted(
            self.hist.keys(),
            key=lambda k: -(10**9) if k == "zero" else int(k),
        )
        target_rank = int(math.floor(0.99 * (self.count - 1)))
        cum = 0
        p99_key_idx = len(ordered_keys) - 1
        for idx, key in enumerate(ordered_keys):
            cum += self.hist[key]
            if cum > target_rank:
                p99_key_idx = idx
                break
        tail_count = 0
        tail_sums = [0.0] * 6
        for key in ordered_keys[p99_key_idx:]:
            tail_count += self.hist[key]
            slot = self.bin_bd_sums.get(key)
            if slot is not None:
                for i in range(6):
                    tail_sums[i] += slot[i]
        tc = float(max(1, tail_count))
        p99_bd = LatencyBreakdown(
            readout_us=tail_sums[0] / tc,
            link_us=tail_sums[1] / tc,
            queue_us=tail_sums[2] / tc,
            decode_us=tail_sums[3] / tc,
            feedback_us=tail_sums[4] / tc,
            stall_us=tail_sums[5] / tc,
        )
        return (mean_v, float(p50_v), float(p99_v), float(p999_v), max_v, overall_bd, p99_bd)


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
    ci_overlaps = (
        candidate.ler_ci_low <= baseline.ler_ci_high
        and baseline.ler_ci_low <= candidate.ler_ci_high
    )
    iso_tag = "iso-LER OK" if ci_overlaps else "LER DIFFERS"
    summary = (
        f"{candidate_name} vs {baseline_name} [{iso_tag}]: "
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
        ci_overlaps=ci_overlaps,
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
        mean_str = (
            f"{rep.latency_mean_us:.2f}"
            if rep.keeps_up
            else f"{rep.latency_mean_us:.2f} [DIVERGING]"
        )
        lines.append(
            f"| {label} | {rep.num_shots} | "
            f"{rep.logical_error_rate:.4g} [{rep.ler_ci_low:.3g},{rep.ler_ci_high:.3g}] | "
            f"{mean_str} | {rep.latency_p99_us:.2f} | "
            f"{rep.buffer_drop_rate * 100:.2f}% | {rep.effective_qlops:.1f} | {tiers} |"
        )
    return "\n".join(lines)


def format_latex_table(rows: Sequence[tuple[str, ShotReport]]) -> str:
    """Format `(label, ShotReport)` rows as a booktabs LaTeX table."""
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Config & Shots & LER (95\% CI) & Mean ($\mu$s) & p99 ($\mu$s) "
        r"& Drops (\%) & Eff.\ QLOPS & Weakest Evidence \\",
        r"\midrule",
    ]
    for label, rep in rows:
        safe_lbl = label.replace("_", r"\_").replace("%", r"\%")
        ev = audit_evidence(rep).weakest_tag.value.replace("_", r"\_")
        lines.append(
            f"{safe_lbl} & {rep.num_shots} & "
            f"{rep.logical_error_rate:.4g} [{rep.ler_ci_low:.3g}, {rep.ler_ci_high:.3g}] & "
            f"{rep.latency_mean_us:.2f} & {rep.latency_p99_us:.2f} & "
            f"{rep.buffer_drop_rate * 100:.2f} & {rep.effective_qlops:.1f} & "
            f"\\texttt{{{ev}}} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def format_csv(rows: Sequence[tuple[str, ShotReport]]) -> str:
    """Format `(label, ShotReport)` rows as RFC-4180 CSV."""
    header = (
        "config,workload,noise_model,p,distance,rounds,patches,shots,logical_errors,"
        "ler,ler_ci_low,ler_ci_high,mean_us,p50_us,p99_us,p999_us,max_us,"
        "drop_rate,deadline_miss_rate,effective_qlops,weakest_evidence"
    )
    out = [header]
    for label, r in rows:
        ev = audit_evidence(r).weakest_tag.value
        safe_lbl = label.replace(",", ";")
        out.append(
            f"{safe_lbl},{r.workload_name},{r.noise_model},{r.p},{r.distance},{r.rounds},"
            f"{r.num_patches},{r.num_shots},{r.logical_errors},{r.logical_error_rate:.8g},"
            f"{r.ler_ci_low:.8g},{r.ler_ci_high:.8g},{r.latency_mean_us:.4f},"
            f"{r.latency_p50_us:.4f},{r.latency_p99_us:.4f},{r.latency_p999_us:.4f},"
            f"{r.latency_max_us:.4f},{r.buffer_drop_rate:.6f},{r.deadline_miss_rate:.6f},"
            f"{r.effective_qlops:.2f},{ev}"
        )
    return "\n".join(out)
