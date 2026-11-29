"""Streaming/resumable JSONL collector and automated Iso-LER operating-point calibrator."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import gc
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from decsim.execution.system import (
    System,
    Task,
    _validate_process_backend,
    _validate_process_system,
    warmup_stim_for_threads,
)
from decsim.observe.metrics import (
    ComparisonReport,
    LatencyBreakdown,
    ShotReport,
    ThermalSummary,
    TierReport,
    audit_evidence,
    compare_to_baseline,
    merge_latency_histograms,
    quantiles_from_histogram,
    summarize_reaction_times,
    wilson_ci,
)
from decsim.workloads import Workload


def _obj_params(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    out: dict[str, Any] = {"type": type(obj).__name__}
    for attr in (
        "name",
        "latency_us",
        "latency_ticks",
        "cycles",
        "_cycles",
        "base_us",
        "alpha_us_per_defect",
        "jitter_ns",
        "default_ns",
        "bandwidth_bps",
        "intercept_us",
        "coefficient_us",
        "exponent",
        "scale",
        "decode_us",
        "rx_us",
        "tx_us",
        "threshold",
        "target_rate",
        "max_escalation_rate",
        "probe_rate",
        "min_slack_ticks",
        "alpha",
        "beta",
        "commit_rounds",
        "buffer_rounds",
        "a_rounds",
        "b_rounds",
        "min_buffer",
        "max_buffer",
        "initial_buffer",
        "max_speculation_depth",
        "absorbing",
        "restart_reread_buffer_regions",
        "window_aware",
        "round_us",
        "round_ticks",
        "gate_us",
        "transport_us",
        "readout_us",
        "burst_prob",
        "burst_error_multiplier",
        "output_error_rate",
        "p_in",
        "levels",
        "gap_threshold",
        "adc_latency_ticks",
        "soft_iq_bits",
        "xor_latency_ticks",
        "pack_latency_ticks",
        "pulse_latency_ticks",
        "event_former_in_controller",
        "capacity_units",
        "capacity_bits",
        "on_full",
        "mode",
        "max_credits",
        "write_cycles",
        "rollback_penalty_ticks",
        "stage",
        "budget_mw",
        "congestion_threshold",
        "quantum_ticks",
        "preempt_overhead_ticks",
    ):
        val = getattr(obj, attr, None)
        if isinstance(val, (bool, int, float, str)):
            out[attr] = val
    clk = getattr(obj, "clock", None)
    if clk is not None and hasattr(clk, "period_ticks"):
        out["clock_period_ticks"] = int(clk.period_ticks)
    return out


def _system_config_fingerprint(sys_inst: System) -> str:
    """Deterministic structural fingerprint of a `System` for resume/merge safety."""
    tiers_desc = [
        {
            "name": t.name,
            "decoder": getattr(t.decoder, "name", type(t.decoder).__name__),
            "num_units": t.num_units,
            "timing": _obj_params(t.timing),
            "confidence": _obj_params(t.confidence),
            "scheduler": _obj_params(t.scheduler),
            "buffer": _obj_params(t.buffer),
            "predecoder": _obj_params(t.predecoder),
            "predecoder_timing": _obj_params(getattr(t, "predecoder_timing", None)),
            "thermal_domain": _obj_params(getattr(t, "thermal_domain", None)),
            "timeout_ticks": t.timeout_ticks,
            "max_batch_size": t.max_batch_size,
            "max_batch_wait_us": t.max_batch_wait_us,
            "max_concurrent_per_stream": t.max_concurrent_per_stream,
        }
        for t in sys_inst.hierarchy.tiers.values()
    ]
    edges_desc = [
        {
            "src": e.src,
            "dst": e.dst,
            "contract": e.contract.value,
            "policy": _obj_params(e.policy),
            "scope": _obj_params(e.scope),
            "link": _obj_params(e.link),
            "race_group": e.race_group,
            "max_retries": getattr(e, "max_retries", 0),
            "race_policy": getattr(e, "race_policy", "first"),
        }
        for e in sys_inst.hierarchy.edges
    ]
    wm = sys_inst.window_manager
    wm_desc = _obj_params(wm)
    qpu = sys_inst.qpu
    qpu_zones = getattr(qpu, "zones", None)
    qpu_desc: dict[str, Any] = _obj_params(qpu) or {}
    if isinstance(qpu_zones, dict):
        qpu_desc["zones"] = {
            zname: {
                **(_obj_params(zone) or {}),
                "round_clock": _obj_params(getattr(zone, "round_clock", None)),
            }
            for zname, zone in sorted(qpu_zones.items())
        }
    qpu_desc["magic_factory"] = _obj_params(getattr(qpu, "magic_factory", None))
    ctrl = sys_inst.controller
    ctrl_desc: dict[str, Any] = _obj_params(ctrl) or {}
    for sub_attr in ("digitizer", "event_former", "packer", "pulse_gen"):
        sub_obj = getattr(ctrl, sub_attr, None)
        if sub_obj is not None:
            ctrl_desc[sub_attr] = _obj_params(sub_obj)
    payload = json.dumps(
        {
            "tiers": tiers_desc,
            "edges": edges_desc,
            "window": wm_desc,
            "qpu": qpu_desc,
            "controller": ctrl_desc,
            "uplink": _obj_params(sys_inst.uplink),
            "feedback_link": _obj_params(sys_inst.feedback_link),
            "syndrome_buffer": _obj_params(sys_inst.syndrome_buffer),
            "retention": _obj_params(sys_inst.retention),
            "pauli_frame": _obj_params(sys_inst.pauli_frame),
            "deadline_ticks": sys_inst.deadline_ticks,
            "barrier_mode": sys_inst.barrier_mode,
            "barrier_violation_policy": sys_inst.barrier_violation_policy,
            "sync_entangled_barriers": sys_inst.sync_entangled_barriers,
            "thermal_model": sys_inst.thermal_model,
        },
        sort_keys=True,
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def _task_run_key(task: Task, sys_inst: System) -> dict[str, Any]:
    """Return canonical run key identifying compatible batches for resume & merging."""
    primary = task.workload.primary_patch
    return {
        "workload_name": task.workload.name,
        "noise_model": task.workload.noise_model,
        "p": float(task.workload.p),
        "distance": int(primary.distance),
        "rounds": int(primary.total_rounds),
        "num_patches": int(task.workload.num_patches),
        "seed": int(task.seed),
        "config_hash": _system_config_fingerprint(sys_inst),
    }


def _report_compat_key(rep: ShotReport) -> tuple[Any, ...]:
    return (
        rep.workload_name,
        rep.noise_model,
        round(float(rep.p), 12),
        int(rep.distance),
        int(rep.rounds),
        int(rep.num_patches),
        rep.integration_scope.value,
        tuple(sorted(rep.tier_reports.keys())),
    )


def merge_shot_reports(reports: Sequence[ShotReport]) -> ShotReport:
    """Merge multiple batch `ShotReport`s from the same task into one aggregate report."""
    if not reports:
        raise ValueError("merge_shot_reports requires at least one report")
    if len(reports) == 1:
        return reports[0]

    first = reports[0]
    first_ck = _report_compat_key(first)
    first_rk = first.extra.get("run_key")
    for idx, r in enumerate(reports[1:], start=1):
        ck = _report_compat_key(r)
        if ck != first_ck:
            raise ValueError(
                f"Cannot merge incompatible ShotReports at index {idx}: "
                f"expected {first_ck!r}, got {ck!r}."
            )
        rk = r.extra.get("run_key")
        if first_rk is not None and rk is not None and rk != first_rk:
            raise ValueError(
                f"Cannot merge ShotReports with mismatched run_key at index {idx}: "
                f"expected {first_rk!r}, got {rk!r}."
            )

    total_shots = sum(r.num_shots for r in reports)
    total_errs = sum(r.logical_errors for r in reports)
    total_wins = sum(r.total_windows for r in reports)
    ler = total_errs / max(1, total_shots)
    ci_lo, ci_hi = wilson_ci(total_errs, total_shots)

    def _ler_per_round_from_rate(p_ler: float, n_rounds: int) -> float:
        if p_ler >= 0.5:
            return 0.5
        if p_ler <= 0.0:
            return 0.0
        return 0.5 * (1.0 - (1.0 - 2.0 * p_ler) ** (1.0 / max(1, n_rounds)))

    # Merge per_patch_ler across batches (shot-weighted) for exact multi-patch ler_per_round
    merged_per_patch_ler: dict[str, float] | None = None
    if all(isinstance(r.extra.get("per_patch_ler"), dict) for r in reports):
        patch_ids = list(first.extra["per_patch_ler"].keys())
        if patch_ids:
            merged_per_patch_ler = {}
            for pid in patch_ids:
                p_errs = sum(
                    float(r.extra["per_patch_ler"].get(pid, 0.0)) * r.num_shots for r in reports
                )
                merged_per_patch_ler[pid] = p_errs / max(1, total_shots)

    per_patch_rounds = first.extra.get("per_patch_rounds")
    if first.num_patches > 1 and merged_per_patch_ler:
        ler_pr = float(
            sum(
                _ler_per_round_from_rate(
                    p_ler,
                    int(per_patch_rounds.get(pid, first.rounds))
                    if isinstance(per_patch_rounds, dict)
                    else first.rounds,
                )
                for pid, p_ler in merged_per_patch_ler.items()
            )
            / len(merged_per_patch_ler)
        )
    else:
        ler_pr = _ler_per_round_from_rate(ler, first.rounds)

    if total_wins > 0:
        w_sum = float(total_wins)

        def _wavg(getter: Callable[[ShotReport], float]) -> float:
            return sum(getter(r) * r.total_windows for r in reports) / w_sum
    else:
        n_rep = float(len(reports))

        def _wavg(getter: Callable[[ShotReport], float]) -> float:
            return sum(getter(r) for r in reports) / n_rep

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
        non_conv = sum(t.non_converged for t in t_list)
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
            non_converged=non_conv,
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

    # Pool sparse 0.5%-resolution log histograms when available for exact pooled tail quantiles!
    hists = [
        r.extra["latency_hist"] for r in reports if isinstance(r.extra.get("latency_hist"), dict)
    ]
    merged_hist: dict[str, int] | None = None
    max_us = max(r.latency_max_us for r in reports)
    if len(hists) == len(reports) and any(hists):
        merged_hist = merge_latency_histograms(hists)
        p50_us, p99_us, p999_us = quantiles_from_histogram(merged_hist, (50.0, 99.0, 99.9))
        ccdf_pcts = (50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.9, 99.95, 99.99)
        ccdf_vals = quantiles_from_histogram(merged_hist, ccdf_pcts)
        merged_ccdf = {f"{p:g}": float(v) for p, v in zip(ccdf_pcts, ccdf_vals, strict=True)}
        merged_ccdf["100"] = float(max_us)
    else:
        p50_us = _wavg(lambda r: r.latency_p50_us)
        p99_us = max(r.latency_p99_us for r in reports)
        p999_us = max(r.latency_p999_us for r in reports)
        ccdf_keys = sorted(
            {k for r in reports for k in r.extra.get("ccdf", {})},
            key=lambda x: float(x),
        )
        merged_ccdf = {}
        for k in ccdf_keys:
            vals = [float(r.extra["ccdf"][k]) for r in reports if k in r.extra.get("ccdf", {})]
            if vals:
                merged_ccdf[k] = max(vals) if float(k) >= 99.0 else sum(vals) / len(vals)

    extra_out: dict[str, Any] = {"ccdf": merged_ccdf}
    if merged_hist is not None:
        extra_out["latency_hist"] = merged_hist
    if first_rk is not None:
        extra_out["run_key"] = first_rk
    if merged_per_patch_ler is not None:
        extra_out["per_patch_ler"] = merged_per_patch_ler
    if isinstance(per_patch_rounds, dict):
        extra_out["per_patch_rounds"] = dict(per_patch_rounds)
    if all(isinstance(r.extra.get("pauli_frame"), dict) for r in reports):
        pf_keys = first.extra["pauli_frame"].keys()
        extra_out["pauli_frame"] = {
            k: sum(r.extra["pauli_frame"].get(k, 0) for r in reports) for k in pf_keys
        }
    if all(isinstance(r.extra.get("speculation"), dict) for r in reports):
        sp_out: dict[str, Any] = {}
        for k in (
            "total_verified",
            "total_mismatches",
            "total_restarts",
            "total_squashed_windows",
            "ui_window_count",
            "rollback_us",
        ):
            sp_out[k] = sum(r.extra["speculation"].get(k, 0) for r in reports)
        for k in ("max_temporal_blast_radius", "max_spatial_blast_radius"):
            sp_out[k] = max(int(r.extra["speculation"].get(k, 0)) for r in reports)
        sp_out["mismatch_rate"] = sp_out["total_mismatches"] / max(1, sp_out["total_verified"])
        extra_out["speculation"] = sp_out
    if all(isinstance(r.extra.get("non_blocking_sliding"), dict) for r in reports):
        nb_out: dict[str, Any] = {}
        for k in (
            "escalations",
            "seam_mismatches",
            "ripple_replays",
            "out_of_order_completions",
            "speculative_escalations_launched",
            "speculative_escalation_hits",
            "speculative_escalations_cancelled",
        ):
            nb_out[k] = sum(int(r.extra["non_blocking_sliding"].get(k, 0)) for r in reports)
        for k in ("max_ripple_depth", "max_unreconciled_gap"):
            nb_out[k] = max(int(r.extra["non_blocking_sliding"].get(k, 0)) for r in reports)
        extra_out["non_blocking_sliding"] = nb_out
    if all("latency_min_us" in r.extra for r in reports):
        extra_out["latency_min_us"] = min(float(r.extra["latency_min_us"]) for r in reports)
    if all(isinstance(r.extra.get("shot_ler_by_latency_bin"), dict) for r in reports):
        merged_ler_bins: dict[str, list[int]] = {}
        for r in reports:
            for k, pair in r.extra["shot_ler_by_latency_bin"].items():
                slot = merged_ler_bins.get(k)
                if slot is None:
                    merged_ler_bins[k] = [int(pair[0]), int(pair[1])]
                else:
                    slot[0] += int(pair[0])
                    slot[1] += int(pair[1])
        extra_out["shot_ler_by_latency_bin"] = merged_ler_bins
    if all(isinstance(r.extra.get("backlog_telemetry"), dict) for r in reports):
        b_cnt = sum(
            int(r.extra["backlog_telemetry"].get("barrier_backlog_count", 0)) for r in reports
        )
        b_sum_us = sum(
            float(r.extra["backlog_telemetry"].get("barrier_backlog_mean_us", 0.0))
            * int(r.extra["backlog_telemetry"].get("barrier_backlog_count", 0))
            for r in reports
        )
        extra_out["backlog_telemetry"] = {
            "max_backlog_run_windows": max(
                int(r.extra["backlog_telemetry"].get("max_backlog_run_windows", 0)) for r in reports
            ),
            "max_deadline_miss_run_windows": max(
                int(r.extra["backlog_telemetry"].get("max_deadline_miss_run_windows", 0))
                for r in reports
            ),
            "barrier_backlog_count": b_cnt,
            "barrier_backlog_mean_us": (b_sum_us / b_cnt) if b_cnt > 0 else 0.0,
            "barrier_backlog_max_us": max(
                float(r.extra["backlog_telemetry"].get("barrier_backlog_max_us", 0.0))
                for r in reports
            ),
            "barrier_queue_depth_max": max(
                int(r.extra["backlog_telemetry"].get("barrier_queue_depth_max", 0)) for r in reports
            ),
        }
    if all("amortized_round_us" in r.extra for r in reports):
        extra_out["amortized_round_us"] = sum(
            float(r.extra["amortized_round_us"]) * r.num_shots for r in reports
        ) / max(1, total_shots)
    term_hists = [
        r.extra["terminal_reaction_hist"]
        for r in reports
        if isinstance(r.extra.get("terminal_reaction_hist"), dict)
    ]
    if len(term_hists) == len(reports) and any(term_hists):
        merged_term_hist = merge_latency_histograms(term_hists)
        extra_out["terminal_reaction_hist"] = merged_term_hist
        t_cnt = sum(
            float(r.extra.get("terminal_reaction_summary", {}).get("count", 0.0)) for r in reports
        )
        t_mean = sum(
            float(r.extra.get("terminal_reaction_summary", {}).get("mean_us", 0.0))
            * float(r.extra.get("terminal_reaction_summary", {}).get("count", 0.0))
            for r in reports
        ) / max(1.0, t_cnt)
        t_max = max(
            float(r.extra.get("terminal_reaction_summary", {}).get("max_us", 0.0)) for r in reports
        )
        tp50, tp95, tp99, tp999 = quantiles_from_histogram(
            merged_term_hist, (50.0, 95.0, 99.0, 99.9)
        )
        extra_out["terminal_reaction_summary"] = {
            "count": t_cnt,
            "mean_us": t_mean,
            "p50_us": float(tp50),
            "p95_us": float(tp95),
            "p99_us": float(tp99),
            "p999_us": float(tp999),
            "max_us": t_max,
        }
    rxn_hists = [
        r.extra["barrier_reaction_hist"]
        for r in reports
        if isinstance(r.extra.get("barrier_reaction_hist"), dict)
    ]
    raw_rxn_total = sum(
        len(r.extra["barrier_reaction_us"])
        for r in reports
        if isinstance(r.extra.get("barrier_reaction_us"), list)
    )
    if (
        all(isinstance(r.extra.get("barrier_reaction_us"), list) for r in reports)
        and raw_rxn_total <= 50_000
        and not any(
            int(r.extra.get("barrier_reaction_summary", {}).get("count", 0))
            > len(r.extra["barrier_reaction_us"])
            for r in reports
        )
    ):
        merged_rxn: list[float] = []
        for r in reports:
            merged_rxn.extend(float(v) for v in r.extra["barrier_reaction_us"])
        extra_out["barrier_reaction_us"] = merged_rxn
        extra_out["barrier_reaction_summary"] = summarize_reaction_times(merged_rxn)
        if rxn_hists:
            extra_out["barrier_reaction_hist"] = merge_latency_histograms(rxn_hists)
    elif rxn_hists:
        merged_rxn_hist = merge_latency_histograms(rxn_hists)
        extra_out["barrier_reaction_us"] = []
        extra_out["barrier_reaction_hist"] = merged_rxn_hist
        r_cnt = sum(
            float(r.extra.get("barrier_reaction_summary", {}).get("count", 0.0)) for r in reports
        )
        r_mean = sum(
            float(r.extra.get("barrier_reaction_summary", {}).get("mean_us", 0.0))
            * float(r.extra.get("barrier_reaction_summary", {}).get("count", 0.0))
            for r in reports
        ) / max(1.0, r_cnt)
        r_max = max(
            float(r.extra.get("barrier_reaction_summary", {}).get("max_us", 0.0)) for r in reports
        )
        rp50, rp95, rp99, rp999 = quantiles_from_histogram(
            merged_rxn_hist, (50.0, 95.0, 99.0, 99.9)
        )
        extra_out["barrier_reaction_summary"] = {
            "count": r_cnt,
            "mean_us": r_mean,
            "p50_us": float(rp50),
            "p95_us": float(rp95),
            "p99_us": float(rp99),
            "p999_us": float(rp999),
            "max_us": r_max,
        }
    extra_out["non_converged_total"] = sum(tr.non_converged for tr in merged_tiers.values())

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
        latency_p50_us=p50_us,
        latency_p99_us=p99_us,
        latency_p999_us=p999_us,
        latency_max_us=max_us,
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
            active_stage_mw={
                st: sum(
                    r.thermal_summary.active_stage_mw.get(st, 0.0) * r.num_shots for r in reports
                )
                / max(1, total_shots)
                for st in {k for r in reports for k in r.thermal_summary.active_stage_mw}
            },
            link_stage_mw={
                st: sum(r.thermal_summary.link_stage_mw.get(st, 0.0) * r.num_shots for r in reports)
                / max(1, total_shots)
                for st in {k for r in reports for k in r.thermal_summary.link_stage_mw}
            },
            thermal_model=first.thermal_summary.thermal_model,
        ),
        peak_qlops=first.peak_qlops,
        effective_qlops=sum(r.effective_qlops * r.num_shots for r in reports) / max(1, total_shots),
        effective_rounds_per_sec=sum(r.effective_rounds_per_sec * r.num_shots for r in reports)
        / max(1, total_shots),
        total_windows=total_wins,
        keeps_up=all(r.keeps_up for r in reports),
        backlog_slope_us_per_window=_wavg(lambda r: r.backlog_slope_us_per_window),
        extra=extra_out,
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
        if "run_key" in rec and "run_key" not in rep.extra:
            rep.extra["run_key"] = rec["run_key"]
        if name not in by_name:
            by_name[name] = []
            order.append(name)
        by_name[name].append(rep)
    return [(name, merge_shot_reports(by_name[name])) for name in order]


def _run_streaming_batch(
    spec: tuple[Callable[[], System], Workload, int, int, int],
) -> ShotReport:
    """Execute one streaming batch inside a worker thread or process."""
    factory, workload, n_run, batch_seed, shot_offset = spec
    sys_inst = factory()
    try:
        return sys_inst.run(
            workload,
            shots=n_run,
            seed=batch_seed,
            shot_offset=shot_offset,
        )
    finally:
        sys_inst._window_model_cache.clear()
        del sys_inst
        gc.collect()


def collect_streaming(
    tasks: Sequence[Task],
    *,
    save_resume_filepath: str | Path | None = None,
    batch_shots: int = 200,
    max_errors: int | None = None,
    resume: bool = True,
    num_workers: int = 1,
    backend: Literal["thread", "process"] = "thread",
    mp_start_method: str | None = None,
) -> dict[str, ShotReport]:
    """Run tasks in checkpointed JSONL batches with resume & `max_errors` early stopping.

    Modelled after `sinter.collect(..., save_resume_filepath=...)`: every completed
    batch is immediately appended to `save_resume_filepath` in the parent process
    with its `run_key` so long Slurm runs survive preemption and never merge
    incompatible configurations.

    Pass `num_workers > 1` with `backend='thread'` (default) or `backend='process'`
    (requires picklable top-level `system_factory` and no in-process `observers`) to
    parallelize batches across workers while preserving deterministic JSONL writes
    and parent-side `max_errors` early stopping.
    """
    if batch_shots <= 0:
        raise ValueError(f"batch_shots must be >= 1, got {batch_shots!r}")
    if backend not in ("thread", "process"):
        raise ValueError(f"backend must be 'thread' or 'process', got {backend!r}")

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
                rep = ShotReport.from_dict(rec["report"])
                if "run_key" in rec and "run_key" not in rep.extra:
                    rep.extra["run_key"] = rec["run_key"]
                existing.setdefault(str(rec["name"]), []).append(rep)
        elif not resume and out_path.exists():
            out_path.unlink()

    pool_cm: contextlib.AbstractContextManager[concurrent.futures.Executor | None]
    if num_workers > 1:
        if backend == "process":
            mp_ctx = _validate_process_backend(tasks, mp_start_method=mp_start_method)
            pool_cm = concurrent.futures.ProcessPoolExecutor(
                max_workers=num_workers, mp_context=mp_ctx
            )
        else:
            warmup_stim_for_threads(tasks)
            pool_cm = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
    else:
        pool_cm = contextlib.nullcontext(None)

    results: dict[str, ShotReport] = {}
    with pool_cm as pool:
        for task in tasks:
            batches = list(existing.get(task.name, ()))
            probe_sys = task.system_factory()
            if backend == "process" and num_workers > 1:
                _validate_process_system(probe_sys, task.name)
            cur_rk = _task_run_key(task, probe_sys)
            if batches:
                prev_rk = batches[0].extra.get("run_key")
                if prev_rk is not None and prev_rk != cur_rk:
                    raise ValueError(
                        f"Cannot resume task {task.name!r}: existing checkpoint run_key "
                        f"{prev_rk!r} does not match current run_key {cur_rk!r}. "
                        "Use a new --out filepath or omit --resume."
                    )
                # Also validate basic workload compatibility even for legacy checkpoints
                primary = task.workload.primary_patch
                b0 = batches[0]
                if (
                    b0.workload_name != task.workload.name
                    or b0.noise_model != task.workload.noise_model
                    or abs(float(b0.p) - float(task.workload.p)) > 1e-12
                    or int(b0.distance) != int(primary.distance)
                    or int(b0.rounds) != int(primary.total_rounds)
                    or int(b0.num_patches) != int(task.workload.num_patches)
                ):
                    raise ValueError(
                        f"Cannot resume task {task.name!r}: checkpoint workload "
                        f"(p={b0.p}, d={b0.distance}, R={b0.rounds}, noise={b0.noise_model}) "
                        f"does not match current workload "
                        f"(p={task.workload.p}, d={primary.distance}, R={primary.total_rounds}, "
                        f"noise={task.workload.noise_model})."
                    )

            done_shots = sum(r.num_shots for r in batches)
            done_errs = sum(r.logical_errors for r in batches)
            batch_idx = len(batches)
            first_inst: System | None = probe_sys

            while done_shots < task.shots:
                if max_errors is not None and done_errs >= max_errors:
                    break
                if pool is None:
                    n_run = min(batch_shots, task.shots - done_shots)
                    sys_inst = first_inst if first_inst is not None else task.system_factory()
                    first_inst = None
                    batch_seed = task.seed + batch_idx * 100_003
                    wave_reports = [
                        sys_inst.run(
                            task.workload,
                            shots=n_run,
                            seed=batch_seed,
                            shot_offset=done_shots,
                        )
                    ]
                else:
                    first_inst = None
                    wave_specs: list[tuple[Callable[[], System], Workload, int, int, int]] = []
                    planned_shots = done_shots
                    planned_idx = batch_idx
                    while planned_shots < task.shots and len(wave_specs) < num_workers:
                        n_run = min(batch_shots, task.shots - planned_shots)
                        batch_seed = task.seed + planned_idx * 100_003
                        wave_specs.append(
                            (task.system_factory, task.workload, n_run, batch_seed, planned_shots)
                        )
                        planned_shots += n_run
                        planned_idx += 1
                    wave_reports = list(pool.map(_run_streaming_batch, wave_specs))

                for rep in wave_reports:
                    rep.extra["run_key"] = cur_rk
                    batches.append(rep)
                    done_shots += rep.num_shots
                    done_errs += rep.logical_errors
                    batch_idx += 1
                    if out_path is not None:
                        line = json.dumps(
                            {
                                "name": task.name,
                                "batch": batch_idx,
                                "run_key": cur_rk,
                                "report": rep.to_dict(),
                            }
                        )
                        with out_path.open("a", encoding="utf-8") as fh:
                            fh.write(line + "\n")
                    if max_errors is not None and done_errs >= max_errors:
                        break

            if not batches:
                raise ValueError(
                    f"collect_streaming produced 0 batches for task {task.name!r} "
                    f"(shots={task.shots}, max_errors={max_errors})"
                )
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
