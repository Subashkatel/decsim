"""Analytical queueing, QEC scaling, and QLOPS oracle (`decsim.observe.analytics`).

Provides closed-form sanity checks and back-of-the-envelope formulas from the
QEC systems literature:
- Whitt (1993) GI/G/m mean wait, Erlang-C delay probability, tail percentiles
- Halfin-Whitt (1981) QED-regime staffing `m = ceil(R + beta * sqrt(R))`
- Little's Law (`L = lambda * W`)
- Delfosse (2001.11427) Lazy pre-decoder failure scaling, units & bandwidth
- DART-Q (2605.09142) on-chip SRAM-fit knee `B*`
- NVQLink (2510.25213) minimum parallel decoders `N_par` & exponential backlog
- SWD reaction-diffusion memory-time kinetics vs buffer depth
- Riverlane / Tang et al. (2611.16271) Peak QLOPS, Effective QLOPS, and
  precision-normalized LER
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any


def erlang_c(rho: float, servers: int) -> float:
    """Exact M/M/m Erlang-C delay probability P(wait > 0)."""
    if servers <= 0:
        raise ValueError(f"servers must be >= 1, got {servers!r}")
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"utilization rho must be in [0, 1), got {rho!r}")
    if rho == 0.0:
        return 0.0
    a = servers * rho
    # Compute sum_{k=0}^{m-1} a^k / k! stably
    term = 1.0
    total = 1.0
    for k in range(1, servers):
        term *= a / k
        total += term
    last = term * (a / servers) / (1.0 - rho)
    return last / (total + last)


def whitt_mean_wait(
    *,
    arrival_rate: float,
    service_mean: float,
    servers: int = 1,
    ca2: float = 1.0,
    cs2: float = 1.0,
) -> float:
    """Whitt (1993) GI/G/m mean queueing wait time `E[W_q]`."""
    if arrival_rate < 0 or service_mean <= 0 or servers <= 0:
        raise ValueError("arrival_rate >= 0, service_mean > 0, servers >= 1 required")
    rho = (arrival_rate * service_mean) / servers
    if rho >= 1.0:
        return float("inf")
    if rho == 0.0:
        return 0.0
    p_wait = erlang_c(rho, servers)
    w_mmm = p_wait * service_mean / (servers * (1.0 - rho))
    return 0.5 * (ca2 + cs2) * w_mmm


def whitt_tail_percentile(
    *,
    arrival_rate: float,
    service_mean: float,
    servers: int = 1,
    quantile: float = 0.99,
    ca2: float = 1.0,
    cs2: float = 1.0,
) -> float:
    """Exponential-tail GI/G/m waiting-time percentile approximation (Whitt 1993)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile!r}")
    rho = (arrival_rate * service_mean) / servers
    if rho >= 1.0:
        return float("inf")
    p_wait = erlang_c(rho, servers)
    if 1.0 - quantile >= p_wait or p_wait <= 0.0:
        return 0.0
    mean_cond_wait = (
        whitt_mean_wait(
            arrival_rate=arrival_rate,
            service_mean=service_mean,
            servers=servers,
            ca2=ca2,
            cs2=cs2,
        )
        / p_wait
    )
    return mean_cond_wait * math.log(p_wait / (1.0 - quantile))


def halfin_whitt_servers(offered_load: float, *, beta: float = 1.0) -> int:
    """Halfin-Whitt (1981) square-root staffing rule `m = ceil(R + beta * sqrt(R))`."""
    if offered_load < 0:
        raise ValueError("offered_load must be >= 0")
    return max(1, int(math.ceil(offered_load + beta * math.sqrt(offered_load))))


def halfin_whitt_delay_prob(beta: float) -> float:
    """Asymptotic Halfin-Whitt delay probability `alpha(beta)` for beta > 0."""
    if beta <= 0:
        return 1.0
    phi = math.exp(-0.5 * beta * beta) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + math.erf(beta / math.sqrt(2.0)))
    return 1.0 / (1.0 + beta * cdf / phi)


def littles_law(arrival_rate: float, mean_sojourn: float) -> float:
    """Little's Law `L = lambda * W`."""
    return arrival_rate * mean_sojourn


def delfosse_required_units_and_bw(
    *,
    p: float,
    distance: int,
    round_us: float,
    l2_service_us: float,
    bits_per_round: int,
    num_patches: int = 1,
    window_rounds: int | None = None,
) -> dict[str, float]:
    """Delfosse (2001.11427) L1 Lazy escalation rate, L2 unit count, and uplink BW."""
    k = window_rounds if window_rounds is not None else distance
    # Leading-order probability that a window has >= 2 nearby errors triggering L2
    n_det_est = max(1, (distance * distance - 1) * k)
    lam = n_det_est * p
    p_escalate = min(1.0, max(0.0, 1.0 - math.exp(-lam) * (1.0 + lam)))
    window_rate_per_us = num_patches / (k * round_us)
    l2_arrival_per_us = window_rate_per_us * p_escalate
    l2_load = l2_arrival_per_us * l2_service_us
    min_l2_units = max(1, int(math.ceil(l2_load * 1.15)))
    raw_bw_gbps = (num_patches * bits_per_round) / (round_us * 1e3)
    filtered_bw_gbps = raw_bw_gbps * p_escalate
    return {
        "p_escalate": p_escalate,
        "l2_offered_load": l2_load,
        "min_l2_units": float(min_l2_units),
        "raw_bw_gbps": raw_bw_gbps,
        "filtered_bw_gbps": filtered_bw_gbps,
    }


def dartq_sram_fit_boundary(sram_capacity_bits: int, bits_per_region: int) -> int:
    """DART-Q (2605.09142) on-chip SRAM-fit knee `B* = floor(S_SRAM / b_region)`."""
    if sram_capacity_bits <= 0 or bits_per_region <= 0:
        raise ValueError("sram_capacity_bits and bits_per_region must be > 0")
    return sram_capacity_bits // bits_per_region


def nvqlink_min_parallel_decoders(decode_us: float, round_us: float) -> int:
    """NVQLink (2510.25213) minimum parallel decoders to prevent backlog runaway."""
    if decode_us <= 0 or round_us <= 0:
        raise ValueError("decode_us and round_us must be > 0")
    return max(1, int(math.ceil(decode_us / round_us)))


def nvqlink_exponential_backlog(
    *,
    num_blocks: int,
    decode_us: float,
    round_us: float,
    parallel_decoders: int = 1,
    window_rounds: int = 1,
) -> float:
    """Backlog latency accumulated over `num_blocks` when `decode_us > N_par * W * round_us`.

    Returns the excess backlog in microseconds (`0.0` when throughput-sustainable).
    """
    service_cap_us = parallel_decoders * window_rounds * round_us
    if decode_us <= service_cap_us:
        return 0.0
    ratio = decode_us / service_cap_us
    # Terhal/NVQLink backlog grows linearly in rounds for memory and exponentially
    # with non-Clifford reaction depth `num_blocks`: (ratio^num_blocks - 1) * decode_us
    return decode_us * (ratio ** min(num_blocks, 30) - 1.0)


def swd_kinetics_memory_time(
    *,
    p: float,
    p_th: float = 0.01,
    distance: int = 5,
    buffer_rounds: int = 3,
) -> float:
    """Sliding-window decoding effective logical memory time (in rounds).

    Models the tradeoff between bulk error rate `(p/p_th)^((d+1)/2)` and
    window-seam error suppression `exp(-buffer_rounds / xi)` with correlation
    length `xi = 1 / ln(p_th / p)`.
    """
    if not (0.0 < p < p_th):
        return 1.0
    bulk_rate = 0.1 * ((p / p_th) ** ((distance + 1) / 2.0))
    seam_rate = 0.1 * ((p / p_th) ** max(1, buffer_rounds))
    total_per_round = min(0.5, bulk_rate + seam_rate)
    return 1.0 / max(1e-18, total_per_round)


def peak_qlops(*, num_patches: int, distance: int, round_us: float) -> float:
    """Peak Quantum Logical Operations Per Second (Riverlane QEC Report 2026)."""
    if num_patches <= 0 or distance <= 0 or round_us <= 0:
        raise ValueError("num_patches, distance, round_us must be > 0")
    return num_patches / (distance * round_us * 1e-6)


def effective_qlops(
    *,
    num_patches: int,
    distance: int,
    round_us: float,
    ler_per_logical_cycle: float,
    stall_fraction: float = 0.0,
) -> float:
    """Effective QLOPS discounted by logical failure rate and decoder stall overhead."""
    peak = peak_qlops(num_patches=num_patches, distance=distance, round_us=round_us)
    alive = max(0.0, 1.0 - ler_per_logical_cycle)
    active = max(0.0, 1.0 - stall_fraction)
    return peak * alive * active


def precision_normalized_ler(
    *,
    ler: float,
    distance: int,
    rounds: int,
) -> float:
    """Per-logical-cycle (`d` rounds) mod-2 parity LER: 0.5*(1 - (1 - 2*LER)^(1/N))."""
    if rounds <= 0 or distance <= 0:
        raise ValueError("distance and rounds must be > 0")
    if ler >= 0.5:
        return 0.5
    if ler <= 0.0:
        return 0.0
    logical_cycles = rounds / float(distance)
    return 0.5 * (1.0 - (1.0 - 2.0 * ler) ** (1.0 / max(1e-9, logical_cycles)))


@dataclasses.dataclass(frozen=True, slots=True)
class MinServersResult:
    """Result of monotone integer binary search for minimum server pool size `M_min`."""

    min_servers: int
    feasible: bool
    evaluations: int
    bracket: tuple[int, int]
    best_metric: Any = None


def find_min_servers(
    evaluate_fn: Callable[[int], bool | tuple[bool, Any]],
    *,
    low: int = 1,
    high: int | None = None,
    max_high: int = 1_048_576,
    auto_expand: bool = True,
) -> MinServersResult:
    """Monotone integer binary search for the smallest `M >= low` passing `evaluate_fn(M)`.

    `evaluate_fn(m)` may return either `bool` (`feasible`) or `(feasible, metric)`.
    If `high` is infeasible and `auto_expand=True`, doubles `high` until feasible
    or `max_high` is reached. Caches evaluations so no candidate `M` is tested twice.
    """
    if low < 1:
        raise ValueError(f"low must be >= 1, got {low!r}")
    if max_high < low:
        raise ValueError(f"max_high ({max_high}) must be >= low ({low})")
    resolved_high = min(max(64, int(low)), max_high) if high is None else int(high)
    if resolved_high < low:
        raise ValueError(f"high ({resolved_high}) must be >= low ({low})")
    if auto_expand and max_high < resolved_high:
        raise ValueError(f"max_high ({max_high}) must be >= high ({resolved_high})")

    cache: dict[int, tuple[bool, Any]] = {}

    def _eval(m: int) -> tuple[bool, Any]:
        cached = cache.get(m)
        if cached is not None:
            return cached
        raw: Any = evaluate_fn(m)
        if isinstance(raw, tuple):
            if len(raw) != 2:
                raise ValueError(f"evaluate_fn tuple return must have length 2, got {len(raw)}")
            ok, metric = bool(raw[0]), raw[1]
        elif isinstance(raw, bool) or (
            type(raw).__module__.startswith("numpy") and type(raw).__name__ in ("bool", "bool_")
        ):
            ok, metric = bool(raw), None
        else:
            raise TypeError(
                f"evaluate_fn must return bool or (bool, metric), got {type(raw).__name__!r}"
            )
        cache[m] = (ok, metric)
        return ok, metric

    lo = int(low)
    hi = resolved_high

    ok_lo, met_lo = _eval(lo)
    if ok_lo:
        return MinServersResult(
            min_servers=lo,
            feasible=True,
            evaluations=len(cache),
            bracket=(lo, lo),
            best_metric=met_lo,
        )

    ok_hi, met_hi = _eval(hi)
    while not ok_hi and auto_expand and hi < max_high:
        lo = hi + 1
        hi = min(max_high, hi * 2)
        ok_hi, met_hi = _eval(hi)

    if not ok_hi:
        return MinServersResult(
            min_servers=hi,
            feasible=False,
            evaluations=len(cache),
            bracket=(int(low), hi),
            best_metric=met_hi,
        )

    init_bracket = (lo, hi)
    best_lo = lo + 1 if lo == int(low) else lo
    best_hi = hi
    while best_lo < best_hi:
        mid = (best_lo + best_hi) // 2
        ok_mid, _ = _eval(mid)
        if ok_mid:
            best_hi = mid
        else:
            best_lo = mid + 1

    _, best_met = _eval(best_lo)
    return MinServersResult(
        min_servers=best_lo,
        feasible=True,
        evaluations=len(cache),
        bracket=init_bracket,
        best_metric=best_met,
    )
