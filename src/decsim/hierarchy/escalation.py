"""Escalation decision policies and provisional KeepTable.

Implements:
- KeepTable: provisional-decision table kept locally so delayed higher-tier
  corrections apply cleanly as XOR deltas.
- FixedThreshold: escalate whenever confidence < threshold or decode non-converged.
- OnlineThreshold: Toshio et al. (2510.25222) Eq. (4) Inverse-Propensity-Weighted
  (IPW) online estimator + Theorem 1 queueing stability rate cap.
- DeadlinePolicy: DART-Q (2605.09142) slack-aware escalation/shedding policy.
"""

from __future__ import annotations

import collections
import dataclasses
import math

import numpy as np

from decsim.core.interfaces import DecodeJob, DecodeResult

_LN_TEN = math.log(10.0)


def decibels_to_nats(decibels: float) -> float:
    """Convert a gap threshold in decibels (`10 log10(LR)`) to natural-log nats."""
    return float(decibels) * _LN_TEN / 10.0


def nats_to_decibels(nats: float) -> float:
    """Convert a natural-log gap threshold in nats to decibels (`10 log10(LR)`)."""
    return float(nats) * 10.0 / _LN_TEN


@dataclasses.dataclass
class KeepEntry:
    """One provisional window entry retained in KeepTable."""

    stream_id: object
    window_id: int
    provisional_flips: tuple[int, ...]
    escalated: bool
    reconciled: bool = False
    delta_applied: tuple[int, ...] | None = None


class KeepTable:
    """Provisional-decision table with XOR-delta repair."""

    def __init__(self, *, max_entries: int = 1024) -> None:
        self.max_entries = max_entries
        self._table: collections.OrderedDict[tuple[object, int], KeepEntry] = (
            collections.OrderedDict()
        )
        self.repairs: int = 0
        self.agreements: int = 0

    def record(
        self,
        stream_id: object,
        window_id: int,
        provisional_flips: tuple[int, ...],
        *,
        escalated: bool,
    ) -> None:
        """Insert or update a provisional decision for `(stream_id, window_id)`."""
        key = (stream_id, window_id)
        self._table[key] = KeepEntry(
            stream_id=stream_id,
            window_id=window_id,
            provisional_flips=provisional_flips,
            escalated=escalated,
        )
        self._table.move_to_end(key)
        while len(self._table) > self.max_entries:
            # Prefer evicting reconciled or non-escalated entries before unreconciled escalated
            # windows so delayed L2 reconciliation never XORs against a missing provisional flip.
            evict_key = next(
                (k for k, e in self._table.items() if not e.escalated or e.reconciled),
                None,
            )
            if evict_key is None:
                break
            self._table.pop(evict_key)

    def reconcile(
        self,
        stream_id: object,
        window_id: int,
        authoritative_flips: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Compute XOR delta between authoritative L2 flips and kept L1 flips."""
        key = (stream_id, window_id)
        entry = self._table.get(key)
        if entry is None:
            return authoritative_flips
        width = max(len(entry.provisional_flips), len(authoritative_flips))
        prov_padded = entry.provisional_flips + (0,) * (width - len(entry.provisional_flips))
        auth_padded = authoritative_flips + (0,) * (width - len(authoritative_flips))
        delta = tuple((int(a) ^ int(b)) & 1 for a, b in zip(prov_padded, auth_padded, strict=True))
        entry.reconciled = True
        entry.delta_applied = delta
        if any(delta):
            self.repairs += 1
        else:
            self.agreements += 1
        return delta

    def discard(self, stream_id: object, window_id: int) -> None:
        """Remove a squashed speculative window entry before re-decoding."""
        self._table.pop((stream_id, window_id), None)

    def __len__(self) -> int:
        return len(self._table)


class FixedThreshold:
    """Escalate if confidence score < `threshold`, non-converged, or timed out.

    Accepts either `threshold` in natural-log nats or `threshold_db` in decibels
    (`10 log10(LR)`, converted via `decibels_to_nats`).
    """

    def __init__(
        self,
        *,
        threshold: float | None = None,
        threshold_db: float | None = None,
        escalate_on_non_converged: bool = True,
        escalate_on_timeout: bool = True,
    ) -> None:
        if threshold is not None and threshold_db is not None:
            raise ValueError("Pass either threshold (nats) or threshold_db (dB), not both")
        if threshold_db is not None:
            self.threshold = decibels_to_nats(threshold_db)
        else:
            self.threshold = 0.0 if threshold is None else float(threshold)
        self.escalate_on_non_converged = escalate_on_non_converged
        self.escalate_on_timeout = escalate_on_timeout
        self.decisions: int = 0
        self.escalations: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative decision and escalation counters."""
        self.decisions = 0
        self.escalations = 0

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        """Return True when downstream escalation is warranted."""
        del job, now
        self.decisions += 1
        if result.escalated:
            self.escalations += 1
            return True
        if self.escalate_on_timeout and result.timed_out:
            self.escalations += 1
            return True
        if self.escalate_on_non_converged and not result.converged:
            self.escalations += 1
            return True
        if result.confidence is not None and result.confidence.score < self.threshold:
            self.escalations += 1
            return True
        return False


class OnlineThreshold:
    """Toshio et al. (2510.25222) IPW online threshold controller + Theorem 1 cap.

    Maintains a dynamic confidence threshold `threshold` targeting an escalation
    rate bounded by `max_escalation_rate` (Theorem 1 stability bound
    `mu_L2 / lambda_L1` with safety margin). With small random probe probability
    `probe_rate`, escalates high-confidence windows to obtain unbiased Inverse
    Propensity Weighted (IPW, Eq. 4) estimates of the unescalated disagreement
    rate without running L2 on every window.
    """

    def __init__(
        self,
        *,
        initial_threshold: float = 2.0,
        target_rate: float = 0.05,
        max_escalation_rate: float = 0.25,
        step_size: float = 0.1,
        probe_rate: float = 0.01,
        window_size: int = 200,
        seed: int = 0,
    ) -> None:
        if not (0.0 <= target_rate <= 1.0):
            raise ValueError(f"target_rate must be in [0, 1], got {target_rate!r}")
        if not (0.0 < max_escalation_rate <= 1.0):
            raise ValueError(f"max_escalation_rate must be in (0, 1], got {max_escalation_rate!r}")
        if not (0.0 <= probe_rate <= 1.0):
            raise ValueError(f"probe_rate must be in [0, 1], got {probe_rate!r}")
        self.threshold = initial_threshold
        self._initial_threshold = initial_threshold
        self.target_rate = min(target_rate, max_escalation_rate)
        self.max_escalation_rate = max_escalation_rate
        self.step_size = step_size
        self.probe_rate = probe_rate
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self._recent_escalations: collections.deque[int] = collections.deque(
            maxlen=max(1, window_size)
        )
        self._ipw_num: float = 0.0
        self._ipw_den: int = 0
        self.last_propensity: float = 1.0
        self.decisions: int = 0
        self.escalations: int = 0
        self.probes: int = 0

    def reset_stats(self) -> None:
        """Reset dynamic threshold, IPW accumulators, and RNG for idempotent runs."""
        self.threshold = self._initial_threshold
        self._rng = np.random.default_rng(self._seed)
        self._recent_escalations.clear()
        self._ipw_num = 0.0
        self._ipw_den = 0
        self.last_propensity = 1.0
        self.decisions = 0
        self.escalations = 0
        self.probes = 0

    @property
    def empirical_escalation_rate(self) -> float:
        """Sliding-window empirical escalation fraction."""
        if not self._recent_escalations:
            return 0.0
        return sum(self._recent_escalations) / len(self._recent_escalations)

    @property
    def ipw_disagreement_estimate(self) -> float:
        """Toshio Eq. (4) IPW estimate of unescalated L1/L2 disagreement rate."""
        if self._ipw_den == 0:
            return 0.0
        return self._ipw_num / self._ipw_den

    def observe_outcome(
        self,
        *,
        escalated: bool,
        probed: bool,
        disagreed: bool,
    ) -> None:
        """Update IPW disagreement estimator (Eq. 4) after L2 returns."""
        self._ipw_den += 1
        if probed and self.probe_rate > 0.0:
            if disagreed:
                self._ipw_num += 1.0 / self.probe_rate
        elif escalated and disagreed:
            # Already escalated deterministically -> contributes 0 to unescalated miss rate
            pass

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        """Decide escalation and adapt threshold while respecting Theorem 1 cap."""
        del job, now
        self.decisions += 1

        score = (
            result.confidence.score
            if result.confidence is not None
            else (0.0 if not result.converged else float("inf"))
        )

        # Theorem 1 rate cap: if sliding-window rate exceeds cap, pull threshold down
        cur_rate = self.empirical_escalation_rate
        capped = len(self._recent_escalations) >= 20 and cur_rate >= self.max_escalation_rate

        natural_esc = (
            result.escalated or result.timed_out or not result.converged or score < self.threshold
        )

        probed = False
        if capped and result.converged and not result.timed_out:
            escalate = False
            self.last_propensity = 0.0
        elif natural_esc:
            escalate = True
            self.last_propensity = 1.0
        elif self.probe_rate > 0.0 and float(self._rng.random()) < self.probe_rate:
            escalate = True
            probed = True
            self.probes += 1
            self.last_propensity = self.probe_rate
        else:
            escalate = False
            self.last_propensity = 0.0

        self._recent_escalations.append(1 if escalate else 0)
        if escalate:
            self.escalations += 1

        # Stochastic approximation update toward target_rate (excluding random probes).
        # When Theorem 1 rate-capped (`capped=True`), treat the suppressed demand as
        # excess escalation so threshold is strictly pulled DOWN rather than raised.
        if not probed:
            observed = 1.0 if (escalate or capped) else 0.0
            err = self.target_rate - observed
            self.threshold = max(0.0, self.threshold + self.step_size * err)

        return escalate


class DeadlinePolicy:
    """DART-Q (2605.09142) deadline/slack-aware escalation policy.

    Avoids escalating if remaining deadline slack is insufficient for L2, or
    escalates only when non-converged/low-confidence AND slack >= `min_slack_ticks`.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.0,
        min_slack_ticks: int = 0,
    ) -> None:
        self.threshold = threshold
        self.min_slack_ticks = min_slack_ticks
        self.decisions: int = 0
        self.escalations: int = 0
        self.deadline_sheds: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative decision, escalation, and deadline-shed counters."""
        self.decisions = 0
        self.escalations = 0
        self.deadline_sheds = 0

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        """Escalate when L1 needs help and sufficient deadline slack remains."""
        self.decisions += 1
        wants = (
            result.escalated
            or result.timed_out
            or not result.converged
            or (result.confidence is not None and result.confidence.score < self.threshold)
        )
        if not wants:
            return False
        if job.deadline_ticks is not None:
            slack = job.deadline_ticks - now
            if slack < self.min_slack_ticks:
                self.deadline_sheds += 1
                return False
        self.escalations += 1
        return True
