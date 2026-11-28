"""Chiu-Jain (1989) AIMD congestion control, Jain fairness index, and AimdThreshold."""

from __future__ import annotations

from collections.abc import Sequence

from decsim.core.interfaces import CongestionSignal, DecodeJob, DecodeResult


def jain_fairness_index(allocations: Sequence[float]) -> float:
    """Compute Jain's fairness index J(x) = (sum x_i)^2 / (n * sum x_i^2) in [1/n, 1]."""
    n = len(allocations)
    if n == 0:
        return 1.0
    s1 = sum(allocations)
    s2 = sum(x * x for x in allocations)
    if s2 == 0.0:
        return 1.0
    return (s1 * s1) / (n * s2)


class AimdController:
    """Chiu-Jain (1989) Additive-Increase Multiplicative-Decrease rate controller.

    When multiple streams share a bottleneck link or L2 decoder pool and receive
    synchronous binary congestion feedback (`congested=True/False`), AIMD
    converges monotonically to equal fair share (Jain's index -> 1.0).
    """

    def __init__(
        self,
        *,
        initial_rate: float = 1.0,
        alpha: float = 0.1,
        beta: float = 0.5,
        min_rate: float = 0.01,
        max_rate: float = 100.0,
    ) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha!r}")
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta!r}")
        self.rate = initial_rate
        self._initial_rate = initial_rate
        self.alpha = alpha
        self.beta = beta
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.increases: int = 0
        self.decreases: int = 0

    def reset_stats(self) -> None:
        """Reset rate and AI/MD step counters to initial state."""
        self.rate = self._initial_rate
        self.increases = 0
        self.decreases = 0

    def step(self, *, congested: bool) -> float:
        """Apply one AIMD update step and return the updated rate."""
        if congested:
            self.rate = max(self.min_rate, self.rate * self.beta)
            self.decreases += 1
        else:
            self.rate = min(self.max_rate, self.rate + self.alpha)
            self.increases += 1
        return self.rate

    def on_signal(self, signal: CongestionSignal | None) -> float:
        """React to an AQM CongestionSignal (None -> AI, drop/ecn_mark -> MD)."""
        congested = signal is not None and signal.kind in ("ecn_mark", "drop")
        return self.step(congested=congested)


class AimdThreshold:
    """EscalationPolicy whose confidence threshold is governed by AIMD feedback.

    High threshold -> more escalations; on downstream congestion (ECN mark or
    queue drop), multiplicatively reduces threshold to shed escalation load;
    otherwise additively raises threshold toward maximum accuracy.
    """

    def __init__(
        self,
        *,
        initial_threshold: float = 2.0,
        alpha: float = 0.05,
        beta: float = 0.5,
        min_threshold: float = 0.0,
        max_threshold: float = 10.0,
    ) -> None:
        self._ctrl = AimdController(
            initial_rate=max(1e-6, initial_threshold),
            alpha=alpha,
            beta=beta,
            min_rate=max(0.0, min_threshold),
            max_rate=max_threshold,
        )
        self.decisions: int = 0
        self.escalations: int = 0

    def reset_stats(self) -> None:
        """Reset AIMD threshold and decision counters for idempotent runs."""
        self._ctrl.reset_stats()
        self.decisions = 0
        self.escalations = 0

    @property
    def threshold(self) -> float:
        """Current AIMD-controlled confidence threshold."""
        return self._ctrl.rate

    def on_congestion(self, signal: CongestionSignal | None) -> float:
        """Update threshold from downstream AQM / queue congestion signal."""
        return self._ctrl.on_signal(signal)

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        """Escalate when non-converged/timed out or confidence < AIMD threshold."""
        del job, now
        self.decisions += 1
        if result.escalated or result.timed_out or not result.converged:
            self.escalations += 1
            return True
        if result.confidence is not None and result.confidence.score < self.threshold:
            self.escalations += 1
            return True
        return False
