"""Magic-state distillation and cultivation factories (15-to-1, MultiLevel, GP|T>-S).

Implements:
- InfiniteFactory: ideal zero-stall magic-state source for ablations.
- Distillation15To1: classic 15-to-1 Bravyi-Kitaev distillation (`p_out = 35 p^3`).
- MultiLevelDistillation: multi-stage stacked distillation cascade.
- GapPricedCultivator: GP|T>-S (`arXiv:2610.19299`) gap-post-selected magic-state
  cultivation trading complementary-gap threshold for fidelity vs acceptance rate.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class MagicStateOutcome:
    """Result of requesting one magic state from a factory."""

    ready_tick: int
    wait_ticks: int
    output_error_rate: float
    accepted: bool
    attempts: int = 1
    error_injected: bool | None = None
    complementary_gap: float | None = None
    source_id: str | None = None
    metadata: dict[str, Any] | None = None


@functools.lru_cache(maxsize=128)
def _factory_accepted_kwargs(func: Any) -> tuple[frozenset[str], bool]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return frozenset(), False
    names: set[str] = set()
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(param.name)
    return frozenset(names), has_var_kw


def invoke_request_state(
    factory: Any,
    now: int,
    *,
    patch_id: Any = None,
    patch_ids: tuple[Any, ...] | None = None,
    zone_name: str | None = None,
    target_error_rate: float | None = None,
    decoder_lag_ticks: int = 0,
    barrier_round: int | None = None,
    window_id: int | None = None,
    distance: int | None = None,
) -> MagicStateOutcome:
    """Invoke `factory.request_state` passing only kwargs accepted by its signature."""
    fn = factory.request_state
    key_fn = getattr(fn, "__func__", fn)
    accepted, has_var_kw = _factory_accepted_kwargs(key_fn)
    optional_names = {
        "patch_id",
        "patch_ids",
        "zone_name",
        "target_error_rate",
        "decoder_lag_ticks",
        "barrier_round",
        "context",
    }
    if not has_var_kw and not (accepted & optional_names):
        return fn(now)
    kwargs: dict[str, Any] = {
        "patch_id": patch_id,
        "patch_ids": patch_ids,
        "zone_name": zone_name,
        "target_error_rate": target_error_rate,
        "decoder_lag_ticks": decoder_lag_ticks,
        "barrier_round": barrier_round,
    }
    if has_var_kw or "context" in accepted:
        kwargs["context"] = {
            "barrier_round": barrier_round,
            "window_id": window_id,
            "distance": distance,
        }
    if has_var_kw:
        return fn(now, **kwargs)
    return fn(now, **{k: v for k, v in kwargs.items() if k in accepted})


class InfiniteFactory:
    """Unbounded zero-wait magic-state factory."""

    def __init__(self, *, output_error_rate: float = 1e-12) -> None:
        self.output_error_rate = output_error_rate
        self.states_consumed: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative consumption counter."""
        self.states_consumed = 0

    def peek_available(self, now: int, *, zone_name: str | None = None) -> int | None:
        """Return `None` indicating unbounded immediate availability."""
        del now, zone_name
        return None

    def request_state(self, now: int) -> MagicStateOutcome:
        """Return a ready magic state immediately at `now`."""
        self.states_consumed += 1
        return MagicStateOutcome(
            ready_tick=now,
            wait_ticks=0,
            output_error_rate=self.output_error_rate,
            accepted=True,
            attempts=1,
        )


class Distillation15To1:
    """15-to-1 Bravyi-Kitaev magic-state distillation factory.

    Output error rate scales as `p_out = 35 * p_in^3` with per-attempt
    acceptance probability `p_accept = max(0, 1 - 15 * p_in)`. Maintains a
    finite output buffer of pre-distilled states; if empty, consumer stalls
    until the next distillation cycle succeeds.
    """

    def __init__(
        self,
        *,
        p_in: float = 1e-3,
        cycle_ticks: int = 15_000_000,
        buffer_capacity: int = 4,
        initial_states: int = 2,
        seed: int = 0,
    ) -> None:
        if not (0.0 < p_in < 1.0 / 15.0):
            raise ValueError(f"p_in must be in (0, 1/15), got {p_in!r}")
        if cycle_ticks <= 0:
            raise ValueError("cycle_ticks must be > 0")
        self.p_in = p_in
        self.cycle_ticks = cycle_ticks
        self.buffer_capacity = max(1, buffer_capacity)
        self._initial_states = min(self.buffer_capacity, max(0, initial_states))
        self.ready_states = self._initial_states
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._last_prod_tick: int = 0
        self.states_produced: int = self.ready_states
        self.states_consumed: int = 0
        self.failed_attempts: int = 0
        self.total_wait_ticks: int = 0

    def reset_for_shot(self) -> None:
        """Reset per-shot distillation clock & buffer level between shots."""
        self._last_prod_tick = 0
        self.ready_states = self._initial_states

    def peek_available(self, now: int, *, zone_name: str | None = None) -> int:
        """Return currently buffered ready states (non-blocking `CheckMagic` probe)."""
        del now, zone_name
        return int(self.ready_states)

    def reset_stats(self) -> None:
        """Reset distillation RNG, buffer level, and cumulative counters."""
        self.reset_for_shot()
        self._rng = np.random.default_rng(self._seed)
        self.states_produced = self.ready_states
        self.states_consumed = 0
        self.failed_attempts = 0
        self.total_wait_ticks = 0

    @property
    def output_error_rate(self) -> float:
        """Leading-order 15-to-1 output logical error rate `35 * p_in^3`."""
        return min(1.0, 35.0 * (self.p_in**3))

    @property
    def acceptance_probability(self) -> float:
        """Probability that one 15-to-1 distillation attempt passes syndrome check."""
        return max(0.0, 1.0 - 15.0 * self.p_in)

    def _refill_until(self, now: int) -> None:
        while (
            self.ready_states < self.buffer_capacity
            and self._last_prod_tick + self.cycle_ticks <= now
        ):
            self._last_prod_tick += self.cycle_ticks
            if float(self._rng.random()) < self.acceptance_probability:
                self.ready_states += 1
                self.states_produced += 1
            else:
                self.failed_attempts += 1

    def request_state(self, now: int) -> MagicStateOutcome:
        """Consume a ready magic state or stall until one finishes distillation."""
        self._refill_until(now)
        if self.ready_states > 0:
            self.ready_states -= 1
            self.states_consumed += 1
            return MagicStateOutcome(
                ready_tick=now,
                wait_ticks=0,
                output_error_rate=self.output_error_rate,
                accepted=True,
                attempts=1,
            )

        # Produce on demand until accepted
        t = max(now, self._last_prod_tick)
        attempts = 0
        while True:
            t += self.cycle_ticks
            attempts += 1
            if float(self._rng.random()) < self.acceptance_probability:
                self._last_prod_tick = t
                self.states_produced += 1
                self.states_consumed += 1
                wait = t - now
                self.total_wait_ticks += wait
                return MagicStateOutcome(
                    ready_tick=t,
                    wait_ticks=wait,
                    output_error_rate=self.output_error_rate,
                    accepted=True,
                    attempts=attempts,
                )
            self.failed_attempts += 1


class MultiLevelDistillation:
    """Stacked L-level 15-to-1 distillation cascade."""

    def __init__(
        self,
        *,
        p_in: float = 1e-3,
        levels: int = 2,
        level_cycle_ticks: int = 15_000_000,
        seed: int = 0,
    ) -> None:
        if levels <= 0:
            raise ValueError("levels must be >= 1")
        self.p_in = p_in
        self.levels = levels
        self.level_cycle_ticks = level_cycle_ticks
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.states_consumed: int = 0
        self.total_wait_ticks: int = 0

    def reset_stats(self) -> None:
        """Reset distillation RNG and cumulative counters."""
        self._rng = np.random.default_rng(self._seed)
        self.states_consumed = 0
        self.total_wait_ticks = 0

    @property
    def output_error_rate(self) -> float:
        """Cascaded output error rate after `levels` rounds of 15-to-1."""
        p = self.p_in
        for _ in range(self.levels):
            p = min(1.0, 35.0 * (p**3))
        return p

    @property
    def acceptance_probability(self) -> float:
        """Combined probability all `levels` pass on first attempt."""
        p = self.p_in
        acc = 1.0
        for _ in range(self.levels):
            acc *= max(0.0, 1.0 - 15.0 * p)
            p = min(1.0, 35.0 * (p**3))
        return acc

    def request_state(self, now: int) -> MagicStateOutcome:
        """Request one multi-level distilled state at `now`."""
        p_acc = max(1e-6, self.acceptance_probability)
        attempts = 1
        while float(self._rng.random()) >= p_acc:
            attempts += 1
        wait = attempts * self.levels * self.level_cycle_ticks
        self.states_consumed += 1
        self.total_wait_ticks += wait
        return MagicStateOutcome(
            ready_tick=now + wait,
            wait_ticks=wait,
            output_error_rate=self.output_error_rate,
            accepted=True,
            attempts=attempts,
        )


class GapPricedCultivator:
    """GP|T>-S (`arXiv:2610.19299`) gap-post-selected magic-state cultivator.

    Cultivates a magic state in `cultivation_ticks` and post-selects on the
    complementary gap `g >= gap_threshold`:
    - Raising `gap_threshold` exponentially suppresses output error rate
      `p_out(tau) = base_error * exp(-error_slope * tau)`
    - While decreasing acceptance probability
      `p_accept(tau) = base_accept * exp(-reject_slope * tau)`.
    """

    def __init__(
        self,
        *,
        gap_threshold: float = 2.0,
        base_error: float = 2e-3,
        error_slope: float = 1.6,
        base_accept: float = 0.85,
        reject_slope: float = 0.35,
        cultivation_ticks: int = 5_000_000,
        seed: int = 0,
    ) -> None:
        if gap_threshold < 0.0:
            raise ValueError(f"gap_threshold must be >= 0, got {gap_threshold!r}")
        self.gap_threshold = gap_threshold
        self.base_error = base_error
        self.error_slope = error_slope
        self.base_accept = base_accept
        self.reject_slope = reject_slope
        self.cultivation_ticks = cultivation_ticks
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.states_consumed: int = 0
        self.rejected_attempts: int = 0
        self.total_wait_ticks: int = 0

    def reset_stats(self) -> None:
        """Reset cultivator RNG and cumulative counters."""
        self._rng = np.random.default_rng(self._seed)
        self.states_consumed = 0
        self.rejected_attempts = 0
        self.total_wait_ticks = 0

    @property
    def output_error_rate(self) -> float:
        """Gap-post-selected output error rate at current `gap_threshold`."""
        return min(1.0, self.base_error * math.exp(-self.error_slope * self.gap_threshold))

    @property
    def acceptance_probability(self) -> float:
        """Post-selection acceptance probability at current `gap_threshold`."""
        return min(
            1.0,
            max(
                1e-6,
                self.base_accept * math.exp(-self.reject_slope * self.gap_threshold),
            ),
        )

    def expected_ticks_per_state(self) -> float:
        """Expected cultivation time per accepted magic state."""
        return self.cultivation_ticks / self.acceptance_probability

    def request_state(
        self,
        now: int,
        *,
        observed_gap: float | None = None,
    ) -> MagicStateOutcome:
        """Cultivate until post-selection passes (or evaluate `observed_gap`)."""
        if observed_gap is not None:
            accepted = observed_gap >= self.gap_threshold
            if accepted:
                self.states_consumed += 1
            else:
                self.rejected_attempts += 1
            return MagicStateOutcome(
                ready_tick=now + self.cultivation_ticks,
                wait_ticks=self.cultivation_ticks,
                output_error_rate=self.output_error_rate,
                accepted=accepted,
                attempts=1,
            )

        p_acc = self.acceptance_probability
        attempts = 1
        while float(self._rng.random()) >= p_acc:
            self.rejected_attempts += 1
            attempts += 1
        wait = attempts * self.cultivation_ticks
        self.states_consumed += 1
        self.total_wait_ticks += wait
        return MagicStateOutcome(
            ready_tick=now + wait,
            wait_ticks=wait,
            output_error_rate=self.output_error_rate,
            accepted=True,
            attempts=attempts,
        )
