"""Active Queue Management (AQM) policies for syndrome & escalation queues.

Implements:
- NoAQM: pass-through (never marks or drops)
- TailDrop: drops or ECN-marks once occupancy reaches a threshold
- PIE: Proportional Integral controller Enhanced (RFC 8033)
- CoDel: Controlled Delay (RFC 8289)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from decsim.engine import us_to_ticks
from decsim.interfaces import CongestionSignal


class NoAQM:
    """Pass-through AQM policy that never drops or ECN-marks."""

    def reset(self) -> None:
        """Reset per-shot internal state."""

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        """Never act on enqueue."""
        del item, now, occupancy, capacity
        return None

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        """Never act on dequeue."""
        del item, now, enqueue_tick, occupancy
        return None


class TailDrop:
    """Threshold drop or ECN marking when buffer occupancy reaches a fraction."""

    def __init__(
        self,
        *,
        mark_fraction: float | None = None,
        ecn_mode: bool = False,
    ) -> None:
        if mark_fraction is not None and not (0.0 < mark_fraction <= 1.0):
            raise ValueError(f"mark_fraction must be in (0, 1], got {mark_fraction!r}")
        self.mark_fraction = mark_fraction
        self.ecn_mode = ecn_mode
        self.drops: int = 0
        self.marks: int = 0

    def reset(self) -> None:
        """Reset per-shot internal state (counters preserved)."""

    def reset_stats(self) -> None:
        """Reset cumulative drop/mark counters for idempotent runs."""
        self.reset()
        self.drops = 0
        self.marks = 0

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        """Drop at capacity or ECN-mark above `mark_fraction`."""
        flow_id = getattr(item, "stream_id", getattr(item, "flow_id", 0))
        if occupancy >= capacity:
            self.drops += 1
            return CongestionSignal(tick=now, flow_id=flow_id, kind="drop", occupancy=occupancy)
        if self.mark_fraction is not None and capacity > 0:
            if occupancy / capacity >= self.mark_fraction:
                if self.ecn_mode:
                    self.marks += 1
                    return CongestionSignal(
                        tick=now, flow_id=flow_id, kind="ecn_mark", occupancy=occupancy
                    )
                self.drops += 1
                return CongestionSignal(tick=now, flow_id=flow_id, kind="drop", occupancy=occupancy)
        return None

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        """TailDrop does not act on dequeue."""
        del item, now, enqueue_tick, occupancy
        return None


class PIE:
    """Proportional Integral controller Enhanced (RFC 8033).

    Maintains a drop/ECN probability `p` updated every `t_update_ticks` from
    current and previous queueing delay relative to `qdelay_ref_ticks`:
        delta = alpha * (qdelay - qdelay_ref) + beta * (qdelay - qdelay_old)
    with RFC 8033 auto-tuning step scaling, burst allowance, and idle decay.
    """

    def __init__(
        self,
        *,
        qdelay_ref_ticks: int | None = None,
        t_update_ticks: int | None = None,
        alpha: float = 0.125,
        beta: float = 1.25,
        max_burst_ticks: int | None = None,
        ecn_threshold: float = 0.10,
        ecn_mode: bool = True,
        seed: int = 0,
    ) -> None:
        self.qdelay_ref_ticks = (
            qdelay_ref_ticks if qdelay_ref_ticks is not None else us_to_ticks(15.0)
        )
        self.t_update_ticks = t_update_ticks if t_update_ticks is not None else us_to_ticks(15.0)
        self.alpha = alpha
        self.beta = beta
        self.max_burst_ticks = (
            max_burst_ticks if max_burst_ticks is not None else us_to_ticks(150.0)
        )
        self.ecn_threshold = ecn_threshold
        self.ecn_mode = ecn_mode
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        self.drop_prob: float = 0.0
        self.qdelay_old_ticks: float = 0.0
        self.current_qdelay_ticks: float = 0.0
        self.burst_allowance_ticks: int = self.max_burst_ticks
        self._last_update_tick: int | None = None
        self.drops: int = 0
        self.marks: int = 0
        self.updates: int = 0

    def reset(self) -> None:
        """Reset per-shot PIE timestamps and probability state."""
        self.drop_prob = 0.0
        self.qdelay_old_ticks = 0.0
        self.current_qdelay_ticks = 0.0
        self.burst_allowance_ticks = self.max_burst_ticks
        self._last_update_tick = None

    def reset_stats(self) -> None:
        """Reset PIE state, cumulative counters, and RNG for idempotent runs."""
        self.reset()
        self._rng = np.random.default_rng(self._seed)
        self.drops = 0
        self.marks = 0
        self.updates = 0

    def _scale_delta(self, delta: float) -> float:
        """RFC 8033 Sec. 4.2 auto-tuning scaling of probability step."""
        p = self.drop_prob
        if p < 1e-6:
            return delta / 2048.0
        if p < 1e-5:
            return delta / 512.0
        if p < 1e-4:
            return delta / 128.0
        if p < 1e-3:
            return delta / 32.0
        if p < 1e-2:
            return delta / 8.0
        if p < 1e-1:
            return delta / 2.0
        return delta

    def update_probability(self, now: int, qdelay_ticks: float) -> float:
        """Run one RFC 8033 drop-probability update step."""
        self.current_qdelay_ticks = max(0.0, qdelay_ticks)
        first_update = self._last_update_tick is None
        if first_update:
            self._last_update_tick = now
        assert self._last_update_tick is not None
        elapsed = now - self._last_update_tick
        if elapsed < self.t_update_ticks and not first_update:
            return self.drop_prob
        self._last_update_tick = now
        self.updates += 1

        ref = max(1.0, float(self.qdelay_ref_ticks))
        # Normalize delay error in units of qdelay_ref for scale-invariant QEC ticks
        err_now = (self.current_qdelay_ticks - self.qdelay_ref_ticks) / ref
        err_diff = (self.current_qdelay_ticks - self.qdelay_old_ticks) / ref
        raw_delta = self.alpha * err_now + self.beta * err_diff
        delta = self._scale_delta(raw_delta)

        # RFC 8033 Sec. 4.2: cap upward jump to 0.02 when p >= 0.1
        if self.drop_prob >= 0.1 and delta > 0.02:
            delta = 0.02

        self.drop_prob = min(1.0, max(0.0, self.drop_prob + delta))

        # Idle decay (RFC 8033 Sec. 4.2): decay rapidly if delay stayed tiny
        if (
            self.current_qdelay_ticks < 0.5 * self.qdelay_ref_ticks
            and self.qdelay_old_ticks < 0.5 * self.qdelay_ref_ticks
        ):
            self.drop_prob *= 0.98

        # Burst allowance management (RFC 8033 Sec. 4.4)
        if (
            self.drop_prob == 0.0
            and self.current_qdelay_ticks < 0.5 * self.qdelay_ref_ticks
            and self.qdelay_old_ticks < 0.5 * self.qdelay_ref_ticks
        ):
            self.burst_allowance_ticks = self.max_burst_ticks
        elif self.burst_allowance_ticks > 0:
            self.burst_allowance_ticks = max(0, self.burst_allowance_ticks - self.t_update_ticks)

        self.qdelay_old_ticks = self.current_qdelay_ticks
        return self.drop_prob

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        """Probabilistically ECN-mark or drop on arrival per RFC 8033."""
        del capacity
        flow_id = getattr(item, "stream_id", getattr(item, "flow_id", 0))
        if (
            self.burst_allowance_ticks > 0
            or (self.current_qdelay_ticks < 0.5 * self.qdelay_ref_ticks and self.drop_prob < 0.2)
            or occupancy <= 2
        ):
            return None
        u = float(self._rng.random())
        if u < self.drop_prob:
            if self.ecn_mode and self.drop_prob <= self.ecn_threshold:
                self.marks += 1
                return CongestionSignal(
                    tick=now,
                    flow_id=flow_id,
                    kind="ecn_mark",
                    sojourn_ticks=int(self.current_qdelay_ticks),
                    occupancy=occupancy,
                )
            self.drops += 1
            return CongestionSignal(
                tick=now,
                flow_id=flow_id,
                kind="drop",
                sojourn_ticks=int(self.current_qdelay_ticks),
                occupancy=occupancy,
            )
        return None

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        """Sample sojourn delay on dequeue and update PIE probability."""
        del item, occupancy
        sojourn = max(0, now - enqueue_tick)
        self.update_probability(now, float(sojourn))
        return None


class CoDel:
    """Controlled Delay AQM (RFC 8289).

    Tracks queue sojourn time on dequeue. Once sojourn remains >= `target_ticks`
    for an entire `interval_ticks`, enters dropping/marking state and schedules
    subsequent marks spaced by `interval / sqrt(count)`.
    """

    def __init__(
        self,
        *,
        target_ticks: int | None = None,
        interval_ticks: int | None = None,
        ecn_mode: bool = True,
    ) -> None:
        self.target_ticks = target_ticks if target_ticks is not None else us_to_ticks(5.0)
        self.interval_ticks = interval_ticks if interval_ticks is not None else us_to_ticks(100.0)
        if self.target_ticks <= 0 or self.interval_ticks <= 0:
            raise ValueError("CoDel target_ticks and interval_ticks must be > 0")
        self.ecn_mode = ecn_mode

        self.first_above_time: int = 0
        self.drop_next: int = 0
        self.count: int = 0
        self.last_count: int = 0
        self.dropping: bool = False
        self.drops: int = 0
        self.marks: int = 0

    def reset(self) -> None:
        """Reset per-shot CoDel sojourn and drop-schedule timestamps."""
        self.first_above_time = 0
        self.drop_next = 0
        self.count = 0
        self.last_count = 0
        self.dropping = False

    def reset_stats(self) -> None:
        """Reset CoDel state and cumulative drop/mark counters."""
        self.reset()
        self.drops = 0
        self.marks = 0

    def _control_law(self, t: int) -> int:
        """RFC 8289 Sec. 4.3 control law: t + interval / sqrt(count)."""
        denom = math.sqrt(max(1, self.count))
        return t + max(1, int(round(self.interval_ticks / denom)))

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        """CoDel acts strictly on dequeue; physical overflow is handled by the buffer."""
        del item, now, occupancy, capacity
        return None

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        """Execute RFC 8289 dodequeue sojourn state machine."""
        flow_id = getattr(item, "stream_id", getattr(item, "flow_id", 0))
        sojourn = max(0, now - enqueue_tick)
        ok_to_drop = False

        if sojourn < self.target_ticks or occupancy <= 1:
            self.first_above_time = 0
        else:
            if self.first_above_time == 0:
                self.first_above_time = now + self.interval_ticks
            elif now >= self.first_above_time:
                ok_to_drop = True

        if self.dropping:
            if not ok_to_drop:
                self.dropping = False
                return None
            if now >= self.drop_next:
                self.count += 1
                self.drop_next = self._control_law(self.drop_next)
                kind = "ecn_mark" if self.ecn_mode else "drop"
                if kind == "ecn_mark":
                    self.marks += 1
                else:
                    self.drops += 1
                return CongestionSignal(
                    tick=now,
                    flow_id=flow_id,
                    kind=kind,
                    sojourn_ticks=sojourn,
                    occupancy=occupancy,
                )
            return None

        if ok_to_drop:
            self.dropping = True
            delta = self.count - self.last_count
            if delta > 1 and (now - self.drop_next) < 16 * self.interval_ticks:
                self.count = delta
            else:
                self.count = 1
            self.last_count = self.count
            self.drop_next = self._control_law(now)
            kind = "ecn_mark" if self.ecn_mode else "drop"
            if kind == "ecn_mark":
                self.marks += 1
            else:
                self.drops += 1
            return CongestionSignal(
                tick=now,
                flow_id=flow_id,
                kind=kind,
                sojourn_ticks=sojourn,
                occupancy=occupancy,
            )
        return None
