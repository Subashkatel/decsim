"""Continuous-time discrete-event simulation kernel and clock primitives.

Uses exact integer picoseconds as the simulation tick unit (1 ns = 1,000 ticks,
1 us = 1,000,000 ticks, 1 ms = 1,000,000,000 ticks). Exact integers prevent
floating-point drift on periodic superconducting/FPGA clocks (e.g., 250 MHz,
274 MHz, 1.1 us rounds) while supporting sub-nanosecond fiber sync jitter
(QubiC 2506.09856) and millisecond neutral-atom / trapped-ion QCCD schedules.
"""

from __future__ import annotations

import dataclasses
import heapq
import math
from collections.abc import Callable
from typing import Any

TICKS_PER_NS: int = 1_000
TICKS_PER_US: int = 1_000_000
TICKS_PER_MS: int = 1_000_000_000
TICKS_PER_SEC: int = 1_000_000_000_000


def ns_to_ticks(ns: float) -> int:
    """Convert nanoseconds to integer picosecond ticks."""
    if not math.isfinite(ns) or ns < 0:
        raise ValueError(f"duration in ns must be finite and >= 0, got {ns!r}")
    return int(round(ns * TICKS_PER_NS))


def us_to_ticks(us: float) -> int:
    """Convert microseconds to integer picosecond ticks."""
    if not math.isfinite(us) or us < 0:
        raise ValueError(f"duration in us must be finite and >= 0, got {us!r}")
    return int(round(us * TICKS_PER_US))


def ms_to_ticks(ms: float) -> int:
    """Convert milliseconds to integer picosecond ticks."""
    if not math.isfinite(ms) or ms < 0:
        raise ValueError(f"duration in ms must be finite and >= 0, got {ms!r}")
    return int(round(ms * TICKS_PER_MS))


def ticks_to_ns(ticks: int) -> float:
    """Convert integer picosecond ticks to nanoseconds."""
    return ticks / TICKS_PER_NS


def ticks_to_us(ticks: int) -> float:
    """Convert integer picosecond ticks to microseconds."""
    return ticks / TICKS_PER_US


@dataclasses.dataclass(frozen=True)
class Clock:
    """Synchronous hardware clock domain defined by frequency in MHz."""

    mhz: float
    name: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.mhz) or self.mhz <= 0:
            raise ValueError(f"clock mhz must be finite and > 0, got {self.mhz!r}")

    @property
    def period_ticks(self) -> int:
        """Exact integer picoseconds per clock cycle."""
        return max(1, int(round(TICKS_PER_US / self.mhz)))

    @property
    def period_ns(self) -> float:
        """Clock period in nanoseconds."""
        return 1_000.0 / self.mhz

    def cycles_to_ticks(self, cycles: int) -> int:
        """Convert an integer cycle count to ticks."""
        if cycles < 0:
            raise ValueError(f"cycles must be >= 0, got {cycles!r}")
        return cycles * self.period_ticks

    def ticks_to_edge(self, cycles: int, now: int) -> int:
        """Delay from `now` until `cycles` rising clock edges have elapsed."""
        if cycles <= 0:
            return 0
        period = self.period_ticks
        rem = now % period
        to_first = period - rem if rem else period
        return to_first + (cycles - 1) * period


FRIDGE_CLOCK_250MHZ = Clock(mhz=250.0, name="fridge_250mhz")
ROOM_CLOCK_1GHZ = Clock(mhz=1000.0, name="room_1ghz")


class TraceSource:
    """Zero-overhead pub/sub hook for lightweight observers and trace recorders."""

    __slots__ = ("_listeners",)

    def __init__(self) -> None:
        self._listeners: list[Callable[..., Any]] = []

    def connect(self, callback: Callable[..., Any]) -> None:
        """Subscribe a callback to this event source."""
        self._listeners.append(callback)

    def disconnect(self, callback: Callable[..., Any]) -> None:
        """Unsubscribe a previously connected callback."""
        self._listeners = [cb for cb in self._listeners if cb is not callback]

    def fire(self, *args: Any, **kwargs: Any) -> None:
        """Notify all listeners; fast no-op when unconnected."""
        for listener in self._listeners:
            listener(*args, **kwargs)

    def __bool__(self) -> bool:
        return bool(self._listeners)


@dataclasses.dataclass(order=False)
class Event:
    """One scheduled event inside the discrete-event engine."""

    tick: int
    priority: int
    seq: int
    action: Callable[[], None]
    label: str = ""
    cancelled: bool = False

    def cancel(self) -> None:
        """Mark this event cancelled so it will be skipped when popped."""
        self.cancelled = True


class Engine:
    """Discrete-event simulation engine with deterministic tie-breaking."""

    def __init__(self) -> None:
        self.now: int = 0
        self._seq: int = 0
        self._queue: list[tuple[int, int, int, Event]] = []
        self._events_processed: int = 0

    @property
    def events_processed(self) -> int:
        """Total number of non-cancelled events executed."""
        return self._events_processed

    @property
    def pending_count(self) -> int:
        """Number of events currently in the heap (including cancelled)."""
        return len(self._queue)

    def schedule_in(
        self,
        delay_ticks: int,
        action: Callable[[], None],
        *,
        priority: int = 0,
        label: str = "",
    ) -> Event:
        """Schedule `action` to execute `delay_ticks` from `self.now`."""
        if delay_ticks < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {delay_ticks!r}")
        return self.schedule_at(self.now + delay_ticks, action, priority=priority, label=label)

    def schedule_at(
        self,
        tick: int,
        action: Callable[[], None],
        *,
        priority: int = 0,
        label: str = "",
    ) -> Event:
        """Schedule `action` at absolute timestamp `tick` (>= `self.now`)."""
        if tick < self.now:
            raise ValueError(f"cannot schedule in the past: {tick} < {self.now}")
        self._seq += 1
        event = Event(
            tick=tick,
            priority=priority,
            seq=self._seq,
            action=action,
            label=label,
        )
        heapq.heappush(self._queue, (tick, priority, self._seq, event))
        return event

    def run(
        self,
        *,
        until_ticks: int | None = None,
        max_events: int | None = None,
    ) -> int:
        """Execute events in timestamp order until empty, `until_ticks`, or per-call cap."""
        if max_events is not None and max_events <= 0:
            return self.now
        if until_ticks is not None and until_ticks < self.now:
            return self.now
        processed = 0
        while self._queue:
            tick, _, _, event = self._queue[0]
            if until_ticks is not None and tick > until_ticks:
                self.now = until_ticks
                break
            heapq.heappop(self._queue)
            if event.cancelled:
                continue
            self.now = tick
            self._events_processed += 1
            processed += 1
            event.action()
            if max_events is not None and processed >= max_events:
                break
        return self.now

    def reset(self) -> None:
        """Clear all pending events and reset simulation time to 0."""
        self.now = 0
        self._seq = 0
        self._queue.clear()
        self._events_processed = 0
