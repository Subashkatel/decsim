"""Synthetic traffic drivers & closed-loop `TraceRecorder` for standalone benches.

Implements the "Record Once Closed-Loop -> Sweep Fast Open-Loop" workflow:
- PeriodicDriver: fixed-period arrivals (e.g. 1.0 us QPU stabilizer rounds)
- PoissonDriver: memoryless exponential inter-arrival process
- OnOffBurstDriver: correlated bursty arrivals (cosmic rays / surgery bursts)
- HeavyTailConsumer: bimodal / Pareto service-time generator
- TraceRecorder: Observer that captures real closed-loop `System` events
- RecordedTraceDriver: replays a `TraceRecorder` into any standalone bench
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np

from decsim.core.engine import us_to_ticks


@dataclasses.dataclass(frozen=True)
class ArrivalEvent:
    """Generic arrival record consumed by BufferBench, LinkBench, and QueueBench."""

    seq_id: int
    stream_id: Any
    arrival_ticks: int
    size_bits: int
    deadline_ticks: int | None = None
    defect_weight: int = 0
    service_ticks: int | None = None
    is_critical: bool = False
    is_auxiliary: bool = False
    speculation_depth: int = 0


def _build_event(
    seq_id: int,
    *,
    num_streams: int,
    arrival_ticks: int,
    size_bits: int,
    deadline_offset_ticks: int | None = None,
    defect_weight: int = 0,
    is_critical: bool = False,
) -> ArrivalEvent:
    dl = arrival_ticks + deadline_offset_ticks if deadline_offset_ticks is not None else None
    return ArrivalEvent(
        seq_id=seq_id,
        stream_id=f"S{seq_id % num_streams}",
        arrival_ticks=arrival_ticks,
        size_bits=size_bits,
        deadline_ticks=dl,
        defect_weight=defect_weight,
        is_critical=is_critical,
    )


class PeriodicDriver:
    """Deterministic periodic traffic generator (e.g. superconducting 1 us rounds)."""

    def __init__(
        self,
        *,
        count: int = 200,
        period_ticks: int | None = None,
        period_us: float = 1.0,
        size_bits: int = 256,
        num_streams: int = 1,
        deadline_offset_ticks: int | None = None,
    ) -> None:
        self.count = count
        self.period_ticks = period_ticks if period_ticks is not None else us_to_ticks(period_us)
        self.size_bits = size_bits
        self.num_streams = max(1, num_streams)
        self.deadline_offset_ticks = deadline_offset_ticks

    def generate(self) -> list[ArrivalEvent]:
        """Generate `count` periodic arrival events."""
        return [
            _build_event(
                i,
                num_streams=self.num_streams,
                arrival_ticks=i * self.period_ticks,
                size_bits=self.size_bits,
                deadline_offset_ticks=self.deadline_offset_ticks,
                is_critical=(i % 4 == 0),
            )
            for i in range(self.count)
        ]


class PoissonDriver:
    """Poisson arrival process with mean rate `rate_per_us`."""

    def __init__(
        self,
        *,
        count: int = 500,
        rate_per_us: float = 0.5,
        size_bits: int = 256,
        num_streams: int = 1,
        deadline_offset_ticks: int | None = None,
        seed: int = 0,
    ) -> None:
        if rate_per_us <= 0:
            raise ValueError("rate_per_us must be > 0")
        self.count = count
        self.rate_per_us = rate_per_us
        self.size_bits = size_bits
        self.num_streams = max(1, num_streams)
        self.deadline_offset_ticks = deadline_offset_ticks
        self.seed = seed

    def generate(self) -> list[ArrivalEvent]:
        """Generate `count` Poisson arrival events."""
        rng = np.random.default_rng(self.seed)
        inters = rng.exponential(scale=1.0 / self.rate_per_us, size=self.count)
        t = 0
        events: list[ArrivalEvent] = []
        for i, dt_us in enumerate(inters):
            t += us_to_ticks(float(dt_us))
            events.append(
                _build_event(
                    i,
                    num_streams=self.num_streams,
                    arrival_ticks=t,
                    size_bits=self.size_bits,
                    deadline_offset_ticks=self.deadline_offset_ticks,
                    is_critical=(i % 5 == 0),
                )
            )
        return events


class OnOffBurstDriver:
    """Markov ON/OFF burst traffic generator (e.g. cosmic-ray or surgery bursts)."""

    def __init__(
        self,
        *,
        count: int = 400,
        on_period_us: float = 0.4,
        burst_length: int = 20,
        off_gap_us: float = 25.0,
        size_bits: int = 512,
        num_streams: int = 2,
        seed: int = 0,
    ) -> None:
        self.count = count
        self.on_period_us = on_period_us
        self.burst_length = max(1, burst_length)
        self.off_gap_us = off_gap_us
        self.size_bits = size_bits
        self.num_streams = max(1, num_streams)
        self.seed = seed

    def generate(self) -> list[ArrivalEvent]:
        """Generate alternating dense bursts and quiet idle gaps."""
        rng = np.random.default_rng(self.seed)
        t = 0
        events: list[ArrivalEvent] = []
        for i in range(self.count):
            if i > 0 and i % self.burst_length == 0:
                t += us_to_ticks(float(rng.exponential(self.off_gap_us)))
            else:
                t += us_to_ticks(self.on_period_us)
            events.append(
                _build_event(
                    i,
                    num_streams=self.num_streams,
                    arrival_ticks=t,
                    size_bits=self.size_bits,
                    defect_weight=int(rng.integers(1, 12)),
                    is_critical=(i % self.burst_length == 0),
                )
            )
        return events


class HeavyTailConsumer:
    """Bimodal / heavy-tail service-time sampler for buffer & queue stress tests."""

    def __init__(
        self,
        *,
        fast_us: float = 0.8,
        tail_us: float = 12.0,
        tail_prob: float = 0.05,
        seed: int = 0,
    ) -> None:
        if not (0.0 <= tail_prob <= 1.0):
            raise ValueError("tail_prob must be in [0, 1]")
        self.fast_ticks = us_to_ticks(fast_us)
        self.tail_ticks = us_to_ticks(tail_us)
        self.tail_prob = tail_prob
        self._rng = np.random.default_rng(seed)

    def __call__(self, event: ArrivalEvent) -> int:
        """Sample service duration in ticks for `event`."""
        del event
        if float(self._rng.random()) < self.tail_prob:
            return self.tail_ticks
        return self.fast_ticks


class TraceRecorder:
    """Observer capturing real closed-loop `System` events for open-loop sweeps.

    Automatically assigns monotonic timestamps across multi-shot `System.run()`
    calls so replaying a recorded trace into `BufferBench`, `LinkBench`, or
    `QueueBench` never piles multiple shots on top of `t = 0`.
    """

    def __init__(
        self, *, event_kind: str = "window_complete", inter_shot_gap_ticks: int = 1_000_000
    ) -> None:
        self.event_kind = event_kind
        self.inter_shot_gap_ticks = max(1, inter_shot_gap_ticks)
        self.records: list[ArrivalEvent] = []
        self._seq: int = 0
        self._last_shot: int | None = None
        self._last_tick: int = -1
        self._shot_offset: int = 0
        self._max_tick_in_shot: int = 0

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        """Capture matching events into portable `ArrivalEvent` records."""
        if self.event_kind.endswith("*"):
            if not kind.startswith(self.event_kind[:-1]):
                return
        elif kind != self.event_kind:
            return

        shot = data.get("shot")
        if shot is not None:
            shot_i = int(shot)
            if self._last_shot is not None and shot_i != self._last_shot:
                self._shot_offset += self._max_tick_in_shot + self.inter_shot_gap_ticks
                self._max_tick_in_shot = 0
            self._last_shot = shot_i
        elif tick < self._last_tick:
            self._shot_offset += self._max_tick_in_shot + self.inter_shot_gap_ticks
            self._max_tick_in_shot = 0

        self._last_tick = tick
        if tick > self._max_tick_in_shot:
            self._max_tick_in_shot = tick

        self._seq += 1
        dur = int(data.get("dur_ticks", 0))
        if dur == 0 and "latency_us" in data:
            dur = us_to_ticks(float(data["latency_us"]))
        self.records.append(
            ArrivalEvent(
                seq_id=self._seq,
                stream_id=data.get("patch", data.get("tier", "P0")),
                arrival_ticks=self._shot_offset + tick,
                size_bits=int(data.get("size_bits", 256)),
                service_ticks=dur if dur > 0 else None,
            )
        )


class RecordedTraceDriver:
    """Replays captured `TraceRecorder` events into any standalone micro-bench."""

    def __init__(self, records: Sequence[ArrivalEvent]) -> None:
        self._records = sorted(records, key=lambda r: (r.arrival_ticks, r.seq_id))

    def generate(self) -> list[ArrivalEvent]:
        """Return recorded events sorted by timestamp."""
        return list(self._records)
