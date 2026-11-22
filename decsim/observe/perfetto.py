"""Optional Perfetto / Chrome Trace Event Format exporter (`Observer` plugin)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from decsim.engine import ticks_to_us


class PerfettoTraceObserver:
    """Records simulation events into Chrome/Perfetto JSON trace format.

    Open the exported `.json` file directly in https://ui.perfetto.dev to
    inspect per-patch syndrome rounds, L1/L2/L3 decodes, escalations, and
    Pauli-frame barriers on a microsecond timeline.
    """

    def __init__(self, *, max_events: int = 50_000) -> None:
        self.max_events = max_events
        self._events: list[dict[str, Any]] = []
        self._tid_map: dict[str, int] = {}

    def _tid_for(self, lane: str) -> int:
        if lane not in self._tid_map:
            self._tid_map[lane] = len(self._tid_map) + 1
        return self._tid_map[lane]

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        """Record one timestamped simulation event (duration `dur_ticks` -> X span)."""
        if len(self._events) >= self.max_events:
            return
        lane = str(data.get("tier", data.get("lane", "system")))
        tid = self._tid_for(lane)
        ts_us = ticks_to_us(tick)
        dur_ticks = data.get("dur_ticks")
        if dur_ticks is not None:
            self._events.append(
                {
                    "name": kind,
                    "cat": lane,
                    "ph": "X",
                    "ts": ts_us,
                    "dur": ticks_to_us(int(dur_ticks)),
                    "pid": 1,
                    "tid": tid,
                    "args": {
                        k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))
                    },
                }
            )
        else:
            self._events.append(
                {
                    "name": kind,
                    "cat": lane,
                    "ph": "i",
                    "s": "t",
                    "ts": ts_us,
                    "pid": 1,
                    "tid": tid,
                    "args": {
                        k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))
                    },
                }
            )

    @property
    def events(self) -> list[dict[str, Any]]:
        """List of recorded Chrome/Perfetto trace event dicts."""
        return self._events

    def to_dict(self) -> dict[str, Any]:
        """Return the complete Perfetto JSON document dictionary."""
        return {"traceEvents": list(self._events), "displayTimeUnit": "ns"}

    def write_json(self, path: str | Path) -> Path:
        """Write Perfetto trace JSON to `path`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p
