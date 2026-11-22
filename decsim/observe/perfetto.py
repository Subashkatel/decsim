"""Enhanced Perfetto / Chrome Trace Event Format exporter (`Observer` plugin).

Zero external dependencies. Open the exported `.json` directly in
https://ui.perfetto.dev to inspect:
- Per-tier decode duration spans (`ph="X"`) and `DecoderChip` microarch sub-spans
  (`fetch`, `compute`, `bank_conflict`, `raw_hazard`, `writeback`)
- Live counter tracks (`ph="C"`) for syndrome buffer occupancy & tier queue depth
- Causal flow arrows (`ph="s"` / `"f"`) tracing `QPU -> Buffer -> L1 -> L2 -> L3 -> PauliFrame`
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from decsim.engine import ticks_to_us


class PerfettoTraceObserver:
    """Records rich Chrome/Perfetto JSON traces with spans, counters, and causal flows."""

    def __init__(self, *, max_events: int = 100_000) -> None:
        self.max_events = max_events
        self._events: list[dict[str, Any]] = []
        self._tid_map: dict[str, int] = {}
        self.truncated_events: int = 0
        self._warned_truncation: bool = False

    def _tid_for(self, lane: str) -> int:
        if lane not in self._tid_map:
            self._tid_map[lane] = len(self._tid_map) + 1
        return self._tid_map[lane]

    def _can_append(self) -> bool:
        if len(self._events) < self.max_events:
            return True
        self.truncated_events += 1
        if not self._warned_truncation:
            self._warned_truncation = True
            warnings.warn(
                f"PerfettoTraceObserver reached max_events={self.max_events}; "
                "subsequent trace events are truncated. Pass a larger max_events to keep all.",
                RuntimeWarning,
                stacklevel=3,
            )
        return False

    def record_counter(self, name: str, tick: int, values: dict[str, int | float]) -> None:
        """Emit a Perfetto counter track sample (`ph='C'`)."""
        if not self._can_append():
            return
        self._events.append(
            {
                "name": name,
                "cat": "counter",
                "ph": "C",
                "ts": ticks_to_us(tick),
                "pid": 1,
                "args": dict(values),
            }
        )

    def record_flow_start(
        self, flow_id: int | str, tick: int, lane: str, name: str = "flow"
    ) -> None:
        """Emit a causal flow arrow start (`ph='s'`)."""
        if not self._can_append():
            return
        self._events.append(
            {
                "name": name,
                "cat": "flow",
                "ph": "s",
                "id": str(flow_id),
                "ts": ticks_to_us(tick),
                "pid": 1,
                "tid": self._tid_for(lane),
            }
        )

    def record_flow_end(self, flow_id: int | str, tick: int, lane: str, name: str = "flow") -> None:
        """Emit a causal flow arrow end (`ph='f'`, enclosing slice binding)."""
        if not self._can_append():
            return
        self._events.append(
            {
                "name": name,
                "cat": "flow",
                "ph": "f",
                "bp": "e",
                "id": str(flow_id),
                "ts": ticks_to_us(tick),
                "pid": 1,
                "tid": self._tid_for(lane),
            }
        )

    def _emit_stage_spans(
        self, tick: int, lane: str, stages: dict[str, int], *, pid: int = 1
    ) -> None:
        """Emit nested `DecoderChip` stage breakdown sub-spans (`ph='X'`)."""
        cur_t = tick
        tid = self._tid_for(f"{lane}_stages")
        for stage_name, dur_t in stages.items():
            if dur_t <= 0 or not self._can_append():
                continue
            self._events.append(
                {
                    "name": stage_name,
                    "cat": f"{lane}:stage",
                    "ph": "X",
                    "ts": ticks_to_us(cur_t),
                    "dur": ticks_to_us(dur_t),
                    "pid": pid,
                    "tid": tid,
                }
            )
            cur_t += dur_t

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        """Handle one timestamped simulation event (spans, counters, flows, chip stages)."""
        if not self._can_append():
            return
        pid = int(data.get("shot", 0)) + 1
        # Counter events: `counter:buffer_occupancy`, `counter:queue_depth`
        if kind.startswith("counter:"):
            c_name = kind.split(":", 1)[1]
            vals = {k: v for k, v in data.items() if isinstance(v, (int, float)) and k != "shot"}
            self._events.append(
                {
                    "name": c_name,
                    "cat": "counter",
                    "ph": "C",
                    "ts": ticks_to_us(tick),
                    "pid": pid,
                    "args": vals,
                }
            )
            return

        # Causal flow arrows: `flow_start` / `flow_end`
        if kind == "flow_start":
            self._events.append(
                {
                    "name": str(data.get("name", "qec_flow")),
                    "cat": "flow",
                    "ph": "s",
                    "id": str(data.get("flow_id", 0)),
                    "ts": ticks_to_us(tick),
                    "pid": pid,
                    "tid": self._tid_for(str(data.get("lane", "system"))),
                }
            )
            return
        if kind == "flow_end":
            self._events.append(
                {
                    "name": str(data.get("name", "qec_flow")),
                    "cat": "flow",
                    "ph": "f",
                    "bp": "e",
                    "id": str(data.get("flow_id", 0)),
                    "ts": ticks_to_us(tick),
                    "pid": pid,
                    "tid": self._tid_for(str(data.get("lane", "system"))),
                }
            )
            return

        lane = str(data.get("tier", data.get("lane", "system")))
        tid = self._tid_for(lane)
        ts_us = ticks_to_us(tick)
        dur_ticks = data.get("dur_ticks")
        scalar_args = {k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))}
        if dur_ticks is not None:
            self._events.append(
                {
                    "name": kind,
                    "cat": lane,
                    "ph": "X",
                    "ts": ts_us,
                    "dur": ticks_to_us(int(dur_ticks)),
                    "pid": pid,
                    "tid": tid,
                    "args": scalar_args,
                }
            )
            stage_ticks = data.get("stage_ticks")
            if isinstance(stage_ticks, dict):
                self._emit_stage_spans(tick, lane, stage_ticks, pid=pid)
        else:
            self._events.append(
                {
                    "name": kind,
                    "cat": lane,
                    "ph": "i",
                    "s": "t",
                    "ts": ts_us,
                    "pid": pid,
                    "tid": tid,
                    "args": scalar_args,
                }
            )

    @property
    def events(self) -> list[dict[str, Any]]:
        """List of recorded Chrome/Perfetto trace event dicts."""
        return self._events

    def to_dict(self) -> dict[str, Any]:
        """Return the complete Perfetto JSON document dictionary."""
        return {"traceEvents": list(self._events), "displayTimeUnit": "us"}

    def write_json(self, path: str | Path) -> Path:
        """Write Perfetto trace JSON to `path`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p
