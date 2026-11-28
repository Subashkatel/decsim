"""Canonical lifecycle and telemetry hooks for all pluggable `decsim` subsystems.

Provides four zero-dependency helpers used uniformly by `System`, `ShotRunner`,
`DecodeHierarchy`, and `DecoderPool` so any custom plug-in can opt into:

- `reset_stats()` (run-level reset at the start of `System.run()`)
- `reset_for_shot()` (shot-level reset at the start of every shot)
- `attach_engine(engine)` (discrete-event `Engine` binding for timed plug-ins)
- `report_telemetry() -> dict[str, Any]` (exported into `report.extra["subsystems"]`)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

__all__ = [
    "attach_component_engine",
    "collect_component_telemetry",
    "reset_component_for_run",
    "reset_component_for_shot",
]


def reset_component_for_run(component: Any) -> None:
    """Invoke run-level reset (`reset_stats`) on `component` if defined."""
    if component is None:
        return
    reset_stats = getattr(component, "reset_stats", None)
    if callable(reset_stats):
        reset_stats()


def reset_component_for_shot(component: Any) -> None:
    """Invoke shot-level reset (`reset_for_shot`, or `reset_pipeline`) on `component` if defined."""
    if component is None:
        return
    reset_shot = getattr(component, "reset_for_shot", None)
    if callable(reset_shot):
        reset_shot()
        return
    reset_pipeline = getattr(component, "reset_pipeline", None)
    if callable(reset_pipeline):
        reset_pipeline()


def attach_component_engine(component: Any, engine: Any) -> None:
    """Bind discrete-event `engine` onto `component` via `attach_engine` if defined."""
    if component is None:
        return
    attach = getattr(component, "attach_engine", None)
    if callable(attach):
        attach(engine)


def collect_component_telemetry(
    named_components: Iterable[tuple[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Collect optional `report_telemetry()` mappings across mounted components.

    Components without `report_telemetry()` or returning an empty mapping are omitted
    so default reports stay lean and bit-identical.
    """
    collected: dict[str, dict[str, Any]] = {}
    seen_ids: set[int] = set()
    for name, component in named_components:
        if component is None:
            continue
        comp_id = id(component)
        if comp_id in seen_ids:
            continue
        seen_ids.add(comp_id)
        reporter = getattr(component, "report_telemetry", None)
        if not callable(reporter):
            continue
        payload = reporter()
        if isinstance(payload, dict) and payload:
            collected[name] = dict(payload)
    return collected
