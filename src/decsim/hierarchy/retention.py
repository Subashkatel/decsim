"""Syndrome round retention policies (`pin_until_landed` vs `shadow_stream`).

Supports both built-in `SyndromeBuffer` subclasses AND any minimal custom
4-method `SyndromeBufferProtocol` implementation.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from decsim.core.interfaces import BufferUnit, SyndromeBufferProtocol
from decsim.transport.buffers import _buffer_contains, _buffer_release

RetentionMode = Literal["pin_until_landed", "shadow_stream"]

__all__ = ["RetentionMode", "RoundRetention"]


class RoundRetention:
    """Reference-counted retention manager coordinating primary & shadow buffers.

    - `pin_until_landed`: keeps rounds pinned in `primary_buffer` until every
      referencing window (including escalated downstream windows) releases its hold.
    - `shadow_stream`: mirrors incoming rounds into `shadow_buffer` (e.g. host
      DRAM) so `primary_buffer` releases once ALL primary-tier holds finish
      (never prematurely evicting a round still pinned by an overlapping
      primary window), while downstream tiers read from `shadow_buffer`.
    """

    def __init__(
        self,
        primary_buffer: SyndromeBufferProtocol,
        *,
        mode: RetentionMode = "pin_until_landed",
        shadow_buffer: SyndromeBufferProtocol | None = None,
        per_stream_capacity_units: int | None = None,
        primary_tier: str | None = None,
    ) -> None:
        if mode not in ("pin_until_landed", "shadow_stream"):
            raise ValueError(f"invalid retention mode: {mode!r}")
        if per_stream_capacity_units is not None and per_stream_capacity_units <= 0:
            raise ValueError(
                f"per_stream_capacity_units must be >= 1 or None, got {per_stream_capacity_units!r}"
            )
        self.primary_buffer = primary_buffer
        self.mode: RetentionMode = mode
        self.shadow_buffer = shadow_buffer
        self.per_stream_capacity_units: int | None = (
            int(per_stream_capacity_units) if per_stream_capacity_units is not None else None
        )
        self.primary_tier: str | None = primary_tier
        self._holds: dict[tuple[Any, ...], set[tuple[str, int]]] = {}
        self._key_stream: dict[tuple[Any, ...], object] = {}
        self._primary_stream_keys: dict[object, set[tuple[Any, ...]]] = {}
        self.peak_units_per_stream: dict[object, int] = {}
        self.overflow_events_per_stream: dict[object, int] = {}
        self.per_stream_overflows: int = 0
        self.shadow_drops: int = 0

    def _is_primary(self, tier_name: str) -> bool:
        return tier_name == (self.primary_tier or "L1")

    def ingest(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        """Admit a round into primary (and shadow if `shadow_stream`)."""
        admitted, ready_ticks = self.primary_buffer.write(unit, now)
        if not admitted:
            return False, ready_ticks
        stream_id = unit.stream_id
        self._key_stream[unit.unit_key] = stream_id
        stream_keys = self._primary_stream_keys.setdefault(stream_id, set())
        stream_keys.add(unit.unit_key)
        occupancy_units = len(stream_keys)
        if occupancy_units > self.peak_units_per_stream.get(stream_id, 0):
            self.peak_units_per_stream[stream_id] = occupancy_units
        if (
            self.per_stream_capacity_units is not None
            and occupancy_units > self.per_stream_capacity_units
        ):
            self.per_stream_overflows += 1
            self.overflow_events_per_stream[stream_id] = (
                self.overflow_events_per_stream.get(stream_id, 0) + 1
            )
        if self.mode == "shadow_stream" and self.shadow_buffer is not None:
            shadow_admitted, _ = self.shadow_buffer.write(unit, now)
            if not shadow_admitted:
                self.shadow_drops += 1
        return True, ready_ticks

    def _release_primary_tracking(self, key: tuple[Any, ...]) -> None:
        stream_id = self._key_stream.pop(key, None)
        if stream_id is not None:
            stream_keys = self._primary_stream_keys.get(stream_id)
            if stream_keys is not None:
                stream_keys.discard(key)

    def pin(
        self,
        keys: Iterable[tuple[Any, ...]],
        *,
        holder_tier: str,
        window_id: int,
    ) -> None:
        """Add a reference hold on `keys` for `(holder_tier, window_id)`."""
        token = (holder_tier, window_id)
        for key in keys:
            self._holds.setdefault(key, set()).add(token)

    def release(
        self,
        keys: Iterable[tuple[Any, ...]],
        *,
        holder_tier: str,
        window_id: int,
        now: int,
    ) -> int:
        """Release holds for `(holder_tier, window_id)`; free unreferenced rounds."""
        token = (holder_tier, window_id)
        is_primary_tier = self._is_primary(holder_tier)
        freed_count = 0
        for key in keys:
            holders = self._holds.get(key)
            if holders is None:
                continue
            holders.discard(token)
            if self.mode == "shadow_stream" and is_primary_tier:
                has_primary_hold = any(
                    self._is_primary(holder_tier_name) for holder_tier_name, _ in holders
                )
                if not has_primary_hold:
                    self._release_primary_tracking(key)
                    if _buffer_contains(self.primary_buffer, key):
                        _buffer_release(self.primary_buffer, key, now)
                        freed_count += 1
                if not holders:
                    self._holds.pop(key, None)
                    if self.shadow_buffer is not None and _buffer_contains(self.shadow_buffer, key):
                        _buffer_release(self.shadow_buffer, key, now)
            elif not holders:
                self._holds.pop(key, None)
                self._release_primary_tracking(key)
                if _buffer_contains(self.primary_buffer, key):
                    _buffer_release(self.primary_buffer, key, now)
                    freed_count += 1
                if self.shadow_buffer is not None and _buffer_contains(self.shadow_buffer, key):
                    _buffer_release(self.shadow_buffer, key, now)
        return freed_count

    def active_hold_count(self, key: tuple[Any, ...]) -> int:
        """Number of active tier/window holds pinning `key`."""
        return len(self._holds.get(key, ()))

    def reset_for_shot(self) -> None:
        """Clear per-shot retention holds and reset primary/shadow buffers."""
        self._holds.clear()
        self._key_stream.clear()
        self._primary_stream_keys.clear()
        if hasattr(self.primary_buffer, "reset_for_shot"):
            self.primary_buffer.reset_for_shot()
        if self.shadow_buffer is not None and hasattr(self.shadow_buffer, "reset_for_shot"):
            self.shadow_buffer.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative stats on primary and shadow buffers for a new run."""
        self._holds.clear()
        self._key_stream.clear()
        self._primary_stream_keys.clear()
        self.peak_units_per_stream.clear()
        self.overflow_events_per_stream.clear()
        self.per_stream_overflows = 0
        self.shadow_drops = 0
        if hasattr(self.primary_buffer, "reset_stats"):
            self.primary_buffer.reset_stats()
        if self.shadow_buffer is not None and hasattr(self.shadow_buffer, "reset_stats"):
            self.shadow_buffer.reset_stats()
