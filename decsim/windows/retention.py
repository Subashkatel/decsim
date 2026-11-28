"""Syndrome round retention policies (`pin_until_landed` vs `shadow_stream`).

Supports both built-in `SyndromeBuffer` subclasses AND any minimal custom
4-method `SyndromeBufferProtocol` implementation.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from decsim.interfaces import BufferUnit, SyndromeBufferProtocol

RetentionMode = Literal["pin_until_landed", "shadow_stream"]


def _buf_release(buf: Any, key: tuple[Any, ...], now: int) -> None:
    try:
        buf.release(key, now=now)
    except TypeError:
        buf.release(key)


def _buf_contains(buf: Any, key: tuple[Any, ...]) -> bool:
    if hasattr(buf, "contains"):
        return bool(buf.contains(key))
    return True


class RoundRetention:
    """Reference-counted retention manager coordinating primary & shadow buffers.

    - `pin_until_landed`: keeps rounds pinned in `primary_buffer` until every
      referencing window (including escalated L2/L3 windows) releases its hold.
    - `shadow_stream`: mirrors incoming rounds into `shadow_buffer` (e.g. host
      DRAM) so `primary_buffer` releases once ALL L1 holds finish (never
      prematurely evicting a round still pinned by an overlapping L1 window!),
      while L2/L3 read from `shadow_buffer`.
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

    def ingest(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        """Admit a round into primary (and shadow if `shadow_stream`)."""
        ok, ready = self.primary_buffer.write(unit, now)
        if not ok:
            return False, ready
        sid = unit.stream_id
        self._key_stream[unit.unit_key] = sid
        skeys = self._primary_stream_keys.get(sid)
        if skeys is None:
            skeys = {unit.unit_key}
            self._primary_stream_keys[sid] = skeys
        else:
            skeys.add(unit.unit_key)
        occ = len(skeys)
        if occ > self.peak_units_per_stream.get(sid, 0):
            self.peak_units_per_stream[sid] = occ
        if self.per_stream_capacity_units is not None and occ > self.per_stream_capacity_units:
            self.per_stream_overflows += 1
            self.overflow_events_per_stream[sid] = self.overflow_events_per_stream.get(sid, 0) + 1
        if self.mode == "shadow_stream" and self.shadow_buffer is not None:
            self.shadow_buffer.write(unit, now)
        return True, ready

    def _release_primary_tracking(self, key: tuple[Any, ...]) -> None:
        sid = self._key_stream.pop(key, None)
        if sid is not None:
            skeys = self._primary_stream_keys.get(sid)
            if skeys is not None:
                skeys.discard(key)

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
        is_primary_tier = holder_tier == "L1" or (
            self.primary_tier is not None and holder_tier == self.primary_tier
        )
        freed = 0
        for key in keys:
            holders = self._holds.get(key)
            if holders is not None:
                holders.discard(token)
            if self.mode == "shadow_stream" and is_primary_tier:
                has_l1_hold = bool(
                    holders
                    and any(
                        t == "L1" or (self.primary_tier is not None and t == self.primary_tier)
                        for t, _ in holders
                    )
                )
                if not has_l1_hold:
                    self._release_primary_tracking(key)
                    if _buf_contains(self.primary_buffer, key):
                        _buf_release(self.primary_buffer, key, now)
                        freed += 1
                if holders is not None and not holders:
                    self._holds.pop(key, None)
                    if self.shadow_buffer is not None:
                        _buf_release(self.shadow_buffer, key, now)
            else:
                if not holders:
                    self._holds.pop(key, None)
                    self._release_primary_tracking(key)
                    if _buf_contains(self.primary_buffer, key):
                        _buf_release(self.primary_buffer, key, now)
                        freed += 1
                    if self.shadow_buffer is not None:
                        _buf_release(self.shadow_buffer, key, now)
        return freed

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
        if hasattr(self.primary_buffer, "reset_stats"):
            self.primary_buffer.reset_stats()
        if self.shadow_buffer is not None and hasattr(self.shadow_buffer, "reset_stats"):
            self.shadow_buffer.reset_stats()
