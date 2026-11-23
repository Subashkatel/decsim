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
    ) -> None:
        if mode not in ("pin_until_landed", "shadow_stream"):
            raise ValueError(f"invalid retention mode: {mode!r}")
        self.primary_buffer = primary_buffer
        self.mode: RetentionMode = mode
        self.shadow_buffer = shadow_buffer
        self._holds: dict[tuple[Any, ...], set[tuple[str, int]]] = {}

    def ingest(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        """Admit a round into primary (and shadow if `shadow_stream`)."""
        ok, ready = self.primary_buffer.write(unit, now)
        if not ok:
            return False, ready
        if self.mode == "shadow_stream" and self.shadow_buffer is not None:
            self.shadow_buffer.write(unit, now)
        return True, ready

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
        freed = 0
        for key in keys:
            holders = self._holds.get(key)
            if holders is not None:
                holders.discard(token)
            if self.mode == "shadow_stream" and holder_tier == "L1":
                # Only release primary once NO remaining L1 windows pin `key`!
                has_l1_hold = bool(holders and any(t == "L1" for t, _ in holders))
                if not has_l1_hold and _buf_contains(self.primary_buffer, key):
                    _buf_release(self.primary_buffer, key, now)
                    freed += 1
                if holders is not None and not holders:
                    self._holds.pop(key, None)
                    if self.shadow_buffer is not None:
                        _buf_release(self.shadow_buffer, key, now)
            else:
                if not holders:
                    self._holds.pop(key, None)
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
        if hasattr(self.primary_buffer, "reset_for_shot"):
            self.primary_buffer.reset_for_shot()
        if self.shadow_buffer is not None and hasattr(self.shadow_buffer, "reset_for_shot"):
            self.shadow_buffer.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative stats on primary and shadow buffers for a new run."""
        self._holds.clear()
        if hasattr(self.primary_buffer, "reset_stats"):
            self.primary_buffer.reset_stats()
        if self.shadow_buffer is not None and hasattr(self.shadow_buffer, "reset_stats"):
            self.shadow_buffer.reset_stats()
