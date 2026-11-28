"""Bounded syndrome, ported-SRAM, and DART-Q region buffers.

Provides three composable storage primitives sharing the SyndromeBufferProtocol:
- SyndromeBuffer: bounded units/bits, gem5-style reservations, pluggable AQM
  and overflow policy (`stall`, `drop`, `spill`), time-weighted occupancy stats.
- PortedSyndromeBuffer: OpenRAM multi-port (`read_ports`, `write_ports`,
  `rw_ports`, `clock`) charging explicit port contention (`port_wait_ticks`).
- RegionBuffer: DART-Q (`arXiv:2605.09142`) on-chip SRAM-fit vs DRAM spill
  buffer with hard region capacity `B_max` and `drop(B_max)` tracking.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal

from decsim.core.engine import TICKS_PER_SEC, Clock
from decsim.core.interfaces import AQMPolicy, BufferUnit, CongestionSignal
from decsim.transport.aqm import NoAQM

OverflowPolicy = Literal["stall", "drop", "spill"]


@dataclasses.dataclass
class BufferStats:
    """Summary statistics exported by any buffer model."""

    writes_admitted: int = 0
    writes_dropped: int = 0
    writes_stalled: int = 0
    writes_spilled: int = 0
    reads: int = 0
    releases: int = 0
    ecn_marks: int = 0
    peak_units: int = 0
    peak_bits: int = 0
    total_port_wait_ticks: int = 0
    total_spill_ticks: int = 0
    total_sojourn_ticks: int = 0
    sojourn_samples: int = 0


class SyndromeBuffer:
    """Bounded syndrome buffer with gem5 reservations, AQM, and overflow control."""

    def __init__(
        self,
        *,
        capacity_units: int = 64,
        capacity_bits: int | None = None,
        on_full: OverflowPolicy = "stall",
        aqm: AQMPolicy | None = None,
        spill_target: SyndromeBuffer | None = None,
        spill_latency_ticks: int = 0,
        name: str = "syndrome_buffer",
    ) -> None:
        if capacity_units <= 0:
            raise ValueError(f"capacity_units must be > 0, got {capacity_units!r}")
        if capacity_bits is not None and capacity_bits <= 0:
            raise ValueError(f"capacity_bits must be > 0, got {capacity_bits!r}")
        if on_full not in ("stall", "drop", "spill"):
            raise ValueError(f"invalid on_full policy: {on_full!r}")
        self.capacity_units = capacity_units
        self.capacity_bits = capacity_bits
        self.on_full: OverflowPolicy = on_full
        self.aqm: AQMPolicy = aqm if aqm is not None else NoAQM()
        self.spill_target = spill_target
        self.spill_latency_ticks = spill_latency_ticks
        self.name = name

        self._entries: dict[tuple[Any, ...], tuple[BufferUnit, int]] = {}
        self._reservations: dict[int, tuple[int, int]] = {}  # id -> (units, bits)
        self._next_res_id: int = 1
        self._used_bits: int = 0
        self._reserved_units: int = 0
        self._reserved_bits: int = 0

        # Time-weighted occupancy tracking
        self._last_tick: int = 0
        self._area_units: float = 0.0
        self._area_bits: float = 0.0
        self._occupancy_hist: dict[int, int] = {}
        self.signals: list[CongestionSignal] = []
        self._signal_cursor: int = 0
        self.stats = BufferStats()

    def consume_signals(self) -> list[CongestionSignal]:
        """Return and mark consumed any new AQM congestion signals since last call."""
        if self._signal_cursor >= len(self.signals):
            return []
        out = self.signals[self._signal_cursor :]
        self._signal_cursor = len(self.signals)
        return out

    def reset_for_shot(self) -> None:
        """Reset per-shot entries, reservations, and clock state between shots."""
        self._entries.clear()
        self._reservations.clear()
        self._used_bits = 0
        self._reserved_units = 0
        self._reserved_bits = 0
        self._last_tick = 0
        self._area_units = 0.0
        self._area_bits = 0.0
        self._occupancy_hist.clear()
        self.signals.clear()
        self._signal_cursor = 0
        if hasattr(self.aqm, "reset"):
            self.aqm.reset()
        if self.spill_target is not None:
            self.spill_target.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative statistics and AQM state at the start of a new `System.run()`."""
        self.reset_for_shot()
        self._next_res_id = 1
        self.stats = BufferStats()
        if hasattr(self.aqm, "reset_stats"):
            self.aqm.reset_stats()
        elif hasattr(self.aqm, "reset"):
            self.aqm.reset()
        if self.spill_target is not None:
            self.spill_target.reset_stats()

    @property
    def occupancy_units(self) -> int:
        """Current stored unit count (excluding unconsumed reservations)."""
        return len(self._entries)

    def depth(self) -> int:
        """Return current stored unit count (alias of `occupancy_units`)."""
        return len(self._entries)

    @property
    def occupancy_bits(self) -> int:
        """Current stored bit count."""
        return self._used_bits

    @property
    def effective_units(self) -> int:
        """Stored plus reserved units."""
        return len(self._entries) + self._reserved_units

    @property
    def effective_bits(self) -> int:
        """Stored plus reserved bits."""
        return self._used_bits + self._reserved_bits

    def _advance_time(self, now: int) -> None:
        if now > self._last_tick:
            dt = now - self._last_tick
            occ = len(self._entries)
            self._area_units += occ * dt
            self._area_bits += self._used_bits * dt
            self._occupancy_hist[occ] = self._occupancy_hist.get(occ, 0) + dt
            self._last_tick = now

    def has_room(self, size_bits: int = 0, units: int = 1) -> bool:
        """Return True if `units` and `size_bits` fit including reservations."""
        if self.effective_units + units > self.capacity_units:
            return False
        if self.capacity_bits is not None and self.effective_bits + size_bits > self.capacity_bits:
            return False
        return True

    def reserve(self, size_bits: int = 0, units: int = 1) -> int | None:
        """Reserve space (gem5 pktfifo style); return reservation id or None."""
        if not self.has_room(size_bits=size_bits, units=units):
            return None
        rid = self._next_res_id
        self._next_res_id += 1
        self._reservations[rid] = (units, size_bits)
        self._reserved_units += units
        self._reserved_bits += size_bits
        return rid

    def release_reservation(self, reservation_id: int) -> None:
        """Cancel an unused reservation."""
        res = self._reservations.pop(reservation_id, None)
        if res is not None:
            u, b = res
            self._reserved_units -= u
            self._reserved_bits -= b

    def write(
        self,
        unit: BufferUnit,
        now: int,
        *,
        reservation_id: int | None = None,
    ) -> tuple[bool, int]:
        """Admit `unit` at `now`; return `(admitted, ready_tick)`."""
        self._advance_time(now)
        if reservation_id is not None:
            self.release_reservation(reservation_id)

        # Consult AQM before admitting
        sig = self.aqm.on_enqueue(unit, now, len(self._entries), self.capacity_units)
        if sig is not None:
            self.signals.append(sig)
            if sig.kind == "ecn_mark":
                self.stats.ecn_marks += 1
            elif sig.kind == "drop":
                self.stats.writes_dropped += 1
                return False, now

        if not self.has_room(size_bits=unit.size_bits, units=1):
            if self.on_full == "drop":
                self.stats.writes_dropped += 1
                return False, now
            if self.on_full == "spill":
                if self.spill_target is not None:
                    ok, ready = self.spill_target.write(unit, now + self.spill_latency_ticks)
                    if ok:
                        self.stats.writes_spilled += 1
                        self.stats.total_spill_ticks += self.spill_latency_ticks
                    return ok, ready
                self.stats.writes_spilled += 1
                self.stats.total_spill_ticks += self.spill_latency_ticks
                return True, now + self.spill_latency_ticks
            # "stall" backpressure: caller must wait until space is freed
            self.stats.writes_stalled += 1
            return False, now

        prev = self._entries.get(unit.unit_key)
        if prev is not None:
            self._used_bits = max(0, self._used_bits - prev[0].size_bits)
        self._entries[unit.unit_key] = (unit, now)
        self._used_bits += unit.size_bits
        self.stats.writes_admitted += 1
        if len(self._entries) > self.stats.peak_units:
            self.stats.peak_units = len(self._entries)
        if self._used_bits > self.stats.peak_bits:
            self.stats.peak_bits = self._used_bits
        return True, now

    def read(self, keys: Sequence[tuple[Any, ...]], now: int) -> int:
        """Read entries `keys` at `now`; return completion tick."""
        self._advance_time(now)
        self.stats.reads += len(keys)
        return now

    def dequeue_check(self, unit_key: tuple[Any, ...], now: int) -> tuple[bool, int]:
        """Inspect AQM on dequeue (e.g. CoDel drop mode) before serving `unit_key`.

        Returns `(dropped, read_ready_tick)`. If AQM emits `kind='drop'`, removes
        the unit from storage immediately, increments `writes_dropped`, and
        returns `(True, now)` so the consumer skips serving it.
        """
        self._advance_time(now)
        entry = self._entries.get(unit_key)
        if entry is None:
            return False, self.read((unit_key,), now)
        unit, enq_tick = entry
        sig = self.aqm.on_dequeue(unit, now, enq_tick, len(self._entries))
        if sig is not None:
            self.signals.append(sig)
            if sig.kind == "ecn_mark":
                self.stats.ecn_marks += 1
            elif sig.kind == "drop":
                self._entries.pop(unit_key, None)
                self._used_bits -= unit.size_bits
                self.stats.writes_dropped += 1
                return True, now
        return False, self.read((unit_key,), now)

    def release(
        self,
        unit_key: tuple[Any, ...],
        now: int | None = None,
        *,
        notify_aqm: bool = True,
    ) -> None:
        """Free storage occupied by `unit_key` and optionally notify AQM."""
        t = self._last_tick if now is None else now
        self._advance_time(t)
        entry = self._entries.pop(unit_key, None)
        if entry is None:
            if self.spill_target is not None:
                self.spill_target.release(unit_key, now=t, notify_aqm=notify_aqm)
            return
        unit, enq_tick = entry
        self._used_bits -= unit.size_bits
        self.stats.releases += 1
        sojourn = max(0, t - enq_tick)
        self.stats.total_sojourn_ticks += sojourn
        self.stats.sojourn_samples += 1
        if notify_aqm:
            sig = self.aqm.on_dequeue(unit, t, enq_tick, len(self._entries))
            if sig is not None:
                # Release occurs AFTER decode; only ECN telemetry applies here
                # (AQM drops happen strictly at enqueue or pre-decode dequeue).
                if sig.kind == "ecn_mark":
                    self.signals.append(sig)
                    self.stats.ecn_marks += 1

    def contains(self, unit_key: tuple[Any, ...]) -> bool:
        """Return True if `unit_key` is currently stored."""
        return unit_key in self._entries

    def get(self, unit_key: tuple[Any, ...]) -> BufferUnit | None:
        """Return the stored `BufferUnit` or None."""
        entry = self._entries.get(unit_key)
        return entry[0] if entry is not None else None

    def mean_occupancy(self, end_tick: int) -> float:
        """Time-weighted mean unit occupancy over `[0, end_tick]`."""
        self._advance_time(end_tick)
        if end_tick <= 0:
            return float(len(self._entries))
        return self._area_units / end_tick

    def mean_occupancy_bits(self, end_tick: int) -> float:
        """Time-weighted mean bit occupancy over `[0, end_tick]`."""
        self._advance_time(end_tick)
        if end_tick <= 0:
            return float(self._used_bits)
        return self._area_bits / end_tick

    def occupancy_histogram(self, end_tick: int) -> dict[int, float]:
        """Fraction of time spent at each occupancy level."""
        self._advance_time(end_tick)
        if end_tick <= 0:
            return {len(self._entries): 1.0}
        return {k: v / end_tick for k, v in sorted(self._occupancy_hist.items())}


class PortedSyndromeBuffer(SyndromeBuffer):
    """OpenRAM-style multi-port SRAM buffer with explicit R/W/RW port contention.

    Models `read_ports`, `write_ports`, and shared `rw_ports` clocked at `clock`.
    Each read/write claims the earliest-available eligible port and accrues
    `port_wait_ticks` whenever all eligible ports are busy at `now`.
    """

    def __init__(
        self,
        *,
        capacity_units: int = 64,
        capacity_bits: int | None = None,
        read_ports: int = 1,
        write_ports: int = 1,
        rw_ports: int = 0,
        clock: Clock | None = None,
        read_cycles: int = 1,
        write_cycles: int = 1,
        on_full: OverflowPolicy = "stall",
        aqm: AQMPolicy | None = None,
        name: str = "ported_sram_buffer",
    ) -> None:
        super().__init__(
            capacity_units=capacity_units,
            capacity_bits=capacity_bits,
            on_full=on_full,
            aqm=aqm,
            name=name,
        )
        if read_ports + rw_ports <= 0:
            raise ValueError("PortedSyndromeBuffer requires at least 1 read or rw port")
        if write_ports + rw_ports <= 0:
            raise ValueError("PortedSyndromeBuffer requires at least 1 write or rw port")
        self.clock = clock if clock is not None else Clock(mhz=250.0, name="sram_250mhz")
        self.read_cycles = max(1, read_cycles)
        self.write_cycles = max(1, write_cycles)
        self._r_free: list[int] = [0] * read_ports
        self._w_free: list[int] = [0] * write_ports
        self._rw_free: list[int] = [0] * rw_ports

    def reset_for_shot(self) -> None:
        """Reset per-shot port-busy timestamps along with buffer entries."""
        super().reset_for_shot()
        self._r_free = [0] * len(self._r_free)
        self._w_free = [0] * len(self._w_free)
        self._rw_free = [0] * len(self._rw_free)

    def _claim_port(self, pools: tuple[list[int], ...], now: int, dur_ticks: int) -> int:
        best_pool: list[int] | None = None
        best_idx = 0
        best_free = 1 << 62
        for pool in pools:
            for idx, free_at in enumerate(pool):
                if free_at < best_free:
                    best_free = free_at
                    best_pool = pool
                    best_idx = idx
        assert best_pool is not None
        start = max(now, best_free)
        wait = start - now
        self.stats.total_port_wait_ticks += wait
        done = start + dur_ticks
        best_pool[best_idx] = done
        return done

    def write(
        self,
        unit: BufferUnit,
        now: int,
        *,
        reservation_id: int | None = None,
    ) -> tuple[bool, int]:
        """Claim a write or RW port and admit `unit`."""
        ok, base_ready = super().write(unit, now, reservation_id=reservation_id)
        if not ok:
            return False, base_ready
        dur = self.clock.cycles_to_ticks(self.write_cycles)
        ready = self._claim_port((self._w_free, self._rw_free), base_ready, dur)
        return True, ready

    def read(self, keys: Sequence[tuple[Any, ...]], now: int) -> int:
        """Claim a read or RW port for each requested key; return latest ready tick."""
        super().read(keys, now)
        if not keys:
            return now
        dur = self.clock.cycles_to_ticks(self.read_cycles)
        latest = now
        for _ in keys:
            done = self._claim_port((self._r_free, self._rw_free), now, dur)
            if done > latest:
                latest = done
        return latest


class RegionBuffer(SyndromeBuffer):
    """DART-Q (`arXiv:2605.09142`) SRAM-fit / DRAM-spill region buffer.

    Holds up to `max_regions` (`B_max`) active decode regions. Regions whose
    cumulative state fits within `sram_capacity_bits` remain on-chip with zero
    spill latency; any region exceeding `sram_capacity_bits` spills to off-chip
    DRAM at `dram_bandwidth_bps` + `dram_base_latency_ticks`, exposing the exact
    DART-Q SRAM-fit knee `B*` and hard drop boundary `drop(B_max)`.
    """

    def __init__(
        self,
        *,
        max_regions: int = 32,
        sram_capacity_bits: int = 1_048_576,
        dram_bandwidth_bps: float = 200e9,
        dram_base_latency_ticks: int = 50_000,
        on_full: OverflowPolicy = "drop",
        name: str = "dartq_region_buffer",
    ) -> None:
        super().__init__(
            capacity_units=max_regions,
            capacity_bits=None,
            on_full=on_full,
            name=name,
        )
        if sram_capacity_bits <= 0:
            raise ValueError(f"sram_capacity_bits must be > 0, got {sram_capacity_bits!r}")
        if dram_bandwidth_bps <= 0:
            raise ValueError(f"dram_bandwidth_bps must be > 0, got {dram_bandwidth_bps!r}")
        self.sram_capacity_bits = sram_capacity_bits
        self.dram_bandwidth_bps = dram_bandwidth_bps
        self.dram_base_latency_ticks = dram_base_latency_ticks
        self._spilled_keys: set[tuple[Any, ...]] = set()
        self._sram_used_bits: int = 0
        self._dram_used_bits: int = 0

    def reset_for_shot(self) -> None:
        """Reset per-shot SRAM/DRAM region occupancy between shots."""
        super().reset_for_shot()
        self._spilled_keys.clear()
        self._sram_used_bits = 0
        self._dram_used_bits = 0

    @property
    def sram_used_bits(self) -> int:
        """Bits currently resident in on-chip SRAM."""
        return self._sram_used_bits

    @property
    def dram_used_bits(self) -> int:
        """Bits currently spilled to off-chip DRAM."""
        return self._dram_used_bits

    @property
    def spilled_region_count(self) -> int:
        """Number of active regions currently residing in DRAM."""
        return len(self._spilled_keys)

    def _dram_transfer_ticks(self, size_bits: int) -> int:
        ser = int(round((size_bits / self.dram_bandwidth_bps) * TICKS_PER_SEC))
        return self.dram_base_latency_ticks + ser

    def _untrack_region_bits(self, unit_key: tuple[Any, ...], bits: int) -> None:
        if unit_key in self._spilled_keys:
            self._spilled_keys.remove(unit_key)
            self._dram_used_bits = max(0, self._dram_used_bits - bits)
        else:
            self._sram_used_bits = max(0, self._sram_used_bits - bits)

    def write(
        self,
        unit: BufferUnit,
        now: int,
        *,
        reservation_id: int | None = None,
    ) -> tuple[bool, int]:
        """Store region in on-chip SRAM if it fits, else spill to DRAM."""
        prev = self._entries.get(unit.unit_key)
        ok, base_ready = super().write(unit, now, reservation_id=reservation_id)
        if not ok:
            return False, base_ready
        if unit.unit_key not in self._entries:
            # Overflow spilled directly to `self.spill_target`; not stored in this buffer.
            return True, base_ready
        if prev is not None:
            self._untrack_region_bits(unit.unit_key, prev[0].size_bits)
        if self._sram_used_bits + unit.size_bits <= self.sram_capacity_bits:
            self._sram_used_bits += unit.size_bits
            return True, base_ready
        # Spill to DRAM
        self._spilled_keys.add(unit.unit_key)
        self._dram_used_bits += unit.size_bits
        self.stats.writes_spilled += 1
        spill_ticks = self._dram_transfer_ticks(unit.size_bits)
        self.stats.total_spill_ticks += spill_ticks
        return True, base_ready + spill_ticks

    def dequeue_check(self, unit_key: tuple[Any, ...], now: int) -> tuple[bool, int]:
        """Keep SRAM/DRAM footprint accounting consistent when AQM drops on dequeue."""
        prev = self._entries.get(unit_key)
        dropped, ready = super().dequeue_check(unit_key, now)
        if dropped and prev is not None:
            self._untrack_region_bits(unit_key, prev[0].size_bits)
        return dropped, ready

    def read(self, keys: Sequence[tuple[Any, ...]], now: int) -> int:
        """Charge DRAM fetch latency for any spilled region in `keys`."""
        super().read(keys, now)
        extra = 0
        for key in keys:
            if key in self._spilled_keys:
                entry = self._entries.get(key)
                bits = entry[0].size_bits if entry is not None else 0
                extra += self._dram_transfer_ticks(bits)
        if extra > 0:
            self.stats.total_spill_ticks += extra
        return now + extra

    def release(
        self,
        unit_key: tuple[Any, ...],
        now: int | None = None,
        *,
        notify_aqm: bool = True,
    ) -> None:
        """Free SRAM or DRAM footprint for `unit_key`."""
        entry = self._entries.get(unit_key)
        if entry is not None:
            self._untrack_region_bits(unit_key, entry[0].size_bits)
        super().release(unit_key, now=now, notify_aqm=notify_aqm)


def _buffer_contains(buffer: Any, key: tuple[Any, ...]) -> bool:
    return bool(buffer.contains(key)) if hasattr(buffer, "contains") else True


def _buffer_dequeue_check(buffer: Any, key: tuple[Any, ...], now: int) -> tuple[bool, int]:
    if hasattr(buffer, "dequeue_check"):
        return buffer.dequeue_check(key, now)
    return False, buffer.read((key,), now)


def _buffer_release(
    buffer: Any, key: tuple[Any, ...], now: int, *, notify_aqm: bool = False
) -> None:
    try:
        buffer.release(key, now=now, notify_aqm=notify_aqm)
    except TypeError:
        try:
            buffer.release(key, now=now)
        except TypeError:
            buffer.release(key)
