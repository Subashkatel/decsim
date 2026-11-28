"""Commutation-aware PauliFrame with provisional commits, XOR-delta repair, and T-barriers.

Tracks logical Pauli frames per logical patch:
- Clifford operations commute past provisional L1 decisions: delayed L2/L3
  corrections land cleanly as XOR deltas (`commuted_repairs += 1`).
- Non-Clifford barriers (T-gate / magic-state injection) require the frame to
  be finalized before the conditional Clifford correction is fired; if a
  non-zero repair delta arrives after a non-Clifford barrier already crossed,
  records a `barrier_violation` and charges `rollback_penalty_ticks`.
- Models finite register-file `write_ports` contention (`write_port_wait_ticks`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Hashable, Sequence

from decsim.core.engine import Clock


@dataclasses.dataclass
class PauliFrameStats:
    """Telemetry counters for PauliFrame updates, repairs, barriers, and ports."""

    provisional_commits: int = 0
    final_commits: int = 0
    repair_deltas: int = 0
    commuted_repairs: int = 0
    barrier_checks: int = 0
    barrier_stalls: int = 0
    barrier_violations: int = 0
    total_barrier_stall_ticks: int = 0
    total_rollback_ticks: int = 0
    total_write_port_wait_ticks: int = 0


class PauliFrame:
    """Commutation-aware multi-patch Pauli frame register file."""

    def __init__(
        self,
        *,
        num_observables: int = 1,
        write_ports: int = 2,
        clock: Clock | None = None,
        write_cycles: int = 1,
        rollback_penalty_ticks: int = 0,
    ) -> None:
        if num_observables <= 0:
            raise ValueError("num_observables must be > 0")
        if write_ports <= 0:
            raise ValueError("write_ports must be > 0")
        self.num_observables = num_observables
        self.clock = clock if clock is not None else Clock(mhz=250.0, name="pf_250mhz")
        self.write_cycles = max(1, write_cycles)
        self.rollback_penalty_ticks = rollback_penalty_ticks

        self._port_free: list[int] = [0] * write_ports
        self._frames: dict[object, list[int]] = {}
        # (patch_id, window_id) -> committed flips & finalized status
        self._window_flips: dict[tuple[object, Hashable], tuple[int, ...]] = {}
        self._finalized: set[tuple[object, Hashable]] = set()
        # patch_id -> set of window_ids crossed by a non-Clifford T-barrier
        self._crossed_barrier_windows: dict[object, set[Hashable]] = {}
        self._violated_patches: set[object] = set()
        self.stats = PauliFrameStats()

    def _is_barrier_crossed(self, patch_id: object, window_id: Hashable) -> bool:
        return window_id in self._crossed_barrier_windows.get(patch_id, ())

    def _claim_write_port(self, now: int) -> int:
        best_idx = min(range(len(self._port_free)), key=lambda i: self._port_free[i])
        start = max(now, self._port_free[best_idx])
        self.stats.total_write_port_wait_ticks += start - now
        done = start + self.clock.cycles_to_ticks(self.write_cycles)
        self._port_free[best_idx] = done
        return done

    def _ensure_patch(self, patch_id: object, width: int) -> list[int]:
        vec = self._frames.get(patch_id)
        if vec is None:
            vec = [0] * max(self.num_observables, width)
            self._frames[patch_id] = vec
        elif len(vec) < width:
            vec.extend([0] * (width - len(vec)))
        return vec

    def _normalize_flips(self, flips: Sequence[int], min_width: int = 0) -> tuple[int, ...]:
        width = max(self.num_observables, min_width, len(flips))
        bits = [int(b) & 1 for b in flips]
        if len(bits) < width:
            bits.extend([0] * (width - len(bits)))
        return tuple(bits)

    def _record_barrier_violation(self, patch_id: object, ready: int) -> int:
        self._violated_patches.add(patch_id)
        self.stats.barrier_violations += 1
        self.stats.total_rollback_ticks += self.rollback_penalty_ticks
        return ready + self.rollback_penalty_ticks

    def spawn_for_shot(self, num_observables: int) -> PauliFrame:
        """Construct a fresh per-shot PauliFrame with identical hardware parameters."""
        return PauliFrame(
            num_observables=max(1, int(num_observables)),
            write_ports=len(self._port_free),
            clock=self.clock,
            write_cycles=self.write_cycles,
            rollback_penalty_ticks=self.rollback_penalty_ticks,
        )

    def is_patch_violated(self, patch_id: object) -> bool:
        """Return True iff `patch_id` experienced a non-Clifford barrier violation."""
        return patch_id in self._violated_patches

    def on_logical_op(
        self,
        gate: str,
        patches: Sequence[object],
        now: int,
        *,
        metadata: dict[str, object] | None = None,
    ) -> int:
        """Optional hook for multi-patch Clifford frame conjugation (returns ready tick)."""
        del gate, patches, metadata
        return now

    def resolve_measurement(
        self,
        patch_id: object,
        basis: str,
        raw_bit: int,
        now: int,
    ) -> int:
        """Resolve a logical measurement outcome against the current Pauli frame."""
        del basis, now
        frame = self.get_frame(patch_id)
        return (int(raw_bit) ^ (frame[0] if frame else 0)) & 1

    def get_frame(self, patch_id: object) -> tuple[int, ...]:
        """Return current accumulated Pauli frame parity tuple for `patch_id`."""
        vec = self._frames.get(patch_id)
        if vec is None:
            return tuple(0 for _ in range(self.num_observables))
        return tuple(vec)

    def commit(
        self,
        patch_id: object,
        window_id: Hashable,
        flips: Sequence[int],
        now: int,
        *,
        provisional: bool = False,
        confidence: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> int:
        """Apply logical `flips` for `(patch_id, window_id)` to the Pauli frame."""
        del confidence, metadata
        ready = self._claim_write_port(now)
        key = (patch_id, window_id)
        prev = self._window_flips.get(key)
        width = max(self.num_observables, len(flips), len(prev) if prev is not None else 0)
        f_tuple = self._normalize_flips(flips, width)
        vec = self._ensure_patch(patch_id, width)
        if prev is None:
            for i, bit in enumerate(f_tuple):
                vec[i] ^= bit
            self._window_flips[key] = f_tuple
            if any(f_tuple) and self._is_barrier_crossed(patch_id, window_id):
                ready = self._record_barrier_violation(patch_id, ready)
        else:
            prev_norm = self._normalize_flips(prev, width)
            delta = tuple((a ^ b) & 1 for a, b in zip(prev_norm, f_tuple, strict=True))
            for i, bit in enumerate(delta):
                vec[i] ^= bit
            self._window_flips[key] = f_tuple
            if any(delta):
                self.stats.repair_deltas += 1
                if self._is_barrier_crossed(patch_id, window_id):
                    ready = self._record_barrier_violation(patch_id, ready)
                else:
                    self.stats.commuted_repairs += 1

        if provisional:
            self.stats.provisional_commits += 1
        else:
            self.stats.final_commits += 1
            self._finalized.add(key)
        return ready

    def apply_repair_delta(
        self,
        patch_id: object,
        window_id: Hashable,
        delta: Sequence[int],
        now: int,
        *,
        confidence: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> tuple[int, bool]:
        """Apply an explicit XOR `delta` repair; return `(ready_tick, violated_barrier)`."""
        del confidence, metadata
        ready = self._claim_write_port(now)
        key = (patch_id, window_id)
        prev = self._window_flips.get(key)
        width = max(self.num_observables, len(delta), len(prev) if prev is not None else 0)
        d_tuple = self._normalize_flips(delta, width)
        prev_norm = self._normalize_flips(prev, width) if prev is not None else (0,) * width
        vec = self._ensure_patch(patch_id, width)
        new_flips = tuple((a ^ b) & 1 for a, b in zip(prev_norm, d_tuple, strict=True))
        for i, bit in enumerate(d_tuple):
            vec[i] ^= bit
        self._window_flips[key] = new_flips
        self._finalized.add(key)

        violated = False
        if any(d_tuple):
            self.stats.repair_deltas += 1
            if self._is_barrier_crossed(patch_id, window_id):
                violated = True
                ready = self._record_barrier_violation(patch_id, ready)
            else:
                self.stats.commuted_repairs += 1
        return ready, violated

    def reset_window(self, patch_id: object, window_id: Hashable) -> None:
        """Undo any previously committed flips for a squashed speculative window."""
        key = (patch_id, window_id)
        prev = self._window_flips.pop(key, None)
        self._finalized.discard(key)
        if prev is not None:
            vec = self._ensure_patch(patch_id, len(prev))
            for i, bit in enumerate(prev):
                vec[i] ^= bit

    def cross_non_clifford_barrier(
        self,
        patch_id: object,
        up_to_window_id: int,
        *,
        window_ids: Sequence[int] | None = None,
        stall_ticks: int = 0,
        patch_ids: Sequence[object] | None = None,
    ) -> bool:
        """Record a non-Clifford T-gate barrier on `patch_id` (or subset `patch_ids`).

        When `window_ids` is supplied (e.g. non-monotonic `ParallelWindow` IDs),
        marks those exact window IDs as barrier-crossed; otherwise marks
        `0..up_to_window_id`. Returns True iff every crossed window is finalized.
        """
        self.stats.barrier_checks += 1
        targets = (
            tuple(int(w) for w in window_ids)
            if window_ids is not None
            else tuple(range(up_to_window_id + 1))
        )
        pids = tuple(patch_ids) if patch_ids is not None else (patch_id,)
        for pid in pids:
            crossed = self._crossed_barrier_windows.setdefault(pid, set())
            crossed.update(targets)
        if stall_ticks > 0:
            self.stats.barrier_stalls += 1
            self.stats.total_barrier_stall_ticks += stall_ticks
        if not targets:
            return True
        return all((pid, wid) in self._finalized for pid in pids for wid in targets)
