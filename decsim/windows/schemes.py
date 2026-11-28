"""Windowing strategies: Sliding, Non-Blocking Sliding, Parallel, Adaptive, Speculative.

Implements:
- WindowSpec: geometry and dependency descriptor for one decode window.
- SlidingWindow: sequential overlapping `(commit_rounds, buffer_rounds)` windows.
- NonBlockingSlidingWindow: non-blocking sliding window with asynchronous
  strong-tier reconciliation and causal seam repair.
- ParallelWindow: two-layer A/B parallel windowing with dynamic sliding/parallel
  switching and seam re-decoding on low-confidence Layer A windows.
- AdaptiveWindow: ADaPT (2605.01149) / Mishima (2605.14637) confidence- and
  defect-driven dynamic buffer sizing with online hypertuner.
- SpeculativeWindow & SpeculativeVerifier: Speculative QEC (2606.24048 / 2607.13062)
  speculative launch, propagating-only restart, temporal/spatial blast radius,
  and unconfirmed-input (UI) window tracking.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from typing import Any, Literal


@dataclasses.dataclass(frozen=True, slots=True)
class WindowSpec:
    """Geometry and dependency metadata for one decode window (1D temporal or 3D spatial)."""

    window_id: int
    start_round: int
    end_round: int
    commit_start: int
    commit_end: int
    kind: str = "sliding"
    depends_on: tuple[int, ...] = ()
    is_final: bool = False
    region_id: str | None = None
    detector_indices: tuple[int, ...] | None = None
    window_model: Any = dataclasses.field(default=None, repr=False, compare=False, hash=False)
    metadata: dict[str, Any] | None = dataclasses.field(
        default=None, repr=False, compare=False, hash=False
    )

    @property
    def num_rounds(self) -> int:
        """Total rounds in `[start_round, end_round)`."""
        return max(0, self.end_round - self.start_round)

    @property
    def commit_rounds(self) -> int:
        """Rounds committed by this window in `[commit_start, commit_end)`."""
        return max(0, self.commit_end - self.commit_start)


class SlidingWindow:
    """Sequential overlapping `(commit_rounds, buffer_rounds)` window manager.

    `terminal_policy`:
    - `"flush"` (default, Skoric / qLDPC / decsim v1): when the remaining rounds
      are `<= commit_rounds + buffer_rounds`, the final window commits all
      remaining rounds so no trailing window is shorter than `W = commit + buffer`.
    - `"lookahead"`: every window strides by `commit_rounds` up to `total_rounds`.
    """

    def __init__(
        self,
        *,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        terminal_policy: str = "flush",
    ) -> None:
        if commit_rounds <= 0:
            raise ValueError(f"commit_rounds must be > 0, got {commit_rounds!r}")
        if buffer_rounds < 0:
            raise ValueError(f"buffer_rounds must be >= 0, got {buffer_rounds!r}")
        if terminal_policy not in ("flush", "lookahead"):
            raise ValueError(
                f"terminal_policy must be 'flush' or 'lookahead', got {terminal_policy!r}"
            )
        self.commit_rounds = commit_rounds
        self.buffer_rounds = buffer_rounds
        self.terminal_policy = terminal_policy

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        """Plan sequential overlapping windows covering `[0, total_rounds)`."""
        if total_rounds <= 0:
            return []
        specs: list[WindowSpec] = []
        window_id = 0
        commit_start = 0
        while commit_start < total_rounds:
            end_round = min(total_rounds, commit_start + self.commit_rounds + self.buffer_rounds)
            if self.terminal_policy == "flush":
                # Flush when fewer than W + F rounds remain (qLDPC / decsim v1 tail rule),
                # i.e. either end_round >= total_rounds or the next window would be shorter than W.
                is_final = end_round >= total_rounds
                commit_end = (
                    total_rounds
                    if is_final
                    else min(total_rounds, commit_start + self.commit_rounds)
                )
            else:
                commit_end = min(total_rounds, commit_start + self.commit_rounds)
                is_final = commit_end >= total_rounds
            dependencies = (window_id - 1,) if window_id > 0 else ()
            specs.append(
                WindowSpec(
                    window_id=window_id,
                    start_round=commit_start,
                    end_round=end_round,
                    commit_start=commit_start,
                    commit_end=commit_end,
                    kind="sliding",
                    depends_on=dependencies,
                    is_final=is_final,
                )
            )
            window_id += 1
            if is_final:
                break
            commit_start = commit_end
        return specs


class ParallelWindow:
    """Two-layer A/B parallel windowing with dynamic switching & seam re-decode.

    Layer A (`parallel_a`) windows are mutually independent and decoded in
    parallel across a decoder pool. Layer B (`parallel_b`) seam windows depend
    on their flanking Layer A windows and resolve the seam region between them.
    """

    def __init__(
        self,
        *,
        a_rounds: int = 5,
        b_rounds: int = 3,
        buffer_rounds: int = 2,
        a_offset: int = 0,
        switch_backlog_rounds: int | None = None,
    ) -> None:
        if a_rounds <= 0 or b_rounds <= 0:
            raise ValueError("a_rounds and b_rounds must be > 0")
        if buffer_rounds < 0:
            raise ValueError("buffer_rounds must be >= 0")
        if a_offset < 0:
            raise ValueError("a_offset must be >= 0")
        self.a_rounds = a_rounds
        self.b_rounds = b_rounds
        self.buffer_rounds = buffer_rounds
        self.a_offset = a_offset
        self.switch_backlog_rounds = (
            switch_backlog_rounds if switch_backlog_rounds is not None else a_rounds + b_rounds
        )
        self.mode: str = "parallel"
        self.seam_redecodes: int = 0

    def reset_stats(self) -> None:
        """Reset per-run parallel-window mode & seam-redecode counters."""
        self.mode = "parallel"
        self.seam_redecodes = 0

    def should_switch_to_parallel(self, backlog_rounds: int) -> bool:
        """Dynamic sliding <-> parallel switching hysteresis based on backlog."""
        if backlog_rounds >= self.switch_backlog_rounds:
            self.mode = "parallel"
            return True
        if backlog_rounds <= max(1, self.switch_backlog_rounds // 2):
            self.mode = "sliding"
            return False
        return self.mode == "parallel"

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        """Build Layer-A independent windows followed by Layer-B seam windows."""
        if total_rounds <= 0:
            return []
        if (
            total_rounds <= self.a_rounds + self.buffer_rounds and self.a_offset == 0
        ) or self.a_offset >= total_rounds:
            return [
                WindowSpec(
                    window_id=0,
                    start_round=0,
                    end_round=total_rounds,
                    commit_start=0,
                    commit_end=total_rounds,
                    kind="parallel_a",
                    depends_on=(),
                    is_final=True,
                )
            ]

        stride = self.a_rounds + self.b_rounds
        layer_a_specs: list[WindowSpec] = []
        layer_b_specs: list[WindowSpec] = []
        window_id = 0

        # Layer A: independent chunks covering [a_offset + k*stride, a_offset + k*stride + a_rounds)
        round_cursor = self.a_offset
        while round_cursor < total_rounds:
            layer_a_commit_start = round_cursor
            layer_a_commit_end = min(total_rounds, round_cursor + self.a_rounds)
            layer_a_start = max(0, layer_a_commit_start - self.buffer_rounds)
            layer_a_end = min(total_rounds, layer_a_commit_end + self.buffer_rounds)
            layer_a_specs.append(
                WindowSpec(
                    window_id=window_id,
                    start_round=layer_a_start,
                    end_round=layer_a_end,
                    commit_start=layer_a_commit_start,
                    commit_end=layer_a_commit_end,
                    kind="parallel_a",
                    depends_on=(),
                    is_final=(layer_a_commit_end >= total_rounds),
                )
            )
            window_id += 1
            round_cursor += stride

        # Optional leading Layer-B window when a_offset > 0 covering [0, a_offset)
        if self.a_offset > 0 and layer_a_specs:
            lead_end = min(total_rounds, layer_a_specs[0].commit_start)
            if lead_end > 0:
                layer_b_specs.append(
                    WindowSpec(
                        window_id=window_id,
                        start_round=0,
                        end_round=min(total_rounds, lead_end + self.buffer_rounds),
                        commit_start=0,
                        commit_end=lead_end,
                        kind="parallel_b",
                        depends_on=(layer_a_specs[0].window_id,),
                        is_final=(lead_end >= total_rounds),
                    )
                )
                window_id += 1

        # Layer B: seam windows filling [layer_a_left.commit_end, layer_a_right.commit_start)
        for index, layer_a_left in enumerate(layer_a_specs):
            seam_start = layer_a_left.commit_end
            if seam_start >= total_rounds:
                break
            layer_a_right = layer_a_specs[index + 1] if index + 1 < len(layer_a_specs) else None
            seam_end = layer_a_right.commit_start if layer_a_right is not None else total_rounds
            if seam_end <= seam_start:
                continue
            layer_b_start = max(0, seam_start - self.buffer_rounds)
            layer_b_end = min(total_rounds, seam_end + self.buffer_rounds)
            dependencies = (
                (layer_a_left.window_id, layer_a_right.window_id)
                if layer_a_right is not None
                else (layer_a_left.window_id,)
            )
            layer_b_specs.append(
                WindowSpec(
                    window_id=window_id,
                    start_round=layer_b_start,
                    end_round=layer_b_end,
                    commit_start=seam_start,
                    commit_end=seam_end,
                    kind="parallel_b",
                    depends_on=dependencies,
                    is_final=(seam_end >= total_rounds),
                )
            )
            window_id += 1

        return layer_a_specs + layer_b_specs

    def build_seam_redecode(
        self,
        failed_window: WindowSpec,
        total_rounds: int,
        *,
        new_window_id: int,
        extra_buffer: int | None = None,
    ) -> WindowSpec:
        """Build a widened seam re-decode window when a parallel window has low confidence."""
        self.seam_redecodes += 1
        padding_rounds = self.buffer_rounds if extra_buffer is None else extra_buffer
        start_round = max(0, failed_window.start_round - padding_rounds)
        end_round = min(total_rounds, failed_window.end_round + padding_rounds)
        return WindowSpec(
            window_id=new_window_id,
            start_round=start_round,
            end_round=end_round,
            commit_start=failed_window.commit_start,
            commit_end=failed_window.commit_end,
            kind="seam_redecode",
            depends_on=(failed_window.window_id,),
            is_final=failed_window.is_final,
        )


class AdaptiveWindow:
    """Lightweight confidence-reactive sliding-window buffer heuristic.

    Adjusts `buffer_rounds` within `[min_buffer, max_buffer]` for *subsequent*
    windows based on scalar confidence scores. For same-window enlarged retries
    (ADaPT, arXiv:2605.01149; Mishima STCG, arXiv:2605.14637), plug in a guarded
    same-tier retry `TierEdge(src=t, dst=t, max_retries=1)` or a custom
    `WindowManagerProtocol` with `make_executor(runner)`.
    """

    def __init__(
        self,
        *,
        commit_rounds: int = 3,
        min_buffer: int = 1,
        max_buffer: int = 7,
        initial_buffer: int = 3,
        low_confidence_threshold: float = 1.5,
        high_confidence_threshold: float = 4.0,
    ) -> None:
        if commit_rounds <= 0:
            raise ValueError("commit_rounds must be > 0")
        if not (0 <= min_buffer <= initial_buffer <= max_buffer):
            raise ValueError("require 0 <= min_buffer <= initial_buffer <= max_buffer")
        self.commit_rounds = commit_rounds
        self.min_buffer = min_buffer
        self.max_buffer = max_buffer
        self.initial_buffer = initial_buffer
        self.current_buffer = initial_buffer
        self.low_confidence_threshold = low_confidence_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.expansions: int = 0
        self.contractions: int = 0
        self._patch_buffers: dict[object, int] = {}

    def reset_for_shot(self) -> None:
        """Reset per-shot buffer depths across all patches while keeping run counters."""
        self.current_buffer = self.initial_buffer
        self._patch_buffers.clear()

    def reset_stats(self) -> None:
        """Reset per-run adaptive counters and per-patch buffer depths."""
        self.current_buffer = self.initial_buffer
        self.expansions = 0
        self.contractions = 0
        self._patch_buffers.clear()

    def buffer_for_patch(self, patch_id: object | None = None) -> int:
        """Return current adaptive buffer depth for `patch_id` (or global default)."""
        if patch_id is None:
            return self.current_buffer
        return self._patch_buffers.get(patch_id, self.initial_buffer)

    def observe_confidence(self, score: float, *, patch_id: object | None = None) -> int:
        """Update buffer depth for `patch_id` (isolated per patch) from confidence score."""
        current_buffer_rounds = self.buffer_for_patch(patch_id)
        if score < self.low_confidence_threshold:
            if current_buffer_rounds < self.max_buffer:
                current_buffer_rounds += 1
                self.expansions += 1
        elif score > self.high_confidence_threshold:
            if current_buffer_rounds > self.min_buffer:
                current_buffer_rounds -= 1
                self.contractions += 1
        if patch_id is not None:
            self._patch_buffers[patch_id] = current_buffer_rounds
        self.current_buffer = current_buffer_rounds
        return current_buffer_rounds

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        """Plan windows using the current adaptive `current_buffer` depth."""
        return SlidingWindow(
            commit_rounds=self.commit_rounds,
            buffer_rounds=self.current_buffer,
        ).plan_windows(total_rounds)

    def next_window(
        self,
        *,
        window_id: int,
        commit_start: int,
        total_rounds: int,
        patch_id: object | None = None,
    ) -> WindowSpec:
        """Emit the next online adaptive window for `patch_id` starting at `commit_start`."""
        buffer_rounds = self.buffer_for_patch(patch_id)
        end_round = min(total_rounds, commit_start + self.commit_rounds + buffer_rounds)
        is_final = end_round >= total_rounds
        commit_end = (
            total_rounds if is_final else min(total_rounds, commit_start + self.commit_rounds)
        )
        return WindowSpec(
            window_id=window_id,
            start_round=commit_start,
            end_round=end_round,
            commit_start=commit_start,
            commit_end=commit_end,
            kind="adaptive",
            depends_on=(window_id - 1,) if window_id > 0 else (),
            is_final=is_final,
        )


@dataclasses.dataclass
class SpeculativeRecord:
    """Tracking state for one speculatively launched window."""

    window_id: int
    patch_id: object
    speculation_depth: int
    predicted_boundary: tuple[int, ...]
    entangled_patches: tuple[object, ...] = ()
    confirmed: bool = False
    restarted: bool = False
    unconfirmed_input: bool = False


@dataclasses.dataclass(frozen=True)
class VerificationOutcome:
    """Result of verifying a speculative window against its true upstream boundary."""

    window_id: int
    matched: bool
    restarted: bool
    temporal_blast_radius: int
    spatial_blast_radius: int
    unconfirmed_input_windows: int


class SpeculativeWindow:
    """Speculative window planner tagging speculative launch depth."""

    def __init__(
        self,
        *,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        max_speculation_depth: int = 4,
    ) -> None:
        self._base = SlidingWindow(commit_rounds=commit_rounds, buffer_rounds=buffer_rounds)
        self.max_speculation_depth = max(1, max_speculation_depth)

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        """Plan windows tagged `kind='speculative'` without blocking dependencies."""
        base_specs = self._base.plan_windows(total_rounds)
        return [
            WindowSpec(
                window_id=spec.window_id,
                start_round=spec.start_round,
                end_round=spec.end_round,
                commit_start=spec.commit_start,
                commit_end=spec.commit_end,
                kind="speculative",
                depends_on=(),
                is_final=spec.is_final,
            )
            for spec in base_specs
        ]


class SpeculativeVerifier:
    """Speculative QEC verifier (2606.24048 / 2607.13062) with propagating-only restart.

    When upstream window `window_id` resolves its true boundary `actual_boundary`,
    compares against the speculated boundary:
    - If `actual_boundary == predicted_boundary`: confirms with zero restarts.
    - If `propagating_only_restart=True` and `propagates=False` (purely local
      Clifford-commuting flip): patches Pauli frame without squashing downstream
      speculative windows (`restarted=False`).
    - Otherwise squashes all downstream speculative windows in the causal cone,
      recording temporal blast radius (# squashed windows) and spatial blast
      radius (# entangled patches affected).
    """

    def __init__(self, *, propagating_only_restart: bool = True) -> None:
        self.propagating_only_restart = propagating_only_restart
        self._active: dict[int, SpeculativeRecord] = {}
        self.total_verified: int = 0
        self.total_mismatches: int = 0
        self.total_restarts: int = 0
        self.total_squashed_windows: int = 0
        self.max_temporal_blast_radius: int = 0
        self.max_spatial_blast_radius: int = 0
        self.ui_window_count: int = 0

    def register(
        self,
        window_id: int,
        patch_id: object,
        predicted_boundary: Sequence[int],
        *,
        speculation_depth: int = 1,
        entangled_patches: Iterable[object] = (),
        unconfirmed_input: bool = False,
    ) -> None:
        """Register an in-flight speculative window."""
        record = SpeculativeRecord(
            window_id=window_id,
            patch_id=patch_id,
            speculation_depth=speculation_depth,
            predicted_boundary=tuple(int(value) for value in predicted_boundary),
            entangled_patches=tuple(entangled_patches),
            unconfirmed_input=unconfirmed_input,
        )
        self._active[window_id] = record
        if unconfirmed_input:
            self.ui_window_count += 1

    def verify(
        self,
        window_id: int,
        actual_boundary: Sequence[int],
        *,
        propagates: bool = True,
    ) -> VerificationOutcome:
        """Verify window `window_id` and compute temporal/spatial blast radius."""
        self.total_verified += 1
        record = self._active.get(window_id)

        def _no_restart(*, matched: bool) -> VerificationOutcome:
            return VerificationOutcome(
                window_id=window_id,
                matched=matched,
                restarted=False,
                temporal_blast_radius=0,
                spatial_blast_radius=0,
                unconfirmed_input_windows=self.ui_window_count,
            )

        if record is None:
            return _no_restart(matched=True)
        actual = tuple(int(value) for value in actual_boundary)
        if actual == record.predicted_boundary:
            record.confirmed = True
            return _no_restart(matched=True)

        self.total_mismatches += 1
        if self.propagating_only_restart and not propagates:
            record.confirmed = True
            return _no_restart(matched=False)

        # Propagating mis-speculation -> squash downstream windows in causal cone
        downstream_records = [
            active_record
            for active_window_id, active_record in self._active.items()
            if active_window_id >= window_id and not active_record.confirmed
        ]
        affected_patches: set[object] = {record.patch_id, *record.entangled_patches}
        for downstream_record in downstream_records:
            downstream_record.restarted = True
            affected_patches.add(downstream_record.patch_id)
            affected_patches.update(downstream_record.entangled_patches)
        temporal_blast = len(downstream_records)
        spatial_blast = len(affected_patches)
        self.total_restarts += 1
        self.total_squashed_windows += temporal_blast
        if temporal_blast > self.max_temporal_blast_radius:
            self.max_temporal_blast_radius = temporal_blast
        if spatial_blast > self.max_spatial_blast_radius:
            self.max_spatial_blast_radius = spatial_blast

        return VerificationOutcome(
            window_id=window_id,
            matched=False,
            restarted=True,
            temporal_blast_radius=temporal_blast,
            spatial_blast_radius=spatial_blast,
            unconfirmed_input_windows=self.ui_window_count,
        )


class NonBlockingSlidingWindow(SlidingWindow):
    """Non-blocking sliding window with asynchronous strong-tier reconciliation.

    Decouples the sequential fast entry-tier sliding pipeline from slower
    escalated strong-tier reconciliation:
    - When the entry tier converges (including low-confidence soft escalations),
      it commits provisional logical flips and propagates its provisional right
      seam so window `k + 1` launches immediately without stalling on downstream
      reconciliation of window `k`.
    - When the entry tier suffers a non-converged hard abort (`converged=False`
      or timeout), window `k + 1` waits for the escalation tier to resolve the
      exact seam rather than speculating past an empty abort boundary.
    - When downstream reconciliation of window `k` completes, per-patch ordered
      reconciliation checks the seam delta `A_final(k) XOR A_spec(k)` and
      repairs downstream windows according to `repair_mode`:
      - `"causal_ripple"` (default): replays downstream windows on `replay_tier`
        (or `entry_tier` if None) whenever their input seam changed, escalating
        only if the replayed decode itself escalates — matching synchronous
        `SlidingWindow` bit-for-bit.
      - `"strong_ripple"`: repairs downstream seam mismatches directly on the
        escalation tier.
      - `"none"`: applies downstream logical flips without downstream seam repair.
    """

    def __init__(
        self,
        *,
        commit_rounds: int = 3,
        buffer_rounds: int = 3,
        terminal_policy: str = "flush",
        repair_mode: Literal["none", "causal_ripple", "strong_ripple"] = "causal_ripple",
        replay_tier: str | None = None,
        parallel_escalation_max_utilization: float | None = None,
        preempt_cancelled_speculation: bool = False,
        eager_primary_release: bool = True,
    ) -> None:
        super().__init__(
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
            terminal_policy=terminal_policy,
        )
        if repair_mode not in ("none", "causal_ripple", "strong_ripple"):
            raise ValueError(
                "repair_mode must be 'none', 'causal_ripple', or 'strong_ripple', "
                f"got {repair_mode!r}"
            )
        if (
            parallel_escalation_max_utilization is not None
            and parallel_escalation_max_utilization < 0.0
        ):
            raise ValueError(
                "parallel_escalation_max_utilization must be >= 0 or None, "
                f"got {parallel_escalation_max_utilization!r}"
            )
        self.repair_mode: Literal["none", "causal_ripple", "strong_ripple"] = repair_mode
        self.replay_tier = replay_tier
        self.parallel_escalation_max_utilization = parallel_escalation_max_utilization
        self.preempt_cancelled_speculation = bool(preempt_cancelled_speculation)
        self.eager_primary_release = bool(eager_primary_release)


__all__ = [
    "AdaptiveWindow",
    "NonBlockingSlidingWindow",
    "ParallelWindow",
    "SlidingWindow",
    "SpeculativeRecord",
    "SpeculativeVerifier",
    "SpeculativeWindow",
    "VerificationOutcome",
    "WindowSpec",
]
