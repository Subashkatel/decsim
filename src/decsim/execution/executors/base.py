"""Base `WindowExecutor` ABC and shared seam-propagation and inter-tier link helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from decsim.core.interfaces import DecodeJob, DecodeResult, TransferItem
from decsim.execution.shot_state import PatchRunState
from decsim.hierarchy import TierEdge
from decsim.hierarchy.pool import TierExecutionRecord
from decsim.hierarchy.windows import WindowSpec
from decsim.observe.metrics import LatencyBreakdown
from decsim.workloads.dem import WindowErrorModel
from decsim.workloads.workloads import PatchStream

if TYPE_CHECKING:
    from decsim.execution.shot_runner import ShotRunner

__all__ = [
    "WindowExecutor",
    "WindowTimingContext",
    "_apply_result_seam",
    "_detectors_with_seam",
    "_extract_result_seam",
    "_extract_right_seam",
    "_job_size_bits",
    "_release_link_credit",
    "_require_physical_edges",
    "_send_via_edge_link",
]


class WindowTimingContext(NamedTuple):
    """Per-window timing and retention context returned by `ShotRunner.prepare_window_timing`."""

    last_round: int
    arrival_ticks: int
    dependency_wait_ticks: int
    round_keys: list[Any]
    deadline_ticks: int | None


def _release_link_credit(link: Any, now_ticks: int) -> None:
    """Release one flow-control credit on `link` if supported."""
    if link is not None and hasattr(link, "release_credit"):
        link.release_credit(now_ticks, 1)


def _require_physical_edges(
    tier_name: str,
    window_id: int,
    decode_result: DecodeResult,
    *,
    dropped: bool = False,
    context: str = "non-final window",
) -> None:
    """Raise `ValueError` if seam propagation needs edges or seam flips on a converged decode."""
    if (
        not dropped
        and not decode_result.timed_out
        and decode_result.converged
        and decode_result.physical_edges is None
        and decode_result.seam_flips is None
    ):
        raise ValueError(
            f"Decoder on tier {tier_name!r} returned physical_edges=None and seam_flips=None "
            f"on {context} {window_id}. Window seam propagation requires either physical fault "
            "selections (`physical_edges`) or pre-extracted boundary detector flips "
            "(`seam_flips`). Return one of them or run whole-shot decoding "
            "(`SlidingWindow(commit_rounds=total_rounds, buffer_rounds=0)`)."
        )


def _extract_result_seam(
    window_model: WindowErrorModel,
    decode_result: DecodeResult,
    *,
    dropped: bool = False,
) -> dict[str, frozenset[int]]:
    """Extract mod-2 `{'left', 'right'}` seam flips from `decode_result`."""
    if dropped or decode_result.timed_out or not decode_result.converged:
        return {"left": frozenset(), "right": frozenset()}
    if decode_result.seam_flips is not None:
        extracted_seams = {
            str(face_name): frozenset(int(detector_id) for detector_id in detector_ids)
            for face_name, detector_ids in decode_result.seam_flips.items()
        }
        extracted_seams.setdefault("left", frozenset())
        extracted_seams.setdefault("right", frozenset())
        return extracted_seams
    if decode_result.physical_edges is not None:
        return window_model.extract_seam_flips(decode_result.physical_edges)
    return {"left": frozenset(), "right": frozenset()}


def _extract_right_seam(
    tier_name: str,
    window_spec: WindowSpec,
    total_rounds: int,
    window_model: WindowErrorModel,
    decode_result: DecodeResult,
    *,
    dropped: bool = False,
) -> frozenset[int]:
    """Validate and extract right-seam flips for non-final windows (empty on final window)."""
    if window_spec.commit_end >= total_rounds:
        return frozenset()
    _require_physical_edges(tier_name, window_spec.window_id, decode_result, dropped=dropped)
    return _extract_result_seam(window_model, decode_result, dropped=dropped)["right"]


def _apply_result_seam(
    window_model: WindowErrorModel,
    decode_result: DecodeResult,
    residual_detectors: np.ndarray,
    *,
    dropped: bool = False,
) -> int:
    """Apply boundary seam flips from `decode_result` (`seam_flips` or `physical_edges`)."""
    if dropped or decode_result.timed_out or not decode_result.converged:
        return 0
    if decode_result.seam_flips is not None:
        return window_model.apply_seam_flips(decode_result.seam_flips, residual_detectors)
    if decode_result.physical_edges is not None:
        return window_model.apply_commit_seam(decode_result.physical_edges, residual_detectors)
    return 0


def _detectors_with_seam(raw_detectors: np.ndarray, input_seam: frozenset[int]) -> np.ndarray:
    """Return a copy of `raw_detectors` with global detector IDs in `input_seam` XORed by 1."""
    if not input_seam or raw_detectors.size == 0:
        return raw_detectors
    detectors = raw_detectors.copy()
    detector_count = int(detectors.size)
    for global_detector_id in input_seam:
        detector_index = int(global_detector_id)
        if 0 <= detector_index < detector_count:
            detectors[detector_index] ^= 1
    return detectors


def _job_size_bits(job: DecodeJob) -> int:
    """Exact syndrome payload size in bits (supports zero-Stim `TimingCatalog` metadata)."""
    if job.syndrome.size > 0:
        return int(job.syndrome.size)
    return max(1, int(job.metadata.get("size_bits", 1)))


def _send_via_edge_link(
    runner: ShotRunner,
    edge: TierEdge,
    patch_id: str,
    item_id: int,
    downstream_job: DecodeJob,
    release_ticks: int,
    on_arrive: Callable[[int, bool], None],
) -> None:
    """Emit flow_start observer event and transmit `downstream_job` over `edge.link`."""
    system = runner.system
    if system.observers:
        system._emit(
            "flow_start",
            release_ticks,
            {
                "shot": runner.shot_index,
                "flow_id": f"{patch_id}:{item_id}:{edge.src}->{edge.dst}",
                "lane": edge.src,
                "name": f"{edge.src}->{edge.dst}",
            },
        )
    if edge.link is None:
        on_arrive(release_ticks, False)
        return
    transfer_item = TransferItem(
        item_id=item_id,
        flow_id=f"{patch_id}:{edge.src}->{edge.dst}",
        arrival_ticks=release_ticks,
        size_bits=_job_size_bits(downstream_job),
        header_bits=64,
    )
    edge.link.send(
        transfer_item,
        release_ticks,
        lambda _item, arrival_ticks, was_dropped: on_arrive(arrival_ticks, was_dropped),
    )


class WindowExecutor(ABC):
    """Strategy interface encapsulating one windowing mode's lifecycle."""

    def __init__(self, runner: ShotRunner) -> None:
        self.runner = runner

    def emit_tier_done(
        self,
        tier_name: str,
        job: DecodeJob,
        execution_record: TierExecutionRecord,
        *,
        flow_id: str,
        flow_name: str,
        extra_payload: dict[str, Any] | None = None,
    ) -> None:
        """Forward a tier execution record to system observers."""
        system = self.runner.system
        system.hierarchy._emit_tier_done_events(
            system.observers,
            shot_index=self.runner.shot_index,
            tier_name=tier_name,
            job=job,
            execution_record=execution_record,
            flow_id=flow_id,
            flow_name=flow_name,
            extra_payload=extra_payload,
        )

    def offload_primary_pins_if_shadow(
        self,
        patch_state: PatchRunState,
        window_id: int,
        round_keys: list[Any],
        now_ticks: int,
        *,
        target_tier: str | None = None,
    ) -> str | None:
        """Under `shadow_stream`, hand off escalated pins from primary to downstream tier."""
        system = self.runner.system
        if system.retention.mode != "shadow_stream" or not round_keys:
            return None
        entry_tier = system.hierarchy.entry_tier
        holder_tier = target_tier or next(
            (edge.dst for edge in system.hierarchy.edges if edge.src == entry_tier), "shadow"
        )
        self.runner.pin_retention(
            patch_state, window_id, round_keys, holder_tier=holder_tier, now_ticks=now_ticks
        )
        self.runner.release_retention(
            patch_state, window_id, round_keys, holder_tier=entry_tier, now_ticks=now_ticks
        )
        return holder_tier

    def init_patch_plans(self, patch: PatchStream) -> list[WindowSpec]:
        """Build initial `WindowSpec` list for `patch`."""
        return self.runner.system.window_manager.plan_windows(patch.total_rounds)

    def init_patch_extras(self, patch_state: PatchRunState) -> None:
        """Attach optional mode-specific state onto `patch_state`."""
        del patch_state

    def on_patch_progress(self, patch_state: PatchRunState) -> None:
        """Release any held escalations or windows before trying new launches."""
        self.runner.try_release_held_escalations(patch_state)

    def can_launch_more(self, patch_state: PatchRunState) -> bool:
        """Return False if strategy-specific concurrency or cooldown blocks launching."""
        del patch_state
        return True

    def is_absorbed(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Return True if `window_id` was absorbed by an earlier strong region."""
        del patch_state, window_id
        return False

    def is_dependency_ready(self, patch_state: PatchRunState, dependency_window_id: int) -> bool:
        """Return True if `dependency_window_id` satisfies launch readiness."""
        return dependency_window_id in patch_state.committed_windows or self.is_absorbed(
            patch_state, dependency_window_id
        )

    def is_rollback_launch(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Return True if `window_id` is being re-launched after a speculative squash."""
        del patch_state, window_id
        return False

    def is_stale_feedback(
        self, patch_state: PatchRunState, window_id: int, generation: int | None
    ) -> bool:
        """Return True if an async feedback callback belongs to a squashed generation."""
        del patch_state, window_id, generation
        return False

    def consume_pin_holder(self, patch_state: PatchRunState, window_id: int) -> bool:
        """Claim ownership of retention pin release once feedback is confirmed live."""
        del patch_state, window_id
        return True

    def record_window_metrics(
        self,
        patch_state: PatchRunState,
        window_id: int,
        breakdown: LatencyBreakdown,
        is_deadline_miss: bool,
    ) -> None:
        """Record completed window metrics (overridden by `SpeculativeExecutor`)."""
        del patch_state, window_id
        self.runner.breakdowns.append(breakdown)
        self.runner.latencies_us.append(breakdown.total_us)
        if is_deadline_miss:
            self.runner.metrics.deadline_miss_count += 1

    def finalize_patch(self, patch_state: PatchRunState) -> None:
        """Post-`engine.run()` strategy finalization (for example, speculative metric flush)."""
        del patch_state

    @abstractmethod
    def launch_window(
        self, patch_state: PatchRunState, window_spec: WindowSpec, *, is_rollback: bool
    ) -> None:
        """Build `WindowErrorModel` and `DecodeJob` and submit `window_spec` to the hierarchy."""
