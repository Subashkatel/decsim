"""Base `WindowExecutor` ABC and shared seam-propagation / inter-tier link helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.hierarchy import TierEdge
from decsim.interfaces import DecodeJob, DecodeResult, TransferItem
from decsim.observe.metrics import LatencyBreakdown
from decsim.pool import TierExecutionRecord
from decsim.shot_state import PatchRunState
from decsim.windows.schemes import WindowSpec
from decsim.workloads.workloads import PatchStream

if TYPE_CHECKING:
    from decsim.shot_runner import ShotRunner

__all__ = [
    "WindowExecutor",
    "WindowTimingCtx",
    "_apply_result_seam",
    "_dets_with_seam",
    "_extract_result_seam",
    "_extract_right_seam",
    "_job_size_bits",
    "_release_link_credit",
    "_require_physical_edges",
    "_send_via_edge_link",
]


class WindowTimingCtx(NamedTuple):
    """Per-window timing & retention context returned by `ShotRunner.prepare_window_timing`."""

    last_r: int
    t_window_arr: int
    dep_wait_ticks: int
    r_keys: list[Any]
    deadline: int | None


def _release_link_credit(link: Any, now: int) -> None:
    """Release one flow-control credit on `link` if supported."""
    if link is not None and hasattr(link, "release_credit"):
        link.release_credit(now, 1)


def _require_physical_edges(
    tier_name: str,
    window_id: int,
    res: DecodeResult,
    *,
    dropped: bool = False,
    context: str = "non-final window",
) -> None:
    """Raise `ValueError` if seam propagation needs edges/seam_flips on a converged decode."""
    if (
        not dropped
        and not res.timed_out
        and res.converged
        and res.physical_edges is None
        and res.seam_flips is None
    ):
        raise ValueError(
            f"Decoder on tier {tier_name!r} returned physical_edges=None and seam_flips=None "
            f"on {context} {window_id}. Window seam propagation requires either physical fault "
            "selections (`physical_edges`) or pre-extracted boundary detector flips "
            "(`seam_flips`). Return one of them or run whole-shot decoding "
            "(`SlidingWindow(commit_rounds=total_rounds, buffer_rounds=0)`)."
        )


def _extract_result_seam(
    wm: WindowErrorModel,
    res: DecodeResult,
    *,
    dropped: bool = False,
) -> dict[str, frozenset[int]]:
    """Extract mod-2 `{'left', 'right'}` seam flips from `res` (empty on abort/timeout/drop)."""
    if dropped or res.timed_out or not res.converged:
        return {"left": frozenset(), "right": frozenset()}
    if res.seam_flips is not None:
        return {
            "left": frozenset(int(g) for g in res.seam_flips.get("left", ())),
            "right": frozenset(int(g) for g in res.seam_flips.get("right", ())),
        }
    if res.physical_edges is not None:
        return wm.extract_seam_flips(res.physical_edges)
    return {"left": frozenset(), "right": frozenset()}


def _extract_right_seam(
    tier_name: str,
    spec: WindowSpec,
    total_rounds: int,
    wm: WindowErrorModel,
    res: DecodeResult,
    *,
    dropped: bool = False,
) -> frozenset[int]:
    """Validate and extract right-seam flips for non-final windows (empty on final window)."""
    if spec.commit_end >= total_rounds:
        return frozenset()
    _require_physical_edges(tier_name, spec.window_id, res, dropped=dropped)
    return _extract_result_seam(wm, res, dropped=dropped)["right"]


def _apply_result_seam(
    wm: WindowErrorModel,
    res: DecodeResult,
    residual_dets: np.ndarray,
    *,
    dropped: bool = False,
) -> int:
    """Apply boundary seam flips from `res` (either `seam_flips` or `physical_edges`)."""
    if dropped or res.timed_out or not res.converged:
        return 0
    if res.seam_flips is not None:
        return wm.apply_seam_flips(res.seam_flips, residual_dets)
    if res.physical_edges is not None:
        return wm.apply_commit_seam(res.physical_edges, residual_dets)
    return 0


def _dets_with_seam(raw_dets: np.ndarray, seam_in: frozenset[int]) -> np.ndarray:
    """Return a copy of `raw_dets` with global detector IDs in `seam_in` XORed by 1."""
    if not seam_in or raw_dets.size == 0:
        return raw_dets
    dets = raw_dets.copy()
    n_det = int(dets.size)
    for g_det in seam_in:
        gi = int(g_det)
        if 0 <= gi < n_det:
            dets[gi] ^= 1
    return dets


def _job_size_bits(job: DecodeJob) -> int:
    """Exact syndrome payload size in bits (supports zero-Stim `TimingCatalog` metadata)."""
    if job.syndrome.size > 0:
        return int(job.syndrome.size)
    return max(1, int(job.metadata.get("size_bits", 1)))


def _send_via_edge_link(
    runner: ShotRunner,
    edge: TierEdge,
    pid: str,
    item_id: int,
    sjob: DecodeJob,
    t_rel: int,
    on_arrive: Callable[[int, bool], None],
) -> None:
    """Emit flow_start observer event and transmit `sjob` over `edge.link` (or immediately)."""
    sys_inst = runner.system
    if sys_inst.observers:
        sys_inst._emit(
            "flow_start",
            t_rel,
            {
                "shot": runner.shot_idx,
                "flow_id": f"{pid}:{item_id}:{edge.src}->{edge.dst}",
                "lane": edge.src,
                "name": f"{edge.src}->{edge.dst}",
            },
        )
    if edge.link is None:
        on_arrive(t_rel, False)
        return
    l_item = TransferItem(
        item_id=item_id,
        flow_id=f"{pid}:{edge.src}->{edge.dst}",
        arrival_ticks=t_rel,
        size_bits=_job_size_bits(sjob),
        header_bits=64,
    )
    edge.link.send(l_item, t_rel, lambda _it, _ta, _dr: on_arrive(_ta, _dr))


class WindowExecutor(ABC):
    """Strategy interface encapsulating one windowing mode's lifecycle."""

    def __init__(self, runner: ShotRunner) -> None:
        self.runner = runner

    def emit_tier_done(
        self,
        tier_name: str,
        job: DecodeJob,
        rec: TierExecutionRecord,
        *,
        flow_id: str,
        flow_name: str,
        extra_payload: dict[str, Any] | None = None,
    ) -> None:
        """Forward a tier execution record to system observers."""
        sys_inst = self.runner.system
        sys_inst.hierarchy._emit_tier_done_events(
            sys_inst.observers,
            shot_idx=self.runner.shot_idx,
            tier_name=tier_name,
            job=job,
            rec=rec,
            flow_id=flow_id,
            flow_name=flow_name,
            extra_payload=extra_payload,
        )

    def offload_primary_pins_if_shadow(
        self,
        st: PatchRunState,
        wid: int,
        r_keys: list[Any],
        now: int,
        *,
        dst_tier: str | None = None,
    ) -> str | None:
        """Under `shadow_stream`, hand off escalated pins from primary to downstream tier."""
        sys_inst = self.runner.system
        if sys_inst.retention.mode != "shadow_stream" or not r_keys:
            return None
        entry_tier = sys_inst.hierarchy.entry_tier
        target = dst_tier or next(
            (e.dst for e in sys_inst.hierarchy.edges if e.src == entry_tier), "shadow"
        )
        self.runner.pin_retention(st, wid, r_keys, holder_tier=target, now=now)
        self.runner.release_retention(st, wid, r_keys, holder_tier=entry_tier, now=now)
        return target

    def init_patch_plans(self, patch: PatchStream) -> list[WindowSpec]:
        """Build initial `WindowSpec` list for `patch`."""
        return self.runner.system.window_manager.plan_windows(patch.total_rounds)

    def init_patch_extras(self, st: PatchRunState) -> None:
        """Attach optional mode-specific state onto `st`."""
        del st

    def on_patch_progress(self, st: PatchRunState) -> None:
        """Release any held escalations/windows before trying new launches."""
        self.runner.try_release_held_escalations(st)

    def can_launch_more(self, st: PatchRunState) -> bool:
        """Return False if strategy-specific concurrency/cooldown blocks launching."""
        del st
        return True

    def is_absorbed(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` was absorbed by an earlier strong region."""
        del st, wid
        return False

    def is_dep_ready(self, st: PatchRunState, dep_wid: int) -> bool:
        """Return True if dependency `dep_wid` satisfies launch readiness."""
        return dep_wid in st.committed_windows or self.is_absorbed(st, dep_wid)

    def is_rollback_launch(self, st: PatchRunState, wid: int) -> bool:
        """Return True if `wid` is being re-launched after a speculative squash."""
        del st, wid
        return False

    def is_stale_feedback(self, st: PatchRunState, wid: int, spec_gen: int | None) -> bool:
        """Return True if an async feedback callback belongs to a squashed generation."""
        del st, wid, spec_gen
        return False

    def consume_pin_holder(self, st: PatchRunState, wid: int) -> bool:
        """Claim ownership of retention pin release once feedback is confirmed live."""
        del st, wid
        return True

    def record_window_metrics(
        self, st: PatchRunState, wid: int, bd: LatencyBreakdown, is_dl_miss: bool
    ) -> None:
        """Record completed window metrics (overridden by SpeculativeExecutor)."""
        del st, wid
        self.runner.breakdowns.append(bd)
        self.runner.latencies_us.append(bd.total_us)
        if is_dl_miss:
            self.runner.metrics.dl_misses += 1

    def finalize_patch(self, st: PatchRunState) -> None:
        """Post-`eng.run()` strategy finalization (e.g., speculative metric flush)."""
        del st

    @abstractmethod
    def launch_window(self, st: PatchRunState, spec: WindowSpec, *, is_rollback: bool) -> None:
        """Build `WindowErrorModel` & `DecodeJob` and submit `spec` to the hierarchy."""
