"""Phase 5 regression tests: P5a (buffers, spatial windows, scopes, invalidation)
and P5b (schedulers, moldable gangs, self-retry, min-weight race).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from decsim.benchmarks.drivers import PeriodicDriver
from decsim.benchmarks.harnesses import BufferBench
from decsim.core.engine import ROOM_CLOCK_1GHZ, Clock, Engine, us_to_ticks
from decsim.core.interfaces import (
    BufferUnit,
    DecodeJob,
    DecodeResult,
    QueueJob,
    SoftConfidence,
    StageCycles,
)
from decsim.decoders.backends import PyMatchingDecoder
from decsim.decoders.timing import FixedLatency
from decsim.execution.executors.base import _extract_result_seam
from decsim.execution.system import System
from decsim.hardware.controller import Controller
from decsim.hardware.qpu import SuperconductingQpu
from decsim.hierarchy import DecodeHierarchy, Tier, TierEdge
from decsim.hierarchy.escalation import FixedThreshold
from decsim.hierarchy.pool import DecoderPool
from decsim.hierarchy.schedulers import FifoScheduler
from decsim.hierarchy.scopes import EscalationSlice, RedoWindow, invoke_build_slice
from decsim.hierarchy.windows import (
    NonBlockingSlidingWindow,
    ParallelWindow,
    SlidingWindow,
    WindowSpec,
)
from decsim.transport.buffers import PortedSyndromeBuffer, SyndromeBuffer
from decsim.workloads.circuits import surface_code_memory
from decsim.workloads.dem import WindowErrorModel
from decsim.workloads.workloads import Workload, from_stim


class _AlwaysEscalate:
    def should_escalate(self, _job: DecodeJob, _result: DecodeResult, _now: int) -> bool:
        return True


class _ZeroDecoder:
    name = "zero"

    def decode(self, job: DecodeJob) -> DecodeResult:
        obs_count = (
            int(getattr(job.window_model, "observable_count", 1))
            if job.window_model is not None
            else 1
        )
        return DecodeResult(
            logical_flips=(0,) * max(1, obs_count),
            seam_flips={"left": frozenset(), "right": frozenset()},
        )


def _dummy_window_model(
    *,
    boundary_kind: str = "standard",
    metadata: dict[str, object] | None = None,
) -> WindowErrorModel:
    return WindowErrorModel(
        detector_count=1,
        observable_count=1,
        fault_count=1,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.array([0], dtype=np.int32),
        check_matrix=sp.csc_matrix(np.array([[1]], dtype=np.uint8)),
        observable_matrix=np.array([[1]], dtype=np.uint8),
        owned_observable_matrix=np.array([[1]], dtype=np.uint8),
        fault_is_owned=np.array([True], dtype=bool),
        buffer_boundary_edges=np.array([0], dtype=np.uint8),
        priors=np.array([0.01], dtype=np.float64),
        weights=np.array([4.595], dtype=np.float64),
        endpoint_a=np.array([0], dtype=np.int32),
        endpoint_b=np.array([-1], dtype=np.int32),
        is_graphlike=True,
        boundary_kind=boundary_kind,
        metadata=metadata,
    )


def _small_workload(*, total_rounds: int = 12, distance: int = 3) -> Workload:
    circuit = surface_code_memory(
        distance=distance,
        rounds=total_rounds,
        physical_error_rate=0.003,
    )
    return from_stim(circuit, name=f"d{distance}_r{total_rounds}", distance=distance, p=0.003)


def test_p5a_buffer_depth_and_ported_read_in_system_and_bench() -> None:
    """PortedSyndromeBuffer.read() charges port latency in System and BufferBench."""
    buf = SyndromeBuffer(capacity_units=8)
    assert buf.depth() == 0
    buf.write(BufferUnit(unit_key=(0, 0), stream_id=0, size_bits=16, arrival_ticks=0), now=0)
    assert buf.depth() == 1

    # BufferBench must bill PortedSyndromeBuffer read port contention when read() exists
    ported_bench_buf = PortedSyndromeBuffer(
        capacity_units=16,
        read_ports=1,
        write_ports=1,
        rw_ports=0,
        clock=Clock(mhz=1.0),  # 1 us per port cycle
    )
    driver = PeriodicDriver(period_us=0.5, count=8, size_bits=32)
    bench = BufferBench(buffer=ported_bench_buf, driver=driver, service_us=0.2)
    res = bench.run()
    assert res.admitted == 8
    assert ported_bench_buf.stats.reads == 8

    # System must invoke syndrome_buffer.read() in prepare_window_timing
    ported_sys_buf = PortedSyndromeBuffer(
        capacity_units=64,
        read_ports=1,
        write_ports=1,
        rw_ports=0,
        clock=Clock(mhz=2.0),  # 0.5 us per read cycle
    )
    workload = _small_workload(total_rounds=8)
    hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.2),
                num_units=1,
            )
        ],
        entry_tier="L1",
    )
    system = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        syndrome_buffer=ported_sys_buf,
        window_manager=SlidingWindow(commit_rounds=2, buffer_rounds=2),
        hierarchy=hierarchy,
    )
    report = system.run(workload, shots=2, seed=7)
    assert report.num_shots == 2
    assert ported_sys_buf.stats.reads > 0


def test_p5a_spatial_window_spec_custom_model_and_named_seams() -> None:
    """SlidingExecutor honors WindowSpec.window_model and preserves arbitrary seam keys."""
    dummy_model = _dummy_window_model()
    seam_dict = _extract_result_seam(
        dummy_model,
        DecodeResult(
            logical_flips=(0,),
            seam_flips={"north": frozenset({1, 2}), "south": frozenset({3})},
        ),
    )
    assert seam_dict["north"] == frozenset({1, 2})
    assert seam_dict["south"] == frozenset({3})

    # Custom spatial WindowSpec with pre-built WindowErrorModel bypasses 1D DEM slicing
    workload = _small_workload(total_rounds=6)
    seen_regions: list[str | None] = []

    class SpatialWindowManager(SlidingWindow):
        def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
            specs = super().plan_windows(total_rounds)
            out: list[WindowSpec] = []
            for spec in specs:
                custom_model = _dummy_window_model(
                    boundary_kind="spatial_cut",
                    metadata={"region": f"tile_{spec.window_id}"},
                )
                out.append(
                    dataclasses.replace(
                        spec,
                        region_id=f"tile_{spec.window_id}",
                        detector_indices=(0,),
                        window_model=custom_model,
                        metadata={"custom": True},
                    )
                )
            return out

    class RecordingZeroDecoder(_ZeroDecoder):
        def decode(self, job: DecodeJob) -> DecodeResult:
            assert job.window_model is not None
            seen_regions.append(str(job.window_model.metadata.get("region")))
            assert job.window_model.boundary_kind == "spatial_cut"
            return DecodeResult(
                logical_flips=(0,) * max(1, job.window_model.observable_count),
                seam_flips={"north": frozenset(), "right": frozenset()},
            )

    system = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=SpatialWindowManager(commit_rounds=3, buffer_rounds=0),
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=RecordingZeroDecoder(),
                    timing=FixedLatency(latency_us=0.2),
                )
            ],
            entry_tier="L1",
        ),
    )
    report = system.run(workload, shots=1, seed=5)
    assert report.num_shots == 1
    # surface_code_memory(rounds=6) has 6 + 1 = 7 detector rounds -> 3 windows with commit_rounds=3
    assert seen_regions == ["tile_0", "tile_1", "tile_2"]


def test_p5a_scope_job_result_forwarding_parallel_nonblocking_and_invalidation() -> None:
    """Custom EscalationScope receives job+result; ParallelExecutor & NonBlocking honor it;
    default 1D SlidingExecutor raises NotImplementedError on spatial detector_indices;
    ShotRunner.invalidate_window drops queued/committed state safely.
    """
    seen_calls: list[tuple[int, bool]] = []

    class EnlargingScope:
        name = "enlarging_scope"

        def build_slice(
            self,
            *,
            start_round: int,
            end_round: int,
            commit_start: int,
            commit_end: int,
            total_rounds: int,
            job: DecodeJob | None = None,
            result: DecodeResult | None = None,
        ) -> EscalationSlice:
            seen_calls.append((start_round, job is not None and result is not None))
            # Widen forward by 2 rounds (testing future-causality hold in NonBlocking!)
            return EscalationSlice(
                start_round=start_round,
                end_round=min(total_rounds, end_round + 2),
                commit_start=commit_start,
                commit_end=commit_end,
                scope_name=self.name,
            )

    # Direct invoke_build_slice compatibility for both 5-arg and 7-arg scopes
    spec = WindowSpec(window_id=0, start_round=0, end_round=4, commit_start=0, commit_end=2)
    s_legacy = invoke_build_slice(
        RedoWindow(),
        start_round=spec.start_round,
        end_round=spec.end_round,
        commit_start=spec.commit_start,
        commit_end=spec.commit_end,
        total_rounds=10,
    )
    assert (s_legacy.start_round, s_legacy.end_round) == (0, 4)

    # 1. NonBlockingSlidingExecutor honors widening scope + holds until future rounds arrive
    workload = _small_workload(total_rounds=10)
    nb_hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.2),
            ),
            Tier(
                name="L2",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.5),
            ),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=_AlwaysEscalate(),
                scope=EnlargingScope(),
            )
        ],
        entry_tier="L1",
    )
    nb_system = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=NonBlockingSlidingWindow(commit_rounds=2, buffer_rounds=2),
        hierarchy=nb_hierarchy,
    )
    nb_report = nb_system.run(workload, shots=2, seed=11)
    assert nb_report.num_shots == 2
    assert len(seen_calls) > 0
    assert all(has_job_and_res for _, has_job_and_res in seen_calls)

    # 2. ParallelExecutor honors custom Layer-A scope verbatim
    par_seen: list[str] = []

    class CustomParallelScope:
        name = "custom_parallel_scope"

        def build_slice(
            self,
            *,
            start_round: int,
            end_round: int,
            commit_start: int,
            commit_end: int,
            total_rounds: int,
            job: DecodeJob | None = None,
            result: DecodeResult | None = None,
        ) -> EscalationSlice:
            par_seen.append(f"s{start_round}:{job is not None}:{result is not None}")
            return EscalationSlice(
                start_round=start_round,
                end_round=min(total_rounds, end_round),
                commit_start=commit_start,
                commit_end=commit_end,
                scope_name=self.name,
            )

    par_hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.2),
            ),
            Tier(
                name="L2",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=0.5),
            ),
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L2",
                policy=_AlwaysEscalate(),
                scope=CustomParallelScope(),
            )
        ],
        entry_tier="L1",
    )
    par_system = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=ParallelWindow(a_rounds=2, b_rounds=2, buffer_rounds=1),
        hierarchy=par_hierarchy,
    )
    par_report = par_system.run(_small_workload(total_rounds=12), shots=1, seed=13)
    assert par_report.num_shots == 1
    assert len(par_seen) > 0 and all(s.endswith(":True:True") for s in par_seen)

    # 3. Spatial detector_indices on default 1D SlidingExecutor raises NotImplementedError
    class BadDetectorIndexScope:
        name = "spatial_det_idx"

        def build_slice(
            self,
            *,
            start_round: int,
            end_round: int,
            commit_start: int,
            commit_end: int,
            total_rounds: int,
        ) -> EscalationSlice:
            return EscalationSlice(
                start_round=start_round,
                end_round=min(total_rounds, end_round),
                commit_start=commit_start,
                commit_end=commit_end,
                detector_indices=(0, 1),
                scope_name=self.name,
            )

    bad_sys = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=0),
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.2),
                ),
                Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.4),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=_AlwaysEscalate(),
                    scope=BadDetectorIndexScope(),
                )
            ],
            entry_tier="L1",
        ),
    )
    try:
        bad_sys.run(_small_workload(total_rounds=6), shots=1, seed=1)
        raise AssertionError("Expected NotImplementedError for 1D SlidingExecutor detector_indices")
    except NotImplementedError:
        pass

    # 4. ShotRunner.invalidate_window cleanly discards state
    from decsim.execution.shot_runner import ShotRunner

    inv_wl = _small_workload(total_rounds=6)
    inv_sys = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=0),
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.2),
                )
            ],
            entry_tier="L1",
        ),
    )
    patch = inv_wl.patches[0]
    patch_id = patch.patch_id
    runner = ShotRunner(
        system=inv_sys,
        workload=inv_wl,
        patch_samples={
            patch_id: (
                np.zeros((1, patch.catalog.detector_count), dtype=np.uint8),
                np.zeros((1, patch.catalog.observable_count), dtype=np.uint8),
            )
        },
        shot_index=0,
        global_shot_index=0,
        latencies_us=[],
        breakdowns=[],
    )
    runner.run()
    ps = runner.patch_states[patch_id]
    assert 0 in ps.committed_windows
    assert runner.invalidate_window(patch_id, 0) is True
    assert 0 not in ps.committed_windows
    assert 0 not in ps.launched_windows
    assert runner.invalidate_window(patch_id, 999) is False


def test_p5b_elastic_gang_scheduler_pause_context_and_completion() -> None:
    """DecoderPool supports moldable gangs, HOL-free filtering, pop_next -> None pause,
    pop_next_with_context, and on_job_complete callbacks.
    """
    completed_events: list[tuple[int, int]] = []
    seen_allocs: list[int] = []

    class PauseOnceElasticScheduler(FifoScheduler):
        def __init__(self) -> None:
            self.paused_once = False
            self.context_calls = 0

        def pop_next_with_context(
            self,
            queue: Sequence[QueueJob],
            now_ticks: int,
            *,
            running_jobs: Sequence[QueueJob],
            free_units: int,
            total_units: int,
        ) -> tuple[QueueJob | None, int]:
            del now_ticks, running_jobs, total_units
            self.context_calls += 1
            if not self.paused_once and free_units < 2:
                self.paused_once = True
                return None, 0
            # Prefer jobs that fit in free_units; pick first eligible
            for job in queue:
                if job.min_units <= free_units:
                    if isinstance(queue, list):
                        queue.remove(job)
                    return job, 0
            return None, 0

        def on_job_complete(self, job: QueueJob, now_ticks: int) -> None:
            completed_events.append((job.job_id, now_ticks))

    class GangAwareTiming:
        def estimate(self, job: DecodeJob, _result: DecodeResult) -> StageCycles:
            alloc = int(job.metadata.get("allocated_units", 1))
            seen_allocs.append(alloc)
            # 4000 cycles at 1 GHz = 4 us on 1 unit, 2 us on 2 units, etc.
            return StageCycles(compute=int(4000 // max(1, alloc)), clock=ROOM_CLOCK_1GHZ)

    scheduler = PauseOnceElasticScheduler()
    pool = DecoderPool(
        name="elastic_pool",
        decoder=_ZeroDecoder(),
        timing=GangAwareTiming(),
        num_units=4,
        scheduler=scheduler,
    )
    engine = Engine()
    pool.reset_timing()

    dummy_model = _dummy_window_model()

    def _make_job(wid: int, stream_id: int, req: int, min_u: int) -> DecodeJob:
        return DecodeJob(
            stream_id=stream_id,
            window_id=wid,
            syndrome=np.zeros(1, dtype=np.uint8),
            num_rounds=1,
            window_model=dummy_model,
            metadata={"units_requested": req, "min_units": min_u},
        )

    finishes: dict[int, int] = {}

    # Job 0 requests 3 units (runs immediately on 3 of 4 units, leaving 1 free)
    pool.submit_async(
        engine,
        _make_job(0, stream_id=0, req=3, min_u=3),
        arrival_ticks=0,
        on_complete=lambda rec: finishes.__setitem__(0, rec.finish_ticks),
    )
    # Job 1 needs min 2 units (cannot fit in 1 free unit)
    pool.submit_async(
        engine,
        _make_job(1, stream_id=1, req=2, min_u=2),
        arrival_ticks=1,
        on_complete=lambda rec: finishes.__setitem__(1, rec.finish_ticks),
    )
    # Job 2 needs min 1 unit (HOL-free: must leapfrog Job 1 once pause lifts!)
    pool.submit_async(
        engine,
        _make_job(2, stream_id=2, req=1, min_u=1),
        arrival_ticks=2,
        on_complete=lambda rec: finishes.__setitem__(2, rec.finish_ticks),
    )

    engine.run()
    assert set(finishes.keys()) == {0, 1, 2}
    assert scheduler.context_calls >= 3
    assert len(completed_events) == 3
    # Job 0 got 3 units, Job 2 ran on 1 unit, Job 1 got 2 units
    assert 3 in seen_allocs and 2 in seen_allocs and 1 in seen_allocs


def test_p5b_self_retry_edge_and_min_weight_race() -> None:
    """Guarded same-tier self-retry terminates at max_retries; min_weight race picks
    lower-weight solution and adds compare_ticks.
    """
    # 1. Guarded self-retry on L1 (max_retries=1 -> executes initial + 1 retry = 2 records)
    retry_attempts: list[int] = []

    class RetryingDecoder:
        name = "retrying_decoder"

        def decode(self, job: DecodeJob) -> DecodeResult:
            attempt = len(retry_attempts)
            retry_attempts.append(attempt)
            score = 0.1 if attempt == 0 else 0.95
            obs_count = (
                int(getattr(job.window_model, "observable_count", 1))
                if job.window_model is not None
                else 1
            )
            return DecodeResult(
                logical_flips=(0,) * max(1, obs_count),
                confidence=SoftConfidence(score=score, method="test"),
                seam_flips={"left": frozenset(), "right": frozenset()},
            )

    retry_hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=RetryingDecoder(),
                timing=FixedLatency(latency_us=0.2),
            )
        ],
        edges=[
            TierEdge(
                src="L1",
                dst="L1",
                policy=FixedThreshold(threshold=0.5),
                max_retries=1,
            )
        ],
        entry_tier="L1",
    )
    workload = _small_workload(total_rounds=4)
    retry_sys = System(
        qpu=SuperconductingQpu(round_us=1.0),
        controller=Controller(),
        window_manager=SlidingWindow(commit_rounds=4, buffer_rounds=0),
        hierarchy=retry_hierarchy,
    )
    report = retry_sys.run(workload, shots=1, seed=3)
    assert report.num_shots == 1
    # rounds=4 -> 5 detector rounds -> window 0 retries once (2 decodes) + window 1 (1 decode) = 3
    assert len(retry_attempts) == 3

    # 2. Unguarded self-loop (max_retries=0) must still raise ValueError
    try:
        DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=_ZeroDecoder(),
                    timing=FixedLatency(latency_us=0.1),
                )
            ],
            edges=[TierEdge(src="L1", dst="L1", policy=_AlwaysEscalate(), max_retries=0)],
            entry_tier="L1",
        )
        raise AssertionError("Expected ValueError for unguarded self-loop")
    except ValueError:
        pass

    # 3. Parallel min_weight race with compare_ticks (both async & sync)
    class FixedWeightDecoder:
        def __init__(self, name: str, flip: int, weight: float) -> None:
            self.name = name
            self._flip = flip
            self._weight = weight

        def decode(self, _job: DecodeJob) -> DecodeResult:
            return DecodeResult(
                logical_flips=(self._flip,),
                confidence=SoftConfidence(score=1.0, method="weight", decoded_weight=self._weight),
            )

    race_hierarchy = DecodeHierarchy(
        tiers=[
            Tier(
                name="L0",
                decoder=_ZeroDecoder(),
                timing=FixedLatency(latency_us=0.1),
            ),
            Tier(
                name="FastHeavy",
                decoder=FixedWeightDecoder("fast_heavy", flip=1, weight=10.0),
                timing=FixedLatency(latency_us=0.2),
            ),
            Tier(
                name="SlowLight",
                decoder=FixedWeightDecoder("slow_light", flip=0, weight=2.5),
                timing=FixedLatency(latency_us=0.8),
            ),
        ],
        edges=[
            TierEdge(
                src="L0",
                dst="FastHeavy",
                policy=_AlwaysEscalate(),
                race_group="promatch_race",
                race_policy="min_weight",
                compare_ticks=us_to_ticks(0.1),
            ),
            TierEdge(
                src="L0",
                dst="SlowLight",
                policy=_AlwaysEscalate(),
                race_group="promatch_race",
                race_policy="min_weight",
                compare_ticks=us_to_ticks(0.1),
            ),
        ],
        entry_tier="L0",
    )

    dummy_model = _dummy_window_model()
    job = DecodeJob(
        stream_id=0,
        window_id=0,
        syndrome=np.zeros(1, dtype=np.uint8),
        num_rounds=1,
        window_model=dummy_model,
    )

    # Async path
    engine = Engine()
    race_hierarchy.reset_shot_timing()
    async_outcomes: list[Any] = []
    race_hierarchy.submit_window_async(
        engine,
        job,
        arrival_ticks=0,
        slice_builder=lambda _s: job,
        on_final=async_outcomes.append,
    )
    engine.run()
    assert len(async_outcomes) == 1
    assert async_outcomes[0].final_result.logical_flips == (0,)
    # L0 (0.1) + max(0.2, 0.8) + compare_ticks (0.1) = 1.0 us
    assert async_outcomes[0].finish_ticks == us_to_ticks(1.0)

    # Sync path
    race_hierarchy.reset_shot_timing()
    sync_outcome = race_hierarchy.process_window(
        job,
        arrival_ticks=0,
        slice_builder=lambda _s: job,
    )
    assert sync_outcome.final_result.logical_flips == (0,)
    assert sync_outcome.finish_ticks == us_to_ticks(1.0)
