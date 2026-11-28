"""Regression tests for Phase 3 (P3) timing batching, O(1) launch watermark, and process scale."""

from __future__ import annotations

import pickle

import decsim as ds
from decsim.decoders.lazy import LazyDecoder
from decsim.decoders.timing import FixedLatency
from decsim.hierarchy.windows import SlidingWindow
from decsim.transport.buffers import SyndromeBuffer
from decsim.workloads.dem import TimingCatalog
from decsim.workloads.workloads import Workload


def _make_timing_system() -> ds.System:
    return ds.System(
        hierarchy=ds.DecodeHierarchy(
            tiers=[ds.Tier(name="L1", decoder=LazyDecoder(), timing=FixedLatency(latency_us=1.1))]
        ),
        window_manager=SlidingWindow(commit_rounds=5, buffer_rounds=5),
        barrier_mode="stall",
    )


def test_timing_batching_enabled_under_default_stall_mode_and_bit_exact() -> None:
    wl_batched = Workload.timing_trace(distance=5, total_rounds=50, batch_timing_rounds=True)
    wl_unbatched = Workload.timing_trace(distance=5, total_rounds=50, batch_timing_rounds=False)
    rep_batched = _make_timing_system().run(wl_batched, shots=8, seed=7)
    rep_unbatched = _make_timing_system().run(wl_unbatched, shots=8, seed=7)
    assert rep_batched.to_dict() == rep_unbatched.to_dict()


def test_timing_batching_tight_buffer_and_barriers_bit_exact() -> None:
    wl_batched = Workload.timing_trace(distance=5, total_rounds=40, batch_timing_rounds=True)
    wl_unbatched = Workload.timing_trace(distance=5, total_rounds=40, batch_timing_rounds=False)

    def _tight_sys() -> ds.System:
        return ds.System(
            hierarchy=ds.DecodeHierarchy(
                tiers=[
                    ds.Tier(name="L1", decoder=LazyDecoder(), timing=FixedLatency(latency_us=3.5))
                ]
            ),
            syndrome_buffer=SyndromeBuffer(capacity_units=8, on_full="drop"),
            window_manager=SlidingWindow(commit_rounds=5, buffer_rounds=5),
            barrier_mode="stall",
        )

    assert (
        _tight_sys().run(wl_batched, shots=5, seed=3).to_dict()
        == _tight_sys().run(wl_unbatched, shots=5, seed=3).to_dict()
    )

    # With barriers present, milestone batching falls back cleanly and remains bit-exact
    wl_bar_b = Workload.timing_trace(
        distance=5, total_rounds=30, t_barrier_rounds=(10, 20), batch_timing_rounds=True
    )
    wl_bar_u = Workload.timing_trace(
        distance=5, total_rounds=30, t_barrier_rounds=(10, 20), batch_timing_rounds=False
    )
    assert _make_timing_system().run(wl_bar_b, shots=5, seed=9).to_dict() == (
        _make_timing_system().run(wl_bar_u, shots=5, seed=9).to_dict()
    )


def test_timing_catalog_pickle_clears_window_cache() -> None:
    cat = TimingCatalog(round_count=40, distance=5)
    _ = cat.slice_window(0, 10, 0, 5)
    assert len(cat._window_cache) == 1
    restored = pickle.loads(pickle.dumps(cat))
    assert restored._window_cache == {}
    assert restored.num_rounds == 40


def test_collect_process_lazy_validation_matches_serial_and_fast_long_trace() -> None:
    wl_a = Workload.timing_trace(distance=5, total_rounds=25, batch_timing_rounds=True)
    wl_b = Workload.timing_trace(distance=5, total_rounds=25, batch_timing_rounds=True)
    tasks = [
        ds.Task(name="t0", system_factory=_make_timing_system, workload=wl_a, shots=6, seed=1),
        ds.Task(name="t1", system_factory=_make_timing_system, workload=wl_b, shots=6, seed=2),
    ]
    serial = ds.collect(tasks, num_workers=1)
    proc = ds.collect(tasks, num_workers=2, backend="process")
    assert [n for n, _ in proc] == ["t0", "t1"]
    assert proc[0][1].to_dict() == serial[0][1].to_dict()
    assert proc[1][1].to_dict() == serial[1][1].to_dict()

    # 3,000-round timing trace exercises O(1) watermark and bulk ingest
    wl_long = Workload.timing_trace(distance=7, total_rounds=3000, batch_timing_rounds=True)
    rep_long = _make_timing_system().run(wl_long, shots=2, seed=0)
    assert rep_long.total_windows > 1000
