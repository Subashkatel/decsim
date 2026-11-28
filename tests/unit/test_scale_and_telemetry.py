"""Regression tests for Phase 2 (P2) chunked Stim sampling, O(1) telemetry, and OOM fixes."""

from __future__ import annotations

import numpy as np

import decsim as ds
from decsim.benchmarks.runner import merge_shot_reports
from decsim.decoders.backends import PyMatchingDecoder
from decsim.decoders.timing import FixedLatency
from decsim.observe.metrics import (
    LatencyBreakdown,
    StreamingLatencyAccumulator,
    StreamingScalarAccumulator,
)
from decsim.workloads.circuits import surface_code_memory
from decsim.workloads.dem import FaultMechanism, compute_stim_chunk_shots
from decsim.workloads.workloads import from_stim


def test_fault_mechanism_is_slotted_and_chunk_budget_caps_memory() -> None:
    assert hasattr(FaultMechanism, "__slots__")
    # d=21, R=1000, P=100 => 440,000 detectors/patch => 5.5 MB/shot packed => <= 11 shots in 64 MiB
    chunk = compute_stim_chunk_shots([440_000] * 100, [1] * 100, shots=10_000)
    assert 1 <= chunk <= 12


def test_streaming_latency_accumulator_constant_latency_p99_breakdown_non_empty() -> None:
    acc = StreamingLatencyAccumulator(exact_cap=20)
    bd = LatencyBreakdown(
        readout_us=0.1,
        link_us=0.2,
        queue_us=0.3,
        decode_us=0.7,
        feedback_us=0.2,
        stall_us=0.0,
    )
    for _ in range(50):
        acc.add_shot([1.5], [bd])
    assert acc.spilled
    mean_v, p50_v, p99_v, p999_v, max_v, overall_bd, p99_bd = acc.summarize()
    assert np.isclose(mean_v, 1.5)
    assert np.isclose(max_v, 1.5)
    assert np.isclose(acc.min_latency_us(), 1.5)
    assert p50_v > 0.0 and p99_v > 0.0 and p999_v > 0.0
    assert np.isclose(overall_bd.total_us, 1.5)
    # Constant-latency bin-midpoint cliff must NOT leave p99_bd empty!
    assert np.isclose(p99_bd.total_us, 1.5)
    assert np.isclose(p99_bd.decode_us, 0.7)


def test_streaming_scalar_accumulator_spills_cleanly() -> None:
    acc = StreamingScalarAccumulator(exact_cap=10)
    for idx in range(50):
        acc.add(1.0 + 0.05 * idx)
    assert acc.spilled
    assert len(acc.exact_samples) == 0
    mean_v, p99_v = acc.mean_and_p99()
    assert 2.0 < mean_v < 2.5
    assert 3.2 < p99_v < 3.6
    summary = acc.summary()
    assert summary["count"] == 50.0
    assert np.isclose(summary["max_us"], 1.0 + 0.05 * 49)


def test_chunked_stim_observer_shot_ids_and_sota_telemetry_merge() -> None:
    seen_shots: set[int] = set()

    class _ShotIdObs:
        def on_event(self, kind: str, tick: int, data: dict) -> None:
            del tick
            if kind == "window_complete":
                seen_shots.add(int(data["shot"]))

    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    wl = from_stim(circ, name="d3_r6_bar", distance=3, p=0.005, t_barrier_rounds=(2, 4))
    sys1 = ds.System.single_tier(
        decoder=PyMatchingDecoder(),
        timing=FixedLatency(latency_us=1.2),
        commit_rounds=3,
        buffer_rounds=3,
    )
    sys1.observers.append(_ShotIdObs())
    # 270 shots crosses the 256-shot chunk boundary!
    r1 = sys1.run(wl, shots=270, seed=123)
    assert seen_shots == set(range(270))
    assert r1.extra["latency_min_us"] > 0.0
    assert r1.extra["latency_min_us"] <= r1.latency_max_us
    assert isinstance(r1.extra["shot_ler_by_latency_bin"], dict)
    assert sum(v[0] for v in r1.extra["shot_ler_by_latency_bin"].values()) == 270
    assert "backlog_telemetry" in r1.extra
    assert r1.extra["terminal_reaction_summary"]["count"] == 270.0
    assert r1.extra["amortized_round_us"] > 0.0

    # Verify associative merge_shot_reports across batches
    sys2 = ds.System.single_tier(
        decoder=PyMatchingDecoder(),
        timing=FixedLatency(latency_us=1.2),
        commit_rounds=3,
        buffer_rounds=3,
    )
    ra = sys2.run(wl, shots=10, seed=1)
    rb = sys2.run(wl, shots=12, seed=2)
    merged = merge_shot_reports([ra, rb])
    assert merged.num_shots == 22
    assert np.isclose(
        merged.extra["latency_min_us"],
        min(ra.extra["latency_min_us"], rb.extra["latency_min_us"]),
    )
    assert sum(v[0] for v in merged.extra["shot_ler_by_latency_bin"].values()) == 22
    assert merged.extra["terminal_reaction_summary"]["count"] == 22.0
    assert "barrier_reaction_hist" in merged.extra
