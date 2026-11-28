"""Regression tests for Phase 1 (P1) correctness, SM/WM PreDecoder, and bench fixes."""

from __future__ import annotations

import numpy as np
import pytest

import decsim as ds
from decsim.benchmarks.drivers import PeriodicDriver
from decsim.benchmarks.harnesses import DecoderBench, LinkBench
from decsim.benchmarks.runner import _system_config_fingerprint
from decsim.core.engine import Clock, ns_to_ticks
from decsim.core.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles, TierContract
from decsim.decoders.backends import PyMatchingDecoder
from decsim.decoders.confidence import ClusterGap
from decsim.decoders.timing import FixedLatency, HeliosFpgaCycleModel
from decsim.hardware.qpu import SuperconductingQpu
from decsim.hierarchy.escalation import KeepTable
from decsim.hierarchy.retention import RoundRetention
from decsim.hierarchy.schedulers import MostCritical, PreemptiveScheduler
from decsim.transport.buffers import SyndromeBuffer
from decsim.transport.channels import Channel, CreditChannel
from decsim.workloads.circuits import surface_code_memory
from decsim.workloads.workloads import from_stim


class _SmPreDecoder:
    """SM pre-decoder resolving HW<=1 locally and passing residual+weights on miss."""

    name = "sm_pre"

    def __init__(self) -> None:
        self.batch_calls = 0

    def predecode(self, job: DecodeJob) -> DecodeResult:
        hw = int(np.sum(job.syndrome))
        if hw <= 1:
            return DecodeResult(
                logical_flips=(1,),
                physical_edges=np.zeros(4, dtype=np.uint8),
                seam_flips={"right": frozenset({2})},
                converged=True,
                escalated=False,
                service_ticks=ns_to_ticks(70.0),
            )
        residual = job.syndrome.copy()
        residual[0] ^= 1
        return DecodeResult(
            logical_flips=(1,),
            physical_edges=np.array([1, 0, 1, 0], dtype=np.uint8),
            seam_flips={"right": frozenset({3})},
            converged=False,
            escalated=True,
            residual_syndrome=residual,
            updated_weights=np.array([2.5, 1.5, 3.0, 1.0], dtype=np.float64),
            service_ticks=ns_to_ticks(80.0),
        )

    def predecode_batch(self, jobs: list[DecodeJob]) -> list[DecodeResult]:
        self.batch_calls += 1
        return [self.predecode(job) for job in jobs]


class _SpyMainDecoder:
    name = "spy_main"

    def __init__(self) -> None:
        self.seen_jobs: list[DecodeJob] = []
        self.batch_calls = 0

    def decode(self, job: DecodeJob) -> DecodeResult:
        self.seen_jobs.append(job)
        return DecodeResult(
            logical_flips=(1,),
            physical_edges=np.array([0, 1, 1, 0], dtype=np.uint8),
            seam_flips={"right": frozenset({3, 5})},
            converged=True,
        )

    def decode_batch(self, jobs: list[DecodeJob]) -> list[DecodeResult]:
        self.batch_calls += 1
        return [self.decode(job) for job in jobs]


class _BatchTiming:
    evidence = EvidenceTag.ANALYTICAL

    def __init__(self, cycles_at_1ghz: int) -> None:
        self.cycles_at_1ghz = cycles_at_1ghz

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        del job, result
        return StageCycles(compute=self.cycles_at_1ghz, clock=Clock(1000.0))

    def estimate_batch(self, jobs: list[DecodeJob], results: list[DecodeResult]) -> StageCycles:
        del jobs, results
        return StageCycles(compute=self.cycles_at_1ghz, clock=Clock(1000.0))


def test_sm_predecoder_hit_miss_xor_timing_timeout_and_batch() -> None:
    pre = _SmPreDecoder()
    main = _SpyMainDecoder()
    pool = ds.Tier(
        name="L1",
        decoder=main,
        predecoder=pre,
        timing=_BatchTiming(500),
        timeout_ticks=ns_to_ticks(550.0),
        max_batch_size=4,
    ).make_pool()

    hit_job = DecodeJob(
        stream_id="P0", window_id=0, syndrome=np.array([1, 0, 0, 0], np.uint8), num_rounds=1
    )
    hit_res = pool._compute_result(hit_job)
    # Hit must preserve fast predecoder timing (70 ns), NOT overwrite with main 500 ns!
    assert hit_res.service_ticks == ns_to_ticks(70.0)
    assert hit_res.logical_flips == (1,)
    assert not hit_res.timed_out
    assert len(main.seen_jobs) == 0

    # Miss forwards residual + updated_weights, XOR-merges flips/edges/seams, and sums 80+500 > 550
    miss_job = DecodeJob(
        stream_id="P0", window_id=1, syndrome=np.array([1, 1, 1, 0], np.uint8), num_rounds=1
    )
    miss_res_no_to = pool._compute_result(miss_job, enforce_timeout=False)
    assert np.array_equal(main.seen_jobs[0].syndrome, np.array([0, 1, 1, 0], np.uint8))
    assert main.seen_jobs[0].prior_weights is not None
    assert miss_res_no_to.logical_flips == (0,)  # 1 XOR 1 = 0
    assert np.array_equal(miss_res_no_to.physical_edges, np.array([1, 1, 0, 0], np.uint8))
    assert miss_res_no_to.seam_flips == {"right": frozenset({5})}
    assert miss_res_no_to.service_ticks == ns_to_ticks(580.0)

    miss_res_to = pool._compute_result(miss_job, enforce_timeout=True)
    assert miss_res_to.timed_out
    assert miss_res_to.service_ticks == ns_to_ticks(550.0)

    # Batch path must call predecode_batch and decode_batch on misses
    batch_out = pool._compute_batch_results([hit_job, miss_job], enforce_timeout=False)
    assert pre.batch_calls == 1
    assert main.batch_calls == 1
    assert batch_out[0].service_ticks == ns_to_ticks(70.0)
    assert batch_out[1].service_ticks == ns_to_ticks(580.0)
    assert batch_out[1].logical_flips == (0,)


def test_residual_syndrome_contract_forwards_updated_weights() -> None:
    class _UpDec:
        name = "up"

        def decode(self, job: DecodeJob) -> DecodeResult:
            res = job.syndrome.copy()
            res[0] ^= 1
            return DecodeResult(
                logical_flips=(1,),
                converged=True,
                residual_syndrome=res,
                updated_weights=np.array([4.0, 2.0], dtype=np.float64),
            )

    class _AlwaysEscalate:
        def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
            del job, result, now
            return True

    spy = _SpyMainDecoder()
    h = ds.DecodeHierarchy(
        tiers=[
            ds.Tier(name="L1", decoder=_UpDec(), timing=FixedLatency(latency_us=0.1)),
            ds.Tier(name="L2", decoder=spy, timing=FixedLatency(latency_us=0.2)),
        ],
        edges=[
            ds.TierEdge(
                src="L1",
                dst="L2",
                policy=_AlwaysEscalate(),
                contract=TierContract.RESIDUAL_SYNDROME,
            )
        ],
    )
    job = DecodeJob(stream_id="P0", window_id=0, syndrome=np.array([1, 1], np.uint8), num_rounds=1)
    out = h.process_window(job, arrival_ticks=0)
    assert spy.seen_jobs[0].prior_weights is not None
    assert np.allclose(spy.seen_jobs[0].prior_weights, [4.0, 2.0])
    assert out.final_result.logical_flips == (0,)


def test_link_bench_credit_channel_completes_without_crash() -> None:
    link = CreditChannel(Channel(latency_ticks=50_000, bandwidth_bps=10e9), credits=2)
    driver = PeriodicDriver(count=10, period_us=0.2, size_bits=64)
    res = LinkBench(link=link, driver=driver).run()
    assert res.sent == 10
    assert res.delivered == 10
    assert res.dropped == 0


def test_decoder_bench_no_conf_double_count_and_seam_flips() -> None:
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=0.005)
    wl = from_stim(circ, name="d3_r6", distance=3, p=0.005)
    timing = HeliosFpgaCycleModel()
    conf = ClusterGap()
    res = DecoderBench(
        decoder=PyMatchingDecoder(),
        workload=wl,
        timing=timing,
        confidence=conf,
    ).run(shots=4)
    assert res.shots == 4

    class _SeamOnlyDecoder:
        name = "seam_only"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=None,
                seam_flips={"left": frozenset(), "right": frozenset()},
                converged=True,
            )

    res2 = DecoderBench(
        decoder=_SeamOnlyDecoder(),
        workload=wl,
        timing=FixedLatency(latency_us=1.0),
    ).run(shots=2)
    assert res2.shots == 2


def test_keep_table_reconcile_normalizes_mismatched_widths() -> None:
    kt = KeepTable()
    kt.record("P0", 0, (1, 0), escalated=True)
    delta = kt.reconcile("P0", 0, ())
    assert delta == (1, 0)
    kt.record("P0", 1, (1,), escalated=True)
    delta2 = kt.reconcile("P0", 1, (1, 1))
    assert delta2 == (0, 1)


def test_system_retention_buffer_sync_and_fingerprint_sensitivity() -> None:
    buf_a = SyndromeBuffer(capacity_units=32)
    buf_b = SyndromeBuffer(capacity_units=32)
    h = ds.DecodeHierarchy(tiers=[ds.Tier(name="L1", decoder=PyMatchingDecoder())])
    sys_sync = ds.System(hierarchy=h, retention=RoundRetention(buf_a))
    assert sys_sync.syndrome_buffer is buf_a
    with pytest.raises(ValueError, match="primary_buffer"):
        ds.System(hierarchy=h, syndrome_buffer=buf_a, retention=RoundRetention(buf_b))

    base = ds.System(hierarchy=h)
    with_uplink = ds.System(hierarchy=h, uplink=Channel(latency_ticks=100_000))
    with_qpu = ds.System(hierarchy=h, qpu=SuperconductingQpu(round_us=0.5))
    h_sched = ds.DecodeHierarchy(
        tiers=[ds.Tier(name="L1", decoder=PyMatchingDecoder(), scheduler=MostCritical())]
    )
    with_sched = ds.System(hierarchy=h_sched)
    assert _system_config_fingerprint(base) != _system_config_fingerprint(with_uplink)
    assert _system_config_fingerprint(base) != _system_config_fingerprint(with_qpu)
    assert _system_config_fingerprint(base) != _system_config_fingerprint(with_sched)


def test_custom_frozen_preemptive_scheduler_delegation() -> None:
    class _AdaptivePreempt:
        __slots__ = ("preemptions",)

        def __init__(self) -> None:
            self.preemptions = 0

        def pop_next(self, queue: list, now: int):
            del now
            return queue.pop(0)

        def slice_service(self, remaining_ticks: int) -> tuple[int, int, bool]:
            q = 200_000
            if remaining_ticks <= q:
                return remaining_ticks, 0, False
            return q, remaining_ticks - q, True

        def next_quantum_ticks(self, remaining_ticks: int, job=None) -> int:
            del job
            return min(remaining_ticks, 200_000)

        def on_preempt(self, job=None) -> int:
            del job
            self.preemptions += 1
            return 10_000

    sched = _AdaptivePreempt()
    assert isinstance(PreemptiveScheduler().next_quantum_ticks(1_000_000), int)
    pool = ds.Tier(
        name="L1",
        decoder=_SpyMainDecoder(),
        timing=FixedLatency(latency_us=1.0),
        scheduler=sched,
    ).make_pool()
    eng = ds.Engine()
    done: list = []
    job0 = DecodeJob(stream_id="P0", window_id=0, syndrome=np.zeros(4, np.uint8), num_rounds=1)
    job1 = DecodeJob(stream_id="P1", window_id=0, syndrome=np.zeros(4, np.uint8), num_rounds=1)
    pool.submit_async(eng, job0, arrival_ticks=0, on_complete=done.append)
    pool.submit_async(eng, job1, arrival_ticks=100_000, on_complete=done.append)
    eng.run()
    assert len(done) == 2
    assert sched.preemptions >= 1
