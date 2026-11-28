"""Tests for micro-benches, TraceRecorder, DecoderChip, analytics, C1-C5, Perfetto, lazy import."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from decsim import (
    DecodeHierarchy,
    PerfettoTraceObserver,
    System,
    Task,
    Tier,
    collect,
    compare_to_baseline,
    format_summary_table,
    pareto_frontier,
)
from decsim.benchmarks import (
    BufferBench,
    DecoderBench,
    HeavyTailConsumer,
    LinkBench,
    OnOffBurstDriver,
    PeriodicDriver,
    PoissonDriver,
    QueueBench,
    RecordedTraceDriver,
    TraceRecorder,
)
from decsim.core.engine import FRIDGE_CLOCK_250MHZ
from decsim.decoders import UnionFindDecoder
from decsim.decoders.timing import HeliosFpgaCycleModel
from decsim.hardware.controller import EventFormer
from decsim.hardware.microarch import (
    ComputeCore,
    ConvergecastTree,
    DecoderChip,
    HashedBankMemory,
    InputStage,
    LazyPredecoder,
    MeshInterconnect,
    PinballPredecoder,
    PortedSRAM,
    PromatchPredecoder,
    RadixCrossbar,
    RegisterFile,
    TechLibrary,
)
from decsim.hierarchy.schedulers import PreemptiveScheduler, WorkStealingScheduler
from decsim.observe.analytics import (
    dartq_sram_fit_boundary,
    delfosse_required_units_and_bw,
    effective_qlops,
    erlang_c,
    halfin_whitt_delay_prob,
    halfin_whitt_servers,
    littles_law,
    nvqlink_exponential_backlog,
    nvqlink_min_parallel_decoders,
    peak_qlops,
    precision_normalized_ler,
    swd_kinetics_memory_time,
    whitt_mean_wait,
    whitt_tail_percentile,
)
from decsim.transport import SyndromeBuffer, THQLink
from decsim.workloads import multi_patch_memory


def test_composable_decoder_chip_microarch_and_system_integration() -> None:
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)

    # 22-bank HashedBankMemory has fewer bank conflicts than 2-bank PortedSRAM on same addresses
    addrs = list(range(0, 32, 2))
    c_sram = PortedSRAM(num_banks=2, ports_per_bank=1).estimate_access(addrs)
    c_hash = HashedBankMemory(num_banks=22, ports_per_bank=1).estimate_access(addrs)
    c_reg = RegisterFile(read_ports=4).estimate_access(addrs)
    assert c_hash.bank_conflict_cycles < c_sram.bank_conflict_cycles
    assert c_reg.bank_conflict_cycles == 0

    # Interconnects
    assert MeshInterconnect(width=5, height=5).sync_cycles(16) > 0
    assert ConvergecastTree(num_leaves=64, radix=4).sync_cycles(16) == 3
    assert RadixCrossbar(ports=8).sync_cycles(16) == 2

    # Pinball LP/HP DVFS + 4K cryo footprint check
    fp_4k = TechLibrary.estimate_footprint(tech="cryo_cmos_4k", num_pes=25, sram_kb=32.0)
    fp_fpga = TechLibrary.estimate_footprint(tech="xilinx_vu19p", num_pes=100, sram_kb=512.0)
    assert TechLibrary.is_4k_feasible(fp_4k, budget_mw=1500.0) is True
    assert TechLibrary.is_4k_feasible(fp_fpga, budget_mw=1500.0) is False

    pinball = PinballPredecoder(hp_defect_threshold=2)
    chip = DecoderChip(
        name="pinball_uf_chip",
        input_stage=InputStage(num_slots=2, embedded_event_former=EventFormer()),
        predecoder=pinball,
        memory=HashedBankMemory(num_banks=22),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
        interconnect=ConvergecastTree(num_leaves=32),
        clock=FRIDGE_CLOCK_250MHZ,
        footprint=fp_4k,
    )
    d_res = DecoderBench(decoder=chip, workload=wl, k_tolerance=2.0).run(shots=60, seed=3)
    assert d_res.shots == 60
    assert d_res.mean_cycles > 0 and d_res.k_tolerant_cutoff_us >= d_res.mean_us
    assert d_res.feasible_4k is True
    assert pinball.lp_invocations + pinball.hp_invocations == 60

    # DecoderChip plugs directly into a Tier inside System!
    sys_chip = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=chip, footprint=fp_4k)])
    )
    rep = sys_chip.run(wl, shots=25, seed=3)
    assert rep.thermal_summary.stage_mw["4K"] == fp_4k.total_mw

    # Smoke Promatch & Lazy predecoders + timeout escalation
    chip_to = DecoderChip(
        name="timeout_chip",
        predecoder=PromatchPredecoder(max_local_defects=0),
        core=ComputeCore(
            decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel(), timeout_cycles=5
        ),
    )
    chip_lazy = DecoderChip(
        name="lazy_chip",
        predecoder=LazyPredecoder(),
        core=ComputeCore(decoder=UnionFindDecoder()),
    )
    DecoderBench(decoder=chip_to, workload=wl).run(shots=10, seed=1)
    DecoderBench(decoder=chip_lazy, workload=wl).run(shots=10, seed=1)
    assert chip_to.timeouts > 0


def test_benches_trace_recorder_and_analytics_oracle(tmp_path: Path) -> None:
    # 1. QueueBench vs Whitt GI/G/m analytical oracle
    lam = 0.6  # per us
    svc = 1.0  # us (M/D/2 -> rho = 0.3, ca2 = 1.0, cs2 = 0.0)
    w_pred = whitt_mean_wait(arrival_rate=lam, service_mean=svc, servers=2, ca2=1.0, cs2=0.0)
    q_res = QueueBench(
        num_servers=2,
        driver=PoissonDriver(count=800, rate_per_us=lam, num_streams=4, seed=9),
        service_us=svc,
    ).run()
    assert abs(q_res.mean_wait_us - w_pred) < 0.15
    assert q_res.stream_jain_fairness > 0.99

    # QueueBench with Shinjuku preemptive & ZygOS work-stealing on heavy-tail bursts
    ht = HeavyTailConsumer(fast_us=0.5, tail_us=10.0, tail_prob=0.1, seed=2)
    q_pre = QueueBench(
        scheduler=PreemptiveScheduler(quantum_ticks=2_000_000),
        num_servers=2,
        driver=OnOffBurstDriver(count=150, seed=2),
        service_ticks_fn=ht,
    ).run()
    q_ws = QueueBench(
        scheduler=WorkStealingScheduler(num_workers=2, seed=2),
        num_servers=2,
        driver=PeriodicDriver(count=100, period_us=0.4),
        service_us=1.0,
    ).run()
    assert q_pre.preemptions > 0 and q_ws.completed == 100

    # 2. Record Once Closed-Loop -> Sweep Fast Open-Loop + Perfetto JSON export
    wl = multi_patch_memory(num_patches=2, distance=3, rounds=6, p=3e-3)
    recorder = TraceRecorder()
    perfetto = PerfettoTraceObserver()
    sys_obj = System.two_tier()
    sys_obj.observers.extend([recorder, perfetto])
    rep = sys_obj.run(wl, shots=15, seed=1)
    assert len(recorder.records) > 0
    trace_path = perfetto.write_json(tmp_path / "trace.json")
    loaded = json.loads(trace_path.read_text(encoding="utf-8"))
    assert len(loaded["traceEvents"]) > 0

    b_replay = BufferBench(
        buffer=SyndromeBuffer(capacity_units=16, on_full="drop"),
        driver=RecordedTraceDriver(recorder.records),
        service_us=0.5,
    ).run()
    l_replay = LinkBench(link=THQLink(seed=1), driver=RecordedTraceDriver(recorder.records)).run()
    assert b_replay.arrivals == len(recorder.records)
    assert l_replay.delivered == len(recorder.records)

    # 3. C1-C5 Eq. 1 exact breakdown sum, compare_to_baseline, pareto, Sinter collect
    assert abs(rep.breakdown.total_us - rep.latency_mean_us) < 1e-6
    tasks = [
        Task("1-tier", System.single_tier, wl, shots=20, seed=1),
        Task("2-tier", System.two_tier, wl, shots=20, seed=1),
        Task("3-tier", System.three_tier, wl, shots=20, seed=1),
    ]
    rows = collect(tasks, num_workers=2)
    assert len(rows) == 3
    cmp = compare_to_baseline(
        rows[1][1], rows[0][1], candidate_name="2-tier", baseline_name="1-tier"
    )
    assert "2-tier vs 1-tier" in cmp.summary
    front = pareto_frontier([r for _, r in rows])
    assert 1 <= len(front) <= 3
    md = format_summary_table(rows)
    assert "| 1-tier |" in md and "| 3-tier |" in md

    # 4. Remaining analytics formulas
    assert 0.0 < erlang_c(0.5, 2) < 1.0
    assert whitt_tail_percentile(arrival_rate=0.8, service_mean=1.0, servers=2) > 0.0
    assert halfin_whitt_servers(10.0, beta=1.0) >= 14
    assert 0.0 < halfin_whitt_delay_prob(1.0) < 1.0
    assert abs(littles_law(2.0, 3.0) - 6.0) < 1e-12
    delf = delfosse_required_units_and_bw(
        p=1e-3, distance=5, round_us=1.0, l2_service_us=5.0, bits_per_round=24
    )
    assert delf["filtered_bw_gbps"] <= delf["raw_bw_gbps"]
    assert dartq_sram_fit_boundary(8192, 1024) == 8
    assert nvqlink_min_parallel_decoders(4.5, 1.0) == 5
    assert (
        nvqlink_exponential_backlog(num_blocks=5, decode_us=2.0, round_us=1.0, parallel_decoders=1)
        > 0.0
    )
    assert (
        nvqlink_exponential_backlog(num_blocks=5, decode_us=2.0, round_us=1.0, parallel_decoders=2)
        == 0.0
    )
    assert swd_kinetics_memory_time(
        p=1e-3, p_th=1e-2, distance=5, buffer_rounds=5
    ) > swd_kinetics_memory_time(p=1e-3, p_th=1e-2, distance=5, buffer_rounds=1)
    assert effective_qlops(
        num_patches=4, distance=5, round_us=1.0, ler_per_logical_cycle=0.01
    ) < peak_qlops(num_patches=4, distance=5, round_us=1.0)
    assert 0.0 < precision_normalized_ler(ler=0.05, distance=3, rounds=9) < 0.05


def test_lazy_root_import_leaves_heavy_deps_unloaded() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    code = """
import sys, decsim
for mod in ('matplotlib', 'pymatching', 'ldpc', 'scipy', 'stim'):
    assert mod not in sys.modules, f'eagerly imported {mod}'
assert decsim.__version__ == '3.0.0'
print('LAZY_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_OK" in proc.stdout
