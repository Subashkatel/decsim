"""Tests for QPU modalities, factories, Controller, workloads, transversal CNOT, schedulers."""

from __future__ import annotations

import numpy as np
import pytest

from decsim import System
from decsim.core.engine import ticks_to_us, us_to_ticks
from decsim.core.interfaces import DecodeJob, QueueJob, SyndromePacket
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.hardware import (
    QPU,
    Distillation15To1,
    GapPricedCultivator,
    HeliosQccdQpu,
    InfiniteFactory,
    MultiLevelDistillation,
    NeutralAtomQpu,
    SpinQubitQpu,
    SuperconductingQpu,
    Zone,
)
from decsim.hardware.controller import (
    Controller,
    Digitizer,
    EventFormer,
    PulseGenerator,
    RoundPacker,
)
from decsim.hardware.pauli_frame import PauliFrame
from decsim.hierarchy.schedulers import (
    FifoScheduler,
    LongestUndecoded,
    MostCritical,
    NonPreemptiveEDF,
    PreemptiveScheduler,
    RoundRobin,
    ShallowSpeculationsFirst,
    TriageDualMode,
    WorkStealingScheduler,
)
from decsim.workloads import (
    FaultCatalog,
    IterativeTransversalDecoder,
    JointTransversalDecoder,
    OrderedTransversalDecoder,
    from_lightstim,
    lattice_surgery_program,
    multi_patch_circuits,
    surface_code_memory,
)


def test_qpu_modalities_erasures_bursts_and_stall_idling() -> None:
    sc = SuperconductingQpu(round_us=1.0)
    spin = SpinQubitQpu(round_us=10.0)
    na = NeutralAtomQpu(seed=4)
    qccd = HeliosQccdQpu()

    assert ticks_to_us(sc.round_timestamps(1)[0]) == 1.0
    assert ticks_to_us(spin.round_timestamps(1)[0]) == 10.0
    assert ticks_to_us(na.round_timestamps(1)[0]) > 500.0
    assert ticks_to_us(qccd.round_timestamps(1)[0]) > 500.0
    assert na.get_zone().erasure_rate == 0.0

    # Synthetic uncoupled erasure_rate > 0 is explicitly rejected
    with pytest.raises(NotImplementedError, match="erasure_rate"):
        NeutralAtomQpu(erasure_rate=0.1, seed=4)

    # Multi-zone heterogeneous QPU + burst injection + explicit erasure overlay helper
    mz = QPU(
        zones={
            "compute": Zone(name="compute", burst_prob=1.0, base_error_rate=0.05),
            "magic_factory": Zone(name="magic_factory", distance=7),
        },
        seed=1,
    )
    pkt = mz.emit_round_packet(
        block_id="P0",
        round_idx=0,
        t_ready_ticks=1_000_000,
        detectors=np.zeros(40, dtype=np.uint8),
        zone_name="compute",
    )
    assert mz.burst_rounds_injected == 1
    assert pkt.erasure_flags == ()
    overlay = mz.build_erasure_overlay((2, 7, 15), num_edges=60)
    assert overlay is not None and overlay.zero_weight_edges == (2, 7, 15)

    # Stall-induced idling error probability scales monotonically with stall duration
    p_short = sc.stall_idling_error_prob(us_to_ticks(1.0))
    p_long = sc.stall_idling_error_prob(us_to_ticks(100.0))
    assert 0.0 < p_short < p_long < 1.0


def test_magic_state_factories_15to1_multilevel_and_gap_priced_cultivator() -> None:
    inf = InfiniteFactory()
    assert inf.request_state(0).wait_ticks == 0

    d15 = Distillation15To1(p_in=1e-3, initial_states=1, seed=0)
    assert abs(d15.output_error_rate - 35e-9) < 1e-12
    assert abs(d15.acceptance_probability - 0.985) < 1e-9
    out1 = d15.request_state(0)
    out2 = d15.request_state(100)
    assert out1.wait_ticks == 0 and out2.wait_ticks >= d15.cycle_ticks

    ml = MultiLevelDistillation(p_in=1e-3, levels=2, seed=0)
    assert ml.output_error_rate < d15.output_error_rate
    assert ml.request_state(0).accepted

    # GP|T>-S (2610.19299): tighter gap threshold -> lower error rate & lower acceptance
    g_lo = GapPricedCultivator(gap_threshold=1.0, seed=1)
    g_hi = GapPricedCultivator(gap_threshold=4.0, seed=1)
    assert g_hi.output_error_rate < g_lo.output_error_rate
    assert g_hi.acceptance_probability < g_lo.acceptance_probability
    assert g_hi.expected_ticks_per_state() > g_lo.expected_ticks_per_state()
    assert g_hi.request_state(0, observed_gap=5.0).accepted is True
    assert g_hi.request_state(0, observed_gap=1.0).accepted is False


def test_controller_pipeline_and_relocatable_event_former() -> None:
    ef = EventFormer(max_blocks=2, already_detection_events=False)
    ctrl = Controller(
        digitizer=Digitizer(adc_latency_ticks=50_000),
        event_former=ef,
        packer=RoundPacker(pack_latency_ticks=10_000),
        pulse_gen=PulseGenerator(pulse_latency_ticks=100_000),
        event_former_in_controller=True,
    )
    p0 = SyndromePacket("P0", 0, 1_000_000, np.array([1, 0, 1], dtype=np.uint8))
    p1 = SyndromePacket("P0", 1, 2_000_000, np.array([1, 1, 0], dtype=np.uint8))
    out0, item0, t0 = ctrl.ingest_round(p0, 1_000_000)
    out1, item1, t1 = ctrl.ingest_round(p1, 2_000_000)
    # XOR detection-event formation: [1,1,0] XOR [1,0,1] == [0,1,1]
    np.testing.assert_array_equal(out0.detectors, np.array([1, 0, 1], dtype=np.uint8))
    np.testing.assert_array_equal(out1.detectors, np.array([0, 1, 1], dtype=np.uint8))
    assert t0 == 1_000_000 + ctrl.readout_pipeline_ticks
    assert item0.total_bits > 0 and item1.total_bits > 0
    assert ctrl.send_feedback(t1) == t1 + 100_000


def test_multi_patch_workloads_and_transversal_cnot_decoders() -> None:
    # All 4 named multi_patch_circuits + LightStim + lattice_surgery run cleanly in System
    for name in ("bell_surgery", "ghz_4patch", "magic_state_injection", "t_factory_plus_compute"):
        wl = multi_patch_circuits(name, distance=3, rounds=6, p=2e-3)
        assert wl.num_patches >= 2
        rep = System.multi_patch(l1_units=4, l2_units=2).run(wl, shots=10, seed=1)
        assert rep.num_patches == wl.num_patches
        assert rep.num_shots == 10

    ls = from_lightstim(num_patches=3, distance=3, rounds=6, p=2e-3)
    surg = lattice_surgery_program(num_data_patches=2, cycles=2, distance=3, p=2e-3)
    assert ls.num_patches == 3 and surg.num_patches == 3

    # Transversal CNOT decoders (Ordered, Iterative, Joint)
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=3e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    sampler = circ.compile_detector_sampler(seed=2)
    dets, _ = sampler.sample(shots=4, separate_observables=True)
    c_job = DecodeJob("C", 0, dets[0].astype(np.uint8), 3, window_model=wm)
    t_job = DecodeJob("T", 0, dets[1].astype(np.uint8), 3, window_model=wm)

    base = PyMatchingDecoder()
    r_ord = OrderedTransversalDecoder(base).decode_pair(c_job, t_job)
    r_itr = IterativeTransversalDecoder(base, max_iters=3).decode_pair(c_job, t_job)
    r_jnt = JointTransversalDecoder(UnionFindDecoder()).decode_pair(c_job, t_job)
    assert r_ord.mode == "ordered" and r_itr.mode == "iterative" and r_jnt.mode == "joint"
    assert r_itr.iterations >= 1


def test_all_nine_schedulers_and_commutation_aware_pauli_frame() -> None:
    jobs = [
        QueueJob(
            job_id=0,
            stream_id="A",
            arrival_ticks=100,
            deadline_ticks=500,
            is_critical=False,
            speculation_depth=2,
            defect_weight=8,
        ),
        QueueJob(
            job_id=1,
            stream_id="B",
            arrival_ticks=200,
            deadline_ticks=300,
            is_critical=True,
            speculation_depth=0,
            defect_weight=2,
        ),
        QueueJob(
            job_id=2,
            stream_id="A",
            arrival_ticks=50,
            deadline_ticks=800,
            is_critical=False,
            speculation_depth=1,
            defect_weight=1,
            is_auxiliary=True,
        ),
    ]
    assert FifoScheduler().pop_next(list(jobs), 250).job_id == 0
    assert NonPreemptiveEDF().pop_next(list(jobs), 250).job_id == 1
    assert LongestUndecoded().pop_next(list(jobs), 250).job_id == 2
    assert MostCritical().pop_next(list(jobs), 250).job_id == 1
    assert ShallowSpeculationsFirst().pop_next(list(jobs), 250).job_id == 1

    rr = RoundRobin()
    q_rr = list(jobs)
    first_stream = rr.pop_next(q_rr, 250).stream_id
    second_stream = rr.pop_next(q_rr, 250).stream_id
    assert first_stream != second_stream

    # TriageDualMode switches between latency & throughput mode
    triage = TriageDualMode(congestion_threshold=3)
    assert triage.pop_next(list(jobs[:2]), 250).is_critical is True
    assert triage.pop_next(list(jobs), 250).is_auxiliary is True
    assert triage.latency_mode_dispatches == 1 and triage.throughput_mode_dispatches == 1

    # ZygOS WorkStealingScheduler
    ws = WorkStealingScheduler(num_workers=2, seed=0)
    ws.enqueue_for_worker(0, jobs[0])
    ws.enqueue_for_worker(0, jobs[1])
    stolen = ws.pop_for_worker(1)
    assert stolen is not None and ws.steals == 1

    # Shinjuku PreemptiveScheduler
    sh = PreemptiveScheduler(quantum_ticks=1000, preempt_overhead_ticks=100)
    run_t, left_t, pre = sh.slice_service(2500)
    assert run_t == 1100 and left_t == 1500 and pre is True and sh.preemptions == 1

    # Commutation-aware PauliFrame: Clifford commutes; post-T-barrier triggers violation + rollback
    pf = PauliFrame(num_observables=1, write_ports=1, rollback_penalty_ticks=50_000)
    pf.commit("P0", 0, (0,), now=0, provisional=True)
    # Repair BEFORE any T-barrier -> commutes cleanly
    _, viol1 = pf.apply_repair_delta("P0", 0, (1,), now=10_000)
    assert not viol1 and pf.stats.commuted_repairs == 1 and pf.get_frame("P0") == (1,)

    # Provisional window 1 crossed by a T-barrier, THEN non-zero repair arrives -> violation!
    pf.commit("P0", 1, (0,), now=20_000, provisional=True)
    was_final = pf.cross_non_clifford_barrier("P0", up_to_window_id=1, stall_ticks=5_000)
    assert not was_final
    _, viol2 = pf.apply_repair_delta("P0", 1, (1,), now=30_000)
    assert viol2 and pf.stats.barrier_violations == 1 and pf.stats.total_rollback_ticks == 50_000
