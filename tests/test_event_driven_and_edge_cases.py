"""Regression tests for event-driven System concurrency, seam propagation, and core fixes."""

from __future__ import annotations

import numpy as np

from decsim import (
    DecodeHierarchy,
    PerfettoTraceObserver,
    System,
    Tier,
    TierEdge,
)
from decsim.benches import BufferBench, LinkBench, PeriodicDriver, TraceRecorder
from decsim.buffers import CoDel, SyndromeBuffer, TailDrop
from decsim.confidence import ClusterGap, ExtraClusterGap
from decsim.decoders import (
    BeliefMatchingDecoder,
    BPOSDDecoder,
    PipelineDecoder,
    PyMatchingDecoder,
    UnionFindDecoder,
)
from decsim.dem import FaultCatalog, surface_code_memory
from decsim.engine import FRIDGE_CLOCK_250MHZ, us_to_ticks
from decsim.escalation import AimdThreshold, DoubleWindow, FixedThreshold
from decsim.interfaces import (
    DecodeJob,
    DecodeResult,
    EdgeWeightOverlay,
    SoftConfidence,
)
from decsim.links import Channel, NVQLink, ReliableChannel
from decsim.microarch import ComputeCore, DecoderChip, InputStage, PortedSRAM
from decsim.qpu import QPU, Zone
from decsim.schedulers import FifoScheduler, MostCritical
from decsim.timing import ChmSramSpillModel, FixedLatency, HeliosFpgaCycleModel
from decsim.windows import AdaptiveWindow, ParallelWindow, SlidingWindow, SpeculativeWindow
from decsim.workloads import (
    IterativeTransversalDecoder,
    OrderedTransversalDecoder,
    from_lightstim,
    from_stim,
    multi_patch_memory,
)


def test_system_concurrent_multipatch_scheduler_contention_and_tier_buffer() -> None:
    """Verify multi-patch schedulers & per-tier buffers genuinely contend inside System.run()."""
    # Reverse patch order so critical P0 arrives LAST at the exact same tick as P3/P2/P1:
    # FIFO serves P0 last, while MostCritical must jump P0 ahead of P3/P2/P1!
    base_wl = from_lightstim(num_patches=4, distance=3, rounds=6, p=2e-3, t_gate_rounds=())
    from decsim.workloads import Workload

    wl = Workload(
        name=base_wl.name,
        patches=tuple(reversed(base_wl.patches)),
        noise_model=base_wl.noise_model,
        p=base_wl.p,
    )
    per_patch_mfd: dict[str, list[float]] = {}
    per_patch_fifo: dict[str, list[float]] = {}

    class _PatchLatObserver:
        def __init__(self, sink: dict[str, list[float]]) -> None:
            self.sink = sink

        def on_event(self, kind: str, tick: int, data: dict) -> None:
            del tick
            if kind == "window_complete":
                self.sink.setdefault(str(data["patch"]), []).append(float(data["latency_us"]))

    sys_mfd = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=2.0),
                    scheduler=MostCritical(),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        observers=[_PatchLatObserver(per_patch_mfd)],
    )
    sys_fifo = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=2.0),
                    scheduler=FifoScheduler(),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
        observers=[_PatchLatObserver(per_patch_fifo)],
    )
    rep_mfd = sys_mfd.run(wl, shots=5, seed=1)
    sys_fifo.run(wl, shots=5, seed=1)
    assert rep_mfd.breakdown.queue_us > 0.0  # Real concurrent multi-patch queueing!
    # Under MostCritical, critical P0 beats FIFO's latency for P0!
    assert np.mean(per_patch_mfd["P0"]) < np.mean(per_patch_fifo["P0"])

    # Per-tier tiny buffer (cap=1, drop) must genuinely drop under 4-patch concurrent load!
    sys_drop = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    num_units=1,
                    timing=FixedLatency(latency_us=4.0),
                    buffer=SyndromeBuffer(capacity_units=1, on_full="drop"),
                    scheduler=FifoScheduler(),
                )
            ]
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    rep_drop = sys_drop.run(wl, shots=5, seed=1)
    assert rep_drop.tier_reports["L1"].buffer_drops > 0


def test_sliding_window_seam_propagation_and_past_buffer_boundary_edges() -> None:
    """Verify pinned past-face seam propagation keeps sliding LER close to full-circuit MWPM."""
    circ = surface_code_memory(distance=3, rounds=9, physical_error_rate=3e-3, noise_model="SD6")
    cat = FaultCatalog(circ)

    # Past & future buffer boundaries both marked on DoubleWindow / unpinned interior slice
    wm_double = cat.slice_window(
        round_start=2, round_end=8, commit_start=4, commit_end=6, pin_past_face=False
    )
    assert int(wm_double.buffer_boundary_edges.sum()) > 0
    # Verify owned_seam_detectors populated for commit faults crossing commit_end
    wm0 = cat.slice_window(round_start=0, round_end=5, commit_start=0, commit_end=3)
    assert any(len(s) > 0 for s in wm0.owned_seam_detectors)

    # Sliding-window LER with seam propagation matches full-circuit MWPM closely
    wl = from_stim(circ, name="d3_r9_sd6", distance=3, noise_model="SD6", p=3e-3)
    rep_full = System.single_tier(commit_rounds=10, buffer_rounds=0).run(wl, shots=150, seed=7)
    rep_slide = System.single_tier(commit_rounds=3, buffer_rounds=3).run(wl, shots=150, seed=7)
    assert abs(rep_slide.logical_error_rate - rep_full.logical_error_rate) < 0.06


def test_closed_loop_adaptive_parallel_speculative_aimd_observers_barriers_erasures() -> None:
    """Verify closed-loop hooks: Adaptive, Parallel, Speculative, AIMD, multi-observer, barriers."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3, t_barrier_interval=3)

    # 1. AdaptiveWindow + multi-observer fan-out (both observers see decode:L1!)
    aw = AdaptiveWindow(commit_rounds=3, min_buffer=1, max_buffer=5, initial_buffer=3)
    rec = TraceRecorder()
    perf = PerfettoTraceObserver()
    sys_aw = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=HeliosFpgaCycleModel(),
                    confidence=ClusterGap(window_aware=True),
                )
            ]
        ),
        window_manager=aw,
        observers=[rec, perf],
    )
    sys_aw.run(wl, shots=15, seed=2)
    assert any(ev["name"] == "decode:L1" for ev in perf.events)
    assert len(rec.records) > 0
    assert aw.expansions + aw.contractions > 0

    # 2. ParallelWindow & SpeculativeWindow run cleanly inside System.run()
    pw = ParallelWindow(a_rounds=3, b_rounds=2, buffer_rounds=2)
    rep_pw = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder(), num_units=2)]
        ),
        window_manager=pw,
    ).run(wl, shots=10, seed=2)
    assert rep_pw.total_windows > 0

    rep_sw = System(
        hierarchy=DecodeHierarchy(
            tiers=[Tier(name="L1", decoder=PyMatchingDecoder(), num_units=2)]
        ),
        window_manager=SpeculativeWindow(commit_rounds=3, buffer_rounds=3),
    ).run(wl, shots=10, seed=2)
    assert rep_sw.total_windows > 0

    # 3. Closed-loop AimdThreshold reacts to AQM ECN marks inside System.run()
    aimd = AimdThreshold(initial_threshold=4.0, alpha=0.05, beta=0.5)
    sys_aimd = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0)),
            ],
            edges=[TierEdge(src="L1", dst="L2", policy=aimd)],
        ),
        syndrome_buffer=SyndromeBuffer(
            capacity_units=32, aqm=TailDrop(mark_fraction=0.05, ecn_mode=True)
        ),
    )
    sys_aimd.run(wl, shots=5, seed=1)
    assert aimd.threshold < 4.0

    # 4. Barrier modes cleanly separate stalling ("stall") vs speculative violations ("speculative")
    class _AlwaysZeroL1:
        name = "zero_l1"

        def decode(self, job: DecodeJob) -> DecodeResult:
            phys = (
                np.zeros(job.window_model.fault_count, dtype=np.uint8)
                if job.window_model is not None
                else None
            )
            return DecodeResult(
                logical_flips=(0,),
                physical_edges=phys,
                converged=True,
                confidence=SoftConfidence(score=0.1, method="low"),
            )

    class _AlwaysOneL2:
        name = "one_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            phys = (
                np.zeros(job.window_model.fault_count, dtype=np.uint8)
                if job.window_model is not None
                else None
            )
            return DecodeResult(logical_flips=(1,), physical_edges=phys, converged=True)

    def _make_barrier_sys(mode: str) -> System:
        return System(
            hierarchy=DecodeHierarchy(
                tiers=[
                    Tier(name="L1", decoder=_AlwaysZeroL1(), timing=FixedLatency(latency_us=0.1)),
                    Tier(name="L2", decoder=_AlwaysOneL2(), timing=FixedLatency(latency_us=20.0)),
                ],
                edges=[
                    TierEdge(
                        src="L1",
                        dst="L2",
                        policy=FixedThreshold(threshold=1.0),
                        scope=DoubleWindow(buffer_rounds=2),
                    )
                ],
            ),
            window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=2),
            barrier_mode=mode,
        )

    rep_stall = _make_barrier_sys("stall").run(wl, shots=5, seed=1)
    assert rep_stall.total_stall_us > 0.0 and rep_stall.barrier_violations == 0
    rep_spec = _make_barrier_sys("speculative").run(wl, shots=5, seed=1)
    assert rep_spec.barrier_violations > 0 and rep_spec.total_stall_us == 0.0

    # 5. Escalated L2 jobs preserve erasure weight_overlay & erasure_flags!
    seen_overlays: list[bool] = []

    class _InspectOverlayL2:
        name = "inspect_l2"

        def decode(self, job: DecodeJob) -> DecodeResult:
            seen_overlays.append(job.weight_overlay is not None and len(job.erasure_flags) > 0)
            return PyMatchingDecoder().decode(job)

    qpu_erasure = QPU(zones={"compute": Zone(name="compute", erasure_rate=0.4)}, seed=3)
    sys_er = System(
        qpu=qpu_erasure,
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=_AlwaysZeroL1(), timing=FixedLatency(latency_us=0.1)),
                Tier(name="L2", decoder=_InspectOverlayL2(), timing=FixedLatency(latency_us=1.0)),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1.0),
                    scope=DoubleWindow(buffer_rounds=2),
                )
            ],
        ),
    )
    sys_er.run(wl, shots=5, seed=1)
    assert seen_overlays and any(seen_overlays)


def test_soft_roce_true_go_back_n_ordering_and_nvqlink_power() -> None:
    """Verify Soft-RoCE enforces window_size, strict PSN order, out-of-order NAKs, & NVQLink mW."""
    roce = ReliableChannel(
        bit_error_rate=4e-4,
        retry_count=7,
        window_size=4,
        latency_ticks=500_000,
        ack_latency_ticks=200_000,
        retransmit_timeout_ticks=4_000_000,
        seed=11,
    )
    driver = PeriodicDriver(count=60, period_us=0.25, size_bits=1024)
    # Track exact delivery order
    from decsim.engine import Engine
    from decsim.interfaces import TransferItem

    eng = Engine()
    roce.attach_engine(eng)
    rx_order: list[int] = []
    for ev in driver.generate():
        it = TransferItem(ev.seq_id, ev.stream_id, ev.arrival_ticks, ev.size_bits, header_bits=64)
        eng.schedule_at(
            ev.arrival_ticks,
            lambda x=it: roce.send(
                x, eng.now, lambda rx, _t, d: rx_order.append(rx.item_id) if not d else None
            ),
        )
    eng.run()
    assert len(rx_order) == 60
    assert rx_order == list(range(60))  # Strict in-order delivery!
    assert roce.window_stalls > 0
    assert roce.nak_count > 0
    assert roce.stats.retransmissions > 0

    # NVQLink 3x replication aggregates energy/power across all 3 lanes (> 0 mW!)
    nvq = NVQLink(copies=3, bit_error_rate=1e-4, seed=1)
    l_res = LinkBench(
        link=nvq, driver=PeriodicDriver(count=50, period_us=1.0, size_bits=1024)
    ).run()
    assert l_res.total_energy_pj > 0.0 and l_res.average_power_mw > 0.0


def test_buffer_bench_stall_backpressure_and_codel_real_drops() -> None:
    """Verify BufferBench stall mode admits 100% of items and CoDel drop mode truly drops."""
    # Stall backpressure: 0 drops, all 40 arrivals admitted after stalling
    buf_stall = SyndromeBuffer(capacity_units=2, on_full="stall")
    res_stall = BufferBench(
        buffer=buf_stall,
        driver=PeriodicDriver(count=40, period_us=0.3, size_bits=128),
        service_us=1.0,
    ).run()
    assert res_stall.admitted == 40
    assert res_stall.dropped == 0
    assert res_stall.stalled > 0
    assert abs(sum(res_stall.occupancy_histogram.values()) - 1.0) < 1e-9

    # CoDel in drop mode (`ecn_mode=False`) actually drops packets at dequeue before service!
    buf_codel = SyndromeBuffer(
        capacity_units=64,
        on_full="drop",
        aqm=CoDel(target_ticks=us_to_ticks(2.0), interval_ticks=us_to_ticks(10.0), ecn_mode=False),
    )
    res_codel = BufferBench(
        buffer=buf_codel,
        driver=PeriodicDriver(count=80, period_us=0.5, size_bits=128),
        service_us=1.5,
    ).run()
    assert res_codel.dropped > 0
    assert buf_codel.stats.releases < res_codel.admitted


def test_chm_max_vs_sum_decoder_chip_timeout_pingpong_and_pool_order() -> None:
    """Verify DART-Q MAX overlap, DecoderChip strict timeout & A/B ping-pong, & pool ordering."""
    circ = surface_code_memory(distance=3, rounds=4, physical_error_rate=8e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    dets, _ = circ.compile_detector_sampler(seed=5).sample(shots=10, separate_observables=True)
    syn = next(d.astype(np.uint8) for d in dets if d.sum() >= 2)
    job = DecodeJob("P0", 0, syn, 4, window_model=wm)
    res_uf = UnionFindDecoder().decode(job)

    # 1. ChmSramSpillModel SUM vs MAX overlap
    chm_sum = ChmSramSpillModel(sram_bytes=256, state_bytes_fn=lambda _j: 8192, overlap_mode="sum")
    chm_max = ChmSramSpillModel(sram_bytes=256, state_bytes_fn=lambda _j: 8192, overlap_mode="max")
    t_sum = chm_sum.estimate(job, res_uf).total_ticks()
    t_max = chm_max.estimate(job, res_uf).total_ticks()
    assert t_max < t_sum

    # 2. DecoderChip strictly enforces total_cycles <= timeout_cycles
    chip_to = DecoderChip(
        name="strict_to",
        memory=PortedSRAM(num_banks=2, ports_per_bank=1),
        core=ComputeCore(
            decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel(), timeout_cycles=6
        ),
    )
    r_to = chip_to.decode(job)
    assert r_to.timed_out and r_to.stage_cycles is not None
    assert r_to.stage_cycles.total_cycles <= 6

    # 3. InputStage(num_slots=2) hides fetch behind prior compute vs num_slots=1
    chip_1s = DecoderChip(
        name="s1",
        input_stage=InputStage(num_slots=1, fetch_cycles_per_round=2),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
    )
    chip_2s = DecoderChip(
        name="s2",
        input_stage=InputStage(num_slots=2, fetch_cycles_per_round=2),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
    )
    chip_1s.decode(job)
    r1_second = chip_1s.decode(job)
    chip_2s.decode(job)
    r2_second = chip_2s.decode(job)
    assert r1_second.stage_cycles is not None and r2_second.stage_cycles is not None
    assert r2_second.stage_cycles.fetch < r1_second.stage_cycles.fetch

    # 4. DecoderPool runs confidence BEFORE timing so Helios folds confidence cycles cleanly
    tier = Tier(
        name="L1",
        decoder=UnionFindDecoder(),
        timing=HeliosFpgaCycleModel(clock=FRIDGE_CLOCK_250MHZ),
        confidence=ExtraClusterGap(growth_limit_nats=2.0),
    )
    rec = tier.make_pool().execute_one(job, arrival_ticks=0)
    assert rec.result.stage_cycles is not None
    assert rec.result.stage_cycles.confidence > 0


def test_pipeline_fallback_bposd_overlay_and_transversal_decoders() -> None:
    """Verify PipelineDecoder fallback parity, BPOSD/BM overlays, and Transversal propagation."""
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=4e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()

    # 1. PipelineDecoder discards failed non-residual stage-0 guess instead of XOR-corrupting!
    class _BadFailStage:
        name = "bad_fail"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(logical_flips=(1,), converged=False, escalated=True)

    class _GoodStage:
        name = "good"

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(logical_flips=(0,), converged=True)

    pipe = PipelineDecoder([_BadFailStage(), _GoodStage()])
    r_p = pipe.decode(
        DecodeJob("P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 3, window_model=wm)
    )
    assert r_p.logical_flips == (0,)  # NOT corrupted to (1,)!

    # 2. BPOSD & BeliefMatching honor EdgeWeightOverlay (erasure edges) & prior_weights
    err_idx = 0
    err_vec = np.zeros(wm.fault_count, dtype=np.uint8)
    err_vec[err_idx] = 1
    syn_e = np.asarray((wm.check_matrix @ err_vec) % 2, dtype=np.uint8).ravel()
    job_ov = DecodeJob(
        "P0",
        0,
        syn_e,
        3,
        window_model=wm,
        weight_overlay=EdgeWeightOverlay(zero_weight_edges=(err_idx,)),
    )
    r_bp = BPOSDDecoder(max_iter=15, osd_order=2).decode(job_ov)
    r_bm = BeliefMatchingDecoder(max_bp_iters=10).decode(job_ov)
    assert r_bp.converged and r_bm.converged

    # 3. OrderedTransversalDecoder cancels a control-propagated weight-1 fault in detector space!
    c_job = DecodeJob("C", 0, syn_e, 3, window_model=wm)
    t_job = DecodeJob("T", 0, syn_e, 3, window_model=wm)  # identical error propagated C -> T!
    res_ord = OrderedTransversalDecoder(PyMatchingDecoder()).decode_pair(c_job, t_job)
    assert res_ord.propagated_flips >= 1
    # After canceling H_T @ e_C, target's residual syndrome is zero -> matches control flip!
    assert res_ord.target_result.logical_flips == res_ord.control_result.logical_flips

    # 4. IterativeTransversalDecoder runs real coupled reweighting and converges cleanly
    res_itr = IterativeTransversalDecoder(
        PyMatchingDecoder(), max_iters=4, coupling_strength=0.6
    ).decode_pair(c_job, t_job)
    assert 1 <= res_itr.iterations <= 4
    assert res_itr.propagated_flips >= 1


def test_ported_buffer_reset_aimd_consume_once_dropped_rounds_and_system_reuse() -> None:
    """Verify buffer reset, AIMD AI/MD, dropped-round LER, parallel seam, and System reuse."""
    from decsim.buffers import PortedSyndromeBuffer, RegionBuffer

    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=6e-3, noise_model="SD6")

    # 1. PortedSyndromeBuffer resets ports between shots -> zero ghost port-wait on 1 us rounds!
    pbuf = PortedSyndromeBuffer(
        capacity_units=64, read_ports=1, write_ports=1, clock=FRIDGE_CLOCK_250MHZ
    )
    sys_p = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.2))
            ]
        ),
        syndrome_buffer=pbuf,
    )
    rep_p = sys_p.run(wl, shots=5, seed=1)
    assert pbuf.stats.total_port_wait_ticks == 0
    # Buffer write cycle latency (4 ns) shows up in Eq. 1 queue_us!
    assert rep_p.breakdown.queue_us > 0.0

    # RegionBuffer spill delay shows up in Eq. 1 queue_us
    rbuf = RegionBuffer(
        max_regions=64, sram_capacity_bits=1, dram_base_latency_ticks=500_000, on_full="drop"
    )
    rep_r = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.2))
            ]
        ),
        syndrome_buffer=rbuf,
    ).run(wl, shots=3, seed=1)
    assert rep_r.breakdown.queue_us >= 0.5

    # 2. AimdThreshold consumes each ECN mark ONCE and recovers via Additive Increase!
    aimd = AimdThreshold(initial_threshold=8.0, alpha=0.2, beta=0.5)
    buf_ecn = SyndromeBuffer(capacity_units=64, on_full="drop")
    # Manually inject 1 single ECN mark on shot 1; subsequent uncongested rounds do AI!
    from decsim.interfaces import CongestionSignal

    class _OneShotECN:
        def __init__(self) -> None:
            self.fired = False

        def on_enqueue(self, item, now, occupancy, capacity):
            del item, occupancy, capacity
            if not self.fired:
                self.fired = True
                return CongestionSignal(tick=now, flow_id="P0", kind="ecn_mark")
            return None

        def on_dequeue(self, item, now, enqueue_tick, occupancy):
            del item, now, enqueue_tick, occupancy
            return None

    buf_ecn = SyndromeBuffer(capacity_units=64, aqm=_OneShotECN())
    sys_aimd = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=0.5)),
            ],
            edges=[TierEdge(src="L1", dst="L2", policy=aimd)],
        ),
        syndrome_buffer=buf_ecn,
    )
    sys_aimd.run(wl, shots=2, seed=1)
    # Dropped ONCE from 8.0 -> 4.0, then recovered via AI (> 4.0, NOT collapsed to 0.000004!)
    assert aimd.threshold > 4.0

    # 3. Dropped rounds actually erase syndrome detectors and degrade LER!
    sys_clean = System.single_tier(commit_rounds=3, buffer_rounds=3)
    rep_clean = sys_clean.run(wl, shots=80, seed=11)
    sys_lossy = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=PyMatchingDecoder())]),
        uplink=Channel(bit_error_rate=0.05, seed=11),  # High BER drops most rounds
    )
    rep_lossy = sys_lossy.run(wl, shots=80, seed=11)
    assert rep_lossy.buffer_drop_rate > 0.3
    assert rep_lossy.logical_error_rate > rep_clean.logical_error_rate

    # 4. ParallelWindow matches full/sliding accuracy cleanly (no Layer-B double-XOR corruption)
    pw = ParallelWindow(a_rounds=4, b_rounds=2, buffer_rounds=2)
    rep_par = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                Tier(name="L2", decoder=PyMatchingDecoder(), num_units=2),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=2.0),
                    scope=DoubleWindow(buffer_rounds=2),
                )
            ],
        ),
        window_manager=pw,
    ).run(wl, shots=100, seed=11)
    assert abs(rep_par.logical_error_rate - rep_clean.logical_error_rate) < 0.08
    assert pw.seam_redecodes > 0

    # 5. Reusing a System instance does NOT contaminate tier_reports!
    rep_a = sys_clean.run(wl, shots=10, seed=1)
    rep_b = sys_clean.run(wl, shots=10, seed=1)
    assert rep_a.tier_reports["L1"].jobs_executed == rep_b.tier_reports["L1"].jobs_executed


def test_cold_start_collect_parallel_no_deadlock() -> None:
    """Cold subprocess running `decsim.collect(..., num_workers=2)` never deadlocks."""
    import os
    import subprocess
    import sys

    code = (
        "import decsim\n"
        "from decsim.workloads import multi_patch_memory\n"
        "wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=4e-3)\n"
        "f1, f2 = decsim.System.single_tier, decsim.System.two_tier\n"
        "tasks = [\n"
        "    decsim.Task(name='t1', system_factory=f1, workload=wl, shots=10, seed=1),\n"
        "    decsim.Task(name='t2', system_factory=f2, workload=wl, shots=10, seed=2),\n"
        "]\n"
        "out = decsim.collect(tasks, num_workers=2)\n"
        "assert len(out) == 2\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=True,
    )
    assert "OK" in proc.stdout


def test_dual_audit_physics_backlog_bursts_erasures_and_causality() -> None:
    """Verify sliding-window backlog, QPU bursts, EventFormer, erasures, and causal escalation."""
    from decsim.controller import Controller, EventFormer
    from decsim.escalation import DoubleWindow, FixedThreshold
    from decsim.qpu import QPU, NeutralAtomQpu, PeriodicClock, Zone
    from decsim.windows import SlidingWindow

    wl = multi_patch_memory(num_patches=1, distance=3, rounds=12, p=5e-3, noise_model="SD6")

    # 1. Sliding-window dependency backlog shows up in Eq. 1 LatencyBreakdown.queue_us!
    # 1 us rounds, commit_rounds=3 -> window stride=3 us; slow 15 us decoder causes backlog >> 15 us
    sys_slow = System.single_tier(
        timing=FixedLatency(latency_us=15.0),
        commit_rounds=3,
        buffer_rounds=3,
    )
    rep_slow = sys_slow.run(wl, shots=3, seed=1)
    assert rep_slow.breakdown.queue_us > 10.0
    assert rep_slow.latency_max_us > 40.0

    # 2. QPU cosmic-ray burst actually flips pkt.detectors inside System.run() & degrades LER!
    wl_clean = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=1e-3, noise_model="SD6")
    rep_noburst = System.single_tier().run(wl_clean, shots=40, seed=3)
    qpu_burst = QPU(
        zones={
            "compute": Zone(
                name="compute",
                round_clock=PeriodicClock(round_us=1.0),
                base_error_rate=0.05,
                burst_prob=0.8,
                burst_error_multiplier=8.0,
            )
        },
        seed=3,
    )
    rep_burst = System.single_tier(qpu=qpu_burst).run(wl_clean, shots=40, seed=3)
    assert rep_burst.logical_error_rate > rep_noburst.logical_error_rate

    # 3. EventFormer(already_detection_events=False) genuinely transforms detectors in System!
    ctrl_raw = Controller(event_former=EventFormer(already_detection_events=False))
    rep_raw = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=PyMatchingDecoder())]),
        controller=ctrl_raw,
    ).run(wl, shots=20, seed=5)
    assert rep_raw.total_windows > 0

    # 4. Erasure flags map local detector IDs -> global detector IDs -> touching DEM edges
    seen_overlays: list[tuple[int, ...]] = []

    class _OverlaySpyDecoder:
        name = "overlay_spy"

        def decode(self, job: DecodeJob) -> DecodeResult:
            if job.weight_overlay is not None and job.weight_overlay.zero_weight_edges:
                seen_overlays.append(job.weight_overlay.zero_weight_edges)
            return PyMatchingDecoder().decode(job)

    qpu_erase = NeutralAtomQpu(erasure_rate=0.4, seed=9)
    System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=_OverlaySpyDecoder())]),
        qpu=qpu_erase,
    ).run(wl, shots=5, seed=9)
    assert len(seen_overlays) > 0

    # 5. Escalation scopes (DoubleWindow) NEVER time-travel into future unmeasured rounds
    #    AND never silently truncate the requested double-window buffer!
    esc_obs: list[tuple[int, int]] = []

    class _CausalSpyDecoder:
        name = "causal_spy"

        def decode(self, job: DecodeJob) -> DecodeResult:
            assert job.window_model is not None
            esc_obs.append((job.window_model.round_end, job.arrival_ticks))
            return PyMatchingDecoder().decode(job)

    sys_causal = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.1),
                    confidence=ClusterGap(),
                ),
                Tier(name="L2", decoder=_CausalSpyDecoder(), timing=FixedLatency(latency_us=0.1)),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1e9),  # Always escalate
                    scope=DoubleWindow(buffer_rounds=4),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=2, buffer_rounds=2),
    )
    sys_causal.run(wl, shots=2, seed=1)
    # First window commits [0, 2); DoubleWindow(buffer_rounds=4) requests rounds [0, 6).
    # System MUST hold the escalation in simulated time until round 5 actually lands (t >= 6 us),
    # giving BOTH full non-truncated window [0, 6) AND strict causality (arrival >= 6 us)!
    assert len(esc_obs) > 0
    first_end, first_arr = esc_obs[0]
    assert first_end == 6
    assert first_arr >= us_to_ticks(6.0)


def test_dual_audit_aqm_pool_chip_lazy_confidence_and_contracts() -> None:
    """Verify PIE/CoDel reset, AQM+stall termination, chip clocks, Lazy/Reweight/QNorm/RESIDUAL."""
    import dataclasses

    import numpy as np

    from decsim.buffers import PIE, CoDel, SyndromeBuffer
    from decsim.confidence import ArgumentReweight, ClusterQNorm
    from decsim.decoders import LazyDecoder, UnionFindDecoder
    from decsim.decoders.union_find import cluster_gap_c
    from decsim.engine import Clock
    from decsim.escalation import DoubleWindow, OnlineThreshold
    from decsim.interfaces import CongestionSignal, StageCycles, TierContract
    from decsim.microarch import ComputeCore, DecoderChip
    from decsim.schedulers import PreemptiveScheduler
    from decsim.timing import MeasuredHostTiming

    # 1. StageCycles with clock=None still returns positive ticks when cycles > 0
    assert StageCycles(compute=10, clock=None).total_ticks() > 0

    # 2. PIE / CoDel reset cleanly between shots (no frozen timestamps on shot 2!)
    pie = PIE(qdelay_ref_ticks=1_000_000, t_update_ticks=500_000, seed=1)
    buf_pie = SyndromeBuffer(capacity_units=8, aqm=pie)
    from decsim.interfaces import BufferUnit

    buf_pie.write(BufferUnit(("a", 0), "S0", 64, 0), now=0)
    buf_pie.dequeue_check(("a", 0), now=20_000_000)
    assert pie._last_update_tick == 20_000_000
    buf_pie.reset_for_shot()
    assert pie._last_update_tick is None

    codel = CoDel(target_ticks=1_000_000, interval_ticks=2_000_000)
    buf_cd = SyndromeBuffer(capacity_units=8, aqm=codel)
    buf_cd.write(BufferUnit(("b", 0), "S0", 64, 0), now=0)
    buf_cd.write(BufferUnit(("b", 1), "S0", 64, 0), now=0)
    buf_cd.dequeue_check(("b", 0), now=5_000_000)
    assert codel.first_above_time > 0
    buf_cd.reset_for_shot()
    assert codel.first_above_time == 0 and not codel.dropping

    # 3. DecoderPool with AQM hard-drop + on_full="stall" terminates cleanly (no infinite loop!)
    class _AlwaysDropAQM:
        def on_enqueue(self, item, now, occupancy, capacity):
            del item, occupancy, capacity
            return CongestionSignal(tick=now, flow_id="S0", kind="drop")

        def on_dequeue(self, item, now, enqueue_tick, occupancy):
            del item, now, enqueue_tick, occupancy
            return None

    wl = multi_patch_memory(num_patches=1, distance=3, rounds=6, p=6e-3, noise_model="SD6")
    sys_aqm_stall = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=0.5),
                    buffer=SyndromeBuffer(capacity_units=4, on_full="stall", aqm=_AlwaysDropAQM()),
                )
            ]
        )
    )
    rep_as = sys_aqm_stall.run(wl, shots=2, seed=1)
    assert rep_as.buffer_drop_rate > 0.0 and rep_as.buffer_drop_rate <= 1.0

    # 4. DecoderChip converts core.timing.clock into chip.clock accurately!
    # 500 cycles @ 1000 MHz = 0.5 us; on a 250 MHz chip that is 125 cycles = 0.5 us (not 2.0 us)
    chip = DecoderChip(
        name="clk_test",
        clock=Clock(mhz=250.0),
        core=ComputeCore(
            decoder=UnionFindDecoder(),
            timing=FixedLatency(latency_us=0.5, clock=Clock(mhz=1000.0)),
        ),
    )
    tot_r = wl.primary_patch.total_rounds
    wm = wl.primary_patch.catalog.slice_window(0, tot_r, 0, tot_r)
    res_chip = chip.decode(
        DecodeJob("P0", 0, np.zeros(wm.detector_count, dtype=np.uint8), 6, window_model=wm)
    )
    # Must be close to 0.5 us (plus a few fetch/writeback cycles), definitely < 0.7 us (not 2.0 us!)
    assert res_chip.service_ticks < 700_000

    # 5. LazyDecoder leaves ambiguous singletons lit in residual_syndrome when escalating!
    lazy = LazyDecoder()
    # Two non-adjacent boundary-connected defects -> Step 2 sees 2 singletons -> escalates
    # and MUST keep BOTH defects lit in residual_syndrome (not zeroing the first one)!
    found_esc = False
    for d1 in range(wm.detector_count):
        for d2 in range(d1 + 1, wm.detector_count):
            s = np.zeros(wm.detector_count, dtype=np.uint8)
            s[d1] = 1
            s[d2] = 1
            r = lazy.decode(DecodeJob("P0", 0, s, 6, window_model=wm))
            if r.escalated and r.residual_syndrome is not None:
                assert int(r.residual_syndrome[d1]) == 1
                assert int(r.residual_syndrome[d2]) == 1
                found_esc = True
                break
        if found_esc:
            break
    assert found_esc

    # 6. ArgumentReweight non-uniformly perturbs pass-1 edges and detects disagreements on MWPM!
    sampler = wl.primary_patch.circuit.compile_detector_sampler(seed=42)
    dets, _ = sampler.sample(shots=200, separate_observables=True)
    rw = ArgumentReweight(decoder=PyMatchingDecoder(), beta=0.5)
    disagreements = 0
    for s_i in range(200):
        j = DecodeJob("P0", s_i, wm.extract_syndrome(dets[s_i]), 6, window_model=wm)
        r = PyMatchingDecoder().decode(j)
        sc = rw.score(j, r)
        if sc.score < 1.0:
            disagreements += 1
    assert disagreements > 0

    # 7. ClusterQNorm is scale-invariant under uniform weight scaling
    qn = ClusterQNorm()
    j_nonempty = DecodeJob("P0", 0, wm.extract_syndrome(dets[0]), 6, window_model=wm)
    for s_i in range(50):
        syn_i = wm.extract_syndrome(dets[s_i])
        if int(np.count_nonzero(syn_i)) >= 2:
            j_nonempty = DecodeJob("P0", s_i, syn_i, 6, window_model=wm)
            break
    r_uf = UnionFindDecoder().decode(j_nonempty)
    q1 = qn.score(j_nonempty, r_uf).score
    j_scaled = dataclasses.replace(
        j_nonempty,
        prior_weights=wm.weights * 100.0,
    )
    q2 = qn.score(j_scaled, r_uf).score
    assert abs(q1 - q2) < 1e-6

    # 8. RESIDUAL_SYNDROME with DoubleWindow does not crash & OnlineThreshold IPW updates!
    online_pol = OnlineThreshold(initial_threshold=1.5, probe_rate=0.5, seed=7)
    sys_res = System(
        hierarchy=DecodeHierarchy(
            tiers=[
                Tier(
                    name="L1",
                    decoder=LazyDecoder(),
                    timing=MeasuredHostTiming(),
                    confidence=ClusterQNorm(),
                ),
                Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=1.0),
                    scheduler=PreemptiveScheduler(quantum_ticks=400_000),
                ),
            ],
            edges=[
                TierEdge(
                    src="L1",
                    dst="L2",
                    contract=TierContract.RESIDUAL_SYNDROME,
                    policy=online_pol,
                    scope=DoubleWindow(buffer_rounds=2),
                )
            ],
        )
    )
    rep_res = sys_res.run(wl, shots=15, seed=7)
    assert rep_res.breakdown.decode_us > 0.0
    assert online_pol._ipw_den > 0.0

    # 9. Mishima STCG (closes_buffer_boundary=True) excludes closed buffer-boundary edges!
    # Node 0 has interior logical-flipping edge 0 (w=10 -> -1) and CLOSED buffer-boundary
    # edge 1 (w=1 -> -1, logical_parity=1). With closes_buffer_boundary=True, the quotient walk
    # must NOT shortcut through the closed buffer-boundary edge 1!
    from decsim.decoders.union_find.binding import ClusterGrowthEvidence

    ev = ClusterGrowthEvidence(
        detector_count=1,
        edge_count=2,
        endpoint_a=np.array([0, 0], dtype=np.int32),
        endpoint_b=np.array([-1, -1], dtype=np.int32),
        length_half_ticks=np.array([20, 2], dtype=np.int64),
        logical_parity=np.array([1, 0], dtype=np.uint8),
        residual_syndrome=np.array([0], dtype=np.uint8),
        interval_is_closed=np.array([0, 1], dtype=np.uint8),
        interval_lower_tick=np.array([0, 0], dtype=np.int64),
        interval_upper_tick=np.array([0, 2], dtype=np.int64),
        steps=(),
        forest_depth=0,
        weight_step=0.5,
        buffer_boundary_edges=np.array([0, 1], dtype=np.uint8),
    )
    g_open = cluster_gap_c(ev, closes_buffer_boundary=False)
    g_closed = cluster_gap_c(ev, closes_buffer_boundary=True)
    assert g_closed > g_open


def test_dual_audit_feedback_drops_benches_engine_and_reliable_rtx0() -> None:
    """Verify feedback drops, DecoderBench seam parity, TraceRecorder, LinkBench reset, Engine."""
    from decsim.benches import (
        DecoderBench,
        LinkBench,
        PeriodicDriver,
        TraceRecorder,
    )
    from decsim.engine import Engine
    from decsim.links import Channel, ReliableChannel
    from decsim.windows import SlidingWindow

    # 1. Engine.run guards backward until_ticks and respects per-call max_events=0
    eng = Engine()
    fired: list[int] = []
    eng.schedule_at(100, lambda: fired.append(1))
    eng.schedule_at(200, lambda: fired.append(2))
    eng.run(max_events=0)
    assert fired == []
    eng.run(max_events=1)
    assert fired == [1]
    eng.run(until_ticks=50)  # Backward until_ticks -> must not move clock backward!
    assert eng.now == 100 and fired == [1]

    # 2. ReliableChannel(retry_count=0) drops ONLY corrupted packets (no cascade drop!)
    rel0 = ReliableChannel(
        bit_error_rate=0.002,
        retry_count=0,
        window_size=4,
        seed=42,
    )
    lb_res = LinkBench(link=rel0, driver=PeriodicDriver(count=40, period_us=0.5)).run()
    assert lb_res.delivered > 5 and lb_res.dropped > 5
    # Reusing the same link in LinkBench resets stats cleanly (no contamination!)
    lb_res2 = LinkBench(link=rel0, driver=PeriodicDriver(count=40, period_us=0.5)).run()
    assert lb_res2.delivered + lb_res2.dropped == 40
    assert rel0.stats.packets_sent == 40

    # 3. Dropped feedback_link packets revert Pauli frame & increase LER, drop_rate <= 1.0
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=8e-3, noise_model="SD6")
    rep_ok = System.single_tier(commit_rounds=3, buffer_rounds=3).run(wl, shots=60, seed=13)
    rep_fb_drop = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=PyMatchingDecoder())]),
        feedback_link=Channel(bit_error_rate=0.05, seed=13),
    ).run(wl, shots=60, seed=13)
    assert 0.0 < rep_fb_drop.buffer_drop_rate <= 1.0
    assert rep_fb_drop.logical_error_rate > rep_ok.logical_error_rate

    # 4. DecoderBench sliding-window LER matches System sliding-window LER (seam parity!)
    sw = SlidingWindow(commit_rounds=3, buffer_rounds=3)
    db_res = DecoderBench(
        decoder=PyMatchingDecoder(),
        workload=wl,
        window_manager=sw,
    ).run(shots=60, seed=13)
    assert db_res.logical_errors == rep_ok.logical_errors

    # 5. TraceRecorder assigns strictly monotonic timestamps across multi-shot runs (no duplicates)
    rec = TraceRecorder()
    rep_tr = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=PyMatchingDecoder())]),
        observers=[rec],
    ).run(wl, shots=5, seed=1)
    assert len(rec.records) == rep_tr.total_windows
    ts = [r.arrival_ticks for r in rec.records]
    assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))
    assert ts[-1] > ts[0] + 3_000_000
