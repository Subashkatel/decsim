"""Quantitative cross-area paper replications, decoder parity, and edge-case tests.

Covers:
- Part 1: CorrelatedPyMatchingDecoder, UnweightedPyMatchingDecoder, EnsembleDecoder
  (Vote / MostLikely / SumLikelihood / FirstConverged + dissent_decoder), and
  UnionFindDecoder(uniform_weights=True).
- Part 2: All 6 edge-case fixes (stall deadlock detection, L2/link drops in
  ShotReport.buffer_drop_rate, Perfetto multi-shot pid alignment, minimal
  SyndromeBufferProtocol in viz exporters, branching/parallel-racing SVG DAG,
  and AdaptiveWindow/ParallelWindow resets + per-patch isolation).
- Part 3: Quantitative paper replications across Areas 1-4 (Helios, Riverlane CC
  Zenodo, Pinball 4K, Delfosse Lazy, Meister ClusterGap, Toshio/Mishima, DART-Q,
  NVQLink, THQ-Link, QubiC GTY, DECONET, Skoric/Tan, Triage, ADaPT, Transversal
  CNOT, and GP|T>-S).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import stim

import decsim
from decsim.analytics import dartq_sram_fit_boundary, nvqlink_min_parallel_decoders
from decsim.benches import (
    BufferBench,
    HeavyTailConsumer,
    LinkBench,
    OnOffBurstDriver,
    PeriodicDriver,
    PoissonDriver,
    QueueBench,
)
from decsim.buffers import RegionBuffer, SyndromeBuffer
from decsim.confidence import ClusterGap, ExtraClusterGap
from decsim.decoders import (
    CorrelatedPyMatchingDecoder,
    EnsembleDecoder,
    FirstConverged,
    LazyDecoder,
    MostLikely,
    PyMatchingDecoder,
    SumLikelihood,
    UnionFindDecoder,
    UnweightedPyMatchingDecoder,
    Vote,
)
from decsim.dem import FaultCatalog
from decsim.engine import ticks_to_us, us_to_ticks
from decsim.escalation import DoubleWindow, FixedThreshold, KeepTable, OnlineThreshold
from decsim.interfaces import BufferUnit, DecodeJob, DecodeResult
from decsim.links import (
    Channel,
    DeconetTreeGridFabric,
    Mesh2DFabric,
    NVQLink,
    QubicGtyFiber,
    THQLink,
)
from decsim.microarch import (
    ComputeCore,
    DecoderChip,
    HashedBankMemory,
    PinballPredecoder,
    TechLibrary,
)
from decsim.observe import PerfettoTraceObserver, to_dot, to_mermaid
from decsim.qpu import GapPricedCultivator
from decsim.schedulers import FifoScheduler, TriageDualMode
from decsim.timing import (
    ChmSramSpillModel,
    CollisionClusteringModel,
    FixedLatency,
    HeliosFpgaCycleModel,
)
from decsim.viz import export_html_dashboard
from decsim.viz.dashboard import _svg_topology
from decsim.windows import AdaptiveWindow, ParallelWindow, SlidingWindow
from decsim.workloads import (
    IterativeTransversalDecoder,
    OrderedTransversalDecoder,
    multi_patch_memory,
)


def test_part1_correlated_unweighted_and_ensemble_decoders() -> None:
    """Verify Correlated MWPM < Weighted MWPM < Unweighted MWPM and EnsembleDecoder modes."""
    wl = multi_patch_memory(num_patches=1, distance=5, rounds=5, p=8e-3, noise_model="sd6")
    patch = wl.primary_patch
    wm = patch.catalog.full_window()
    n_shots = 1500
    dets, obs = patch.circuit.compile_detector_sampler(seed=42).sample(
        n_shots, separate_observables=True
    )

    unw = UnweightedPyMatchingDecoder()
    wgt = PyMatchingDecoder()
    cor = CorrelatedPyMatchingDecoder()

    def _ler(dec: Any) -> float:
        errs = 0
        for i in range(n_shots):
            r = dec.decode(DecodeJob("P0", i, dets[i], 5, window_model=wm))
            if (r.logical_flips[0] ^ int(obs[i, 0])) & 1:
                errs += 1
        return errs / n_shots

    ler_unw = _ler(unw)
    ler_wgt = _ler(wgt)
    ler_cor = _ler(cor)
    assert ler_cor < ler_wgt < ler_unw

    # Exercise all 4 EnsembleDecoder pooling rules + dissent_decoder
    class _FixedFlipDecoder:
        def __init__(self, flip: int, ticks: int, converged: bool = True) -> None:
            self.flip = flip
            self.ticks = ticks
            self.converged = converged

        def decode(self, job: DecodeJob) -> DecodeResult:
            del job
            return DecodeResult(
                logical_flips=(self.flip,),
                converged=self.converged,
                service_ticks=self.ticks,
                forced_class_weight=1.0 if self.flip == 1 else 5.0,
            )

    j0 = DecodeJob("P0", 0, dets[0], 5, window_model=wm)
    members = [
        _FixedFlipDecoder(0, ticks=300),
        _FixedFlipDecoder(0, ticks=200),
        _FixedFlipDecoder(1, ticks=100),
    ]
    r_vote = EnsembleDecoder(members, pooling=Vote()).decode(j0)
    assert r_vote.logical_flips == (0,)
    assert r_vote.confidence is not None and abs(r_vote.confidence.score - 2.0 / 3.0) < 1e-9

    r_ml = EnsembleDecoder(members, pooling=MostLikely()).decode(j0)
    assert r_ml.logical_flips == (1,)  # weight 1.0 < 5.0

    r_sl = EnsembleDecoder(members, pooling=SumLikelihood()).decode(j0)
    assert r_sl.logical_flips == (1,)

    r_fc = EnsembleDecoder(members, pooling=FirstConverged(count=1)).decode(j0)
    assert r_fc.logical_flips == (1,) and r_fc.service_ticks == 100

    # Dissent decoder fires whenever agreement < 1.0
    r_dis = EnsembleDecoder(
        [_FixedFlipDecoder(0, ticks=50), _FixedFlipDecoder(1, ticks=50)],
        pooling="vote",
        dissent_decoder=_FixedFlipDecoder(1, ticks=25),
    ).decode(j0)
    assert r_dis.logical_flips == (1,) and r_dis.service_ticks == 75


def test_part2_six_edge_case_fixes(tmp_path: Path) -> None:
    """Verify all 6 edge-case fixes: stall deadlock, L2 drops, Perfetto pid, minimal viz, DAG."""
    wl = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=5e-3, noise_model="sd6")

    # 1. Silent on_full="stall" deadlock raises clear RuntimeError (cap=2 < 6-round window!)
    sys_deadlock = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[decsim.Tier(name="L1", decoder=PyMatchingDecoder())]
        ),
        syndrome_buffer=SyndromeBuffer(capacity_units=2, on_full="stall"),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    with pytest.raises(RuntimeError, match="deadlock"):
        sys_deadlock.run(wl, shots=1, seed=1)

    # 2. L2 tier buffer drops AND inter-tier link drops surface in ShotReport.buffer_drop_rate!
    sys_l2_drop = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[
                decsim.Tier(
                    name="L1",
                    decoder=UnionFindDecoder(),
                    timing=FixedLatency(latency_us=0.1),
                    confidence=ClusterGap(),
                ),
                decsim.Tier(
                    name="L2",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_us=20.0),
                    buffer=SyndromeBuffer(capacity_units=1, on_full="drop"),
                ),
            ],
            edges=[
                decsim.TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=1e9),
                    link=Channel(bit_error_rate=0.02, seed=1),
                )
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=1, buffer_rounds=1),
    )
    rep_l2 = sys_l2_drop.run(wl, shots=5, seed=1)
    assert rep_l2.buffer_drop_rate > 0.0

    # 3. PerfettoTraceObserver multi-shot pid alignment across ALL spans, flows, counters & stages
    # Use a deterministic always-escalate policy so L2 executes on every shot (pid 1, 2, 3)!
    class _AlwaysEsc:
        def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
            del job, result, now
            return True

    chip = DecoderChip(
        name="l1_chip",
        memory=HashedBankMemory(num_banks=22),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
    )
    obs = PerfettoTraceObserver()
    sys_tr = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[
                decsim.Tier(name="L1", decoder=chip, confidence=ClusterGap()),
                decsim.Tier(
                    name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=1.0)
                ),
            ],
            edges=[decsim.TierEdge(src="L1", dst="L2", policy=_AlwaysEsc())],
        ),
        observers=[obs],
    )
    sys_tr.run(wl, shots=3, seed=1)
    shot_pids = {ev["pid"] for ev in obs.events}
    assert shot_pids == {1, 2, 3}
    # Every decode:L1, decode:L2, stage sub-span, and flow event must have shots on pid 1, 2, AND 3
    for cat in ("L1", "L2", "L1:stage", "flow"):
        pids_cat = {ev["pid"] for ev in obs.events if ev.get("cat") == cat}
        assert pids_cat == {1, 2, 3}, f"misaligned pids for cat={cat}: {pids_cat}"

    # 4. Minimal 4-method SyndromeBufferProtocol works cleanly in to_dot, to_mermaid, and dashboard
    class _MinBuf:
        def __init__(self) -> None:
            self._s: dict[Any, BufferUnit] = {}

        def has_room(self, size_bits: int) -> bool:
            del size_bits
            return True

        def write(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
            self._s[unit.unit_key] = unit
            return True, now

        def read(self, keys: Any, now: int) -> int:
            del keys
            return now

        def release(self, unit_key: Any) -> None:
            self._s.pop(unit_key, None)

    sys_min = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[decsim.Tier(name="L1", decoder=PyMatchingDecoder())]
        ),
        syndrome_buffer=_MinBuf(),  # type: ignore[arg-type]
    )
    rep_min = sys_min.run(wl, shots=3, seed=1)
    assert "custom" in to_dot(sys_min, rep_min)
    assert "custom" in to_mermaid(sys_min, rep_min)
    html_p = export_html_dashboard(sys_min, [("min", rep_min)], tmp_path / "min_buf.html")
    assert html_p.exists() and "custom" in html_p.read_text(encoding="utf-8")

    # 5. Branching / parallel-racing DAG renders curved branch edges (not chained L2a -> L2b!)
    sys_race = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[
                decsim.Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                decsim.Tier(name="L2_fast", decoder=PyMatchingDecoder()),
                decsim.Tier(name="L2_corr", decoder=CorrelatedPyMatchingDecoder()),
            ],
            edges=[
                decsim.TierEdge(
                    src="L1", dst="L2_fast", policy=FixedThreshold(threshold=2.0), race_group="r1"
                ),
                decsim.TierEdge(
                    src="L1", dst="L2_corr", policy=FixedThreshold(threshold=2.0), race_group="r1"
                ),
            ],
        )
    )
    svg = _svg_topology(sys_race, None)
    assert "<path " in svg and "L2_fast" in svg and "L2_corr" in svg and "r1" in svg

    # 6. AdaptiveWindow & ParallelWindow reset cleanly across System.run() + per-patch isolation
    aw = AdaptiveWindow(commit_rounds=3, min_buffer=1, max_buffer=5, initial_buffer=3)
    aw.observe_confidence(0.1, patch_id="P0")
    aw.observe_confidence(9.0, patch_id="P1")
    assert aw.buffer_for_patch("P0") == 4 and aw.buffer_for_patch("P1") == 2

    sys_aw = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[decsim.Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap())]
        ),
        window_manager=aw,
    )
    sys_aw.run(wl, shots=3, seed=1)
    c1 = (aw.expansions, aw.contractions)
    sys_aw.run(wl, shots=3, seed=1)
    c2 = (aw.expansions, aw.contractions)
    assert c1 == c2

    pw = ParallelWindow(a_rounds=4, b_rounds=2, buffer_rounds=2)
    sys_pw = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[
                decsim.Tier(name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap()),
                decsim.Tier(name="L2", decoder=PyMatchingDecoder()),
            ],
            edges=[
                decsim.TierEdge(
                    src="L1",
                    dst="L2",
                    policy=FixedThreshold(threshold=2.0),
                    scope=DoubleWindow(buffer_rounds=2),
                )
            ],
        ),
        window_manager=pw,
    )
    sys_pw.run(wl, shots=5, seed=1)
    s1 = pw.seam_redecodes
    sys_pw.run(wl, shots=5, seed=1)
    assert pw.seam_redecodes == s1


def test_part3_area1_hardware_calibrations() -> None:
    """Area 1: Helios 100 MHz unweighted, Riverlane CC Zenodo FPGA/ASIC, Pinball 4K, TechLibrary."""
    # Helios unweighted @ 100 MHz, phenom p=1e-3: published d=5 (24.5), d=11 (16.2), d=13 (15.0)
    tm_helios = HeliosFpgaCycleModel()
    uf_unw = UnionFindDecoder(uniform_weights=True)
    for d, target_ns in [(5, 24.5), (11, 16.2), (13, 15.0)]:
        circ = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=d,
            before_round_data_depolarization=1e-3,
            before_measure_flip_probability=1e-3,
        )
        wm = FaultCatalog(circ).full_window()
        dets = circ.compile_detector_sampler(seed=1).sample(80)
        ns_list = [
            ticks_to_us(
                tm_helios.estimate(
                    j := DecodeJob("P0", i, dets[i], d, window_model=wm), uf_unw.decode(j)
                ).total_ticks()
            )
            * 1e3
            / d
            for i in range(80)
        ]
        mean_ns = float(np.mean(ns_list))
        assert 0.75 * target_ns <= mean_ns <= 1.35 * target_ns

    # Riverlane Collision Clustering calibrated to Zenodo (d=21 FPGA ~810-910 ns, d=23 ASIC ~240 ns)
    cc_fpga = CollisionClusteringModel(target="fpga", bases=1)
    cc_asic = CollisionClusteringModel(target="asic", bases=1)
    # Zenodo single-basis defect weights: d=21 w=62 (~840-920 ns/r); d=23 w=82 (~250 ns/r)
    syn_21 = np.ones(62, dtype=np.uint8)
    syn_23 = np.ones(82, dtype=np.uint8)
    fpga_21_ns = (
        ticks_to_us(cc_fpga.estimate(DecodeJob("P0", 0, syn_21, 21), None).total_ticks()) * 1e3 / 21
    )
    asic_23_ns = (
        ticks_to_us(cc_asic.estimate(DecodeJob("P0", 0, syn_23, 23), None).total_ticks()) * 1e3 / 23
    )
    assert 700.0 <= fpga_21_ns <= 1050.0
    assert 200.0 <= asic_23_ns <= 320.0

    # Pinball 22nm FDSOI 4K & Riverlane 12nm ASIC TechLibrary profiles
    pb = PinballPredecoder()
    assert pb.lp_clock.mhz == 12.5 and pb.hp_clock.mhz == 100.0
    assert pb.hp_mw / pb.lp_mw > 20.0  # 22.2x LP power reduction
    fp_4k = TechLibrary.estimate_footprint(tech="cryo_cmos_4k", num_pes=400, sram_kb=0.0)
    assert fp_4k.area_mm2 < 0.05 and fp_4k.total_mw < 0.6 and TechLibrary.is_4k_feasible(fp_4k)
    fp_12 = TechLibrary.estimate_footprint(tech="asic_12nm", num_pes=529, sram_kb=0.0)
    assert 0.05 <= fp_12.area_mm2 <= 0.08 and 6.0 <= fp_12.total_mw <= 10.0


def test_part3_area2_to_4_paper_replications() -> None:
    """Areas 2-4: Delfosse, Meister, Toshio/Mishima, DART-Q, Links, DECONET, Triage, GP|T>-S."""
    # Area 2: Delfosse Lazy 0 disagreements & >95% local resolution at p=1e-4, d=5
    wl_lazy = multi_patch_memory(num_patches=1, distance=5, rounds=5, p=1e-4, noise_model="sd6")
    wm_l = wl_lazy.primary_patch.catalog.full_window()
    dets_l = wl_lazy.primary_patch.circuit.compile_detector_sampler(seed=7).sample(200)
    lazy, mwpm = LazyDecoder(), PyMatchingDecoder()
    resolved = 0
    for i in range(200):
        j = DecodeJob("P0", i, dets_l[i], 5, window_model=wm_l)
        rl = lazy.decode(j)
        if not rl.escalated and rl.converged:
            resolved += 1
            assert rl.logical_flips == mwpm.decode(j).logical_flips
    assert resolved / 200.0 >= 0.95

    # Area 2: Meister ClusterGap post-selection strictly lowers LER + Kishi ExtraClusterGap runs
    wl5 = multi_patch_memory(num_patches=1, distance=5, rounds=5, p=5e-3, noise_model="sd6")
    wm5 = wl5.primary_patch.catalog.full_window()
    dets5, obs5 = wl5.primary_patch.circuit.compile_detector_sampler(seed=11).sample(
        300, separate_observables=True
    )
    uf = UnionFindDecoder()
    cg = ClusterGap(window_aware=False)
    ecg = ExtraClusterGap(growth_limit_nats=2.3026)
    gaps, errs = [], []
    for i in range(300):
        j = DecodeJob("P0", i, dets5[i], 5, window_model=wm5)
        r = uf.decode(j)
        gaps.append(cg.score(j, r).score)
        if i < 5:
            assert ecg.score(j, r).score >= 0.0
        errs.append(int((r.logical_flips[0] ^ int(obs5[i, 0])) & 1))
    g_arr, e_arr = np.array(gaps), np.array(errs)
    assert e_arr[g_arr >= np.percentile(g_arr, 15)].mean() < e_arr.mean()

    # Area 2: Toshio DoubleWindow + OnlineThreshold IPW & Pinpoint KeepTable
    ipw = OnlineThreshold(initial_threshold=2.0, probe_rate=0.3, seed=3)
    wl_t = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=5e-3, noise_model="sd6")
    sys_ipw = decsim.System(
        hierarchy=decsim.DecodeHierarchy(
            tiers=[
                decsim.Tier(
                    name="L1", decoder=UnionFindDecoder(), confidence=ClusterGap(window_aware=True)
                ),
                decsim.Tier(
                    name="L2", decoder=PyMatchingDecoder(), timing=FixedLatency(latency_us=2.0)
                ),
            ],
            edges=[
                decsim.TierEdge(src="L1", dst="L2", policy=ipw, scope=DoubleWindow(buffer_rounds=3))
            ],
        ),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    sys_ipw.run(wl_t, shots=30, seed=3)
    assert ipw._ipw_den > 0.0
    kt = KeepTable(max_entries=32)
    kt.record("P0", 0, (0,), escalated=True)
    assert kt.reconcile("P0", 0, (1,)) == (1,) and kt.repairs == 1

    # Area 3: DART-Q B* knee, CHM spill, NVQLink / THQ-Link / QubiC GTY calibrated RTTs, DECONET
    assert dartq_sram_fit_boundary(4096, 1024) == 4
    chm = ChmSramSpillModel(
        sram_bytes=4096, iterations=10, rw_factor=2.0, offchip_bandwidth_gbps=64.0
    )
    assert abs(ticks_to_us(chm.spill_ticks(12288)) - 2.56) < 1e-6
    drv_b = OnOffBurstDriver(
        count=120, on_period_us=0.3, burst_length=12, off_gap_us=8.0, size_bits=1024, seed=2
    )
    r_fit = BufferBench(
        buffer=RegionBuffer(max_regions=16, sram_capacity_bits=16384), driver=drv_b, service_us=0.8
    ).run()
    r_spl = BufferBench(
        buffer=RegionBuffer(max_regions=16, sram_capacity_bits=4096), driver=drv_b, service_us=0.8
    ).run()
    assert r_fit.spilled == 0 and r_spl.spilled > 0

    assert nvqlink_min_parallel_decoders(decode_us=12.0, round_us=1.4) == 9
    l_thq = LinkBench(link=THQLink(seed=1), driver=PeriodicDriver(count=50, size_bits=512)).run()
    l_nvq = LinkBench(
        link=NVQLink(copies=2, seed=1), driver=PeriodicDriver(count=50, size_bits=512)
    ).run()
    l_qub = LinkBench(
        link=QubicGtyFiber(seed=1), driver=PeriodicDriver(count=50, size_bits=512)
    ).run()
    assert 2.6 <= 2 * l_thq.mean_latency_us <= 3.3  # THQ-Link 2.944 us RTT
    assert 3.6 <= 2 * l_nvq.mean_latency_us <= 4.1  # NVQLink 3.839 us RTT
    assert 0.06 <= l_qub.mean_latency_us <= 0.12  # QubiC GTY 71.2 ns + serialization
    m32 = Mesh2DFabric(width=32, height=32).transfer_latency_ticks((0, 0), (31, 31), 256)
    d32 = DeconetTreeGridFabric(width=32, height=32).transfer_latency_ticks((0, 0), (31, 31), 256)
    assert m32 > 3.0 * d32

    # Area 4: TriageDualMode beats FIFO under bursty heavy-tail load, Transversal CNOT, GP|T>-S
    q_drv = PoissonDriver(
        count=250, rate_per_us=1.3, num_streams=4, deadline_offset_ticks=4_000_000, seed=9
    )
    q_fifo = QueueBench(
        scheduler=FifoScheduler(),
        num_servers=2,
        driver=q_drv,
        service_ticks_fn=HeavyTailConsumer(fast_us=0.7, tail_us=6.0, tail_prob=0.1, seed=9),
    ).run()
    q_tri = QueueBench(
        scheduler=TriageDualMode(congestion_threshold=4),
        num_servers=2,
        driver=q_drv,
        service_ticks_fn=HeavyTailConsumer(fast_us=0.7, tail_us=6.0, tail_prob=0.1, seed=9),
    ).run()
    assert q_tri.deadline_miss_rate <= q_fifo.deadline_miss_rate

    tc_wl = multi_patch_memory(num_patches=2, distance=3, rounds=3, p=5e-3)
    p0, p1 = tc_wl.patches[0], tc_wl.patches[1]
    w0, w1 = p0.catalog.full_window(), p1.catalog.full_window()
    d0 = p0.circuit.compile_detector_sampler(seed=1).sample(1)[0]
    d1 = p1.circuit.compile_detector_sampler(seed=2).sample(1)[0]
    assert (
        OrderedTransversalDecoder(PyMatchingDecoder())
        .decode_pair(
            DecodeJob("c", 0, d0, 3, window_model=w0), DecodeJob("t", 0, d1, 3, window_model=w1)
        )
        .control_result.converged
    )
    assert (
        IterativeTransversalDecoder(PyMatchingDecoder(), max_iters=3)
        .decode_pair(
            DecodeJob("c", 0, d0, 3, window_model=w0), DecodeJob("t", 0, d1, 3, window_model=w1)
        )
        .iterations
        >= 1
    )

    c_lo = GapPricedCultivator(gap_threshold=0.5, seed=7)
    c_hi = GapPricedCultivator(gap_threshold=4.0, seed=7)
    assert c_hi.output_error_rate < c_lo.output_error_rate
    assert c_hi.acceptance_probability < c_lo.acceptance_probability
    assert c_hi.expected_ticks_per_state() > c_lo.expected_ticks_per_state()
    assert c_hi.request_state(us_to_ticks(10.0)).accepted
