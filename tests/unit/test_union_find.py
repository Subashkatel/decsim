"""Tests for compiled C Union-Find (plain + ASan/UBSan), Helios cycles, and gap confidence."""

from __future__ import annotations

import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from decsim.core.engine import FRIDGE_CLOCK_250MHZ
from decsim.core.interfaces import DecodeJob
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.confidence import (
    ArgumentReweight,
    ClusterGap,
    ClusterQNorm,
    ComplementaryGap,
    ExtraClusterGap,
    OracleConfidence,
)
from decsim.decoders.timing import (
    ChmSramSpillModel,
    CollisionClusteringModel,
    GpuKernelPipeline,
    HeliosFpgaCycleModel,
    LookupTableTiming,
    MeasuredHostTiming,
)
from decsim.decoders.union_find import extra_cluster_growth_c
from decsim.workloads import FaultCatalog, repetition_code_memory, surface_code_memory


def test_union_find_satisfies_syndrome_and_matches_low_weight() -> None:
    circ = surface_code_memory(distance=3, rounds=5, physical_error_rate=3e-3, noise_model="SD6")
    cat = FaultCatalog(circ)
    wm = cat.full_window()
    sampler = circ.compile_detector_sampler(seed=42)
    dets, obs = sampler.sample(shots=100, separate_observables=True)

    uf = UnionFindDecoder()
    mwpm = PyMatchingDecoder()
    uf_errs = 0
    mwpm_errs = 0
    for s in range(100):
        syn = dets[s].astype(np.uint8)
        job = DecodeJob(
            stream_id="P0", window_id=s, syndrome=syn, num_rounds=cat.num_rounds, window_model=wm
        )
        r_uf = uf.decode(job)
        r_mw = mwpm.decode(job)
        assert r_uf.converged
        assert r_uf.physical_edges is not None
        assert r_uf.cluster_evidence is not None
        reconstructed = (wm.check_matrix @ r_uf.physical_edges) % 2
        np.testing.assert_array_equal(reconstructed, syn)
        if r_uf.logical_flips[0] != int(obs[s, 0]):
            uf_errs += 1
        if r_mw.logical_flips[0] != int(obs[s, 0]):
            mwpm_errs += 1

    assert uf_errs < 20
    assert mwpm_errs < 15


def test_union_find_sanitized_asan_ubsan_clean() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    san_so = repo_root / "decsim" / "decoders" / "union_find" / "union_find_sanitized.so"
    if not san_so.exists():
        pytest.skip("union_find_sanitized.so not built")

    probe_code = """
import numpy as np
from decsim.workloads import surface_code_memory, FaultCatalog
from decsim.decoders.union_find import binding
circ = surface_code_memory(distance=3, rounds=4, physical_error_rate=8e-3, noise_model='SD6')
wm = FaultCatalog(circ).full_window()
sampler = circ.compile_detector_sampler(seed=7)
dets, _ = sampler.sample(shots=30, separate_observables=True)
for syn in [np.zeros(wm.detector_count, dtype=np.uint8),
            np.ones(wm.detector_count, dtype=np.uint8),
            *[dets[i].astype(np.uint8) for i in range(30)]]:
    edges, ev = binding.decode_union_find(wm, syn)
    g1 = binding.cluster_gap_c(ev, closes_buffer_boundary=True)
    g2, _ = binding.extra_cluster_growth_c(ev, 6)
    assert g1 >= 0.0 and g2 >= 0.0
print('SAN_OK')
"""
    asan_candidates = sorted(
        glob.glob("/usr/lib64/libasan.so.*") + glob.glob("/lib64/libasan.so.*")
    )
    env = {
        "PYTHONPATH": str(repo_root),
        "DECSIM_UNION_FIND_LIBRARY": str(san_so),
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
    }
    if asan_candidates:
        env["LD_PRELOAD"] = asan_candidates[0]
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"ASan/UBSan failed:\n{proc.stdout}\n{proc.stderr}"
    assert "SAN_OK" in proc.stdout


def test_helios_cycle_model_matches_exact_rtl_formula() -> None:
    circ = surface_code_memory(distance=3, rounds=5, physical_error_rate=8e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    sampler = circ.compile_detector_sampler(seed=11)
    dets, _ = sampler.sample(shots=20, separate_observables=True)

    uf = UnionFindDecoder()
    helios = HeliosFpgaCycleModel(clock=FRIDGE_CLOCK_250MHZ)
    for s in range(20):
        job = DecodeJob(
            stream_id="P0",
            window_id=s,
            syndrome=dets[s].astype(np.uint8),
            num_rounds=5,
            window_model=wm,
        )
        res = uf.decode(job)
        stages = helios.estimate(job, res)
        assert stages.clock == FRIDGE_CLOCK_250MHZ
        assert stages.total_cycles > 0
        ev = res.cluster_evidence
        assert ev is not None
        assert stages.compute == helios.decode_cycles(ev)


def test_cluster_gap_window_aware_and_extra_cluster_gap_theorems() -> None:
    circ = repetition_code_memory(distance=5, rounds=6, physical_error_rate=2e-2)
    cat = FaultCatalog(circ)
    wm = cat.slice_window(round_start=0, round_end=4, commit_start=0, commit_end=2)
    assert int(wm.buffer_boundary_edges.sum()) > 0

    sampler = circ.compile_detector_sampler(seed=99)
    dets, _ = sampler.sample(shots=60, separate_observables=True)

    uf = UnionFindDecoder()
    cg_std = ClusterGap(window_aware=False)
    cg_win = ClusterGap(window_aware=True)
    ecg_small = ExtraClusterGap(growth_limit_nats=1.0)
    ecg_large = ExtraClusterGap(growth_limit_nats=3.0)
    qnorm = ClusterQNorm(alpha=2.0)

    saw_lit = 0
    for s in range(60):
        syn = wm.extract_syndrome(dets[s].astype(np.uint8))
        if not syn.any():
            continue
        saw_lit += 1
        job = DecodeJob(stream_id="P0", window_id=s, syndrome=syn, num_rounds=4, window_model=wm)
        res = uf.decode(job)
        s_std = cg_std.score(job, res)
        s_win = cg_win.score(job, res)
        s_e1 = ecg_small.score(job, res)
        s_e2 = ecg_large.score(job, res)
        s_q = qnorm.score(job, res)

        assert s_std.score >= 0.0
        assert s_win.score >= 0.0
        assert s_q.score >= 0.0
        # Kishi Theorem 1: larger growth limit searches further (raw gap non-increasing;
        # capped confidence min(gap, limit) non-decreasing).
        assert s_e2.score <= s_e1.score + 1e-9
        assert min(s_e2.score, 3.0) >= min(s_e1.score, 1.0) - 1e-9
        assert s_e2.compute_ticks >= 0
        assert res.cluster_evidence is not None
        gap_c, extra_steps = extra_cluster_growth_c(res.cluster_evidence, 6)
        assert gap_c >= 0.0
        assert sum(st.growth_ticks for st in extra_steps) <= 6

    assert saw_lit >= 10


def test_argument_reweight_oracle_and_timing_models() -> None:
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=5e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    sampler = circ.compile_detector_sampler(seed=5)
    dets, obs = sampler.sample(shots=15, separate_observables=True)

    mwpm = PyMatchingDecoder()
    comp_gap = ComplementaryGap(mwpm)
    arg_rw = ArgumentReweight(mwpm)

    measured = MeasuredHostTiming()
    models = [
        CollisionClusteringModel(),
        ChmSramSpillModel(sram_bytes=512, state_bytes_fn=lambda _j: 2048),
        GpuKernelPipeline(seed=1),
        LookupTableTiming(table_ns={(3, 0): 200.0, (3, 2): 400.0}, default_ns=500.0),
        measured,
    ]

    for s in range(15):
        syn = dets[s].astype(np.uint8)
        job = DecodeJob(stream_id="P0", window_id=s, syndrome=syn, num_rounds=3, window_model=wm)
        res = measured.time_call(lambda j=job: mwpm.decode(j))
        cg = comp_gap.score(job, res)
        ar = arg_rw.score(job, res)
        oc = OracleConfidence(true_flips_by_window={("P0", s): (int(obs[s, 0]),)}).score(job, res)
        assert cg.score >= 0.0
        assert ar.score >= 0.0
        assert oc.score in (0.0, float("inf"))
        for tm in models:
            st = tm.estimate(job, res)
            assert st.total_ticks() >= 0


def test_uf_even_half_ticks_helios_lone_fusion_and_timeout_invalidation() -> None:
    """Regression test for Part C/J/K audit fixes:
    1. length_half_ticks produces even half-ticks (`2 * max(1, round_half_up(w/step))`)
       and corrects 100% of weight-1 errors at d=3.
    2. HeliosFpgaCycleModel charges `max(1, hop_count)` cycles for `fusion_kind=1`.
    3. A timed-out Tier invalidates its result (`converged=False`, `physical_edges=None`).
    """
    from decsim.core.engine import Engine, us_to_ticks
    from decsim.core.interfaces import ClusterGrowthEvidence, GrowthStep
    from decsim.decoders.timing import FixedLatency
    from decsim.hierarchy import DecodeHierarchy, Tier

    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=3e-3, noise_model="SD6")
    wm = FaultCatalog(circ).full_window()
    lengths = wm.length_half_ticks(weight_step=1.0)
    assert np.all(lengths % 2 == 0)

    h_csc = wm.check_matrix.tocsc()
    obs_row = wm.owned_observable_row(0)
    syn = np.zeros(wm.detector_count, dtype=np.uint8)
    uf = UnionFindDecoder(weight_step=1.0)
    for col in range(wm.fault_count):
        rows = h_csc.indices[h_csc.indptr[col] : h_csc.indptr[col + 1]]
        syn[:] = 0
        syn[rows] = 1
        res = uf.decode(
            DecodeJob(stream_id="P0", window_id=col, syndrome=syn, num_rounds=3, window_model=wm)
        )
        assert res.physical_edges is not None
        assert np.array_equal((wm.check_matrix @ res.physical_edges) % 2, syn)
        assert int(res.logical_flips[0]) == int(obs_row[col])

    helios = HeliosFpgaCycleModel(delay_cycles=3, setup_cycles=1)
    empty_u8 = np.zeros(0, dtype=np.uint8)
    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_i64 = np.zeros(0, dtype=np.int64)
    ev = ClusterGrowthEvidence(
        detector_count=1,
        edge_count=1,
        endpoint_a=empty_i32,
        endpoint_b=empty_i32,
        length_half_ticks=empty_i64,
        logical_parity=empty_u8,
        residual_syndrome=empty_u8,
        interval_is_closed=empty_u8,
        interval_lower_tick=empty_i64,
        interval_upper_tick=empty_i64,
        steps=(GrowthStep(edge_count=1, hop_count=0, growth_ticks=1, fusion_kind=1),),
        forest_depth=0,
        weight_step=1.0,
    )
    # 1 + setup(1) + (2+3)*1 + max(1, 0) + (3+2+0) = 13 cycles
    assert helios.decode_cycles(ev) == 13

    hier = DecodeHierarchy(
        tiers=[
            Tier(
                name="L1",
                decoder=PyMatchingDecoder(),
                timing=FixedLatency(latency_us=5.0),
                timeout_ticks=us_to_ticks(1.0),
            )
        ]
    )
    syn_one = np.zeros(wm.detector_count, dtype=np.uint8)
    syn_one[h_csc.indices[h_csc.indptr[0] : h_csc.indptr[1]]] = 1
    eng = Engine()
    outcomes: list = []
    hier.submit_window_async(
        eng,
        DecodeJob(stream_id="P0", window_id=0, syndrome=syn_one, num_rounds=3, window_model=wm),
        arrival_ticks=0,
        on_final=outcomes.append,
    )
    eng.run()
    assert len(outcomes) == 1
    res_to = outcomes[0].final_result
    assert res_to.timed_out is True
    assert res_to.converged is False
    assert res_to.physical_edges is None
    assert res_to.logical_flips == (0,)
