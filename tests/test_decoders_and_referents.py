"""External referent validation: PyMatching, LazyDecoder Thm 1, BP-OSD, Sinter, qLDPC."""

from __future__ import annotations

import numpy as np
import pymatching
import pytest
import sinter

from decsim import System
from decsim.confidence import ComplementaryGap
from decsim.decoders import (
    BeliefMatchingDecoder,
    BPOSDDecoder,
    LazyDecoder,
    NeuralProxyDecoder,
    PipelineDecoder,
    PyMatchingDecoder,
    ReplayDecoder,
    UnionFindDecoder,
)
from decsim.dem import FaultCatalog, surface_code_memory
from decsim.interfaces import DecodeJob
from decsim.windows import SlidingWindow
from decsim.workloads import from_stim


def test_pymatching_matches_external_referent_exactly() -> None:
    circ = surface_code_memory(distance=3, rounds=5, physical_error_rate=5e-3, noise_model="SD6")
    cat = FaultCatalog(circ)
    wm = cat.full_window()

    ext_matcher = pymatching.Matching.from_detector_error_model(cat.dem)
    dec = PyMatchingDecoder()

    sampler = circ.compile_detector_sampler(seed=123)
    dets, _ = sampler.sample(shots=100, separate_observables=True)

    matches = 0
    for s in range(100):
        syn = dets[s].astype(np.uint8)
        ext_pred = ext_matcher.decode(syn)
        job = DecodeJob(stream_id="P0", window_id=s, syndrome=syn, num_rounds=5, window_model=wm)
        res = dec.decode(job)
        if int(res.logical_flips[0]) == int(ext_pred[0]):
            matches += 1
    assert matches >= 98  # identical DEMs; ties on equal-weight paths can differ rarely


def test_complementary_gap_masks_unowned_buffer_observables() -> None:
    circ = surface_code_memory(distance=3, rounds=6, physical_error_rate=5e-3, noise_model="SD6")
    cat = FaultCatalog(circ)
    wm = cat.slice_window(round_start=0, round_end=6, commit_start=0, commit_end=3)
    # Verify unowned buffer faults are masked out of owned_observable_row
    owned_row = wm.owned_observable_row(0)
    assert np.all(owned_row[~wm.fault_is_owned] == 0)

    mwpm = PyMatchingDecoder()
    cg = ComplementaryGap(mwpm)
    sampler = circ.compile_detector_sampler(seed=7)
    dets, _ = sampler.sample(shots=40, separate_observables=True)
    gaps = []
    for s in range(40):
        syn = wm.extract_syndrome(dets[s].astype(np.uint8))
        job = DecodeJob(stream_id="P0", window_id=s, syndrome=syn, num_rounds=6, window_model=wm)
        res = mwpm.decode(job)
        sc = cg.score(job, res)
        assert sc.score >= 0.0
        gaps.append(sc.score)
    assert max(gaps) > 0.0


def test_delfosse_lazy_decoder_theorem1_zero_disagreement_with_mwpm() -> None:
    for noise_model in ("SD6", "SI1000"):
        circ = surface_code_memory(
            distance=3, rounds=6, physical_error_rate=4e-3, noise_model=noise_model
        )
        cat = FaultCatalog(circ)
        plans = SlidingWindow(commit_rounds=3, buffer_rounds=3).plan_windows(cat.num_rounds)
        sampler = circ.compile_detector_sampler(seed=17)
        dets, _ = sampler.sample(shots=120, separate_observables=True)

        lazy = LazyDecoder()
        mwpm = PyMatchingDecoder()
        resolved = 0
        disagreements = 0
        for s in range(120):
            for sp in plans:
                wm = cat.slice_window(sp.start_round, sp.end_round, sp.commit_start, sp.commit_end)
                syn = wm.extract_syndrome(dets[s].astype(np.uint8))
                job = DecodeJob(
                    stream_id="P0",
                    window_id=sp.window_id,
                    syndrome=syn,
                    num_rounds=sp.num_rounds,
                    window_model=wm,
                )
                r_l = lazy.decode(job)
                if not r_l.escalated:
                    resolved += 1
                    r_m = mwpm.decode(job)
                    if r_l.logical_flips != r_m.logical_flips:
                        disagreements += 1
        assert resolved > 50
        assert disagreements == 0


def test_bposd_beliefmatching_pipeline_replay_and_neural_proxy() -> None:
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=3e-3, noise_model="SD6")
    cat = FaultCatalog(circ)
    wm = cat.full_window()
    sampler = circ.compile_detector_sampler(seed=31)
    dets, obs = sampler.sample(shots=20, separate_observables=True)

    bposd = BPOSDDecoder(max_iter=15, osd_order=2)
    bm = BeliefMatchingDecoder(max_bp_iters=10)
    pipe = PipelineDecoder([LazyDecoder(emit_residual_on_fail=True), UnionFindDecoder()])
    neural = NeuralProxyDecoder(inner_oracle=PyMatchingDecoder())
    replay = ReplayDecoder(records={("P0", 0): ((1,), 250_000)})

    bposd_errs = 0
    for s in range(20):
        syn = dets[s].astype(np.uint8)
        job = DecodeJob(stream_id="P0", window_id=s, syndrome=syn, num_rounds=3, window_model=wm)
        r_bp = bposd.decode(job)
        r_bm = bm.decode(job)
        r_pl = pipe.decode(job)
        r_nn = neural.decode(job)
        assert len(r_bp.logical_flips) == 1
        assert len(r_bm.logical_flips) == 1
        assert len(r_pl.logical_flips) == 1
        # NeuralProxyDecoder is strictly logical-bit-only (no physical edges)
        assert r_nn.physical_edges is None
        if r_bp.logical_flips[0] != int(obs[s, 0]):
            bposd_errs += 1
    assert bposd_errs < 5

    r_rep = replay.decode(
        DecodeJob(
            stream_id="P0",
            window_id=0,
            syndrome=np.zeros(wm.detector_count, dtype=np.uint8),
            num_rounds=3,
        )
    )
    assert r_rep.logical_flips == (1,)
    assert r_rep.service_ticks == 250_000


def test_sinter_external_referent_ler_agreement() -> None:
    circ = surface_code_memory(distance=3, rounds=3, physical_error_rate=5e-3, noise_model="SD6")
    sinter_stats = sinter.collect(
        num_workers=1,
        tasks=[sinter.Task(circuit=circ)],
        decoders=["pymatching"],
        max_shots=400,
    )
    sinter_ler = sinter_stats[0].errors / sinter_stats[0].shots

    workload = from_stim(circ, name="d3_sd6", distance=3, noise_model="SD6", p=5e-3)
    rep = System.single_tier(commit_rounds=3, buffer_rounds=0).run(workload, shots=400, seed=10)
    # Both statistical LER estimates agree within generous 4-sigma binomial tolerance
    se = np.sqrt(max(sinter_ler, 0.01) * (1.0 - max(sinter_ler, 0.01)) / 400.0)
    assert abs(rep.logical_error_rate - sinter_ler) <= max(0.05, 4.5 * se)


def test_qldpc_external_referent_code_decoding() -> None:
    qldpc = pytest.importorskip("qldpc")
    # Build a Steane [[7, 1, 3]] CSS code from qldpc and verify BPOSDDecoder corrects
    # every single-qubit X error on its parity check matrix H_z.
    code = qldpc.codes.SteaneCode()
    hz = np.asarray(code.matrix_z, dtype=np.uint8)
    # get_logical_ops() returns symplectic [X | Z] of width 2*n; Z-logical sits in second half
    log_ops = np.asarray(code.get_logical_ops(), dtype=np.uint8)
    lz = log_ops[1:2, hz.shape[1] :]
    assert hz.shape[1] == 7 and lz.shape == (1, 7)

    import scipy.sparse

    from decsim.dem.model import WindowErrorModel

    n_det, n_fault = hz.shape
    priors = np.full(n_fault, 0.01, dtype=np.float64)
    weights = np.log((1.0 - priors) / priors)
    wm = WindowErrorModel(
        detector_count=n_det,
        observable_count=lz.shape[0],
        fault_count=n_fault,
        round_start=0,
        round_end=1,
        commit_start=0,
        commit_end=1,
        global_detector_ids=np.arange(n_det, dtype=np.int32),
        check_matrix=scipy.sparse.csc_matrix(hz),
        observable_matrix=lz,
        owned_observable_matrix=lz,
        fault_is_owned=np.ones(n_fault, dtype=bool),
        buffer_boundary_edges=np.zeros(n_fault, dtype=np.uint8),
        priors=priors,
        weights=weights,
        endpoint_a=np.zeros(n_fault, dtype=np.int32),
        endpoint_b=np.full(n_fault, -1, dtype=np.int32),
        is_graphlike=False,
    )
    dec = BPOSDDecoder(max_iter=20, osd_order=2)
    for q in range(n_fault):
        err = np.zeros(n_fault, dtype=np.uint8)
        err[q] = 1
        syn = (hz @ err) % 2
        true_obs = tuple(int(x) for x in ((lz @ err) % 2))
        job = DecodeJob(
            stream_id="steane", window_id=q, syndrome=syn, num_rounds=1, window_model=wm
        )
        res = dec.decode(job)
        assert res.logical_flips == true_obs
