# External Paper Replications

Standalone replication scripts validating `decsim` against **8 published QEC systems papers** using only `decsim`'s public plug-in APIs (zero core shortcuts).

| Script | Paper(s) | What It Replicates & Modeling Boundary |
|---|---|---|
| [`rep1_riscq.py`](rep1_riscq.py) | RISC-Q (`arXiv:2603.16203`) | **Fig. 9 (`d=3..21`)**: Independent `decsim` prediction using Helios [19]'s `100 MHz` VCU129 clock, unweighted UF, `rounds=d`, phenomenological `p=0.001` (`0.2%–5.0%` error across all 10 distances, plus `+355 ns` router jump at `d>=17`), plus an `SD6` sensitivity sweep. **Fig. 8 (`d=3`)**: Hardware-calibrated stage replay (`451.7` vs `451 ns` stage sum). |
| [`rep2_aries.py`](rep2_aries.py) | ARIES (`arXiv:2610.17058`) | **Part A (First-principles L1)**: Derives Level-1 physical-op bandwidth & `4 K` power from `(n_logical, d)` across `d=15..27` inside `decsim`, bracketing all 3 benchmarks' published L1 powers. **Part B (Trace replay)**: Replays published Fig. 6 L1–L5 rates through `ThermalSummary` (`0.07%–1.52%` vs Fig. 8) enforcing both `1.5 W` thermal and `60 Gbps` cryo link caps (L3–L5 rates come from ARIES's closed-source Q#→Rust driver). |
| [`rep3_riverlane.py`](rep3_riverlane.py) | Riverlane / Rigetti (`arXiv:2410.05202`) | Real 8-qubit no-reset `stability-8` Stim circuit (`4 Z*Z` stabilizers, `X`-basis final readout, unweighted FPGA UF vs weighted MWPM, `156.25 MHz`), multi-round `pack() -> None`, timelike LER suppression (`0.1075 -> 0.0035` across `5..25` rounds), and positive Fig. 3(d) latency–LER correlation in microseconds (`0.0%` low-Q vs `30.0%` high-Q at `5r`). Comm/control (`3.1 us` at `9r`) is paper-calibrated; Ankaa-2 hardware heating/leakage trace is unpublished. |
| [`rep4_promatch.py`](rep4_promatch.py) | Promatch (`arXiv:2404.03136`) | Exact Z-stabilizer component (`rounds=d`, `720` Z-detectors at `d=11` matching Table 8), 4-step Promatch pre-decoder (`250 MHz`), HW-dependent time-adaptive Astrea stopping (`0` timeouts), `68.59 ns` pre-decode at `d=11` (published `68.2 ns`), and `Promatch \|\| AG` parallel `min_weight` race beating Smith & Astrea-G across `p=0.002..0.004`. |
| [`rep5_adapt_mishima.py`](rep5_adapt_mishima.py) | Mishima (`arXiv:2605.14637`) & ADaPT (`arXiv:2605.01149`) | **Part A (Mishima)**: Algorithm 1 STCG (`MishimaSTCG`) at `d=7, r_com=7, b_0=2 -> b_1=7, R=35` — `47.7%–68.8%` buffer cut while recovering LER (`0.0040 -> 0.0030/0.0025`) and beating conventional `ComplementaryGap`. **Part B (ADaPT)**: Real `BPLSDDecoder(minimum_sum, lsd_order=0)` + `ClusterQNorm` + empirical CPU decode time on `d=5` planar stand-in — `29.49%` retry rate (in `[20%, 30%]`), `0.769x` total per-shot decode time, and `ler_per_round` recovery (`0.00593 -> 0.00334`, vs `0.00289` full). |
| [`rep6_elastic_gpts.py`](rep6_elastic_gpts.py) | Elastic (`arXiv:2406.17995`) & GP\|T\>-S (`arXiv:2610.19299`) | **Part A (Elastic)**: `ParallelWindow` on bursty 12-patch workload (`max_per_stream_in_queue = 4` under log-normal tails), comparing MLS vs RR vs MFD (`41.7%–58.3%` savings vs peak; compiled LSC traces live externally on Zenodo `18555903`). **Part B (GP\|T\>-S)**: Alg. 1 perimeter Pareto allocator + unbiased Eq. (1)–(2) dynamic gap pricing across all 8 Table 2 small benchmarks: `27.2%–47.9%` at `eps=1e-3` (published `35%–65%` cycles, `32%–56%` vol) and `85.8%–97.4%` cycle / `66.7%–94.8%` volume at `eps=1e-5` (published `81%–95%` / `43%–93%`), `100%` budgets respected. |

## Running

After installing `decsim` (`pip install -e .`), run any script directly from the repository root:

```bash
python examples/paper_replications/rep1_riscq.py
```

Generated JSON outputs (`out_*.json`) are ignored by `.gitignore` and not committed to version control.
