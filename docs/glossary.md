# `decsim` Glossary

`decsim` uses plain full-word English identifiers, whereas QEC papers often use compact mathematical symbols and acronyms. This glossary maps canonical `decsim` terms to the QEC literature in both directions.

## Core Simulation & Timing Terms

| `decsim` term | Meaning & unit | Literature / referent |
|---|---|---|
| `round_index` | Zero-based stabilizer measurement cycle on a patch. | Stabilizer round $r$ |
| `tick` | Integer discrete-event simulation clock unit ($1\,\mu\text{s} = 10^6$ ticks, `TICKS_PER_US` in `src/decsim/core/engine.py`). | SimPy / gem5 integer event tick |
| `syndrome` | Binary detection-event vector (`np.uint8`) read by a decoder window. | Detection events $d_t = m_t \oplus m_{t-1}$ |
| `patch_id` / `stream_id` | Identifier of one logical patch's continuous syndrome stream. | Logical qubit patch / decode stream |
| `window_id` | Zero-based index of a planned decoding window (`WindowSpec`) on a patch. | Window index $k$ |
| `WindowErrorModel` | Sliced sparse check matrix, priors, owned observables, and seam detector IDs for one window (`src/decsim/workloads/dem.py`). | Sliced DEM / decoding graph |
| `FaultCatalog` / `TimingCatalog` | Full-circuit Stim fault catalog vs. lightweight zero-fault timing-only catalog (`src/decsim/workloads/dem.py`). | Stim `DetectorErrorModel` |
| `reaction_time` | Elapsed time from the final round needed by a non-Clifford barrier to the feed-forward correction landing at the QPU. | Logical reaction time (SWIPER, arXiv:2412.05115) |

## Windowing Regions & Seams

| `decsim` term | Literature symbol & definition | Primary source |
|---|---|---|
| `commit_rounds` | $r_{\text{com}}$ ($n_{\text{com}}$): number of rounds whose inferred faults are committed by a window. | Skoric et al., arXiv:2209.08552 Sec. I B; Toshio et al., arXiv:2510.25222 Sec. III C |
| `buffer_rounds` | $r_{\text{buf}}$ ($n_{\text{buf}}$): lookahead rounds decoded for boundary accuracy but committed by the next window. | Dennis et al., quant-ph/0110143; Skoric et al., arXiv:2209.08552 |
| `left_seam_detector_ids`, `right_seam_detector_ids` | Boundary detectors straddling a commit cut where faults committed by window $k$ flip artificial defects in window $k+1$. | Skoric et al., arXiv:2209.08552 (artificial defects); Bombin et al., arXiv:2303.04846 |
| `SlidingWindow` | Sequential overlapping-recovery sliding window (`src/decsim/execution/executors/sliding.py`). | Skoric et al., arXiv:2209.08552 |
| `ParallelWindow` | Two-layer independent Type-A / seam Type-B sandwich window schedule (`src/decsim/execution/executors/parallel.py`). | Tan et al., arXiv:2209.09219 |
| `SpeculativeWindow` | Launches window $k+1$ speculatively and rolls back on verified seam mismatch (`src/decsim/execution/executors/speculative.py`). | Speculative sliding window |
| `NonBlockingSlidingWindow` | Advances entry-tier decoding past escalated windows using provisional seams, then reconciles out-of-order escalations via causal seam-mismatch ripple (`src/decsim/execution/executors/nonblocking.py`). | Non-blocking hierarchical sliding window |
| `DoubleWindow` (`absorbing=True`) | Escalation scope that absorbs the next weak window into a larger strong window of width $r_{\text{com}} + 2 r_{\text{buf}}$ (`src/decsim/execution/executors/double_window.py`). | Toshio et al., arXiv:2510.25222 Sec. III C & Fig. 12 |

## Hierarchical Decoding, Confidence & Retention

| `decsim` term | Meaning | Primary source |
|---|---|---|
| Entry tier / weak tier | First fast tier in `DecodeHierarchy` that decodes every incoming window and emits a soft confidence signal. | Toshio et al., arXiv:2510.25222 Sec. III A |
| Escalation tier / strong tier | Downstream higher-accuracy tier invoked when a `TierEdge` policy triggers escalation. | Toshio et al., arXiv:2510.25222 Sec. III A |
| `ComplementaryGap` | Difference in minimum matching weight between the two logical classes of a window (`src/decsim/decoders/confidence.py`). | Gidney et al., arXiv:2312.04522; Toshio et al., arXiv:2510.25222 Sec. II B |
| `ClusterGap` | Single-pass cluster-growth confidence gap (`src/decsim/decoders/confidence.py`). | Meister et al., arXiv:2405.07433 Alg. 2; Kishi et al., arXiv:2602.03336 |
| `BPOSDDecoder` / `BPLSDDecoder` | Belief Propagation with Ordered / Localized Statistics Decoding (`src/decsim/decoders/backends.py`). | Panteleev & Kalachev, arXiv:1904.02703; Hillmann et al., arXiv:2406.18655 |
| `RoundRetention` | Per-tier pin reference counting over `primary_buffer` and optional `shadow_buffer` (`src/decsim/hierarchy/retention.py`). | Hierarchical syndrome retention (`pin_until_landed` vs `shadow_stream`) |
| `PauliFrame` & `KeepTable` | Tracks provisional and final logical frame updates, XOR repair deltas, and non-Clifford T-gate barriers (`src/decsim/hardware/pauli_frame.py`, `src/decsim/hierarchy/escalation.py`). | Real-time Pauli-frame tracking |
