# Fidelity & Evidence Matrix

Systems simulators lose credibility when analytical approximations are presented alongside physical measurements without clear boundaries. Every `ShotReport` emitted by `decsim` carries an automated **Evidence Audit** (`report.extra["evidence_audit"]`, `decsim.audit_evidence(report)`) that identifies the weakest `EvidenceTag` in the end-to-end chain and warns when mixed-fidelity models are combined.

## Modeling Fidelity Tiers

| Subsystem | Fidelity Level | What Is Actually Modeled | Limitations / Assumptions |
|---|---|---|---|
| **QEC Noise & Syndromes** (`decsim.dem`, `decsim.workloads`) | **Exact (Stim)** | Circuit-level Stim sampling (`SI1000`, `SD6`, color code, lazy Bivariate Bicycle `[[72, 12, 6]]`, custom circuits), full DEM parsing with `^` hyperedge groups, window slicing, pinned past-face seam propagation, catalog-level DEM bursts, zero-rebuild `EdgeWeightOverlay`. | Synthetic detector-level `Zone.erasure_rate > 0` is disabled (raises `NotImplementedError`); pass real heralded erasure edge indices from a Stim circuit via `EdgeWeightOverlay`. Does not simulate analog IQ waveforms or Lindblad master equations. |
| **Decoders** (`decsim.decoders`, `decsim.interop`) | **Exact Algorithmic** | Compiled C Union-Find & cluster-gap kernels (`union_find.c`, `cluster_gap.c`, ASan/UBSan tested), PyMatching MWPM / Unweighted / Two-Pass Correlated MWPM, Lazy, BP-OSD, BeliefMatching, Relay-BP, Tesseract, Ensemble, plus `SinterDecoderAdapter` / `SubprocessDecoder` / `HardwareTraceDecoder` (rejects duplicate rows, reports `unused_row_count`). | `NeuralProxyDecoder` is a latency/logical-bit proxy; plug real PyTorch/ONNX inference via `infer_fn`. |
| **Discrete-Event Engine, Buffers, AQM, Links, Schedulers, Pauli Frame** | **Exact Event-Driven** | Integer-picosecond continuous-time event queue, exact port contention (`PortedSyndromeBuffer`), QPU backpressure on `SyndromeBuffer(on_full="stall")`, SRAM/DRAM spill (`RegionBuffer`), RFC 8033 `PIE`, RFC 8289 `CoDel`, credit flow control, Go-Back-N `ReliableChannel`, packet replication, multi-patch queueing & preemption, commutation-aware Pauli frame, entangled cross-patch `T`-gate barriers & `barrier_violation_policy`. | Switch-fabric packet modeling is link/hop-level rather than full L2/L3 kernel TCP/RDMA stack simulation (use ns-3/OMNeT++ via `LinkModel` if switch micro-bursts are needed). |
| **Hardware Timing Models** (`HeliosFpgaCycleModel`, `CollisionClusteringModel`, `GpuKernelPipeline`) | **Calibrated Empirical / Cycle-Level** | `HeliosFpgaCycleModel` evaluates RTL-derived growth/merge/peel cycle equations from actual C Union-Find cluster evidence; `CollisionClusteringModel` uses a 3-stage defect-weight model fitted to published FPGA dataset measurements (`±10%` typical mean error); `GpuKernelPipeline.estimate_batch` models sublinear batch scaling (required whenever `max_batch_size > 1`). | Cycle models capture algorithmic scaling and stage contention, not place-and-route timing closure or clock-tree skew. |
| **Link Presets** (`THQLink`, `NVQLink`, `QubicGtyFiber`) | **Measured Literature Defaults** | Default bandwidth, one-way latency, jitter, and BER match published hardware loop measurements. | Environmental drift, connector loss, and custom board layouts should be overridden explicitly. |
| **Area / Power / Thermal & Magic-State Factories** (`TechLibrary`, `ChmSramSpillModel`, `GapPricedCultivator`) | **First-Order Analytical** | Static TDP and activity + link wire power (`thermal_model="static"|"activity"`), order-of-magnitude LUT/FF/area/mW budgets, SRAM-fit bandwidth spill equations, and parameterized cultivation/distillation rate curves. | Not a substitute for Vivado/Design Compiler synthesis or SPICE power signoff; replace via `HardwareFootprint` or `TimingModel` with real EDA numbers when available. |

## Verified Core vs. Experimental Boundary

- **Independently Verified Core** (checked against Stim, PyMatching, `qLDPC`, brute-force Meister ClusterGap, Helios RTL, D/D/1 queueing theory, and `decsim` v1 Part J):
  - `Engine`, `FaultCatalog`, `WindowErrorModel`, `SlidingWindow`, absorbing `DoubleWindow`
  - `UnionFindDecoder`, `PyMatchingDecoder`, `CorrelatedPyMatchingDecoder`, `ClusterGap`, `ExtraClusterGap`
  - `HeliosFpgaCycleModel`, `DetectionEventTime`, `FixedLatency`, `GpuKernelPipeline`, `PairCompare`
  - `HardwareTraceDecoder`, `SubprocessDecoder`, `SinterDecoderAdapter`, `PauliFrame`, `SyndromeBuffer`
- **Analytical / Research-Extension Modules** (unit- and A/B-tested internally, not independently cross-validated against external hardware/RTL):
  - `ParallelWindow`, `AdaptiveWindow`, `SpeculativeWindow`, `MagicStateFactory` / `GapPricedCultivator`, `DecoderChip` / `TechLibrary`, `NeutralAtomQpu` / `HeliosQccdQpu` / `SpinQubitQpu`, transversal decoders, `NeuralProxyDecoder`, and `RelayBPDecoder` / `TesseractDecoder` / `bivariate_bicycle_memory`.

## Stall-Idling Noise Calibration vs. Exact Stim (`SI1000`)

`QPU.stall_idling_error_prob` models `n_rounds = stall_us / round_us` idle QEC cycles with per-round logical error `p_L_round = (0.03 / d) * (p / p_th)^((d+1)/2)` (`p_th = 0.0068` for `SI1000`, `0.009` for `SD6`), and `ShotRunner` XORs stall-induced flips mod-2 onto the patch observable so multi-barrier stalls stay physically bounded (`<= 0.50`). Measured against 4,000-shot Stim + PyMatching `SI1000` idle rounds:

| Distance `d` | Physical `p` | Idle Rounds | Stim LER | Formula LER | Ratio (Formula / Stim) |
|---:|---:|---:|---:|---:|---:|
| 3 | `2e-3` | 10 / 25 | `0.0095` / `0.0205` | `0.0086` / `0.0212` | `0.90x` / `1.03x` |
| 3 | `4e-3` | 10 / 25 | `0.0415` / `0.0810` | `0.0335` / `0.0797` | `0.81x` / `0.98x` |
| 3 | `6e-3` | 10 / 25 | `0.0835` / `0.1440` | `0.0726` / `0.1623` | `0.87x` / `1.13x` |
| 5 | `2e-3` | 10 / 25 | `0.0020` / `0.0050` | `0.0015` / `0.0038` | `0.76x` / `0.76x` |
| 5 | `4e-3` | 10 / 25 | `0.0238` / `0.0403` | `0.0121` / `0.0297` | `0.51x` / `0.74x` |
| 5 | `6e-3` | 10 / 25 | `0.0573` / `0.1072` | `0.0397` / `0.0935` | `0.69x` / `0.87x` |
| 7 | `2e-3` | 10 / 25 | `0.0005` / `0.0010` | `0.0003` / `0.0008` | `0.64x` / `0.80x` |
| 7 | `4e-3` | 10 / 25 | `0.0075` / `0.0165` | `0.0051` / `0.0127` | `0.68x` / `0.77x` |
| 7 | `6e-3` | 10 / 25 | `0.0445` / `0.0882` | `0.0254` / `0.0611` | `0.57x` / `0.69x` |

## `EvidenceTag` Hierarchy (Weakest → Strongest)

1. `analytical` — closed-form formula or constant latency
2. `simulated_cycle_model` — cycle-level execution model over real syndrome evidence
3. `synthesis_estimate` — post-synthesis FPGA/ASIC timing or resource table
4. `post_layout_estimate` — post-place-and-route / signoff timing & power
5. `measured_fpga` — hardware FPGA measurements replayed via `HardwareTraceDecoder` or measured presets
6. `measured_silicon` — measured ASIC / cryo-CMOS silicon characterization
7. `measured_classical_loop` — measured classical host/control-to-decoder loop (`MeasuredHostTiming`, `SubprocessDecoder`, `SinterDecoderAdapter`, loop link presets)
8. `live_qpu_data` — live QPU closed-loop feed-forward measurement
