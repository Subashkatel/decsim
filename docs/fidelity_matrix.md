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
  - `HeliosFpgaCycleModel`, `DetectionEventTime`, `FixedLatency`, `PairCompare`
  - `HardwareTraceDecoder`, `SubprocessDecoder`, `SinterDecoderAdapter`, `PauliFrame`, `SyndromeBuffer`
- **Analytical / Research-Extension Modules** (unit- and A/B-tested internally, not independently cross-validated against external hardware/RTL):
  - `GpuKernelPipeline` (tagged `EvidenceTag.ANALYTICAL`; default `4 µs` decode and `0.15`/`0.20` batch slopes are analytical assumptions), `ParallelWindow`, `AdaptiveWindow`, `SpeculativeWindow`, `MagicStateFactory` / `GapPricedCultivator`, `DecoderChip` / `TechLibrary`, `NeutralAtomQpu` / `HeliosQccdQpu` / `SpinQubitQpu`, transversal decoders, `NeuralProxyDecoder`, and `RelayBPDecoder` / `TesseractDecoder` / `bivariate_bicycle_memory`.

## Stall-Idling Noise Calibration vs. Exact Stim (`SD6` & `SI1000`)

`QPU.stall_idling_error_prob` models `n_rounds = stall_us / round_us` idle QEC cycles with per-round logical error `p_L_round = A * (p / p_th)^((d+1)/2)`, where `ShotRunner` XORs stall-induced flips mod-2 onto `obs_stall_mask` so multi-barrier stalls stay physically bounded (`<= 0.50`). Note: stalls do not dynamically splice extra decoded rounds into the Stim circuit (the feedback loop where stalled rounds generate additional decoding work is not modeled).

Fitted against 200k–400k-shot Stim + PyMatching idle rounds across `d ∈ {3, 5, 7}` and `p ∈ [0.001, 0.005]` (`independent_check_2026-11-23_c1e46c8/t20_fit.py`):

| Noise Model | Fitted Per-Round Formula | `d = 3` (Formula / Stim) | `d = 5` (Formula / Stim) | `d = 7` (Formula / Stim) |
|---|---|---:|---:|---:|
| **`SD6`** (default) | `0.018 * (p / 0.0089)^((d+1)/2)` | `0.96–1.06x` | `0.95–1.03x` | `0.95–1.09x` |
| **`SI1000`** | `0.011 * (p / 0.0083)^((d+1)/2)` | `0.92–1.01x` | `0.92–1.40x`* | `0.94–1.03x` |

*\*The `1.40x` SI1000 point is `d=5, p=0.001`, which carries a 14% Monte Carlo statistical error.*

## `EvidenceTag` Hierarchy (Weakest → Strongest)

1. `analytical` — closed-form formula or constant latency
2. `simulated_cycle_model` — cycle-level execution model over real syndrome evidence
3. `synthesis_estimate` — post-synthesis FPGA/ASIC timing or resource table
4. `post_layout_estimate` — post-place-and-route / signoff timing & power
5. `measured_fpga` — hardware FPGA measurements replayed via `HardwareTraceDecoder` or measured presets
6. `measured_silicon` — measured ASIC / cryo-CMOS silicon characterization
7. `measured_classical_loop` — measured classical host/control-to-decoder loop (`MeasuredHostTiming`, `SubprocessDecoder`, `SinterDecoderAdapter`, loop link presets)
8. `live_qpu_data` — live QPU closed-loop feed-forward measurement
