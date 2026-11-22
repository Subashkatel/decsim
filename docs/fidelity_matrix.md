# Fidelity & Evidence Matrix

Systems simulators lose credibility when analytical approximations are presented alongside physical measurements without clear boundaries. Every `ShotReport` emitted by `decsim` carries an automated **Evidence Audit** (`report.extra["evidence_audit"]`, `decsim.audit_evidence(report)`) that identifies the weakest `EvidenceTag` in the end-to-end chain and warns when mixed-fidelity models are combined.

## Modeling Fidelity Tiers

| Subsystem | Fidelity Level | What Is Actually Modeled | Limitations / Assumptions |
|---|---|---|---|
| **QEC Noise & Syndromes** (`decsim.dem`, `decsim.workloads`) | **Exact (Stim)** | Circuit-level Stim sampling (`SI1000`, `SD6`, custom circuits), full DEM parsing with `^` hyperedge groups, window slicing, pinned past-face seam propagation, zero-rebuild erasure overlays. | Does not simulate analog IQ waveforms or continuous-time Lindblad master equations. |
| **Decoders** (`decsim.decoders`, `decsim.interop`) | **Exact Algorithmic** | Compiled C Union-Find & cluster-gap kernels (`union_find.c`, `cluster_gap.c`, ASan/UBSan tested), PyMatching MWPM / Unweighted / Two-Pass Correlated MWPM, Lazy, BP-OSD, BeliefMatching, Relay-BP, Tesseract, Ensemble, plus `SinterDecoderAdapter` / `SubprocessDecoder` / `HardwareTraceDecoder`. | `NeuralProxyDecoder` is a latency/logical-bit proxy; plug real PyTorch/ONNX inference via `infer_fn`. |
| **Discrete-Event Engine, Buffers, AQM, Links, Schedulers, Pauli Frame** | **Exact Event-Driven** | Integer-picosecond continuous-time event queue, exact port contention (`PortedSyndromeBuffer`), SRAM/DRAM spill (`RegionBuffer`), RFC 8033 `PIE`, RFC 8289 `CoDel`, credit flow control, Go-Back-N `ReliableChannel`, packet replication, multi-patch queueing & preemption, commutation-aware Pauli frame & `T`-gate barriers. | Switch-fabric packet modeling is link/hop-level rather than full L2/L3 kernel TCP/RDMA stack simulation (use ns-3/OMNeT++ via `LinkModel` if switch micro-bursts are needed). |
| **Hardware Timing Models** (`HeliosFpgaCycleModel`, `CollisionClusteringModel`) | **Calibrated Empirical / Cycle-Level** | `HeliosFpgaCycleModel` evaluates RTL-derived growth/merge/peel cycle equations from actual C Union-Find cluster evidence; `CollisionClusteringModel` uses a 3-stage defect-weight model fitted to published FPGA dataset measurements (`±10%` typical mean error). | Cycle models capture algorithmic scaling and stage contention, not place-and-route timing closure or clock-tree skew. |
| **Link Presets** (`THQLink`, `NVQLink`, `QubicGtyFiber`) | **Measured Literature Defaults** | Default bandwidth, one-way latency, jitter, and BER match published hardware loop measurements. | Environmental drift, connector loss, and custom board layouts should be overridden explicitly. |
| **Area / Power / Thermal & Magic-State Factories** (`TechLibrary`, `ChmSramSpillModel`, `GapPricedCultivator`) | **First-Order Analytical** | Order-of-magnitude LUT/FF/area/mW budgets, SRAM-fit bandwidth spill equations, and parameterized cultivation/distillation rate curves. | Not a substitute for Vivado/Design Compiler synthesis or SPICE power signoff; replace via `HardwareFootprint` or `TimingModel` with real EDA numbers when available. |

## `EvidenceTag` Hierarchy (Weakest → Strongest)

1. `analytical` — closed-form formula or constant latency
2. `simulated_cycle_model` — cycle-level execution model over real syndrome evidence
3. `synthesis_estimate` — post-synthesis FPGA/ASIC timing or resource table
4. `post_layout_estimate` — post-place-and-route / signoff timing & power
5. `measured_fpga` — hardware FPGA measurements replayed via `HardwareTraceDecoder` or measured presets
6. `measured_silicon` — measured ASIC / cryo-CMOS silicon characterization
7. `measured_classical_loop` — measured classical host/control-to-decoder loop (`WallClockTimingModel`, `SubprocessDecoder`, `SinterDecoderAdapter`, loop link presets)
8. `live_qpu_data` — live QPU closed-loop feed-forward measurement
