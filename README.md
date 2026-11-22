# `decsim` v3 — QEC Systems & Microarchitecture Simulator

`decsim` v3 is a clean-break, continuous-time discrete-event simulator for real-time **quantum error correction (QEC) systems, interconnects, buffers, and hierarchical `L1 / L2 / L3 ...` decoding architectures**.

## Core Architecture

- **Generic `L1 / L2 / L3 ...` `DecodeHierarchy` DAG** (`decsim/hierarchy.py`): build 1-tier baselines, 2-tier, 3-tier, or arbitrary acyclic multi-tier hierarchies with parallel racing (`race_group`) and all 5 typed inter-tier contracts (`all_or_fallback`, `residual_syndrome`, `prior_steering`, `timeout_fallback`, `code_concatenation`).
- **Dual-Mode Zero-Divergence Design** (`decsim/benches/`): run 4 fast standalone micro-benches (`BufferBench`, `LinkBench`, `QueueBench`, `DecoderBench`) or capture closed-loop traces with `TraceRecorder` ("Record Once Closed-Loop -> Sweep Fast Open-Loop") using the **exact same** component classes as full closed-loop `System` runs.
- **Composable `DecoderChip` Microarchitecture** (`decsim/microarch/`): assemble hardware decoders from `InputStage` (ping-pong slots + optional embedded `EventFormer`), `PredecoderStage` (`PinballPredecoder` LP/HP DVFS, `PromatchPredecoder`, `LazyPredecoder`), `MemoryModel` (`RegisterFile`, `PortedSRAM`, 22-bank `HashedBankMemory` w/ bank-conflict & RAW hazard stalls), `ComputeCore`, `InterconnectModel` (`MeshInterconnect`, `ConvergecastTree`, `RadixCrossbar`), and `TechLibrary` (FPGA/ASIC LUT/FF/BRAM/mm²/mW & 4K budget checks).
- **11 Typed Plug-In `Protocol` Contracts** (`decsim/interfaces.py`): swap any `Decoder`, `TimingModel`, `PreDecoder`, `SyndromeBufferProtocol`, `AQMPolicy`, `WindowManagerProtocol`, `ConfidenceSignal`, `EscalationPolicy`, `Scheduler`, `LinkModel`, or `Observer` in ~15 lines with zero inheritance boilerplate.
- **Mandatory C1–C5 Reporting & Visualization** (`decsim/observe/`, `decsim/viz/`): every `System.run()` emits C1–C5 metrics (Wilson 95% LER CI, Eq. 1 latency decomposition, conditional p99 attribution, per-tier escalation & thermal budgets, Peak & Effective QLOPS), `compare_to_baseline()`, `pareto_frontier()`, `format_summary_table()`, zero-dependency `to_dot()` / `to_mermaid()` thermal-clustered topology exporters, enhanced `PerfettoTraceObserver` (counters, causal flows, `DecoderChip` stage spans), and lazy-loaded `decsim.viz` (`export_html_dashboard` + 4 paper-ready `matplotlib` helpers).

## Quickstart

```bash
# Build compiled C Union-Find + Cluster-Gap kernels (and optional ASan/UBSan build)
bash tools/build_union_find.sh
bash tools/build_union_find.sh --sanitize

# Run format, lint, and package-DAG checks
bash tools/check.sh

# Run full external-referent & plug-in verification suite
pytest tests -q
```

### 5-Line Hierarchical QEC Simulation

```python
import decsim
from decsim.workloads import multi_patch_memory

workload = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=3e-3, noise_model="si1000")
r1 = decsim.System.single_tier().run(workload, shots=200, seed=0)
r2 = decsim.System.two_tier().run(workload, shots=200, seed=0)
r3 = decsim.System.three_tier().run(workload, shots=200, seed=0)

print(decsim.format_summary_table([("1-tier", r1), ("2-tier", r2), ("3-tier", r3)]))
print(decsim.compare_to_baseline(r2, r1, candidate_name="2-tier", baseline_name="1-tier").summary)
```

## Cookbook Examples (`examples/`)

| Example | What It Demonstrates |
|---|---|
| `examples/bench_buffer_aqm.py` | Standalone `BufferBench`: capacity sweep, OpenRAM port contention, DART-Q SRAM-fit knee, PIE & CoDel AQM |
| `examples/bench_link_ber.py` | Standalone `LinkBench`: Soft-RoCE BER retries, NVQLink replication, CryoSerDes 4K power, DECONET vs 2D Mesh |
| `examples/bench_queue_aimd.py` | Standalone `QueueBench`: FIFO/EDF/SWIPER/Triage/ZygOS/Shinjuku vs Whitt $GI/G/m$ oracle + AIMD fairness |
| `examples/bench_decoder_chip.py` | Standalone `DecoderBench`: composable 4K `DecoderChip` (Pinball DVFS + 22-bank SRAM + Helios UF) |
| `examples/system_single_tier.py` | Full closed-loop 1-tier baseline with C1–C5 Eq. 1 & p99 latency decomposition |
| `examples/system_two_tier.py` | Full 2-tier `L1 -> L2` (DoubleWindow) + `compare_to_baseline()` + `TraceRecorder` closed->open replay |
| `examples/system_three_tier_multipatch.py` | 3-tier `L1 -> L2 -> L3` + LightStim multi-patch workload + Sinter-style `collect()` |
| `examples/system_custom_plugins.py` | Custom ~15-line `TimingModel`, `EscalationPolicy`, `Scheduler`, and composable `DecoderChip` wired into `System` |
