# `decsim`

Discrete-event simulator and benchmarking suite for real-time and hierarchical quantum error correction (QEC) decoding systems.

`decsim` models the closed-loop classical QEC data path — QPU stabilizer rounds, readout/controller digitization, syndrome buffers and active queue management, cryo/room-temperature interconnects, single- or multi-tier (`L1 / L2 / L3 ...`) decoder pools, sliding/parallel/adaptive windowing, commutation-aware Pauli frames, and non-Clifford feed-forward `T`-gate stalls — on an exact integer-picosecond discrete-event engine.

## Installation

```bash
pip install -e .                # core simulator + Stim + PyMatching + SciPy + builds C Union-Find kernel
pip install -e ".[viz]"         # + matplotlib publication figure exporter
pip install -e ".[ldpc]"        # + BP-OSD & BeliefMatching decoders
decsim validate                 # ~1s live self-check (Stim, Sinter, UF, ClusterGap, D/D/1, EvidenceTag)
```

`pip install` compiles the native CPython C-API extension `decsim.decoders.union_find._uf_cext` automatically via `setup.py` (`setuptools.Extension`), emitting a platform-tagged wheel with zero external build dependencies. For ASan/UBSan sanitizer verification of the C kernels via the `ctypes` fallback, run `bash tools/build_union_find.sh --sanitize` and set `DECSIM_UNION_FIND_LIBRARY`.

## 30-Second CLI Quickstart

```bash
# List locked canonical benchmark suites
decsim list-suites

# Run a resumable JSONL benchmark comparing 1-tier vs 2-tier architectures
decsim bench --suite sc-si1000 --preset single_tier --preset two_tier \
    --shots 1000 --out results.jsonl --perfetto trace.json --dot topology.dot

# Resume an interrupted run, or compare with matched-accuracy Wilson CI checks
decsim compare results.jsonl --baseline single_tier
decsim compare results.jsonl --latex

# Automatically find the lowest-latency escalation threshold at matched LER
decsim iso-ler --suite sc-si1000 --shots 1000 --out iso.jsonl

# Export publication-ready tail-latency CCDF, Eq. 1 breakdown & Pareto figures
decsim plot results.jsonl --out figs/ --format pdf
```

Open `trace.json` directly in [ui.perfetto.dev](https://ui.perfetto.dev) for cycle-level span, counter, and causal-flow inspection, or render `topology.dot` with Graphviz (`dot -Tpdf topology.dot -o topology.pdf`).

## Bring Your Own Hardware or External Decoder

Hardware and software teams do not need to rewrite their decoder in Python:

- **Offline hardware trace replay (`.stim` / `.dem` / `.b8`):**
  ```bash
  decsim trace export --suite sc-si1000 --shots 10000 --out trace_dir/
  # Run your FPGA, ASIC, CUDA, or C++ decoder offline to produce hw_latencies.csv
  decsim trace replay --trace trace_dir/ --latencies hw_latencies.csv --out replay.jsonl
  ```
- **Sinter adapter:** wrap any `sinter.Decoder` with `decsim.interop.SinterDecoderAdapter`.
- **External binary adapter:** wrap any C++, Rust, CUDA, or Verilator executable over stdin/stdout JSON-lines with `decsim.interop.SubprocessDecoder`.
- **Typed Python `Protocol` contracts:** replace any of the 11 subsystems (`Decoder`, `TimingModel`, `PreDecoder`, `SyndromeBufferProtocol`, `AQMPolicy`, `WindowManagerProtocol`, `ConfidenceSignal`, `EscalationPolicy`, `Scheduler`, `LinkModel`, `Observer`) with a standalone ~15-line class.

## Python API Example

```python
import decsim
from decsim.benchmarks import get_suite

suite = get_suite("sc-si1000")
workload = suite.build_workload(distance=5, rounds=15, p=3e-3)

r1 = decsim.System.single_tier(qpu=suite.build_qpu()).run(workload, shots=500, seed=0)
r2 = decsim.System.two_tier(qpu=suite.build_qpu()).run(workload, shots=500, seed=0)

print(decsim.format_summary_table([("1-tier MWPM", r1), ("2-tier UF->MWPM", r2)]))
print(decsim.compare_to_baseline(r2, r1, candidate_name="2-tier", baseline_name="1-tier").summary)
```

## Architecture & Documentation

- **[Quickstart & Declarative Configs](docs/quickstart.md)** — CLI workflows, TOML/JSON architecture files, Slurm checkpointing/resume, Perfetto & Graphviz visualization.
- **[Custom Decoders & Hardware Trace Replay](docs/custom_decoders_and_traces.md)** — Integrating `sinter.Decoder`, C++/CUDA binaries, `.b8` trace bundles, and custom Python `Protocol` plugins.
- **[Fidelity & Evidence Matrix](docs/fidelity_matrix.md)** — Explicit separation of exact discrete-event/DEM simulation vs. empirical timing models vs. first-order analytical models, plus automated `EvidenceTag` provenance audits.
- **[Cookbook Examples](examples/)** — 8 self-contained Python scripts covering standalone micro-benches (`BufferBench`, `LinkBench`, `QueueBench`, `DecoderBench`) and multi-tier closed-loop systems.

## Development & Verification

```bash
bash tools/build_union_find.sh --sanitize  # ASan/UBSan C kernel build
bash tools/check.sh                        # ruff format, lint, and acyclic package-DAG check
pytest tests -q                            # full test suite
```
