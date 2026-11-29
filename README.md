# `decsim`

`decsim` is a discrete-event simulator and benchmarking suite for real-time and hierarchical quantum error correction (QEC) decoding systems.

While tools like Stim and Sinter measure decoder *accuracy*, `decsim` models the full closed-loop classical QEC system — showing how readout, interconnects, syndrome buffers, windowing policies, multi-tier decoder pools, and `T`-gate barriers interact to determine **both logical error rate and tail latency**:

```text
QPU Stabilizer Rounds ──▶ Readout / Controller ──▶ Uplink ──▶ Syndrome Buffer & Retention
                                                                        │
QPU T-Gate Feedback ◀── Pauli Frame & Barriers ◀── Windowing & Multi-Tier Decoder Pools (L1 -> L2 -> ...)
```

> **New to `decsim`?** Start with the step-by-step interactive walkthrough notebook: **[`examples/getting_started.ipynb`](examples/getting_started.ipynb)** (with live outputs and inline plots).

## Where Is What? (Repository Map)

```text
decsim/
├── src/decsim/          # Installable package (9 acyclic domain layers)
│   ├── core/            # Discrete-event Engine, Clock, plug-in Protocols, lifecycle
│   ├── hardware/        # QPU, magic-state factories, controller, Pauli frame, decoder chip
│   ├── transport/       # Syndrome buffers, AQM backpressure, cryo/room-temp links & fabrics
│   ├── workloads/       # Stim circuits, DEM models, multi-patch workloads, Sinter & trace adapters
│   ├── decoders/        # C11 Union-Find, PyMatching, BP+OSD/LSD, Relay-BP, confidence, timing
│   ├── hierarchy/       # Window schemes, retention, schedulers, escalation, DecoderPool, DecodeHierarchy
│   ├── execution/       # Shot runner, window executors (sliding/parallel/nonblocking), System
│   ├── observe/         # ShotReport metrics, Perfetto traces, DOT/Mermaid topology, plots, analytics
│   ├── benchmarks/      # Benchmark suites, TOML/JSON config loader, runner, component micro-benches
│   └── cli.py           # `decsim` CLI (validate, bench, iso-ler, compare, plot, trace)
├── csrc/union_find/     # Portable C11 decoder kernels (compiled into decsim.decoders._uf_cext)
├── tests/               # Domain-mirrored test suite (unit/, integration/, test_architecture.py)
├── examples/            # Runnable tutorials & external paper replications (examples/paper_replications/)
├── docs/                # Quickstart, custom decoders, fidelity matrix, glossary
└── ARCHITECTURE.md      # Concise guide to layers, invariants, and extension contracts
```

## Installation

Requires Python 3.11+. Installing compiles the native C11 Union-Find extension automatically.

```bash
pip install -e .                  # core simulator (Stim, PyMatching, NumPy, SciPy + C11 Union-Find)
pip install -e ".[ldpc]"          # + BP+OSD, BP+LSD, and BeliefMatching decoders
pip install -e ".[bb-decoders]"   # + Relay-BP and Tesseract decoders
pip install -e ".[viz]"           # + matplotlib figure export
pip install -e ".[dev]"           # + ruff and mypy
decsim validate                   # ~1s self-check verifying installation
```

## Quick Examples

### 1. Compare a 1-Tier vs. 2-Tier System

```python
import decsim
from decsim.benchmarks import get_suite

suite = get_suite("sc-si1000")
workload = suite.build_workload(distance=5, rounds=15, p=3e-3)

single = decsim.System.single_tier(qpu=suite.build_qpu()).run(workload, shots=500, seed=0)
two_tier = decsim.System.two_tier(qpu=suite.build_qpu()).run(workload, shots=500, seed=0)

print(decsim.format_summary_table([("1-tier MWPM", single), ("2-tier UF->MWPM", two_tier)]))
print(decsim.compare_to_baseline(two_tier, single, candidate_name="2-tier", baseline_name="1-tier").summary)
```

### 2. Build a 2-Tier Non-Blocking Sliding Window System

```python
import decsim
from decsim.core.interfaces import TierContract
from decsim.decoders import (
    ClusterGap,
    CorrelatedPyMatchingDecoder,
    FixedLatency,
    UnionFindDecoder,
)
from decsim.hierarchy import FixedThreshold, NonBlockingSlidingWindow
from decsim.workloads import multi_patch_memory

hierarchy = decsim.DecodeHierarchy(
    tiers=[
        decsim.Tier(
            name="L1",
            decoder=UnionFindDecoder(),
            timing=FixedLatency(latency_us=0.5),
            confidence=ClusterGap(window_aware=True),
        ),
        decsim.Tier(
            name="L2",
            decoder=CorrelatedPyMatchingDecoder(),
            timing=FixedLatency(latency_us=8.0),
            num_units=2,
        ),
    ],
    edges=[
        decsim.TierEdge(
            src="L1",
            dst="L2",
            policy=FixedThreshold(threshold=2.0),
            contract=TierContract.ALL_OR_FALLBACK,
        )
    ],
)

system = decsim.System(
    hierarchy=hierarchy,
    window_manager=NonBlockingSlidingWindow(
        commit_rounds=3,
        buffer_rounds=3,
        repair_mode="causal_ripple",
    ),
)
workload = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=3e-3)
report = system.run(workload, shots=200, seed=0)
print(decsim.format_summary_table([("Non-Blocking L1->L2", report)]))
```

### 3. Plug In Your Own Hardware Timing Model or Decoder

Any class implementing a `Protocol` in [`src/decsim/core/interfaces.py`](src/decsim/core/interfaces.py) plugs straight into `System` or `Tier` — no base class required:

```python
from decsim.core.engine import Clock
from decsim.core.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles


class MyFpgaCycleModel:
    """Example custom hardware timing model (400 MHz FPGA)."""

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL
    clock = Clock(mhz=400.0, name="my_fpga_400mhz")

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        del result
        return StageCycles(
            fetch=job.num_rounds,
            compute=20 + 6 * job.defect_weight,
            writeback=4,
            clock=self.clock,
            evidence=self.evidence,
        )
```

For `sinter.Decoder` (`SinterDecoderAdapter`), C++/CUDA/Rust executables (`SubprocessDecoder`), or offline FPGA/ASIC/GPU trace replay (`decsim trace export` / `replay`), see [`docs/custom_decoders_and_traces.md`](docs/custom_decoders_and_traces.md).

### 4. CLI Benchmarks & Perfetto Traces

```bash
decsim list-suites
decsim bench --suite sc-si1000 --preset single_tier --preset two_tier \
    --shots 1000 --out results.jsonl --perfetto trace.json --dot topology.dot
decsim compare results.jsonl --baseline single_tier
decsim plot results.jsonl --out figs/ --format pdf
```

Open `trace.json` in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect per-round flows, queue depth, buffer occupancy, and decode spans.

## Ready-to-Run Examples

| Script | What it demonstrates |
|---|---|
| [`examples/getting_started.ipynb`](examples/getting_started.ipynb) | **Interactive walkthrough notebook** — first simulation, 1-tier vs 2-tier, custom Stim circuit, threshold sweep + plots, custom FPGA timing plug-in |
| [`examples/system_single_tier.py`](examples/system_single_tier.py) | Minimal 1-tier closed-loop system |
| [`examples/system_two_tier.py`](examples/system_two_tier.py) | 2-tier `L1 -> L2` hierarchical escalation |
| [`examples/system_three_tier_multipatch.py`](examples/system_three_tier_multipatch.py) | 3-tier multi-patch system under shared decoder contention |
| [`examples/system_custom_plugins.py`](examples/system_custom_plugins.py) | Custom `TimingModel`, `EscalationPolicy`, `Scheduler`, and `DecoderChip` |
| [`examples/bench_decoder_chip.py`](examples/bench_decoder_chip.py) | Standalone microarchitecture chip & cycle-model bench |
| [`examples/bench_buffer_aqm.py`](examples/bench_buffer_aqm.py) | Standalone syndrome buffer & AQM backpressure bench |
| [`examples/bench_link_ber.py`](examples/bench_link_ber.py) | Standalone cryo/room-temperature interconnect BER & latency bench |
| [`examples/bench_queue_aimd.py`](examples/bench_queue_aimd.py) | Standalone multi-unit decoder queue & AIMD escalation bench |
| [`examples/paper_replications/`](examples/paper_replications/README.md) | 6 standalone replication scripts validating `decsim` against 8 published QEC papers |

## Documentation

- **[Architecture Guide](ARCHITECTURE.md)** — Package layers, DAG invariants, C11 boundary, and extension protocols.
- **[Quickstart & Declarative Configs](docs/quickstart.md)** — CLI options, TOML/JSON system configs, checkpointing/resume, visualization.
- **[Custom Decoders & Trace Replay](docs/custom_decoders_and_traces.md)** — `SubprocessDecoder`, CSV trace replay, `SinterDecoderAdapter`, and Python plug-ins.
- **[Fidelity & Evidence Matrix](docs/fidelity_matrix.md)** — Exact simulation vs. empirical timing vs. analytical models.
- **[Glossary](docs/glossary.md)** — Canonical `decsim` terminology mapped to QEC literature.

## Development & Verification

```bash
bash tools/check.sh          # ruff format/lint, mypy, and architecture/DAG gates
pytest tests -q              # full unit, integration, and replication test suite
```
