# `decsim`

`decsim` is a discrete-event simulator and benchmarking suite for real-time and hierarchical quantum error correction (QEC) decoding systems.

While tools like Stim and Sinter measure decoder *accuracy*, `decsim` models the full closed-loop classical QEC system — showing how readout, interconnects, syndrome buffers, windowing policies, multi-tier decoder pools, and `T`-gate barriers interact to determine **both logical error rate and tail latency**:

```text
QPU Stabilizer Rounds ──▶ Readout / Controller ──▶ Uplink ──▶ Syndrome Buffer & Retention
                                                                        │
QPU T-Gate Feedback ◀── Pauli Frame & Barriers ◀── Windowing & Multi-Tier Decoder Pools (L1 -> L2 -> ...)
```

## What `decsim` Does

- **Exact integer-picosecond discrete-event simulation** of single-patch and multi-patch QEC workloads.
- **Built-in & pluggable decoders**: C Union-Find, PyMatching (plain and Fowler correlated), BP+OSD, BP+LSD, BeliefMatching, Relay-BP, Tesseract, Ensemble, Pipeline, and custom wrappers.
- **Windowing strategies**: Sliding, Non-Blocking Sliding (`causal_ripple` / `strong_ripple`), Parallel (Layer A/B), Adaptive, Speculative, and Absorbing Double Window.
- **System-level hardware modeling**: finite syndrome buffers with retention pinning or `shadow_stream` offload, AQM backpressure, cryo/room-temperature links (`RoCE`, `NVQLink`, custom), schedulers (`FIFO`, `EDF`, preemptive, work-stealing), and decoupled hardware timing models (RTL cycle models, empirical trace distributions, GPU kernel pipelines).
- **Outputs**: logical error rate with Wilson confidence intervals, latency breakdowns, tail CCDFs, LaTeX tables, Graphviz/Mermaid topologies, and Chrome/Perfetto traces (`ui.perfetto.dev`).

## Installation

Requires Python 3.11+. Installing builds the native C Union-Find extension automatically.

```bash
pip install -e .                  # core simulator (Stim, PyMatching, NumPy, SciPy + C Union-Find)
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

Decouple a fast entry tier (`L1`) from an asynchronous strong tier (`L2`) with causal seam repair (`repair_mode="causal_ripple"` matches synchronous `SlidingWindow` bit-for-bit):

```python
import decsim
from decsim.confidence import ClusterGap
from decsim.decoders import CorrelatedPyMatchingDecoder, UnionFindDecoder
from decsim.escalation import FixedThreshold
from decsim.interfaces import TierContract
from decsim.timing import FixedLatency
from decsim.windows import NonBlockingSlidingWindow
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

### 3. Plug In Your Own Hardware Timing Model

Any class with an `estimate(job, result) -> StageCycles` method works as a `TimingModel` — no base class required. You can also sample measured hardware traces with `EmpiricalDistributionTiming`:

```python
from decsim.engine import Clock
from decsim.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles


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

Pass `timing=MyFpgaCycleModel()` into any `decsim.Tier(...)`. To replay measured latency histograms instead of a cycle formula, pass `decsim.timing.EmpiricalDistributionTiming(distributions_us)` (see [models.py](decsim/timing/models.py)).

### 4. Use an External Decoder or Tool (CUDA-Q QEC, Sinter, C++/CUDA, FPGA)

You do not need to rewrite your decoder inside `decsim`. Pick whichever integration matches your stack:

#### A. Wrap a Python / GPU / CUDA-Q QEC decoder (`Decoder` protocol)

Any Python object with a `decode(job: DecodeJob) -> DecodeResult` method plugs straight into `Tier(decoder=...)`. For example, wrapping a GPU decoder from `cudaq_qec` (or PyTorch / JAX / custom Cython):

```python
import numpy as np
from decsim.interfaces import DecodeJob, DecodeResult


class CudaQDecoderWrapper:
    """Thin adapter for an external Python/GPU decoder (e.g. cudaq_qec)."""

    name = "cudaq_qec"

    def __init__(self, decoder_name: str = "single_qubit_bitflip", **kwargs) -> None:
        import cudaq_qec  # imported lazily when you use this wrapper

        self._cudaq_qec = cudaq_qec
        self._decoder_name = decoder_name
        self._kwargs = kwargs
        self._cache: dict[str, object] = {}

    def decode(self, job: DecodeJob) -> DecodeResult:
        model = job.window_model
        assert model is not None
        key = model.content_digest()
        if key not in self._cache:
            check = model.check_matrix.toarray().astype(np.uint8)
            self._cache[key] = self._cudaq_qec.get_decoder(
                self._decoder_name, check, **self._kwargs
            )
        decoder = self._cache[key]
        out = decoder.decode(np.asarray(job.syndrome, dtype=np.uint8).tolist())
        # Map returned physical error bits to owned logical observables
        edges = np.asarray(out.result, dtype=np.uint8)
        flips = tuple(int(bit) for bit in (model.owned_observable_matrix @ edges) % 2)
        return DecodeResult(logical_flips=flips, physical_edges=edges, converged=bool(out.converged))
```

Pair `CudaQDecoderWrapper` with `decsim.timing.MeasuredHostTiming(clock_mode="thread_cputime")` or `decsim.timing.GpuKernelPipeline(...)` inside a `Tier`.

#### B. Wrap any `sinter.Decoder`

```python
import sinter
from decsim.interop import SinterDecoderAdapter

adapter = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
```

#### C. Drive a compiled C++, Rust, CUDA, or Verilator binary (`SubprocessDecoder`)

```python
from decsim import DecodeHierarchy, System, Tier
from decsim.interfaces import EvidenceTag
from decsim.interop import SubprocessDecoder

with SubprocessDecoder(
    ["./my_cuda_or_cpp_decoder", "--dem", "model.dem"],
    evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP,
) as decoder:
    system = System(hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=decoder)]))
    report = system.run(workload, shots=1000, seed=0)
```

#### D. Replay offline FPGA / ASIC / GPU traces (`.stim` / `.dem` / `.b8`)

```bash
# 1. Export standard Stim/Sinter syndrome bundles
decsim trace export --suite sc-si1000 --shots 10000 --out trace_dir/

# 2. Run your FPGA, ASIC, CUDA-Q, or C++ decoder offline to produce hw_latencies.csv

# 3. Replay predictions & latencies through decsim's buffer, link, Pauli frame, and T-gate engine
decsim trace replay --trace trace_dir/ --latencies hw_latencies.csv --out replay.jsonl
```

### 5. Run CLI Benchmarks & Inspect Perfetto Traces

```bash
decsim list-suites
decsim bench --suite sc-si1000 --preset single_tier --preset two_tier \
    --shots 1000 --out results.jsonl --perfetto trace.json --dot topology.dot
decsim compare results.jsonl --baseline single_tier
decsim plot results.jsonl --out figs/ --format pdf
```

Open `trace.json` in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect per-round flows, queue depth, buffer occupancy, and decode spans.

## Ready-to-Run Cookbook Scripts

Explore the self-contained scripts in [`examples/`](examples/):

| Script | What it demonstrates |
|---|---|
| [`examples/system_single_tier.py`](examples/system_single_tier.py) | Minimal 1-tier closed-loop system |
| [`examples/system_two_tier.py`](examples/system_two_tier.py) | 2-tier `L1 -> L2` hierarchical escalation |
| [`examples/system_three_tier_multipatch.py`](examples/system_three_tier_multipatch.py) | 3-tier multi-patch system under shared decoder contention |
| [`examples/system_custom_plugins.py`](examples/system_custom_plugins.py) | Custom `TimingModel`, `EscalationPolicy`, `Scheduler`, and `DecoderChip` |
| [`examples/bench_decoder_chip.py`](examples/bench_decoder_chip.py) | Standalone microarchitecture chip & cycle-model bench |
| [`examples/bench_buffer_aqm.py`](examples/bench_buffer_aqm.py) | Standalone syndrome buffer & AQM backpressure bench |
| [`examples/bench_link_ber.py`](examples/bench_link_ber.py) | Standalone cryo/room-temperature interconnect BER & latency bench |
| [`examples/bench_queue_aimd.py`](examples/bench_queue_aimd.py) | Standalone multi-unit decoder queue & AIMD escalation bench |

## Documentation & Style

- **[Quickstart & Declarative Configs](docs/quickstart.md)** — CLI options, TOML/JSON system configs, checkpointing/resume, visualization.
- **[Custom Decoders & Trace Replay](docs/custom_decoders_and_traces.md)** — Full JSON-lines protocol for `SubprocessDecoder`, CSV schema for `trace replay`, `SinterDecoderAdapter`, and all 11 plug-in `Protocol` contracts.
- **[Fidelity & Evidence Matrix](docs/fidelity_matrix.md)** — Separation of exact simulation vs. empirical timing vs. analytical models, plus `EvidenceTag` audits.
- **[Glossary](docs/glossary.md)** — Canonical `decsim` terminology mapped to QEC literature.
- **[Style Guide](STYLE.md)** — Naming, typing, and comment conventions enforced by `tools/check_naming.py`.

## Development & Verification

```bash
bash tools/check.sh          # ruff format/lint, package-DAG cycle check, naming check, strict mypy
pytest tests -q              # full test suite
```
