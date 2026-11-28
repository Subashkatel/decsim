# Custom Decoders & Hardware Trace Replay

`decsim` provides four ways to evaluate your own decoder inside a full closed-loop QEC system.

## 1. Offline Hardware Trace Replay (FPGA / ASIC / GPU / Verilator)

Export standard Stim/Sinter `.stim`, `.dem`, and bit-packed `.b8` syndrome files:

```bash
decsim trace export --suite sc-si1000 --distance 5 --rounds 15 --shots 5000 --out trace_d5/
```

This creates:
```text
trace_d5/
  manifest.json
  P0/
    circuit.stim
    model.dem
    dets.b8
    obs.b8
```

Run your hardware or C++/CUDA decoder offline over `trace_d5/` and record a CSV (or JSONL) with columns (`patch_id` is required for multi-patch workloads; include `lit_edges` or `physical_edges` for multi-window sliding seam propagation, or replay with `--window-mode whole` / `--window-mode parallel`):

```csv
patch_id,shot_id,window_id,logical_flips,latency_ns,converged,lit_edges
P0,0,0,0,412.5,true,"[]"
P0,0,1,0,398.0,true,"[4, 19]"
```

Replay those exact measured predictions and latencies through `decsim`'s closed-loop QPU, buffer, interconnect, Pauli frame, and `T`-gate stall simulator:

```bash
decsim trace replay --trace trace_d5/ --latencies hw_results.csv --name my_fpga --out replay.jsonl
# Or for whole-shot traces that omit physical_edges / lit_edges:
decsim trace replay --trace trace_d5/ --latencies hw_results.csv --window-mode whole --out replay.jsonl
```

## 2. Live External Executable (`SubprocessDecoder`)

Wrap any compiled C++, Rust, CUDA, or Verilator binary that reads one JSON request per line from `stdin` and writes one JSON response per line to `stdout`:

```python
from decsim import DecodeHierarchy, System, Tier
from decsim.core.interfaces import EvidenceTag
from decsim.hierarchy import SlidingWindow
from decsim.workloads import SubprocessDecoder

with SubprocessDecoder(
    ["./my_cpp_decoder", "--dem", "model.dem"], evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP
) as dec:
    sys = System(
        hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=dec)]),
        window_manager=SlidingWindow(commit_rounds=3, buffer_rounds=3),
    )
    report = sys.run(workload, shots=1000, seed=0)
```

Request format: `{"request_id": 1, "shot_idx": 0, "window_id": 0, "stream_id": "P0", "num_rounds": 6, "round_start": 0, "round_end": 6, "commit_start": 0, "commit_end": 3, "num_faults": 120, "model_id": "...", "syndrome": [0, 1, ...]}` (with `"dem"` included once per new `model_id`).  
Response format: `{"request_id": 1, "logical_flips": [0], "latency_ns": 420.0, "converged": true, "lit_edges": []}` (`request_id` must match the request; `lit_edges` or `physical_edges` is required for multi-window `SlidingWindow` seam propagation; `latency_ns` and `confidence` are optional).

## 3. Existing `sinter.Decoder` (`SinterDecoderAdapter`)

Because `sinter.Decoder` returns logical observables only (no physical edge selections), use whole-shot decoding (`commit_rounds = total_rounds, buffer_rounds = 0`) or `ParallelWindow`:

```python
import sinter
from decsim import DecodeHierarchy, System, Tier
from decsim.hierarchy import SlidingWindow
from decsim.workloads import SinterDecoderAdapter

adapter = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
sys = System(
    hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=adapter)]),
    window_manager=SlidingWindow(
        commit_rounds=workload.primary_patch.total_rounds, buffer_rounds=0
    ),
)
```

## 4. Native Python `Protocol` Plug-Ins

Every major subsystem is defined by a `@runtime_checkable` `Protocol` in `decsim.core.interfaces` (`Decoder`, `TimingModel`, `PreDecoder`, `SyndromeBufferProtocol`, `AQMPolicy`, `WindowManagerProtocol`, `ConfidenceSignal`, `EscalationPolicy`, `Scheduler`, `LinkModel`, `Observer`) — no base-class inheritance required:

```python
from decsim.core.engine import FRIDGE_CLOCK_250MHZ
from decsim.core.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles


class MyCycleModel:
    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        return StageCycles(compute=12 + 4 * job.defect_weight, clock=FRIDGE_CLOCK_250MHZ)
```
