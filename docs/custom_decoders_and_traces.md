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

Run your hardware or C++/CUDA decoder offline over `trace_d5/` and record a CSV (or JSONL) with columns:

```csv
shot_id,window_id,logical_flips,latency_ns,converged
0,0,0,412.5,true
0,1,0,398.0,true
```

Replay those exact measured predictions and latencies through `decsim`'s closed-loop QPU, buffer, interconnect, Pauli frame, and `T`-gate stall simulator:

```bash
decsim trace replay --trace trace_d5/ --latencies hw_results.csv --name my_fpga --out replay.jsonl
```

## 2. Live External Executable (`SubprocessDecoder`)

Wrap any compiled C++, Rust, CUDA, or Verilator binary that reads one JSON request per line from `stdin` and writes one JSON response per line to `stdout`:

```python
from decsim import DecodeHierarchy, System, Tier
from decsim.interfaces import EvidenceTag
from decsim.interop import SubprocessDecoder

with SubprocessDecoder(
    ["./my_cpp_decoder", "--dem", "model.dem"], evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP
) as dec:
    sys = System(hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=dec)]))
    report = sys.run(workload, shots=1000, seed=0)
```

Request format: `{"shot_idx": 0, "window_id": 0, "stream_id": "P0", "num_rounds": 6, "syndrome": [0, 1, ...]}`  
Response format: `{"logical_flips": [0], "latency_ns": 420.0, "converged": true}` (`latency_ns` is optional; host wall-clock ns is measured automatically if omitted).

## 3. Existing `sinter.Decoder` (`SinterDecoderAdapter`)

```python
import sinter
from decsim import DecodeHierarchy, System, Tier
from decsim.interop import SinterDecoderAdapter

adapter = SinterDecoderAdapter(sinter.BUILT_IN_DECODERS["pymatching"])
sys = System(hierarchy=DecodeHierarchy(tiers=[Tier(name="L1", decoder=adapter)]))
```

## 4. Native Python `Protocol` Plug-Ins

Every major subsystem is defined by a `@runtime_checkable` `Protocol` in `decsim.interfaces` (`Decoder`, `TimingModel`, `PreDecoder`, `SyndromeBufferProtocol`, `AQMPolicy`, `WindowManagerProtocol`, `ConfidenceSignal`, `EscalationPolicy`, `Scheduler`, `LinkModel`, `Observer`) — no base-class inheritance required:

```python
from decsim.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles
from decsim.engine import FRIDGE_CLOCK_250MHZ


class MyCycleModel:
    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        return StageCycles(compute=12 + 4 * job.defect_weight, clock=FRIDGE_CLOCK_250MHZ)
```
