# Quickstart & Declarative Architecture Configs

## 1. Running Locked Benchmark Suites

`decsim` ships versioned (`v1.0`) canonical workloads so experiments share identical circuits, noise parameters, round clocks, and deadlines:

```bash
decsim list-suites
decsim bench --suite sc-si1000 --preset single_tier --preset two_tier \
    --shots 2000 --batch-shots 200 --max-errors 100 --out run.jsonl
```

If a Slurm job is preempted mid-run, re-run the exact same command with `--resume`: completed JSONL batches are preserved and only the remaining shots execute.

## 2. Declarative TOML / JSON Architecture Files

Define custom multi-tier hierarchies without writing Python wiring (`arch.toml`):

```toml
name = "cryo_uf_to_host_mwpm"
deadline_us = 10.0
barrier_mode = "stall"              # "stall" | "speculative"
thermal_model = "activity"          # "static" | "activity"

[qpu]
type = "superconducting"            # optional: overrides --suite QPU cadence
round_us = 1.0

[controller]
adc_latency_ns = 80.0               # ADC + IQ discrimination
xor_latency_ns = 8.0                # detection-event XOR formation
pack_latency_ns = 12.0              # wire packet framing
pulse_latency_ns = 120.0            # feedback pulse generator + RF line

[pauli_frame]
write_ports = 2
clock_mhz = 250.0
write_cycles = 1
rollback_penalty_us = 0.0

[window]
type = "sliding"                    # "sliding" | "parallel" | "adaptive" | "speculative"
commit_rounds = 3
buffer_rounds = 3

[buffer]
type = "syndrome_buffer"            # "syndrome_buffer" | "ported_sram" | "region_buffer"
capacity_units = 64
on_full = "drop"                    # "drop" | "stall"
aqm = { type = "codel" }            # "tail_drop" | "pie" | "codel"

[uplink]
type = "channel"                    # or preset: "cryo_serdes", "qubic_gty", "pcie_link", "nvlink", "thq_link", "nvq_link", "backline_roce"
latency_ns = 150.0
jitter_ns = 10.0
bandwidth_bps = 25e9

[feedback_link]
type = "channel"
latency_ns = 120.0
bandwidth_bps = 25e9

[[tiers]]
name = "L1"
decoder = { type = "union_find", uniform_weights = false }
timing = { type = "helios", clock_mhz = 100.0 }
confidence = { type = "cluster_gap", window_aware = true }
timeout_us = 8.0

[[tiers]]
name = "L2"
decoder = "correlated_pymatching"
num_units = 2
timing = { type = "fixed", latency_us = 4.0 }
scheduler = "mfd"

[[edges]]
src = "L1"
dst = "L2"
contract = "all_or_fallback"
policy = { type = "fixed_threshold", threshold_db = 20.0 }
scope = { type = "double_window", buffer_rounds = 3, absorbing = true }
link = "backline_roce"
```

Run it directly from the CLI (typos or unknown keys raise a clear `ValueError` listing all valid keys):

```bash
decsim bench --suite sc-si1000 --config arch.toml --shots 1000 --out arch.jsonl
```

### Component Reference (`arch.toml` / `.json` / `.yaml`)

Every component accepts either a built-in string/table or a dotted Python plugin path (`"my_file:MyClass"`):

| Section | Built-in `type` values |
|---|---|
| `tiers[].decoder` | `union_find`, `pymatching`, `correlated_pymatching`, `unweighted_pymatching`, `lazy`, `bp_osd`, `belief_matching`, `relay_bp`, `tesseract`, `sinter`, `subprocess`, `hw_trace` |
| `tiers[].timing` | `fixed` (`latency_us`), `helios` (`clock_mhz`), `pair_compare` (`preset="riverlane_2ghz_asic"`), `detection_event` (`epyc_distance` or `intercept_us`/`coefficient_us`/`exponent`), `collision_clustering`, `chm_spill`, `gpu`, `measured_host` |
| `tiers[].confidence` | `cluster_gap`, `extra_cluster_gap`, `complementary_gap`, `cluster_qnorm`, `argument_reweight` |
| `tiers[].scheduler` | `fifo`, `edf`, `rr`, `mfd`, `triage`, `preemptive` |
| `edges[].policy` | `fixed_threshold` (`threshold` or `threshold_db`), `online_threshold`, `aimd_threshold` |
| `edges[].scope` | `redo`, `double_window` (`buffer_rounds`, `absorbing`) |
| `uplink`, `feedback_link`, `edges[].link` | `channel` (`latency_ns`/`latency_us`, `jitter_ns`, `bandwidth_bps`, `bit_error_rate`), `cryo_serdes`, `qubic_gty`, `pcie_link`, `nvlink`, `thq_link`, `nvq_link`, `backline_roce` |
| `buffer`, `tiers[].buffer` | `syndrome_buffer`, `ported_sram`, `region_buffer` (with optional `aqm`: `tail_drop`, `pie`, `codel`) |
| `window` | `sliding`, `parallel`, `adaptive`, `speculative` |
| `qpu` | `superconducting` (`round_us`), `custom_zone` (`round_us`, `burst_prob`), `spin`, `neutral_atom`, `helios_qccd` |

## 3. Matched-Accuracy (Iso-LER) Comparison

Avoid cherry-picking escalation thresholds by calibrating at matched logical accuracy:

```bash
decsim iso-ler --suite sc-si1000 --shots 1000 --thresholds 0.5,1.0,1.5,2.0,3.0,4.0 --out iso.jsonl
decsim compare iso.jsonl --baseline single_tier --latex
```

## 4. Inspection & Figures

- **Cycle-level timeline debugging:** pass `--perfetto trace.json` to `decsim bench` and open `trace.json` in [ui.perfetto.dev](https://ui.perfetto.dev) (shows per-shot lanes, decode spans, `DecoderChip` stage sub-spans, buffer occupancy & queue depth counters, and causal flow arrows).
- **Architecture topology diagrams:**
  ```bash
  decsim topology --config arch.toml --report arch.jsonl --format dot --out topo.dot
  dot -Tpdf topo.dot -o topo.pdf
  ```
- **Publication figures:**
  ```bash
  decsim plot run.jsonl --out figs/ --format pdf --deadline-us 10.0
  ```
  Writes `tail_ccdf.pdf` (log-scale $P(L_{\text{e2e}} > t)$), `latency_breakdown.pdf` (Eq. 1 mean & conditional p99), and `pareto_frontier.pdf` (LER with 95% Wilson CI vs. p99 latency).
