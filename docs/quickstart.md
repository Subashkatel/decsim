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

[window]
type = "sliding"
commit_rounds = 3
buffer_rounds = 3

[buffer]
type = "syndrome_buffer"
capacity_units = 64
on_full = "drop"
aqm = { type = "codel" }

[[tiers]]
name = "L1"
decoder = { type = "union_find", uniform_weights = false }
timing = { type = "helios", clock_mhz = 100.0 }
confidence = { type = "cluster_gap", window_aware = true }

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
policy = { type = "fixed_threshold", threshold = 2.0 }
scope = { type = "double_window", buffer_rounds = 3 }
link = "backline_roce"
```

Run it directly from the CLI:

```bash
decsim bench --suite sc-si1000 --config arch.toml --shots 1000 --out arch.jsonl
```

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
