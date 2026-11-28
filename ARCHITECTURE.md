# `decsim` Architecture

This document is a short map of `decsim` so a new reader or contributor can locate any subsystem in under 30 seconds.

## 1. Bird's-Eye Pipeline

```text
QPU Stabilizer Rounds ──▶ Controller (ADC / XOR / Packer) ──▶ Uplink Channel / Fabric
                                                                      │
QPU T-Gate Feedback ◀── Pauli Frame & Barriers ◀── Execution & Multi-Tier Hierarchy ◀── Syndrome Buffer
```

## 2. Package Layer Map (`src/decsim/`)

`decsim` is organized into **9 strictly acyclic domain layers** (verified automatically by `tests/test_architecture.py`):

| Layer | Package | Responsibility | Key Files |
|---|---|---|---|
| **L0** | `core/` | Integer-picosecond discrete-event kernel, typed plug-in `Protocol` contracts, lifecycle hooks | `engine.py`, `interfaces.py`, `lifecycle.py` |
| **L1** | `hardware/` | Physical & classical QEC hardware models (QPU, magic-state factories, readout controller, Pauli frame, decoder chip microarch) | `qpu.py`, `factories.py`, `controller.py`, `pauli_frame.py`, `microarch.py` |
| **L1** | `transport/` | Finite syndrome buffers, AQM backpressure, cryo/room-temperature links, fabrics, interconnect presets | `buffers.py`, `aqm.py`, `channels.py`, `fabrics.py`, `presets.py` |
| **L1** | `workloads/` | Stim circuits, detector error models (`WindowErrorModel`), multi-patch/transversal workloads, Sinter & subprocess adapters, offline traces | `dem.py`, `circuits.py`, `workloads.py`, `transversal.py`, `adapters.py`, `traces.py` |
| **L2** | `decoders/` | Lazy-loaded decoder backends (C11 Union-Find, PyMatching, BP+OSD/LSD, Relay-BP, Tesseract), confidence signals, hardware timing models | `backends.py`, `lazy.py`, `union_find.py`, `confidence.py`, `timing.py`, `pair_compare.py` |
| **L3** | `hierarchy/` | Windowing schemes, round retention, pool schedulers, escalation policies/AIMD/scopes, `DecoderPool`, `DecodeHierarchy` | `windows.py`, `retention.py`, `schedulers.py`, `escalation.py`, `aimd.py`, `scopes.py`, `pool.py`, `hierarchy.py` |
| **L4** | `execution/` | Per-shot state, event-driven `ShotRunner`, window executors (sliding, non-blocking, parallel, double-window, speculative), top-level `System` | `shot_state.py`, `shot_runner.py`, `system.py`, `executors/*.py` |
| **L5** | `observe/` | Streaming `ShotReport` metrics, Chrome/Perfetto trace export, Graphviz/Mermaid topology, lazy `matplotlib` plots, analytical models | `metrics.py`, `perfetto.py`, `topology.py`, `plots.py`, `analytics.py` |
| **L6** | `benchmarks/` | Standard QEC benchmark suites, declarative TOML/JSON config loader, checkpointed runner, traffic drivers, standalone component micro-benches | `suites.py`, `config.py`, `runner.py`, `drivers.py`, `harnesses.py` |

Top-level files inside `src/decsim/`:
- `__init__.py` — curated Tier-1 user API (`System`, `Tier`, `DecodeHierarchy`, `ShotReport`, etc.) with PEP 562 lazy loading, `globals()` caching, `__dir__()`, and static `TYPE_CHECKING` stubs.
- `cli.py` — command-line interface (`decsim validate`, `decsim bench`, `decsim compare`, `decsim plot`, `decsim trace`).
- `py.typed` — PEP 561 typing marker.

## 3. Native C11 Boundary (`csrc/union_find/`)

All portable C11 decoder kernels (`union_find.c`, `cluster_gap.c`, `graph_workspace.h`, `_uf_cext.c`) live in top-level `csrc/union_find/`. `setup.py` compiles them into `decsim.decoders._uf_cext` (releasing the GIL and operating via zero-copy `Py_buffer`), wrapped by `src/decsim/decoders/union_find.py`. Source `.c`/`.h` files are included in source distributions (`MANIFEST.in`) and never shipped inside binary wheels.

## 4. Extension Contracts

Every major subsystem is replaceable without editing `src/decsim/` by implementing its `Protocol` in `src/decsim/core/interfaces.py` (`Decoder`, `PreDecoder`, `TimingModel`, `ConfidenceSignal`, `EscalationPolicy`, `EscalationScopeProtocol`, `WindowManagerProtocol`, `Scheduler`, `SyndromeBufferProtocol`, `AQMPolicy`, `LinkModel`, `QPUProtocol`, `MagicStateFactoryProtocol`, `ControllerProtocol`, `PauliFrameProtocol`, `Observer`).

## 5. Key Invariants (Enforced in `tests/test_architecture.py`)

1. **Strict DAG**: Zero runtime and zero `TYPE_CHECKING` circular dependencies across all modules and subpackages.
2. **Sub-10 ms Cold Start**: `import decsim` and `from decsim.decoders import UnionFindDecoder` never eagerly import `scipy`, `stim`, `pymatching`, `ldpc`, `sinter`, or `matplotlib`.
3. **Deterministic Integer Picoseconds**: All simulation timestamps use exact `int` picoseconds (`Clock`, `Engine`).
4. **Domain-Mirrored Tests**: `tests/unit/` tests individual subsystems; `tests/integration/` tests end-to-end physics, concurrency, and paper replications.
