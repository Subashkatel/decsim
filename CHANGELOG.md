# Changelog

All notable changes to `decsim` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0]

### Architecture & Packaging
- Adopted standard `src/decsim/` layout with 9 strictly acyclic domain subpackages (`core`, `hardware`, `transport`, `workloads`, `decoders`, `hierarchy`, `execution`, `observe`, `benchmarks`) and top-level `csrc/union_find/` for C11 sources.
- Built portable C11 CPython extension (`decsim.decoders._uf_cext`) via `setuptools.Extension` with zero-copy `Py_buffer`, `METH_FASTCALL`, GIL release, and `DECSIM_UNION_FIND_LIBRARY` `ctypes` override for ASan/UBSan testing.
- Curated top-level PEP 562 lazy API in `decsim/__init__.py` with `TYPE_CHECKING` stubs, `globals()` caching, `__dir__()`, and PEP 561 `py.typed`.

### Simulation & Subsystem Features
- Exact integer-picosecond discrete-event closed-loop QEC simulation supporting single-patch and multi-patch workloads, dynamic QPU round spacing, magic-state factories, readout controllers, Pauli frames, and entangled cross-patch `T`-gate barriers.
- Windowing executors: `SlidingWindow`, `NonBlockingSlidingWindow` (`causal_ripple` / `strong_ripple`), `ParallelWindow`, `AdaptiveWindow`, `SpeculativeWindow`, and absorbing double-window execution, plus guarded self-retry edges, `EscalationScopeProtocol`, and `min_weight` parallel racing.
- Multi-unit `DecoderPool` with moldable gang scheduling, AQM backpressure (`TailDrop`, `CoDel`, `PIE`), cryo/room-temperature links with per-stage thermal power accounting, and standalone component micro-benches.
- Streaming `O(1)` telemetry, byte-budgeted bit-packed Stim sampling, opt-in multiprocessing (`backend="process"`), Perfetto trace export, DOT/Mermaid topology export, and offline trace replay / Sinter / subprocess decoder adapters.
- Standalone external-paper replication suite in `examples/paper_replications/` covering 8 published QEC systems papers.
