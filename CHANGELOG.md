# Changelog

All notable changes to `decsim` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - 2026-11-23

### Architecture & Packaging
- Split monolithic core execution files into focused modules:
  - `decsim/pool.py` (`DecoderPool`, `Tier`, slotted `TierExecutionRecord` & `AsyncJobMeta`) extracted from `decsim/hierarchy.py`.
  - `decsim/shot_runner.py` (`ShotRunner`, Strategy executors `SlidingExecutor`, `AdaptiveSlidingExecutor`, `ParallelExecutor`, `AbsorbingDoubleWindowExecutor`, `SpeculativeExecutor`, and slotted per-shot runtime state) extracted from `decsim/system.py`.
- Replaced `build_py` `gcc` shelling with a pure-C11 CPython C-API extension (`decsim/decoders/union_find/_uf_cext.c`) built via standard `setuptools.Extension`, emitting proper platform-tagged wheels (`Root-Is-Purelib: false`), supporting PEP 517 isolated builds, and preserving `DECSIM_UNION_FIND_LIBRARY` `ctypes` fallback for ASan/UBSan sanitizer runs.
- Added PEP 561 `decsim/py.typed`, `[tool.mypy]` / `[tool.pyright]` configuration in `pyproject.toml`, `.github/workflows/ci.yml`, and `.pre-commit-config.yaml`.

### Performance & Parallelism
- Accelerated C Union-Find & ClusterGap bindings via zero-copy `Py_buffer` + `METH_FASTCALL` + GIL release (`Py_BEGIN_ALLOW_THREADS`) + exact `O(V+E)` graphlike C residual verification.
- Added `slots=True` to hot frozen data records and internal runtime state, eliminated hot-loop `dataclasses.replace(...)` allocations in `Controller` and `DecoderPool`, and added zero-copy read-only fast path in `_apply_pkt_detectors`.
- Made `FaultCatalog`, `Workload`, `_ModelLruCache`, `System`, and CLI benchmark factories cleanly picklable (compact `FaultCatalog.__reduce__` with blake2b LRU cache).
- Added guarded opt-in `backend="process"` (and `mp_start_method`) to `collect()`, `collect_streaming()`, and `decsim bench --workers --backend` with pre-flight checks rejecting `observers`, `SubprocessDecoder`, unpicklable closures, and multi-threaded `fork()`.

### Bug Fixes (from Combinatorial Fuzzing & Audit)
- Fixed `ValueError: cannot schedule in the past` crash on `CoDel`/`PIE` dequeue drops (`DecoderPool._dropped_record` now uses `drop_ticks=engine.now`).
- Fixed absorbing `DoubleWindow` escalation invariant (`escalations_out <= jobs_executed`) by routing all edge triggers through `DecodeHierarchy.evaluate_edge_trigger` and skipping escalation on dropped L1 jobs.
- Fixed `MultiHopLink([CreditChannel(...)])` deadlock by forwarding `release_credit()` along the hop chain.
- Fixed repeat-run state leaks across `PacketReplication`, `MultiHopLink`, `Mesh2DFabric`, `DeconetTreeGridFabric`, `PIE`, `TailDrop`, `CoDel`, `SyndromeBuffer`, `GpuKernelPipeline`, `Distillation15To1`, `MultiLevelDistillation`, `GapPricedCultivator`, `QPU`, `RoundRobin`, `FixedThreshold`, `DeadlinePolicy`, `PinballPredecoder`, `PromatchPredecoder`, `LazyPredecoder`, `DecoderChip`, `HardwareTraceDecoder`, and `RoundPacker`.
