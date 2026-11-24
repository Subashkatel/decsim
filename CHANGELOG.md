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

### Phase 2 & Step 1 Audit Hardening
- **Stateless `cluster_gap.c` boundary-collapse optimization**: `4.25x` end-to-end speedup at `d=7` and `4.79x` at `d=11` (`~17x` faster `cluster_gap_c`, bit-exact `0.0` max abs diff vs. Part J & brute-force oracle).
- **C-ABI & numeric hardening**: Validated parity bounds (`<= 1`), open intervals (`0 <= lo <= hi <= length`), `growth_limit_ticks >= 0`, `ctypes` endpoint bounds, strided arrays, overflow-safe `ticks_to_close`, `syn & 1` masking, and NaN/Inf rejection in `WindowErrorModel`.
- **Audit Step 1 closures**:
  - Disabled synthetic detector-level `Zone.erasure_rate > 0` (raises `NotImplementedError`; `NeutralAtomQpu` defaults to `0.0`) while preserving `EdgeWeightOverlay` for real heralded-erasure circuits.
  - Required explicit `TimingModel.estimate_batch(jobs, results)` whenever `max_batch_size > 1`, and implemented sublinear batch scaling in `GpuKernelPipeline.estimate_batch`.
  - Wired QPU round pause, timestamp shifting, and `total_stall_us` accounting on `SyndromeBuffer(on_full="stall")`.
  - Made `HardwareTraceDecoder` raise on duplicate `.csv`/`.jsonl`/dict keys and added `unused_row_count` / `unused_keys` reporting across `HardwareTraceDecoder`, `ReplayDecoder`, and `decsim trace replay`.
  - Added fail-fast `RuntimeError` when `feedback_link` drops/never invokes its delivery callback for a committed window.
  - Fixed multi-barrier stall idling to XOR mod-2 onto `obs_stall_mask` (physically bounded `<= 0.50`) and refitted `stall_idling_error_prob` per noise model against 200k–400k-shot Stim (`SD6`: `0.018 * (p / 0.0089)^((d+1)/2)`, `0.95–1.09x`; `SI1000`: `0.011 * (p / 0.0083)^((d+1)/2)`, `0.92–1.03x`).
  - Re-tagged `GpuKernelPipeline` as `EvidenceTag.ANALYTICAL` and moved it out of the verified core list.
  - Added `ShotReport.keeps_up`, `ShotReport.backlog_slope_us_per_window`, `extra["offered_load"]`, and `[DIVERGING]` flagging in `format_summary_table` so overloaded runs (`rho >= 1`) are explicitly identified.
  - Added `scipy>=1.11`, `stim>=1.13`, and `pymatching>=2.2` to `[project].dependencies` in `pyproject.toml` while preserving lazy top-level imports (`loaded == []`).
- **Physics & Hypergraph Extensions**: Added activity + link cryo-thermal power (`thermal_model="activity"`), catalog-level DEM bursts, `mismatched_workload`, entangled cross-patch barriers (`sync_entangled_barriers=True`), `barrier_violation_policy`, `color_code_workload`, lazy `bivariate_bicycle_memory`, and hardened `PyMatchingDecoder(correlated=True)`, `BeliefMatchingDecoder`, `RelayBPDecoder`, and `TesseractDecoder`.
