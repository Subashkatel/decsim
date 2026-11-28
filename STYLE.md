# How `decsim` Is Written

These rules govern every new and refactored line of `decsim` (`v3`). They carry
forward the readability principles from `decsim_v2/STYLE.md` reconciled cleanly
with `decsim` v3's Python 3.11+ typing, `pyproject.toml`, `decsim/interfaces.py`,
and `tools/check.sh`.

## The Target

Three goals, in priority order:

1. **Zero decoding overhead**: A reader opens any file and understands every
   name, unit, and ownership boundary without mentally expanding abbreviations
   or jumping to another file.
2. **Traceable pipeline**: A reader follows one syndrome round end-to-end
   through plain named calls — QPU emits a round, controller digitizes and
   packs it, buffer holds it under retention pins, window executor dispatches a
   decode job, decoder pool schedules and runs it, hierarchy escalates when
   needed, Pauli frame commits and repairs flips, feedback lands at the QPU,
   and retention releases the round.
3. **Pluggable components**: A new decoder, timing model, buffer, link,
   escalation policy, or windowing scheme plugs in by implementing the
   corresponding `Protocol` in `decsim/interfaces.py` without editing unrelated
   components.

## Rule 1. Keep Lines Clear and Readable

Write flat, idiomatic Python that a reader can scan quickly without unpacking
deeply nested expressions or callback pyramids.

- Name intermediate values when they carry real domain meaning or are reused;
  do not create trivial one-line temporaries or wrapper classes solely to
  satisfy a mechanical count.
- Prefer early-return guard clauses over deep `if`/`else` nesting.
- Use standard `super().method(...)` for base-class calls.
- Split long functions (target `< 80` lines) where their responsibilities
  naturally divide, giving each helper a plain action name. Never split into
  meaningless `_part1`/`_part2` helpers.

## Rule 2. Names Are Full Words That Say What the Thing Is

**No cryptic abbreviations.** Every local variable, parameter, helper, and
internal dataclass field must be written as full English words.

- **Allowed short acronyms** (field-standard words that stay):
  `qpu`, `id`, `io`, `xor`, `json`.
- **Single-letter names**: Forbidden except `p` (physical error rate) and `d`
  (code distance) inside functions whose docstring cites the paper or equation
  they implement, plus `_` for an intentionally ignored value.
- **Concrete rewrites**:
  - `st` -> `patch_state`
  - `wm` -> `window_model` (for `WindowErrorModel`) or `window_manager` (for `WindowManagerProtocol`) — never reuse one name for two types (no homonyms)
  - `sp` -> `speculative_state` or `window_spec`
  - `nb` -> `nonblocking_state`
  - `dw`, `abs_st` -> `absorbing_state`
  - `ctx` -> `timing_context`
  - `eng` -> `engine`
  - `wid`, `pid`, `jid`, `ukey` -> `window_id`, `patch_id`, `job_id`, `unit_key`
  - `s_r`, `e_r`, `cs_r`, `ce_r` -> `start_round`, `end_round`, `commit_start`, `commit_end`
  - `rec`, `res`, `bd`, `syn`, `fb`, `dl` -> `execution_record`, `decode_result`, `breakdown`, `syndrome`, `feedback`, `deadline`
  - `qjob`, `qj`, `sjob`, `ds_job`, `ds_rec` -> `queued_job`, `strong_job`, `downstream_job`, `downstream_record`
  - `r_keys`, `g_det`, `u_idx`, `h_csc` -> `round_keys`, `global_detector_id`, `unit_index`, `check_matrix_csc`
- **No synonym drift**: Pick one canonical term per concept (`patch_id` for a
  patch identifier, `window_id` for a window index, `round_index` for a round).
- **No hardcoded tier names in generic state**: Generic executors and shot
  state use role names (`entry_`, `escalation_`, `weak_`, `strong_`,
  `downstream_`), never hardcoded `l1_`/`l2_`/`l3_`.
- **Collections**: Name mappings `<value>_by_<key>` (e.g.,
  `pin_holder_tier_by_window`, `round_ready_ticks_by_round`,
  `escalation_job_id_by_window`).
- **Booleans, durations, counts**:
  - Booleans start with `is_`, `has_`, `can_`, `was_`, `should_`, or read as a
    clear predicate.
  - Durations and timestamps carry their unit (`_ticks`, `_microseconds`, or
    `_us` on existing `main` public APIs).
  - Counts end in `_count` (or explicit plural noun on existing `main` APIs).
- **Action names for methods & callbacks**: Name methods for what they do
  (`release_link_credit`, `reconcile_head_escalation`, `apply_seam_mismatch`),
  not opaque phase labels.
- See `docs/glossary.md` for the bidirectional map between `decsim` names and
  QEC literature notation.

## Rule 3. Comments Say Why, in the Present Tense

A comment explains a physical law, unit, invariant, or source citation in the
present tense.

- Never narrate the syntax directly below the comment.
- Never tell defect stories (`"Fixed bug where..."`, `"Previously..."`) or cite
  internal audit finding IDs (`CRIT-1`, `S-BUG-2`, `HIGH-6`).
- Every module starts with a concise docstring explaining what it models,
  citing primary arXiv IDs verified against Page 1 of the paper.
- Do not write docstrings that merely restate a self-explanatory signature.

## Rule 4. Only the Checks That Are Necessary

- **Input boundaries** (user configs, Stim circuits, CLI args, data files):
  validate once, loudly, raising `ValueError` or `TypeError` with a clear
  sentence.
- **Broken internal contracts** (e.g., causality violation, missing physical
  edges when seam propagation is required): raise `RuntimeError` or `ValueError`
  loudly rather than silently returning corrupt numbers.
- **Internal invariants**: use concise `assert` statements.

## Rule 5. Public API Stability vs. No Dead Code

- **Inside feature branches**: preserve `main`'s existing public API signatures
  and serialized observer/JSON schemas unless a separate public-API migration
  is explicitly planned.
- **For newly added code and internal state**: no compatibility aliases, no
  dead fields, no unused helpers, and no half-implemented modes. Delete dead
  code in the commit that renders it unused.

## Rule 6. One Responsibility per Module & Explicit Exports

- Define explicit `__all__` on every new or refactored package and module.
- Keep public classes and functions above private `_`-prefixed helpers.
- Annotate every public and private function cleanly so `mypy decsim` passes
  with `0` strict errors.

## Rule 7. Components Plug In Through Protocols (`decsim/interfaces.py`)

Components depend on `Protocol` contracts in `decsim/interfaces.py` (`Decoder`,
`TimingModel`, `ConfidenceSignal`, `EscalationPolicy`, `EscalationScope`,
`SyndromeBufferProtocol`, `LinkModel`, `WindowManagerProtocol`, `Observer`)
rather than concrete peer classes.

## Rule 8. Decisions Come From Primary Sources

Every QEC, microarchitecture, or queueing model cites its verified primary
referent (arXiv ID checked against Page 1 of the PDF, or software referent such
as Stim, PyMatching, `ldpc`, gem5, SimPy). Never ship fabricated or unverified
citations or paper-specific project names inside `decsim/`.

## Rule 9. Python 3.11+ & Automated Verification (`tools/check.sh`)

- Use `from __future__ import annotations`, modern `X | None` union syntax, and
  100-column formatting (`pyproject.toml`).
- Every commit must pass `bash tools/check.sh` cleanly:
  1. `ruff format --check`
  2. `ruff check` (`E`, `F`, `I`, `B`, `UP`, `D`, `N`, `ARG`)
  3. `python tools/check_uses_graph.py` (`0` import cycles)
  4. `python tools/check_naming.py` (`0` Rule 2 / Rule 3 violations on scoped modules)
  5. `mypy decsim` (`0` strict errors)
- Never use `# noqa` hacks to silence naming or lint errors.

## Rule 10. Behavior-Preserving Refactors

Never mix behavior changes with readability or naming refactors. Prove
refactors preserve exact behavior with deterministic Golden Master SHA-256
checks over `ShotReport` and observer event streams (0 ticks moved, 0 bits
moved) plus the full `pytest` suite.
