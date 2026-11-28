"""AST-based Rule 2 naming and Rule 3 comment linter for decsim (STYLE.md).

Checks Python source files for:
1. Single-letter identifiers (only `p` and `d` are allowed inside functions whose
   docstring cites a paper or equation, plus `_` for intentionally discarded values).
2. Banned cryptic abbreviations in function names, parameters, local variables,
   and internal dataclass fields (allowing `qpu`, `id`, `io`, `xor`, `json`).
3. Hardcoded tier labels (`l1`, `l2`, `l3`) in generic executor / shot-state code.
4. Defect-story or audit-tag comments (`CRIT-1`, `S-BUG-2`, `HIGH-6`, `FIXME`, etc.).

Existing public API names frozen on `main` (e.g., `num_rounds`, `latency_us`,
`to_correlated_dem`) are listed explicitly in `MAIN_PUBLIC_API_EXEMPTIONS` so
branch refactors never break `main`'s public interface while enforcing Rule 2
strictly on every internal variable, private helper, and new symbol.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
import tokenize

# Modules refactored under STYLE.md on `feat/hierarchical-windowing-clean`.
# Modules are added to this list in the same commit that brings them to 0 violations.
DEFAULT_SCOPED_PATHS: tuple[str, ...] = (
    "tools/check_naming.py",
    "decsim/shot_state.py",
    "decsim/executors",
    "decsim/shot_runner.py",
    "decsim/pool.py",
    "decsim/hierarchy.py",
    "decsim/windows/retention.py",
    "decsim/windows/schemes.py",
    "decsim/dem/model.py",
    "decsim/decoders/backends.py",
    "decsim/timing/models.py",
)

# Rule 2 explicit acronym allowlist (field-standard words).
ALLOWED_ACRONYMS: frozenset[str] = frozenset({"qpu", "id", "io", "xor", "json"})

# Cryptic abbreviations banned as whole identifiers or `_`-separated segments.
BANNED_SEGMENTS: frozenset[str] = frozenset(
    {
        "acc",
        "agg",
        "arr",
        "bal",
        "bchk",
        "bd",
        "bnd",
        "buf",
        "cat",
        "cb",
        "cfg",
        "cnt",
        "comm",
        "ctx",
        "cur",
        "det",
        "dets",
        "djob",
        "dl",
        "ds",
        "dw",
        "eng",
        "ep",
        "errs",
        "esc",
        "escs",
        "esrc",
        "ewm",
        "fb",
        "fh",
        "fin",
        "fn",
        "gd",
        "hi",
        "hier",
        "hist",
        "hists",
        "idx",
        "jid",
        "lat",
        "lim",
        "lo",
        "mat",
        "mc",
        "met",
        "mid",
        "ms",
        "nb",
        "obs",
        "ov",
        "pbuf",
        "pct",
        "pcts",
        "pf",
        "pid",
        "pos",
        "prov",
        "qj",
        "qjob",
        "rb",
        "rec",
        "recs",
        "rel",
        "rem",
        "rep",
        "res",
        "rk",
        "rxn",
        "sbuf",
        "seq",
        "sjob",
        "sp",
        "st",
        "svc",
        "syn",
        "thr",
        "tjob",
        "tmp",
        "tos",
        "tr",
        "ts",
        "uid",
        "ukey",
        "val",
        "vals",
        "wid",
        "wl",
        "wm",
    }
)

# Compound abbreviations with single-letter prefixes/suffixes not caught by segment checks.
BANNED_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "a_in",
        "a_out",
        "b_hi",
        "b_lo",
        "b_r",
        "b_round",
        "c_e",
        "c_s",
        "ce_r",
        "cs_r",
        "e_r",
        "f_ready",
        "g_det",
        "h_csc",
        "k_spec",
        "l_obs",
        "m_out",
        "m_wait",
        "n_det",
        "n_dets",
        "n_faults",
        "n_idx",
        "n_keys",
        "n_obs",
        "n_plans",
        "n_res",
        "n_rounds",
        "n_run",
        "n_wins",
        "p_arr",
        "p_c",
        "p_over",
        "p_raw",
        "p_ready",
        "p_val",
        "r_buf",
        "r_dets",
        "r_end",
        "r_idx",
        "r_keys",
        "r_start",
        "r_ts",
        "s_ok",
        "s_r",
        "sys_inst",
        "t_actual",
        "t_arr",
        "t_buf",
        "t_complete",
        "t_ctrl",
        "t_cursor",
        "t_esc",
        "t_fb",
        "t_fin",
        "t_landed",
        "t_link",
        "t_ready",
        "t_rel",
        "t_res",
        "t_sync",
        "u_idx",
        "v_obs",
        "w_e",
        "w_s",
    }
)

# Hardcoded tier labels forbidden in generic executor and shot-state code.
HARDCODED_TIER_SEGMENTS: frozenset[str] = frozenset({"l1", "l2", "l3"})

# Files where hardcoded l1/l2/l3 identifiers are explicitly banned.
TIER_AGNOSTIC_PREFIXES: tuple[str, ...] = (
    "decsim/executors/",
    "decsim/shot_state.py",
    "decsim/shot_runner.py",
    "decsim/pool.py",
    "decsim/hierarchy.py",
)

# Frozen public API symbols already shipped on `main` (42e9af4) — kept strictly
# for backward compatibility with `main` callers & tests (never for local variables).
MAIN_PUBLIC_API_EXEMPTIONS: frozenset[str] = frozenset(
    {
        "apply_overlay",
        "avg_latency_us",
        "barrier_reaction_us",
        "batch_wait_us",
        "circuit_to_dem",
        "decode_us",
        "default_ns",
        "det_beam",
        "feedback_us",
        "from_dem",
        "infer_fn",
        "jitter_ns",
        "key_fn",
        "latency_max_us",
        "latency_mean_us",
        "latency_p50_us",
        "latency_p999_us",
        "latency_p99_us",
        "latency_us",
        "link_us",
        "lsd_method",
        "lsd_order",
        "max_batch_wait_us",
        "ms_scaling_factor",
        "num_blocks",
        "num_data_patches",
        "num_edges",
        "num_observables",
        "num_patches",
        "num_rounds",
        "num_shots",
        "num_units",
        "osd_method",
        "osd_order",
        "p99_breakdown",
        "p99_service_us",
        "queue_us",
        "readout_us",
        "round_idx",
        "shot_idx",
        "src",
        "dst",
        "stall_us",
        "state_bytes_fn",
        "t_barrier_rounds",
        "ticks_to_us",
        "to_correlated_dem",
        "to_correlated_seam_dem",
        "to_pymatching",
        "total_us",
        "us_to_ticks",
        "window_idx",
    }
)

PAPER_REF_RE = re.compile(
    r"(arXiv|Eq\.|Equation|Sec\.|Section|Alg\.|Algorithm|Fig\.|Theorem|et al\.|\d{4}\.\d{4,5})",
    re.IGNORECASE,
)

DEFECT_STORY_RE = re.compile(
    r"\b(CRIT-\d+|HIGH-\d+|MED-\d+|LOW-\d+|S-BUG-\d+|BUG-\d+|A-C\d+|A-H\d+|A-M\d+|"
    r"B-\d+|C-\d+|D-\d+|FIXME|HACK|TODO|BUGFIX|FIX:)\b",
    re.IGNORECASE,
)


def _source_paths(targets: list[pathlib.Path]) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    for target in targets:
        if target.is_file() and target.suffix == ".py":
            paths.append(target)
        elif target.is_dir():
            for child in sorted(target.rglob("*.py")):
                if "__pycache__" not in child.parts:
                    paths.append(child)
    return sorted(set(paths))


def _check_identifier(
    name: str,
    *,
    is_public_api: bool,
    allow_paper_pd: bool,
    enforce_tier_agnostic: bool,
) -> str | None:
    if not name or name == "_" or (name.startswith("__") and name.endswith("__")):
        return None
    if is_public_api and name in MAIN_PUBLIC_API_EXEMPTIONS:
        return None
    if name in ("self", "cls"):
        return None

    stripped = name.lstrip("_")
    if not stripped:
        return None

    lower = stripped.lower()
    if lower in ALLOWED_ACRONYMS:
        return None

    if len(stripped) == 1 and stripped.isalpha():
        if allow_paper_pd and lower in ("p", "d"):
            return None
        return f"single-letter identifier {name!r}"

    if lower in BANNED_EXACT_NAMES:
        return f"abbreviated identifier {name!r}"

    segments = [segment for segment in lower.split("_") if segment]
    for segment in segments:
        if enforce_tier_agnostic and segment in HARDCODED_TIER_SEGMENTS:
            return f"hardcoded tier name {segment!r} in {name!r}"
        if segment in BANNED_SEGMENTS and segment not in ALLOWED_ACRONYMS:
            return f"abbreviated segment {segment!r} in {name!r}"
    return None


class _NamingVisitor(ast.NodeVisitor):
    def __init__(self, relative_path: str) -> None:
        self.relative_path = relative_path
        self.enforce_tier_agnostic = any(
            relative_path.startswith(prefix) for prefix in TIER_AGNOSTIC_PREFIXES
        )
        self.findings: list[tuple[int, str]] = []
        self._paper_scope_depth = 0
        self._public_class_stack: list[bool] = []

    def _record(self, lineno: int, name: str, *, is_public_api: bool) -> None:
        reason = _check_identifier(
            name,
            is_public_api=is_public_api,
            allow_paper_pd=self._paper_scope_depth > 0,
            enforce_tier_agnostic=self.enforce_tier_agnostic,
        )
        if reason is not None:
            self.findings.append((lineno, reason))

    def _has_paper_docstring(self, node: ast.AST) -> bool:
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            return bool(PAPER_REF_RE.search(doc))
        return False

    def visit_Module(self, node: ast.Module) -> None:
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        is_paper = self._has_paper_docstring(node)
        if is_paper:
            self._paper_scope_depth += 1
        self._public_class_stack.append(not node.name.startswith("_"))
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                is_pub = not stmt.target.id.startswith("_")
                self._record(stmt.lineno, stmt.target.id, is_public_api=is_pub)
        self.generic_visit(node)
        self._public_class_stack.pop()
        if is_paper:
            self._paper_scope_depth -= 1

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        in_public_class = bool(self._public_class_stack and self._public_class_stack[-1])
        is_pub_func = (not node.name.startswith("_")) or (
            node.name == "__init__" and in_public_class
        )
        self._record(node.lineno, node.name, is_public_api=is_pub_func)
        is_paper = self._has_paper_docstring(node)
        if is_paper:
            self._paper_scope_depth += 1
        all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)
        for arg in all_args:
            self._record(arg.lineno, arg.arg, is_public_api=is_pub_func)
        for stmt in node.body:
            self.visit(stmt)
        if is_paper:
            self._paper_scope_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        for arg in all_args:
            self._record(arg.lineno, arg.arg, is_public_api=False)
        self.visit(node.body)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._record(node.lineno, node.id, is_public_api=False)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._record(node.lineno, node.name, is_public_api=False)
        self.generic_visit(node)


def check_file(path: pathlib.Path, root: pathlib.Path) -> list[str]:
    """Return formatted Rule 2 / Rule 3 violation lines for `path`."""
    try:
        relative_path = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative_path = path.as_posix()
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=relative_path)
    visitor = _NamingVisitor(relative_path)
    visitor.visit(tree)

    findings = list(visitor.findings)
    with path.open("rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type == tokenize.COMMENT and DEFECT_STORY_RE.search(token.string):
                findings.append((token.start[0], f"defect-story comment {token.string.strip()!r}"))

    seen: set[tuple[int, str]] = set()
    formatted: list[str] = []
    for lineno, message in sorted(findings):
        key = (lineno, message)
        if key not in seen:
            seen.add(key)
            formatted.append(f"{relative_path}:{lineno}: {message}")
    return formatted


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    report_unscoped = False
    if "--report-unscoped" in arguments:
        report_unscoped = True
        arguments.remove("--report-unscoped")

    if arguments:
        target_paths = [
            root / argument if not pathlib.Path(argument).is_absolute() else pathlib.Path(argument)
            for argument in arguments
        ]
    else:
        target_paths = [root / relative_entry for relative_entry in DEFAULT_SCOPED_PATHS]

    scoped_files = _source_paths(target_paths)
    scoped_violations: list[str] = []
    for file_path in scoped_files:
        scoped_violations.extend(check_file(file_path, root))

    for line in scoped_violations:
        print(line)
    print(f"naming check: {len(scoped_files)} scoped files, {len(scoped_violations)} violations")

    if report_unscoped:
        scoped_set = {file_path.resolve() for file_path in scoped_files}
        all_decsim = _source_paths([root / "decsim"])
        unscoped = [file_path for file_path in all_decsim if file_path.resolve() not in scoped_set]
        unscoped_count = sum(len(check_file(file_path, root)) for file_path in unscoped)
        print(
            f"unscoped baseline (untouched/non-core main files): "
            f"{len(unscoped)} files, {unscoped_count} violations"
        )

    return 1 if scoped_violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
