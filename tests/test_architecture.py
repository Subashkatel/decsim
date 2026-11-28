"""Architectural invariants, import-DAG acyclicity, PEP 562, and repository hygiene gates."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "src" / "decsim"


def _tarjan_sccs(nodes: set[str], adj: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def test_full_package_dag_is_strictly_acyclic() -> None:
    """Every subpackage and root module (runtime AND TYPE_CHECKING) must have zero cycles."""
    subpkgs = {p.name for p in PKG_ROOT.iterdir() if p.is_dir() and not p.name.startswith("__")}
    nodes: set[str] = set(subpkgs)
    adj: dict[str, set[str]] = defaultdict(set)

    for py in sorted(PKG_ROOT.rglob("*.py")):
        rel = py.relative_to(PKG_ROOT)
        if rel.name == "__init__.py":
            continue
        src_node = rel.parts[0] if len(rel.parts) > 1 else f"root:{rel.stem}"
        nodes.add(src_node)
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            target_mod: str | None = None
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("decsim.")
            ):
                target_mod = node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("decsim."):
                        target_mod = alias.name
            if not target_mod:
                continue
            parts = target_mod.split(".")
            if len(parts) < 2:
                continue
            dst_node = parts[1] if parts[1] in subpkgs else f"root:{parts[1]}"
            if dst_node in nodes or parts[1] in subpkgs:
                if dst_node != src_node:
                    adj[src_node].add(dst_node)

    sccs = _tarjan_sccs(nodes, adj)
    assert sccs == [], f"Package dependency cycle(s) detected: {sccs}"


def test_zero_single_file_subpackages_and_bounded_depth() -> None:
    """Every subpackage under src/decsim/ must justify itself with >= 2 implementation files."""
    subpkgs = sorted(p for p in PKG_ROOT.iterdir() if p.is_dir() and not p.name.startswith("__"))
    assert 6 <= len(subpkgs) <= 10, f"Expected 6-10 domain subpackages, got {len(subpkgs)}"
    single_file: list[str] = []
    for sp in subpkgs:
        impl_files = [p for p in sp.rglob("*.py") if p.name != "__init__.py"]
        if len(impl_files) < 2:
            single_file.append(sp.name)
    assert not single_file, f"Single-file subpackage(s) found: {single_file}"

    for py in PKG_ROOT.rglob("*.py"):
        depth = len(py.relative_to(PKG_ROOT).parts) - 1
        assert depth <= 3, f"Module exceeds max depth 3: {py.relative_to(PKG_ROOT)}"


def test_top_level_pep562_api_hygiene() -> None:
    """Top-level decsim.__init__ must expose curated __all__, __dir__(), and cached lazy attrs."""
    import decsim

    assert len(decsim.__all__) <= 38, f"Top-level __all__ bloated: {len(decsim.__all__)}"
    assert set(decsim.__all__).issubset(set(dir(decsim)))

    # Verify globals() caching on first access
    _ = decsim.Clock
    assert "Clock" in decsim.__dict__

    # Verify every exported name in __all__ resolves cleanly
    for name in decsim.__all__:
        assert getattr(decsim, name) is not None


def test_lazy_imports_avoid_heavy_optional_deps() -> None:
    """Importing decsim, decsim.decoders, decsim.observe, decsim.cli loads no heavy libraries."""
    code = (
        "import sys, decsim, decsim.decoders, decsim.observe, decsim.cli\n"
        "from decsim.decoders import UnionFindDecoder\n"
        "pkgs = ('matplotlib', 'pymatching', 'ldpc', 'scipy', 'stim', 'sinter')\n"
        "heavy = [m for m in pkgs if m in sys.modules]\n"
        "assert not heavy, f'Unexpected eager heavy imports: {heavy}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_repo_has_zero_internal_clutter_or_cluster_paths() -> None:
    """Ensure no sprint-named test files, committed output JSONs, or hardcoded user paths exist."""
    tests_dir = REPO_ROOT / "tests"
    bad_test_pat = re.compile(r"test_(p[0-9]+_|phase[0-9]+_|phd_)")
    bad_tests = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in tests_dir.rglob("*.py")
        if bad_test_pat.search(p.name)
    ]
    assert not bad_tests, f"Internal sprint/audit test filenames found: {bad_tests}"

    bad_jsons = [
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "examples").rglob("out_*.json")
    ]
    assert not bad_jsons, f"Generated JSON output blobs committed in examples/: {bad_jsons}"

    path_leaks: list[str] = []
    for folder in (REPO_ROOT / "src", REPO_ROOT / "docs", REPO_ROOT / "examples"):
        for f in folder.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".md", ".toml", ".sh"):
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if "/scratch/gpfs/" in txt:
                    path_leaks.append(f.relative_to(REPO_ROOT).as_posix())
    assert not path_leaks, f"Hardcoded cluster paths found: {path_leaks}"
