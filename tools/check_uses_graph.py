"""Verify that decsim's internal package dependency graph is strictly acyclic."""

import ast
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent / "decsim"


def _package_of(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT)
    return rel.parts[0] if len(rel.parts) > 1 else "(root)"


def _imports_of(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("decsim."):
                    parts = alias.name.split(".")
                    if len(parts) >= 2:
                        deps.add(parts[1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("decsim."):
                parts = node.module.split(".")
                if len(parts) >= 2:
                    deps.add(parts[1])
    return deps


def main() -> int:
    packages = {p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith("__")}
    graph: dict[str, set[str]] = defaultdict(set)
    for py_file in sorted(ROOT.rglob("*.py")):
        src_pkg = _package_of(py_file)
        if src_pkg not in packages:
            continue
        for dep in _imports_of(py_file):
            if dep in packages and dep != src_pkg:
                graph[src_pkg].add(dep)

    visited: set[str] = set()
    visiting: set[str] = set()
    cycles: list[list[str]] = []

    def dfs(node: str, stack: list[str]) -> None:
        visiting.add(node)
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt in visiting:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif nxt not in visited:
                dfs(nxt, stack)
        stack.pop()
        visiting.remove(node)
        visited.add(node)

    for pkg in sorted(packages):
        if pkg not in visited:
            dfs(pkg, [])

    if cycles:
        print(f"ERROR: {len(cycles)} package cycle(s) found:", file=sys.stderr)
        for c in cycles:
            print("  " + " -> ".join(c), file=sys.stderr)
        return 1
    print(f"uses graph: {len(packages)} packages, 0 cycles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
