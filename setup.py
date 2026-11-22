"""Setuptools build hook that compiles the C Union-Find & Cluster-Gap kernels automatically."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.develop import develop as _develop

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # pragma: no cover - older setuptools
    _editable_wheel = None


def _build_union_find_so(root: Path) -> Path:
    """Compile `union_find.c` + `cluster_gap.c` into `decsim/decoders/union_find/union_find.so`."""
    uf_dir = root / "decsim" / "decoders" / "union_find"
    sources = [uf_dir / "union_find.c", uf_dir / "cluster_gap.c"]
    target = uf_dir / "union_find.so"
    compiler = os.environ.get("CC", "gcc")
    flags = [
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-fPIC",
        "-shared",
        "-O2",
    ]
    fd, staged_name = tempfile.mkstemp(prefix="union_find.so.", dir=str(uf_dir))
    os.close(fd)
    staged = Path(staged_name)
    try:
        subprocess.run(
            [compiler, *flags, *(str(s) for s in sources), "-o", str(staged)],
            check=True,
        )
        os.chmod(staged, 0o755)
        os.replace(staged, target)
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    return target


class _BuildPyWithUF(_build_py):
    def run(self) -> None:
        _build_union_find_so(Path(__file__).resolve().parent)
        super().run()


class _DevelopWithUF(_develop):
    def run(self) -> None:
        _build_union_find_so(Path(__file__).resolve().parent)
        super().run()


_CMDCLASS: dict[str, type] = {
    "build_py": _BuildPyWithUF,
    "develop": _DevelopWithUF,
}

if _editable_wheel is not None:

    class _EditableWheelWithUF(_editable_wheel):  # type: ignore[misc]
        def run(self) -> None:
            _build_union_find_so(Path(__file__).resolve().parent)
            super().run()

    _CMDCLASS["editable_wheel"] = _EditableWheelWithUF


setup(cmdclass=_CMDCLASS)
