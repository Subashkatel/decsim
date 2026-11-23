"""Setuptools build configuration for decsim's zero-dependency CPython C extension."""

from __future__ import annotations

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _PortableBuildExt(build_ext):
    """Apply portable C11 optimization flags per compiler family (MSVC vs GCC/Clang)."""

    def build_extensions(self) -> None:
        ctype = self.compiler.compiler_type
        for ext in self.extensions:
            if ctype == "msvc":
                ext.extra_compile_args = ["/O2", "/W3"]
            else:
                ext.extra_compile_args = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Wvla"]
        super().build_extensions()


_UF_EXTENSION = Extension(
    name="decsim.decoders.union_find._uf_cext",
    sources=[
        "decsim/decoders/union_find/_uf_cext.c",
        "decsim/decoders/union_find/union_find.c",
        "decsim/decoders/union_find/cluster_gap.c",
    ],
    include_dirs=["decsim/decoders/union_find"],
)

setup(
    ext_modules=[_UF_EXTENSION],
    cmdclass={"build_ext": _PortableBuildExt},
)
