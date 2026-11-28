#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v ruff >/dev/null 2>&1; then
    if [ -x "../envs/venv/bin/ruff" ]; then
        export PATH="$(cd ../envs/venv/bin && pwd):$PATH"
    fi
fi
TARGETS=(decsim tools)
[ -d tests ] && TARGETS+=(tests)
[ -d examples ] && TARGETS+=(examples)
ruff format --check "${TARGETS[@]}"
ruff check "${TARGETS[@]}"
python tools/check_uses_graph.py
python tools/check_naming.py
if command -v mypy >/dev/null 2>&1; then
    mypy decsim
fi
