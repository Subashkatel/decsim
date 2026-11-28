#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ruff format --check src tests examples
ruff check src tests examples
if command -v mypy >/dev/null 2>&1; then
    mypy src/decsim
fi
pytest tests/test_architecture.py -q
