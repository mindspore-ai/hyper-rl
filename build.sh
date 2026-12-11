#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if command -v uv >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python || command -v python3)
    uv build --wheel --python "${PYTHON_BIN}" --no-python-downloads --out-dir dist .
else
    python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
fi
