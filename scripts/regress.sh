#!/usr/bin/env bash
# Full regression: lint, golden model, and the RTL simulation suite.
#
# There is deliberately no Makefile. `make` is not present on Windows, and
# cocotb's Python runner covers the same ground on every platform.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Prefer the project virtualenv when it exists, so a bare `bash
# scripts/regress.sh` works without activating anything first.
if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON="$ROOT/.venv/Scripts/python.exe"      # Windows
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"              # Linux / macOS
else
  PYTHON="python"
fi

echo "=== Lint ==="
bash "$ROOT/scripts/lint.sh"

echo
echo "=== Golden model + RTL regression ==="
"$PYTHON" -m pytest -v "$@"
