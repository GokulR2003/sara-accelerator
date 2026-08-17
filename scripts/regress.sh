#!/usr/bin/env bash
# Full regression: lint, golden model, RTL simulation, functional coverage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python"
fi

echo "=== Lint ==="
bash "$ROOT/scripts/lint.sh"

echo
echo "=== Golden model ==="
"$PYTHON" -m pytest golden/ -q

echo
echo "=== RTL simulation ==="
# Prefer ModelSim locally; fall back to Icarus, which is what CI uses.
if [ -x "${MODELSIM_BIN:-/d/intelFPGA/18.1/modelsim_ase/win32aloem}/vsim.exe" ]; then
  bash "$ROOT/scripts/msim.sh"
else
  bash "$ROOT/scripts/isim.sh"
fi

echo
echo "=== Functional coverage ==="
"$PYTHON" tb/vectors/coverage.py | tail -14
