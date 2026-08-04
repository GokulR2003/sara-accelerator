#!/usr/bin/env bash
# Lint every RTL file. Zero warnings required.
#
# Implicit bit-width mismatch is the most common defect in beginner Verilog:
# it produces silently wrong hardware that simulates correctly. Verilator
# catches it for free, so this runs on every commit and in CI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATUS=0

# Each entry: "<top-module> <source files...>"
TARGETS=(
  "mult_brick   rtl/primitives/mult_brick.v"
  "sat_add      rtl/primitives/sat_add.v"
  "clock_gate   rtl/primitives/clock_gate.v"
  "mac_precision rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v"
  "pe           rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v"
)

for entry in "${TARGETS[@]}"; do
  read -r top files <<< "$entry"
  # Skip targets whose sources do not exist yet.
  missing=0
  for f in $files; do
    [ -f "$ROOT/$f" ] || missing=1
  done
  if [ "$missing" -eq 1 ]; then
    echo "SKIP  $top (sources not present yet)"
    continue
  fi
  echo "LINT  $top"
  ( cd "$ROOT" && verilator --lint-only -Wall --top-module "$top" $files ) || STATUS=1
done

exit $STATUS
