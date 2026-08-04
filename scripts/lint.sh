#!/usr/bin/env bash
# Lint every RTL file. Zero warnings required.
#
# Implicit bit-width mismatch is the most common defect in beginner Verilog:
# it produces silently wrong hardware that simulates correctly. Verilator
# catches it for free, so this runs on every commit and in CI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATUS=0

# OSS CAD Suite on Windows ships `verilator` as a Perl wrapper that dies when
# Pod::Usage is missing from the bundled Perl. verilator_bin is the real
# executable and behaves identically for lint. On Linux and in CI the plain
# `verilator` from apt works, so prefer it and fall back only when it is broken.
if verilator --version >/dev/null 2>&1; then
  VERILATOR=verilator
elif verilator_bin --version >/dev/null 2>&1; then
  VERILATOR=verilator_bin
else
  echo "ERROR: no working verilator found on PATH" >&2
  exit 1
fi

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
