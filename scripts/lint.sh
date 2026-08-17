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
  # verilator_bin does not locate its own data files the way the wrapper does.
  if [ -z "${VERILATOR_ROOT:-}" ] && [ -d "/c/oss-cad-suite/share/verilator" ]; then
    export VERILATOR_ROOT="C:/oss-cad-suite/share/verilator"
  fi
else
  echo "ERROR: no working verilator found on PATH" >&2
  exit 1
fi

# Each entry: "<top-module>|<extra verilator flags>|<source files...>"
#
# USE_ICG=0 wherever clock_gate is reachable: USE_ICG=1 instantiates the SKY130
# cell, which is not available to a lint-only run.
#
# The ICG blackbox is supplied to every target that reaches clock_gate.
# Verilator resolves module references before evaluating the generate
# condition, and versions differ in how strictly they enforce it, so the stub
# goes in unconditionally rather than relying on the branch being untaken.
ICG="syn/sky130_fd_sc_hd__dlclkp_1.v"

TARGETS=(
  "mult_brick||rtl/primitives/mult_brick.v"
  "sat_add||rtl/primitives/sat_add.v"
  "clock_gate|-GUSE_ICG=0|$ICG rtl/primitives/clock_gate.v"
  "mac_precision|-GUSE_ICG=0|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v"
  "pe|-GUSE_ICG=0|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v"
  # skew_buffer is instantiated at P=2,4,8 and W=1,16 (control vs. operand
  # lanes) - all six combinations must elaborate clean, not just the default.
  "skew_buffer|-GP=2 -GW=16|rtl/array/skew_buffer.v"
  "skew_buffer|-GP=4 -GW=16|rtl/array/skew_buffer.v"
  "skew_buffer|-GP=8 -GW=16|rtl/array/skew_buffer.v"
  "skew_buffer|-GP=2 -GW=1|rtl/array/skew_buffer.v"
  "skew_buffer|-GP=4 -GW=1|rtl/array/skew_buffer.v"
  "skew_buffer|-GP=8 -GW=1|rtl/array/skew_buffer.v"
  # systolic_array must elaborate at multiple mesh sizes: P=2 exercises the
  # minimal skew network, P=8 the largest generate expansion - a generate bug
  # at an extreme will not show at the default P=4.
  "systolic_array|-GUSE_ICG=0 -GP=2|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v"
  "systolic_array|-GUSE_ICG=0 -GP=4|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v"
  "systolic_array|-GUSE_ICG=0 -GP=8|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v"
)

for entry in "${TARGETS[@]}"; do
  IFS='|' read -r top flags files <<< "$entry"
  # Trim whitespace from the module name.
  top="$(echo "$top" | tr -d ' ')"

  missing=0
  for f in $files; do
    [ -f "$ROOT/$f" ] || missing=1
  done
  if [ "$missing" -eq 1 ]; then
    echo "SKIP  $top (sources not present yet)"
    continue
  fi

  echo "LINT  $top ${flags:+($flags)}"
  # shellcheck disable=SC2086
  ( cd "$ROOT" && $VERILATOR --lint-only -Wall $flags --top-module "$top" $files ) || STATUS=1
done

if [ "$STATUS" -eq 0 ]; then
  echo "lint: clean"
fi
exit $STATUS
