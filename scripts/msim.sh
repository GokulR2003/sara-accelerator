#!/usr/bin/env bash
# Run a ModelSim testbench headless and report pass/fail.
#
# This is the local Windows verification loop. cocotb cannot drive ModelSim
# here - ModelSim ASE is 32-bit and cocotb's Windows DLLs are 64-bit - so the
# testbenches are plain Verilog reading vectors produced by the same golden
# model that CI's cocotb suite uses. Both paths check identical arithmetic.
#
#   bash scripts/msim.sh              # run everything
#   bash scripts/msim.sh mult_brick   # run one
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MS="${MODELSIM_BIN:-/d/intelFPGA/18.1/modelsim_ase/win32aloem}"
if [ ! -x "$MS/vsim.exe" ]; then
  echo "ERROR: ModelSim not found at $MS" >&2
  echo "Set MODELSIM_BIN to the directory containing vsim.exe." >&2
  exit 1
fi

WORK="$ROOT/build/msim_work"
PRIMS="rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v"
MACSRC="$PRIMS rtl/mac/mac_precision.v"
PESRC="$MACSRC rtl/pe/pe.v"

# name | sources
declare -A SOURCES=(
  [mult_brick]="rtl/primitives/mult_brick.v tb/modelsim/tb_mult_brick.v"
  [sat_add]="rtl/primitives/sat_add.v tb/modelsim/tb_sat_add.v"
  [mac_precision]="$MACSRC tb/modelsim/tb_mac_precision.v"
  [mac_stream]="$MACSRC tb/modelsim/tb_mac_stream.v"
  [pe]="$PESRC tb/modelsim/tb_pe.v"
  [pe_equiv]="$PESRC tb/rtl/pe_equiv_harness.v tb/modelsim/tb_pe_equiv.v"
)

ORDER=(mult_brick sat_add mac_precision mac_stream pe pe_equiv)
TARGETS=("${@:-}")
if [ -z "${1:-}" ]; then
  TARGETS=("${ORDER[@]}")
fi

# USE_ICG=0 for every simulation: USE_ICG=1 instantiates a SKY130 cell that
# ModelSim has no library for.
VLOG_OPTS="-quiet -gUSE_ICG=0"

mkdir -p "$(dirname "$WORK")"
rm -rf "$WORK"
"$MS/vlib.exe" "$WORK" >/dev/null 2>&1

OVERALL=0
for name in "${TARGETS[@]}"; do
  srcs="${SOURCES[$name]:-}"
  if [ -z "$srcs" ]; then
    echo "ERROR: unknown target '$name'" >&2
    OVERALL=1
    continue
  fi

  missing=0
  for f in $srcs; do
    [ -f "$ROOT/$f" ] || { echo "SKIP  $name (missing $f)"; missing=1; break; }
  done
  [ "$missing" -eq 1 ] && continue

  echo "=== $name ==="
  # shellcheck disable=SC2086
  if ! "$MS/vlog.exe" -work "$WORK" -quiet $srcs 2>&1 | grep -E "^\*\* (Error|Warning)"; then
    : # no compile diagnostics is the good case
  fi

  out=$("$MS/vsim.exe" -c -quiet -work "$WORK" \
        -do "run -all; quit -f" "tb_$name" 2>&1)
  echo "$out" | grep -E "MISMATCH|RANGE|RESULT|fired|^# (PASS|FAIL)|Error:" || true

  if echo "$out" | grep -q "^# PASS"; then
    :
  else
    OVERALL=1
  fi
  echo
done

if [ "$OVERALL" -eq 0 ]; then
  echo "modelsim: all targets PASS"
else
  echo "modelsim: FAILURES PRESENT"
fi
exit $OVERALL
