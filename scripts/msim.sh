#!/usr/bin/env bash
# Run the testbenches under ModelSim. This is the local Windows loop.
#
# The testbenches are plain Verilog reading vectors from the Python golden
# model, so the same suite runs here and under Icarus in CI
# (scripts/isim.sh). One set of testbenches, two simulators, no duplication.
#
#   bash scripts/msim.sh              # run everything
#   bash scripts/msim.sh mult_brick   # run one
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=scripts/sources.sh
source "$ROOT/scripts/sources.sh"

MS="${MODELSIM_BIN:-/d/intelFPGA/18.1/modelsim_ase/win32aloem}"
if [ ! -x "$MS/vsim.exe" ]; then
  echo "ERROR: ModelSim not found at $MS" >&2
  echo "Set MODELSIM_BIN to the directory containing vsim.exe." >&2
  exit 1
fi

ensure_vectors "$ROOT"

WORK="$ROOT/build/msim_work"
mkdir -p "$(dirname "$WORK")"
rm -rf "$WORK"
"$MS/vlib.exe" "$WORK" >/dev/null 2>&1

TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=("${ORDER[@]}")

OVERALL=0
for name in "${TARGETS[@]}"; do
  srcs="${SOURCES[$name]:-}"
  if [ -z "$srcs" ]; then
    echo "ERROR: unknown target '$name'" >&2
    OVERALL=1
    continue
  fi

  echo "=== $name ==="
  # shellcheck disable=SC2086
  "$MS/vlog.exe" -work "$WORK" -quiet +incdir+. $srcs 2>&1 \
    | grep -E "^\*\* (Error|Warning)" || true

  # -l keeps ModelSim's transcript inside build/ instead of dropping it in
  # the repository root, where it was getting picked up by git.
  out=$("$MS/vsim.exe" -c -quiet -work "$WORK" \
        -l "$ROOT/build/msim_transcript.log" \
        -do "run -all; quit -f" "tb_$name" 2>&1)
  echo "$out" | grep -E "MISMATCH|RANGE|FATAL|RESULT|fired|^# (PASS|FAIL)|Error:" || true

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
