#!/usr/bin/env bash
# Run the testbenches under Icarus Verilog. This is the CI path.
#
# The testbenches are plain Verilog reading vectors from the Python golden
# model, so the same suite runs under ModelSim locally (scripts/msim.sh) and
# Icarus here. One set of testbenches, two simulators, no duplication.
#
#   bash scripts/isim.sh              # run everything
#   bash scripts/isim.sh mult_brick   # run one
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=scripts/sources.sh
source "$ROOT/scripts/sources.sh"

command -v iverilog >/dev/null 2>&1 || { echo "ERROR: iverilog not on PATH" >&2; exit 1; }

ensure_vectors "$ROOT"

BUILD="$ROOT/build/isim"
mkdir -p "$BUILD"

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
  if ! iverilog -g2005 -I. -o "$BUILD/$name.vvp" -s "tb_$name" $srcs; then
    echo "COMPILE FAILED: $name"
    OVERALL=1
    echo
    continue
  fi

  out=$(vvp "$BUILD/$name.vvp" 2>&1)
  echo "$out" | grep -E "MISMATCH|RANGE|FATAL|RESULT|fired|^PASS|^FAIL|ERROR" || true

  if echo "$out" | grep -q "^PASS"; then
    :
  else
    OVERALL=1
  fi
  echo
done

if [ "$OVERALL" -eq 0 ]; then
  echo "icarus: all targets PASS"
else
  echo "icarus: FAILURES PRESENT"
fi
exit $OVERALL
