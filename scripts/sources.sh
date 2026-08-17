#!/usr/bin/env bash
# Shared source lists for every simulator front-end.
#
# Sourced by scripts/msim.sh (ModelSim, local Windows loop) and
# scripts/isim.sh (Icarus, CI on Linux). Defining them once means the two
# paths cannot drift apart and start testing different things.

PRIMS="rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v"
MACSRC="$PRIMS rtl/mac/mac_precision.v"
PESRC="$MACSRC rtl/pe/pe.v"

declare -A SOURCES=(
  [mult_brick]="rtl/primitives/mult_brick.v tb/modelsim/tb_mult_brick.v"
  [sat_add]="rtl/primitives/sat_add.v tb/modelsim/tb_sat_add.v"
  [mac_precision]="$MACSRC tb/modelsim/tb_mac_precision.v"
  [mac_stream]="$MACSRC tb/modelsim/tb_mac_stream.v"
  [pe]="$PESRC tb/modelsim/tb_pe.v"
  [pe_equiv]="$PESRC tb/rtl/pe_equiv_harness.v tb/modelsim/tb_pe_equiv.v"
  [skew_buffer]="rtl/array/skew_buffer.v tb/modelsim/tb_skew_buffer.v"
  [array]="rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v tb/modelsim/tb_array.v"
)

ORDER=(mult_brick sat_add mac_precision mac_stream pe pe_equiv skew_buffer array)

# Vectors are generated artifacts, not committed. Regenerate on demand so a
# fresh clone runs the regression with one command. Generation is
# deterministic - fixed seeds - so the same vectors come back every time.
ensure_vectors() {
  local root="$1"
  if [ -f "$root/tb/vectors/vector_counts.vh" ] && \
     [ -f "$root/tb/vectors/gemm_cases.vh" ]; then
    return 0
  fi

  echo "=== generating vectors ==="
  local py
  if   [ -x "$root/.venv/Scripts/python.exe" ]; then py="$root/.venv/Scripts/python.exe"
  elif [ -x "$root/.venv/bin/python" ];        then py="$root/.venv/bin/python"
  else                                              py="python"
  fi
  "$py" "$root/tb/vectors/gen_vectors.py"
  "$py" "$root/tb/vectors/gen_gemm_vectors.py"
  echo
}
