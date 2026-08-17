// Blackbox declaration for the SKY130 integrated clock gate.
//
// Both Verilator and Yosys elaborate module references before evaluating the
// generate condition that selects between the ICG and the bypass, so the cell
// must be resolvable even when the build is USE_ICG=0 and the ICG branch is
// never taken. Verilator versions differ in how strictly they enforce this -
// 5.051 tolerates the missing module, the version in Ubuntu CI does not - so
// providing the stub unconditionally is the version-independent fix.
//
// In the real M7 OpenLane flow this is replaced by the actual cell from the
// SKY130 standard-cell library, which carries timing and power data. Here it
// exists purely so hierarchy resolution can complete.
//
// The lint waivers are expected: a blackbox has no internals, so its inputs
// are unused and its output undriven by construction.

/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off UNDRIVEN */

(* blackbox *)
module sky130_fd_sc_hd__dlclkp_1 (
  input  CLK,
  input  GATE,
  output GCLK
);
endmodule

/* verilator lint_on UNDRIVEN */
/* verilator lint_on UNUSEDSIGNAL */
