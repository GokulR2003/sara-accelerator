// Blackbox declaration for the SKY130 integrated clock gate.
//
// Yosys elaborates every module in the design, including clock_gate under its
// default parameter USE_ICG=1, so the cell must be resolvable even when the
// smoke-test itself builds the USE_ICG=0 configuration.
//
// In the real M7 OpenLane flow this declaration is replaced by the actual cell
// from the SKY130 standard-cell library, which carries timing and power data.
// Here it exists only so the hierarchy check can complete.

(* blackbox *)
module sky130_fd_sc_hd__dlclkp_1 (
  input  CLK,
  input  GATE,
  output GCLK
);
endmodule
