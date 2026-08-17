// Equivalence harness: two PEs, identical stimulus, gating on and off.
//
// Zero gating is a power optimisation. If it ever changes a result it is a
// correctness bug, not a tuning issue. Driving both configurations from the
// same stimulus turns that requirement into a property that can be checked on
// every single cycle rather than at selected sampling points.
//
// Shared by both verification paths: the ModelSim testbench instantiates it
// directly, and cocotb drives it as a toplevel in CI.
//
// Simulation only. Never synthesised.

`default_nettype none

module pe_equiv_harness #(
  parameter ACC_W = 24
)(
  input  wire             clk,
  input  wire             rst_n,
  input  wire             test_en,
  input  wire [1:0]       mode,
  input  wire             valid_in,
  input  wire             acc_clr,
  input  wire             shift_en,
  input  wire [15:0]      a_in,
  input  wire [15:0]      w_in,
  input  wire [ACC_W-1:0] acc_from_above,

  output wire [ACC_W-1:0] acc_gated,
  output wire [ACC_W-1:0] acc_ungated,
  output wire [3:0]       brick_active_gated,
  output wire [3:0]       brick_active_ungated,
  output wire             ovf_gated,
  output wire             ovf_ungated,
  output wire             mismatch
);

  // USE_ICG=0 on both: no simulator here has a SKY130 cell library.
  pe #(.ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(1)) u_gated (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid_in), .acc_clr (acc_clr), .shift_en (shift_en),
    .a_in (a_in), .w_in (w_in), .acc_from_above (acc_from_above),
    .a_out (), .w_out (),
    .acc_to_below (acc_gated),
    .brick_active (brick_active_gated),
    .acc_ovf      (ovf_gated)
  );

  pe #(.ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(0)) u_ungated (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid_in), .acc_clr (acc_clr), .shift_en (shift_en),
    .a_in (a_in), .w_in (w_in), .acc_from_above (acc_from_above),
    .a_out (), .w_out (),
    .acc_to_below (acc_ungated),
    .brick_active (brick_active_ungated),
    .acc_ovf      (ovf_ungated)
  );

  assign mismatch = (acc_gated !== acc_ungated) || (ovf_gated !== ovf_ungated);

endmodule

`default_nettype wire
