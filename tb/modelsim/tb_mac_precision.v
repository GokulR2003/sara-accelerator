// Verification of the precision-scalable MAC under ModelSim.
//
// Single-product checks across all three precision modes. The accumulator is
// cleared for every vector, so this isolates the operand router, the four
// bricks, the sign handling, and the shift-add tree from accumulation effects.
//
// The W8A8 pass is exhaustive: all 65,536 operand pairs. That covers the
// signed sub-word decomposition completely, which is the hardest and most
// bug-prone part of the datapath.
//
// All expected values come from golden/mac_model.py. This testbench performs
// no arithmetic of its own.

`timescale 1ns/1ps

`include "tb/vectors/vector_counts.vh"

module tb_mac_precision;

  localparam integer N_W8A8 = `N_MAC_W8A8;
  localparam integer N_W4A8 = `N_MAC_W4A8;
  localparam integer N_W4A4 = `N_MAC_W4A4;

  localparam integer ACC_W = 24;

  // {mode[2], a_in[16], w_in[16], expected[24]}
  reg [57:0] v8 [0:N_W8A8-1];
  reg [57:0] v48 [0:N_W4A8-1];
  reg [57:0] v44 [0:N_W4A4-1];

  reg                     clk, rst_n, test_en;
  reg  [1:0]              mode;
  reg  [15:0]             a_in, w_in;
  reg                     valid_in, acc_clr, acc_load;
  reg  [ACC_W-1:0]        acc_load_data;
  wire [ACC_W-1:0]        acc_out;
  wire                    acc_ovf;
  wire [3:0]              brick_active;

  integer errors, checked;

  mac_precision #(.ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(1)) dut (
    .clk           (clk),
    .rst_n         (rst_n),
    .test_en       (test_en),
    .mode          (mode),
    .a_in          (a_in),
    .w_in          (w_in),
    .valid_in      (valid_in),
    .acc_clr       (acc_clr),
    .acc_load      (acc_load),
    .acc_load_data (acc_load_data),
    .acc_out       (acc_out),
    .acc_ovf       (acc_ovf),
    .brick_active  (brick_active)
  );

  // 100 MHz
  initial clk = 1'b0;
  always #5 clk = ~clk;

  // Drive one operand pair with the accumulator cleared, drain the pipeline,
  // then compare. Driving on negedge keeps stimulus away from the sampling
  // edge.
  task check_one;
    input        [1:0]       m;
    input        [15:0]      a;
    input        [15:0]      w;
    input signed [ACC_W-1:0] expected;
    begin
      @(negedge clk);
      mode     = m;
      a_in     = a;
      w_in     = w;
      acc_clr  = 1'b1;
      valid_in = 1'b1;
      @(negedge clk);
      valid_in = 1'b0;
      acc_clr  = 1'b0;
      repeat (3) @(negedge clk);

      checked = checked + 1;
      if ($signed(acc_out) !== expected) begin
        errors = errors + 1;
        if (errors <= 10)
          $display("  MISMATCH mode=%0d a=%h w=%h got=%0d expected=%0d",
                   m, a, w, $signed(acc_out), expected);
      end
    end
  endtask

  integer i;

  initial begin
    $readmemh("tb/vectors/mac_w8a8.hex", v8);
    $readmemh("tb/vectors/mac_w4a8.hex", v48);
    $readmemh("tb/vectors/mac_w4a4.hex", v44);

    errors        = 0;
    checked       = 0;
    rst_n         = 1'b0;
    test_en       = 1'b0;
    mode          = 2'b00;
    a_in          = 16'b0;
    w_in          = 16'b0;
    valid_in      = 1'b0;
    acc_clr       = 1'b0;
    acc_load      = 1'b0;
    acc_load_data = {ACC_W{1'b0}};

    repeat (5) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    $display("  W8A8 exhaustive (%0d vectors)...", N_W8A8);
    for (i = 0; i < N_W8A8; i = i + 1)
      check_one(v8[i][57:56], v8[i][55:40], v8[i][39:24], $signed(v8[i][23:0]));

    $display("  W4A8 (%0d vectors)...", N_W4A8);
    for (i = 0; i < N_W4A8; i = i + 1)
      check_one(v48[i][57:56], v48[i][55:40], v48[i][39:24], $signed(v48[i][23:0]));

    $display("  W4A4 (%0d vectors)...", N_W4A4);
    for (i = 0; i < N_W4A4; i = i + 1)
      check_one(v44[i][57:56], v44[i][55:40], v44[i][39:24], $signed(v44[i][23:0]));

    // The reserved encoding 2'b11 must behave exactly as W8A8.
    $display("  reserved encoding 2'b11 aliases to W8A8...");
    for (i = 0; i < 256; i = i + 1)
      check_one(2'b11, v8[i * 257][55:40], v8[i * 257][39:24],
                $signed(v8[i * 257][23:0]));

    $display("RESULT tb_mac_precision: checked=%0d errors=%0d", checked, errors);
    if (errors == 0) $display("PASS");
    else             $display("FAIL");
    $finish;
  end

endmodule
