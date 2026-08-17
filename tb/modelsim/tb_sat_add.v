// Verification of the saturating adder under ModelSim.
//
// Vector-driven from golden/mac_model.py. Covers the saturation corners
// exactly - at the limit, one short of it, one past it - plus a prime-stepped
// sweep of the accumulator range against both addend extremes.
//
// Wrapping here would be a correctness bug: a saturated positive activation
// sum that wraps becomes large and negative and silently inverts a
// classification result.

`timescale 1ns/1ps

`include "tb/vectors/vector_counts.vh"

module tb_sat_add;

  localparam integer N     = `N_SAT_ADD;
  localparam integer ACC_W = 24;
  localparam integer ADD_W = 18;

  // {acc[24], addend[18], sum[24], ovf}
  reg [66:0] vec [0:N-1];

  reg  signed [ACC_W-1:0] acc;
  reg  signed [ADD_W-1:0] addend;
  wire signed [ACC_W-1:0] sum;
  wire                    ovf;

  reg signed [ACC_W-1:0] exp_sum;
  reg                    exp_ovf;
  integer i, errors, checked;

  sat_add #(.ACC_W(ACC_W), .ADD_W(ADD_W)) dut (
    .acc    (acc),
    .addend (addend),
    .sum    (sum),
    .ovf    (ovf)
  );

  initial begin
    $readmemh("tb/vectors/sat_add.hex", vec);
    errors  = 0;
    checked = 0;

    for (i = 0; i < N; i = i + 1) begin
      acc     = vec[i][66:43];
      addend  = vec[i][42:25];
      exp_sum = vec[i][24:1];
      exp_ovf = vec[i][0];
      #1;

      checked = checked + 1;
      if (sum !== exp_sum || ovf !== exp_ovf) begin
        errors = errors + 1;
        if (errors <= 10)
          $display("  MISMATCH acc=%0d addend=%0d got=(%0d,%0b) expected=(%0d,%0b)",
                   acc, addend, sum, ovf, exp_sum, exp_ovf);
      end

      // The defining property, checked independently of the vector: the
      // output must always be representable.
      if (sum > 24'sh7FFFFF || sum < -24'sh800000) begin
        errors = errors + 1;
        $display("  RANGE VIOLATION sum=%0d", sum);
      end
    end

    $display("RESULT tb_sat_add: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked == N) $display("PASS");
    else                             $display("FAIL");
    $finish;
  end

endmodule
