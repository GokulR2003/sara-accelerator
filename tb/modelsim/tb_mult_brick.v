// Exhaustive verification of mult_brick under ModelSim.
//
// Vector-driven: every expected value comes from golden/mac_model.py via
// tb/vectors/gen_vectors.py. This testbench deliberately contains no
// arithmetic of its own - a testbench that recomputes the DUT's algorithm
// shares its misunderstandings and passes when both are wrong.
//
// 1024 vectors = 4b x 4b x 2 signedness flags x 2. Every reachable input.

`timescale 1ns/1ps

`include "tb/vectors/vector_counts.vh"

module tb_mult_brick;

  localparam integer N = `N_MULT_BRICK;

  // {a[4], b[4], a_signed, b_signed, p[10]}
  reg [19:0] vec [0:N-1];

  reg         [3:0] a, b;
  reg               a_signed, b_signed;
  wire signed [9:0] p;

  reg signed [9:0] expected;
  integer i, errors, checked;

  mult_brick dut (
    .a        (a),
    .b        (b),
    .a_signed (a_signed),
    .b_signed (b_signed),
    .p        (p)
  );

  initial begin
    $readmemh("tb/vectors/mult_brick.hex", vec);
    errors  = 0;
    checked = 0;

    for (i = 0; i < N; i = i + 1) begin
      a        = vec[i][19:16];
      b        = vec[i][15:12];
      a_signed = vec[i][11];
      b_signed = vec[i][10];
      expected = vec[i][9:0];
      #1;

      checked = checked + 1;
      if (p !== expected) begin
        errors = errors + 1;
        if (errors <= 10)
          $display("  MISMATCH a=%0d b=%0d a_signed=%0b b_signed=%0b got=%0d expected=%0d",
                   a, b, a_signed, b_signed, p, expected);
      end
    end

    $display("RESULT tb_mult_brick: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked == N) $display("PASS");
    else                             $display("FAIL");
    $finish;
  end

endmodule
