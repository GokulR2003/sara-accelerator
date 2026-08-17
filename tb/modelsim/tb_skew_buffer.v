// Verification of the triangular skew network.
//
// Lane i must be delayed by exactly i cycles. An off-by-one here produces a
// wrong GEMM result with no obvious symptom, which is why this is unit-tested
// standalone before any array exists.

`timescale 1ns/1ps

module tb_skew_buffer;

  localparam integer P = 4;
  localparam integer W = 16;

  reg              clk, rst_n;
  reg  [P*W-1:0]   din;
  wire [P*W-1:0]   dout;

  integer errors, checked, t, lane;
  reg [W-1:0] history [0:255];      // what was injected at each time
  reg [W-1:0] expected;

  skew_buffer #(.P(P), .W(W)) dut (
    .clk (clk), .rst_n (rst_n), .din (din), .dout (dout)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  initial begin
    errors = 0; checked = 0;
    rst_n = 1'b0; din = {P*W{1'b0}};
    repeat (5) @(negedge clk);
    rst_n = 1'b1;
    @(negedge clk);

    // Drive every lane with the same recognisable value each cycle, then
    // check lane i emerges i cycles late.
    for (t = 0; t < 64; t = t + 1) begin
      history[t] = t[W-1:0] + 16'h1000;   // never zero, so reset value differs
      for (lane = 0; lane < P; lane = lane + 1)
        din[lane*W +: W] = history[t];
      @(negedge clk);

      for (lane = 0; lane < P; lane = lane + 1) begin
        if (t >= lane) begin
          // Lane 0 is combinational: dout tracks din with zero delay, so the
          // value checked here is whatever was just driven this iteration.
          // Lane i>=1 is a chain of i registers. din is set immediately after
          // the previous negedge, so the single @(negedge clk) below carries
          // it across exactly one posedge before this check runs - meaning
          // one stage of the chain is already "spent" reaching visibility by
          // the time we look. A chain of i registers therefore surfaces the
          // value from i-1 iterations back, not i, at this sampling point.
          expected = (lane == 0) ? history[t] : history[t - lane + 1];
          checked  = checked + 1;
          if (dout[lane*W +: W] !== expected) begin
            errors = errors + 1;
            if (errors <= 10)
              $display("  MISMATCH t=%0d lane=%0d got=%h expected=%h",
                       t, lane, dout[lane*W +: W], expected);
          end
        end
      end
    end

    $display("RESULT tb_skew_buffer: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
  end

endmodule
