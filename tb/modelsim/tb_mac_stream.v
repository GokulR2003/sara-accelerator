// Accumulation, saturation, and sparsity verification for mac_precision.
//
// Two passes over the same vectors, because they catch different bugs:
//
//   Pass 1  One step at a time, draining the pipeline and comparing after
//           every single accumulate. Localises an error to the exact step
//           that produced it.
//
//   Pass 2  Back-to-back at full throughput, one operand pair per cycle,
//           comparing at the end of each burst. This is the realistic
//           operating mode and it exercises pipeline overlap, which pass 1
//           never does.
//
// A design can pass pass 1 and fail pass 2 - that is precisely a pipelining
// bug, and it is the reason both exist.
//
// Vectors carry the expected accumulator value AND the sticky overflow flag
// after each step, both from golden/mac_model.py.

`timescale 1ns/1ps

`include "tb/vectors/vector_counts.vh"

module tb_mac_stream;

  localparam integer N     = `N_MAC_STREAM;
  localparam integer ACC_W = 24;

  // {mode[2], first, a_in[16], w_in[16], expected[24], ovf}
  reg [59:0] vec [0:N-1];

  reg                     clk, rst_n, test_en;
  reg  [1:0]              mode;
  reg  [15:0]             a_in, w_in;
  reg                     valid_in, acc_clr, acc_load;
  reg  [ACC_W-1:0]        acc_load_data;
  wire [ACC_W-1:0]        acc_out;
  wire                    acc_ovf;
  wire [3:0]              brick_active;

  integer errors, checked, i;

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

  initial clk = 1'b0;
  always #5 clk = ~clk;

  task do_reset;
    begin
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
    end
  endtask

  task drive_step;
    input [1:0]  m;
    input [15:0] a;
    input [15:0] w;
    input        first;
    begin
      @(negedge clk);
      mode     = m;
      a_in     = a;
      w_in     = w;
      acc_clr  = first;
      valid_in = 1'b1;
    end
  endtask

  task drain;
    begin
      @(negedge clk);
      valid_in = 1'b0;
      acc_clr  = 1'b0;
      repeat (3) @(negedge clk);
    end
  endtask

  task compare;
    input signed [ACC_W-1:0] exp_acc;
    input                    exp_ovf;
    input [127:0]            label;
    begin
      checked = checked + 1;
      if ($signed(acc_out) !== exp_acc || acc_ovf !== exp_ovf) begin
        errors = errors + 1;
        if (errors <= 12)
          $display("  MISMATCH %0s i=%0d got=(%0d,%0b) expected=(%0d,%0b)",
                   label, i, $signed(acc_out), acc_ovf, exp_acc, exp_ovf);
      end
    end
  endtask

  initial begin
    $readmemh("tb/vectors/mac_stream.hex", vec);
    errors  = 0;
    checked = 0;

    // ------------------------------------------------------------------
    // Pass 1: step-at-a-time, compare after every accumulate.
    // ------------------------------------------------------------------
    do_reset;
    $display("  pass 1: per-step compare (%0d steps)...", N);
    for (i = 0; i < N; i = i + 1) begin
      drive_step(vec[i][59:58], vec[i][56:41], vec[i][40:25], vec[i][57]);
      drain;
      compare($signed(vec[i][24:1]), vec[i][0], "pass1");
    end

    // ------------------------------------------------------------------
    // Pass 2: back-to-back at full throughput, compare at burst ends.
    // A burst runs from one `first` flag to the one before the next.
    // ------------------------------------------------------------------
    do_reset;
    $display("  pass 2: back-to-back streaming...");
    for (i = 0; i < N; i = i + 1) begin
      drive_step(vec[i][59:58], vec[i][56:41], vec[i][40:25], vec[i][57]);

      // Last vector of a burst: the next one starts a new accumulation, or
      // there is no next one.
      if (i == N - 1 || vec[i+1][57] === 1'b1) begin
        drain;
        compare($signed(vec[i][24:1]), vec[i][0], "pass2");
      end
    end

    $display("RESULT tb_mac_stream: checked=%0d errors=%0d", checked, errors);
    if (errors == 0) $display("PASS");
    else             $display("FAIL");
    $finish;
  end

endmodule
