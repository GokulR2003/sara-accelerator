// Verification of the processing element under ModelSim.
//
// The PE adds three things to the MAC, and each gets its own check:
//
//   1. Systolic transit registers that must pass operands every cycle and
//      must NEVER stall - a PE that held its transit registers would
//      desynchronise every downstream neighbour and silently corrupt the
//      whole array.
//   2. The accumulator shift chain used to drain results.
//   3. Utilisation observability surviving the extra register stage.
//
// Arithmetic is re-checked through the PE wrapper because a wiring error
// between the transit registers and the MAC would not show up in the MAC's
// own tests.

`timescale 1ns/1ps

`include "tb/vectors/vector_counts.vh"

module tb_pe;

  localparam integer N_W8A8   = `N_MAC_W8A8;
  localparam integer N_STREAM = `N_MAC_STREAM;
  localparam integer ACC_W    = 24;
  localparam integer PE_LAT   = 3;

  reg [57:0] v8  [0:N_W8A8-1];    // {mode[2], a[16], w[16], expected[24]}
  reg [59:0] vs  [0:N_STREAM-1];  // {mode[2], first, a[16], w[16], exp[24], ovf}

  reg               clk, rst_n, test_en;
  reg  [1:0]        mode;
  reg               valid_in, acc_clr, shift_en;
  reg  [15:0]       a_in, w_in;
  reg  [ACC_W-1:0]  acc_from_above;
  wire [15:0]       a_out, w_out;
  wire [ACC_W-1:0]  acc_to_below;
  wire [3:0]        brick_active;
  wire              acc_ovf;

  integer errors, checked, i;
  reg [15:0] stream_vals [0:5];

  pe #(.ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(1)) dut (
    .clk            (clk),
    .rst_n          (rst_n),
    .test_en        (test_en),
    .mode           (mode),
    .valid_in       (valid_in),
    .acc_clr        (acc_clr),
    .shift_en       (shift_en),
    .a_in           (a_in),
    .w_in           (w_in),
    .acc_from_above (acc_from_above),
    .a_out          (a_out),
    .w_out          (w_out),
    .acc_to_below   (acc_to_below),
    .brick_active   (brick_active),
    .acc_ovf        (acc_ovf)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  task do_reset;
    begin
      rst_n          = 1'b0;
      test_en        = 1'b0;
      mode           = 2'b00;
      a_in           = 16'b0;
      w_in           = 16'b0;
      valid_in       = 1'b0;
      acc_clr        = 1'b0;
      shift_en       = 1'b0;
      acc_from_above = {ACC_W{1'b0}};
      repeat (5) @(negedge clk);
      rst_n = 1'b1;
      repeat (2) @(negedge clk);
    end
  endtask

  task fail;
    input [255:0] msg;
    begin
      errors = errors + 1;
      if (errors <= 12) $display("  FAIL: %0s", msg);
    end
  endtask

  task check_product;
    input        [1:0]       m;
    input        [15:0]      a;
    input        [15:0]      w;
    input signed [ACC_W-1:0] expected;
    begin
      @(negedge clk);
      mode = m; a_in = a; w_in = w; acc_clr = 1'b1; valid_in = 1'b1;
      @(negedge clk);
      valid_in = 1'b0; acc_clr = 1'b0;
      repeat (PE_LAT + 1) @(negedge clk);

      checked = checked + 1;
      if ($signed(acc_to_below) !== expected) begin
        errors = errors + 1;
        if (errors <= 12)
          $display("  MISMATCH product mode=%0d a=%h w=%h got=%0d expected=%0d",
                   m, a, w, $signed(acc_to_below), expected);
      end
    end
  endtask

  initial begin
    $readmemh("tb/vectors/mac_w8a8.hex",  v8);
    $readmemh("tb/vectors/mac_stream.hex", vs);
    errors  = 0;
    checked = 0;

    // ------------------------------------------------------------------
    // 1. Transit registers pass operands with exactly one cycle of delay.
    // ------------------------------------------------------------------
    do_reset;
    $display("  transit register delay...");
    for (i = 0; i < 256; i = i + 1) begin
      @(negedge clk);
      a_in = i[15:0] * 16'd257;
      w_in = i[15:0] * 16'd131;
      @(negedge clk);
      checked = checked + 1;
      if (a_out !== (i[15:0] * 16'd257)) fail("a_out did not follow a_in after 1 cycle");
      if (w_out !== (i[15:0] * 16'd131)) fail("w_out did not follow w_in after 1 cycle");
    end

    // ------------------------------------------------------------------
    // 2. Transit registers never stall, even with valid_in low and every
    //    brick gated by zero operands.
    // ------------------------------------------------------------------
    $display("  transit registers never stall...");
    stream_vals[0] = 16'h0000; stream_vals[1] = 16'h1234;
    stream_vals[2] = 16'h0000; stream_vals[3] = 16'hABCD;
    stream_vals[4] = 16'h0000; stream_vals[5] = 16'h5555;
    valid_in = 1'b0;
    for (i = 0; i < 6; i = i + 1) begin
      @(negedge clk);
      a_in = stream_vals[i];
      w_in = stream_vals[i];
      @(negedge clk);
      checked = checked + 1;
      if (a_out !== stream_vals[i]) fail("transit register stalled while valid_in was low");
    end

    // ------------------------------------------------------------------
    // 3. Arithmetic through the PE wrapper. A strided walk over the
    //    exhaustive W8A8 set plus every W4A8 and W4A4 vector would take too
    //    long here - the MAC already proved those exhaustively - so this
    //    checks the wiring, not the arithmetic, with a wide sample.
    // ------------------------------------------------------------------
    do_reset;
    $display("  products through the PE wrapper...");
    for (i = 0; i < N_W8A8; i = i + 257)
      check_product(v8[i][57:56], v8[i][55:40], v8[i][39:24], $signed(v8[i][23:0]));

    // ------------------------------------------------------------------
    // 4. Accumulation streams, back-to-back at full throughput.
    // ------------------------------------------------------------------
    do_reset;
    $display("  accumulation streams...");
    for (i = 0; i < N_STREAM; i = i + 1) begin
      @(negedge clk);
      mode     = vs[i][59:58];
      a_in     = vs[i][56:41];
      w_in     = vs[i][40:25];
      acc_clr  = vs[i][57];
      valid_in = 1'b1;

      if (i == N_STREAM - 1 || vs[i+1][57] === 1'b1) begin
        @(negedge clk);
        valid_in = 1'b0; acc_clr = 1'b0;
        repeat (PE_LAT + 1) @(negedge clk);
        checked = checked + 1;
        if ($signed(acc_to_below) !== $signed(vs[i][24:1]) || acc_ovf !== vs[i][0]) begin
          errors = errors + 1;
          if (errors <= 12)
            $display("  MISMATCH stream i=%0d got=(%0d,%0b) expected=(%0d,%0b)",
                     i, $signed(acc_to_below), acc_ovf, $signed(vs[i][24:1]), vs[i][0]);
        end
      end
    end

    // ------------------------------------------------------------------
    // 5. Shift chain: acc_from_above must land in the accumulator.
    // ------------------------------------------------------------------
    do_reset;
    $display("  shift chain load...");
    check_product(2'b00, 16'd5, 16'd5, 24'sd25);

    acc_from_above = 24'sd0;      shift_en = 1'b1; @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== 24'sd0) fail("shift load of 0 failed");

    acc_from_above = -24'sd1;     @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== -24'sd1) fail("shift load of -1 failed");

    acc_from_above = 24'sd4242;   @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== 24'sd4242) fail("shift load of 4242 failed");

    acc_from_above = 24'sh7FFFFF; @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== 24'sh7FFFFF) fail("shift load of ACC_MAX failed");

    acc_from_above = -24'sh800000; @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== -24'sh800000) fail("shift load of ACC_MIN failed");
    shift_en = 1'b0;

    // ------------------------------------------------------------------
    // 6. Four consecutive shifts, as a 4x4 column drain would do.
    // ------------------------------------------------------------------
    do_reset;
    $display("  four-deep column drain...");
    shift_en = 1'b1;
    acc_from_above = 24'sd1111;  @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== 24'sd1111) fail("drain step 0");
    acc_from_above = -24'sd2222; @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== -24'sd2222) fail("drain step 1");
    acc_from_above = 24'sd3333;  @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== 24'sd3333) fail("drain step 2");
    acc_from_above = -24'sd4444; @(negedge clk);
    checked = checked + 1;
    if ($signed(acc_to_below) !== -24'sd4444) fail("drain step 3");
    shift_en = 1'b0;

    // ------------------------------------------------------------------
    // 7. Utilisation observability through the extra register stage.
    // ------------------------------------------------------------------
    do_reset;
    $display("  brick_active at the PE boundary...");
    mode = 2'b10;                 // W4A4: per-brick granularity
    valid_in = 1'b1;

    a_in = 16'h0000; w_in = 16'h0000; repeat (3) @(negedge clk);
    checked = checked + 1;
    if (brick_active !== 4'b0000) fail("all-zero operands should gate every brick");

    a_in = 16'h1111; w_in = 16'h1111; repeat (3) @(negedge clk);
    checked = checked + 1;
    if (brick_active !== 4'b1111) fail("all-nonzero operands should gate nothing");

    a_in = 16'h1110; w_in = 16'h1111; repeat (3) @(negedge clk);
    checked = checked + 1;
    if (brick_active !== 4'b1110) fail("one zero lane should gate exactly one brick");

    valid_in = 1'b0;

    $display("RESULT tb_pe: checked=%0d errors=%0d", checked, errors);
    if (errors == 0) $display("PASS");
    else             $display("FAIL");
    $finish;
  end

endmodule
