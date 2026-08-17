// The gating equivalence property.
//
// For any stimulus, the accumulator with zero-gating ENABLED must be
// bit-identical to the same stimulus with gating DISABLED. Gating saves power;
// it must never change a number.
//
// This single property catches nearly every gating defect: wrong lane masks,
// off-by-one enables, accumulator writes gated when they should not be. It is
// checked on every clock edge rather than at sampling points.
//
// Sparsity is swept 0% to 100% because both extremes are where gating logic
// breaks. At 0% no gate ever fires and bugs hide; at 100% every gate fires at
// once.
//
// The final test is a NEGATIVE CONTROL. Without it, gating logic that was
// accidentally dead would make every check above pass vacuously.

`timescale 1ns/1ps

module tb_pe_equiv;

  localparam integer ACC_W   = 24;
  localparam integer PE_LAT  = 3;
  localparam integer PER_BIN = 400;

  reg              clk, rst_n, test_en;
  reg  [1:0]       mode;
  reg              valid_in, acc_clr, shift_en;
  reg  [15:0]      a_in, w_in;
  reg  [ACC_W-1:0] acc_from_above;

  wire [ACC_W-1:0] acc_gated, acc_ungated;
  wire [3:0]       brick_active_gated, brick_active_ungated;
  wire             ovf_gated, ovf_ungated, mismatch;

  integer errors, checked;
  integer m, s, k, step;
  integer sparsity;
  integer gated_cycles;
  reg [31:0] seed;

  pe_equiv_harness #(.ACC_W(ACC_W)) dut (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid_in), .acc_clr (acc_clr), .shift_en (shift_en),
    .a_in (a_in), .w_in (w_in), .acc_from_above (acc_from_above),
    .acc_gated (acc_gated), .acc_ungated (acc_ungated),
    .brick_active_gated (brick_active_gated),
    .brick_active_ungated (brick_active_ungated),
    .ovf_gated (ovf_gated), .ovf_ungated (ovf_ungated),
    .mismatch (mismatch)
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

  // A 16-bit operand where each nibble is zero with probability sparsity_pct.
  // Non-zero nibbles are drawn from 1..15 so the intended density is exact.
  function [15:0] sparse_operand;
    input integer sparsity_pct;
    integer n;
    reg [15:0] val;
    begin
      val = 16'b0;
      for (n = 0; n < 4; n = n + 1) begin
        if (({$random(seed)} % 100) < sparsity_pct)
          val[n*4 +: 4] = 4'b0;
        else
          val[n*4 +: 4] = 4'd1 + ({$random(seed)} % 15);
      end
      sparse_operand = val;
    end
  endfunction

  initial begin
    errors       = 0;
    checked      = 0;
    seed         = 32'd20260804;

    // ------------------------------------------------------------------
    // 1. The core property, over every mode and every sparsity level.
    // ------------------------------------------------------------------
    do_reset;
    for (m = 0; m < 3; m = m + 1) begin
      for (s = 0; s < 5; s = s + 1) begin
        sparsity = s * 25;
        $display("  mode=%0d sparsity=%0d%%...", m, sparsity);
        mode = m[1:0];

        for (step = 0; step < PER_BIN; step = step + 1) begin
          @(negedge clk);
          a_in     = sparse_operand(sparsity);
          w_in     = sparse_operand(sparsity);
          acc_clr  = (step == 0);
          valid_in = 1'b1;
          @(posedge clk);
          #1;
          checked = checked + 1;
          if (mismatch !== 1'b0) begin
            errors = errors + 1;
            if (errors <= 12)
              $display("  MISMATCH mode=%0d sparsity=%0d step=%0d gated=%0d ungated=%0d",
                       m, sparsity, step, $signed(acc_gated), $signed(acc_ungated));
          end
        end

        @(negedge clk);
        valid_in = 1'b0; acc_clr = 1'b0;
        repeat (PE_LAT + 1) @(negedge clk);
        checked = checked + 1;
        if (acc_gated !== acc_ungated) begin
          errors = errors + 1;
          $display("  FINAL MISMATCH mode=%0d sparsity=%0d gated=%0d ungated=%0d",
                   m, sparsity, $signed(acc_gated), $signed(acc_ungated));
        end
      end
    end

    // ------------------------------------------------------------------
    // 2. Equivalence under saturation: gating must not change which side
    //    the accumulator saturates on.
    // ------------------------------------------------------------------
    do_reset;
    $display("  equivalence under saturation...");
    mode = 2'b00;
    for (step = 0; step < 800; step = step + 1) begin
      @(negedge clk);
      a_in = 16'h007F; w_in = 16'h007F;
      acc_clr = (step == 0);
      valid_in = 1'b1;
      @(posedge clk);
      #1;
      checked = checked + 1;
      if (mismatch !== 1'b0) begin
        errors = errors + 1;
        if (errors <= 12) $display("  MISMATCH saturation step=%0d", step);
      end
    end
    @(negedge clk);
    valid_in = 1'b0; acc_clr = 1'b0;
    repeat (PE_LAT + 1) @(negedge clk);
    checked = checked + 1;
    if (ovf_gated !== 1'b1 || ovf_ungated !== 1'b1) begin
      errors = errors + 1;
      $display("  FAIL: expected both instances to flag overflow, got %0b/%0b",
               ovf_gated, ovf_ungated);
    end

    // ------------------------------------------------------------------
    // 3. NEGATIVE CONTROL.
    //
    // If brick_active never drops, the gating logic is dead and every check
    // above passed for the wrong reason. This test exists so that cannot
    // happen silently.
    // ------------------------------------------------------------------
    do_reset;
    $display("  negative control: gating must actually fire...");
    mode = 2'b10;                       // W4A4, per-brick granularity
    gated_cycles = 0;
    for (step = 0; step < 400; step = step + 1) begin
      @(negedge clk);
      a_in = sparse_operand(50);
      w_in = sparse_operand(50);
      acc_clr = (step == 0);
      valid_in = 1'b1;
      @(posedge clk);
      #1;
      if (brick_active_gated !== 4'b1111) gated_cycles = gated_cycles + 1;
    end
    @(negedge clk);
    valid_in = 1'b0;

    checked = checked + 1;
    $display("  gating fired on %0d/400 cycles at 50%% sparsity", gated_cycles);
    if (gated_cycles <= 200) begin
      errors = errors + 1;
      $display("  FAIL: gating fired on only %0d/400 cycles - equivalence may be vacuous",
               gated_cycles);
    end

    // The ungated instance must never report a gated brick while driven.
    checked = checked + 1;
    if (brick_active_ungated !== 4'b0000 && brick_active_ungated !== 4'b1111) begin
      errors = errors + 1;
      $display("  FAIL: ungated instance reported partial gating %0b", brick_active_ungated);
    end

    $display("RESULT tb_pe_equiv: checked=%0d errors=%0d", checked, errors);
    if (errors == 0) $display("PASS");
    else             $display("FAIL");
    $finish;
  end

endmodule
