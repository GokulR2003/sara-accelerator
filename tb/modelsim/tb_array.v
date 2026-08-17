// Integration test for the systolic array.
//
// The testbench is a MEMORY MODEL, not a schedule driver. It answers "what is
// A[m][k] and B[k][n]" and lets the hardware perform all skewing. A testbench
// that computed the skew itself would reimplement the dataflow it is meant to
// be checking, and any shared misunderstanding would pass silently.
//
// This same interface is what M4's address generator must implement.

`timescale 1ns/1ps
`include "tb/vectors/gemm_cases.vh"

module tb_array;

  parameter  integer P      = 4;
  localparam integer ACC_W  = 24;
  localparam integer PE_LAT = 3;

  reg                clk, rst_n, test_en;
  reg  [1:0]         mode;
  reg                valid_in, acc_clr_in, shift_en;
  reg  [P*16-1:0]    a_in, w_in;
  wire [P*ACC_W-1:0] drain_out;
  wire [P*P*4-1:0]   brick_active;
  wire               acc_ovf_any;

  integer errors, checked;

  systolic_array #(.P(P), .ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(1)) dut (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid_in), .acc_clr_in (acc_clr_in),
    .shift_en (shift_en), .a_in (a_in), .w_in (w_in),
    .drain_out (drain_out), .brick_active (brick_active),
    .acc_ovf_any (acc_ovf_any)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ---------------------------------------------------------------
  // Memory model: matrices held flat, indexed on demand.
  // ---------------------------------------------------------------
  localparam integer MAXA = 64*320;
  localparam integer MAXC = 64*16;

  reg [15:0]       Amem [0:MAXA-1];
  reg [15:0]       Bmem [0:MAXA-1];
  reg [ACC_W-1:0]  Cexp [0:MAXC-1];

  integer M, N, K;

  function [15:0] A_at;
    input integer m, k;
    begin
      A_at = (m < M && k < K) ? Amem[m*K + k] : 16'h0000;
    end
  endfunction

  function [15:0] B_at;
    input integer k, n;
    begin
      B_at = (k < K && n < N) ? Bmem[k*N + n] : 16'h0000;
    end
  endfunction

  task do_reset;
    begin
      rst_n = 1'b0; test_en = 1'b0; mode = 2'b00;
      valid_in = 1'b0; acc_clr_in = 1'b0; shift_en = 1'b0;
      a_in = {P*16{1'b0}}; w_in = {P*16{1'b0}};
      repeat (5) @(negedge clk);
      rst_n = 1'b1;
      repeat (2) @(negedge clk);
    end
  endtask

  // ---------------------------------------------------------------
  // Run one P x P output tile and check it.
  // ---------------------------------------------------------------
  integer k, lane, row, col, drained;
  reg signed [ACC_W-1:0] got, exp;

  task run_tile;
    input integer mt, nt;
    begin
      // Stream k. The array skews internally; we just supply operands.
      for (k = 0; k < K; k = k + 1) begin
        @(negedge clk);
        for (lane = 0; lane < P; lane = lane + 1) begin
          a_in[lane*16 +: 16] = A_at(mt + lane, k);
          w_in[lane*16 +: 16] = B_at(k, nt + lane);
        end
        acc_clr_in = (k == 0);
        valid_in   = 1'b1;
      end

      @(negedge clk);
      valid_in = 1'b0; acc_clr_in = 1'b0;

      // Let the last wavefront reach PE(P-1,P-1) and settle.
      repeat (2*(P-1) + PE_LAT + 1) @(negedge clk);

      // Drain: P shifts, bottom row emerges first.
      shift_en = 1'b1;
      for (drained = 0; drained < P; drained = drained + 1) begin
        row = P - 1 - drained;
        for (col = 0; col < P; col = col + 1) begin
          if (mt + row < M && nt + col < N) begin
            got = $signed(drain_out[col*ACC_W +: ACC_W]);
            exp = $signed(Cexp[(mt + row)*N + (nt + col)]);
            checked = checked + 1;
            if (got !== exp) begin
              errors = errors + 1;
              if (errors <= 12)
                $display("  MISMATCH C[%0d][%0d] got=%0d expected=%0d",
                         mt + row, nt + col, got, exp);
            end
          end
        end
        @(negedge clk);
      end
      shift_en = 1'b0;
    end
  endtask

  integer mt, nt;

  task run_case;
    input [127:0] tag;
    input integer m_, n_, k_;
    begin
      M = m_; N = n_; K = k_;
      $display("  case %0s: M=%0d N=%0d K=%0d", tag, M, N, K);
      do_reset;
      for (mt = 0; mt < M; mt = mt + P)
        for (nt = 0; nt < N; nt = nt + P)
          run_tile(mt, nt);
    end
  endtask

  // ---------------------------------------------------------------
  // Guard against a silent vector-load failure. `$readmemh` leaves a
  // memory at X if the file it names is missing or malformed, and `!==`
  // treats X against an (equally unloaded) X expectation as a match - a
  // run that never actually loaded data would still print PASS. Reduction
  // XOR of an X-containing value is X, which is what this task catches.
  // ---------------------------------------------------------------
  task check_loaded;
    input [127:0] label;
    begin
      if (^Amem[0] === 1'bx || ^Bmem[0] === 1'bx || ^Cexp[0] === 1'bx) begin
        $display("  FATAL: vector load failed for %0s - memory is X", label);
        errors = errors + 1;
      end
    end
  endtask

  initial begin
    errors = 0; checked = 0;

    $readmemh("tb/vectors/gemm_single_a.hex", Amem);
    $readmemh("tb/vectors/gemm_single_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_single_c.hex", Cexp);
    check_loaded("single");
    run_case("single", `GEMM_SINGLE_M, `GEMM_SINGLE_N, `GEMM_SINGLE_K);

    $readmemh("tb/vectors/gemm_multi_a.hex", Amem);
    $readmemh("tb/vectors/gemm_multi_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_multi_c.hex", Cexp);
    check_loaded("multi");
    run_case("multi", `GEMM_MULTI_M, `GEMM_MULTI_N, `GEMM_MULTI_K);

    // Partial tiles: M=6, N=7 with P=4. The last tile in each dimension is
    // ragged, and lanes past the edge must be discarded, not accumulated.
    $readmemh("tb/vectors/gemm_partial_a.hex", Amem);
    $readmemh("tb/vectors/gemm_partial_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_partial_c.hex", Cexp);
    check_loaded("partial");
    run_case("partial", `GEMM_PARTIAL_M, `GEMM_PARTIAL_N, `GEMM_PARTIAL_K);

    // K < P: fill and drain dominate. This is the DKS-block shape.
    $readmemh("tb/vectors/gemm_kltp_a.hex", Amem);
    $readmemh("tb/vectors/gemm_kltp_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_kltp_c.hex", Cexp);
    check_loaded("k<P");
    run_case("k<P", `GEMM_KLTP_M, `GEMM_KLTP_N, `GEMM_KLTP_K);

    // K = 1: single accumulate, no streaming at all.
    $readmemh("tb/vectors/gemm_k1_a.hex", Amem);
    $readmemh("tb/vectors/gemm_k1_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_k1_c.hex", Cexp);
    check_loaded("K=1");
    run_case("K=1", `GEMM_K1_M, `GEMM_K1_N, `GEMM_K1_K);

    // Realistic shape, for cycle measurement as much as correctness.
    $readmemh("tb/vectors/gemm_big_a.hex", Amem);
    $readmemh("tb/vectors/gemm_big_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_big_c.hex", Cexp);
    check_loaded("big");
    run_case("big", `GEMM_BIG_M, `GEMM_BIG_N, `GEMM_BIG_K);

    // Saturation must survive tiling and drain. K=800 of 127*127 clamps at
    // ACC_MAX; -128*127 clamps at ACC_MIN. Constant operands make this
    // deterministic rather than hoping random data reaches the limit.
    $readmemh("tb/vectors/gemm_satpos_a.hex", Amem);
    $readmemh("tb/vectors/gemm_satpos_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_satpos_c.hex", Cexp);
    check_loaded("sat+");
    run_case("sat+", `GEMM_SATPOS_M, `GEMM_SATPOS_N, `GEMM_SATPOS_K);

    $readmemh("tb/vectors/gemm_satneg_a.hex", Amem);
    $readmemh("tb/vectors/gemm_satneg_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_satneg_c.hex", Cexp);
    check_loaded("sat-");
    run_case("sat-", `GEMM_SATNEG_M, `GEMM_SATNEG_N, `GEMM_SATNEG_K);

    $display("RESULT tb_array: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
  end

endmodule
