// P x P output-stationary systolic array.
//
// Callers present unskewed operands for a single k: lane i of a_in is
// A[m_tile+i][k], lane j of w_in is B[k][n_tile+j]. All skewing happens here,
// so no caller has to reason about systolic timing.
//
// Activations march left to right, weights march top to bottom, partial sums
// never move - which is why there is no psum bus. Control travels with A,
// because A and B are aligned by construction.
//
// Deliberately contains no counters and no FSM. Sequencing belongs to
// array_controller, which means a testbench or M4's address generator can
// drive this module identically.

`default_nettype none

module systolic_array #(
  parameter P            = 4,
  parameter ACC_W        = 24,
  parameter USE_ICG      = 1,
  parameter ZERO_GATE_EN = 1
)(
  input  wire                clk,
  input  wire                rst_n,
  input  wire                test_en,
  input  wire [1:0]          mode,
  input  wire                valid_in,
  input  wire                acc_clr_in,
  input  wire                shift_en,
  input  wire [P*16-1:0]     a_in,
  input  wire [P*16-1:0]     w_in,
  output wire [P*ACC_W-1:0]  drain_out,
  output wire [P*P*4-1:0]    brick_active,
  output wire                acc_ovf_any
);

  // -------------------------------------------------------------------
  // Skew. Row i delayed by i, column j delayed by j. Control follows A, so
  // it takes the same row-wise delays.
  // -------------------------------------------------------------------
  wire [P*16-1:0] a_skewed, w_skewed;
  wire [P-1:0]    valid_skewed, acc_clr_skewed;

  skew_buffer #(.P(P), .W(16)) u_skew_a (
    .clk (clk), .rst_n (rst_n), .din (a_in), .dout (a_skewed)
  );

  skew_buffer #(.P(P), .W(16)) u_skew_w (
    .clk (clk), .rst_n (rst_n), .din (w_in), .dout (w_skewed)
  );

  skew_buffer #(.P(P), .W(1)) u_skew_valid (
    .clk (clk), .rst_n (rst_n), .din ({P{valid_in}}), .dout (valid_skewed)
  );

  skew_buffer #(.P(P), .W(1)) u_skew_clr (
    .clk (clk), .rst_n (rst_n), .din ({P{acc_clr_in}}), .dout (acc_clr_skewed)
  );

  // -------------------------------------------------------------------
  // Mesh interconnect.
  //
  // a_h[i][0] is row i's injection point; a_h[i][j+1] is PE(i,j)'s output.
  // acc_v[0][j] is tied low because PE(0,j) has no neighbour above.
  // -------------------------------------------------------------------
  wire [15:0]      a_h   [0:P-1][0:P];
  wire             vld_h [0:P-1][0:P];
  wire             clr_h [0:P-1][0:P];
  wire [15:0]      w_v   [0:P][0:P-1];
  wire [ACC_W-1:0] acc_v [0:P][0:P-1];
  wire [P*P-1:0]   ovf_flat;

  genvar i, j;
  generate
    for (i = 0; i < P; i = i + 1) begin : g_row_inject
      assign a_h[i][0]   = a_skewed[i*16 +: 16];
      assign vld_h[i][0] = valid_skewed[i];
      assign clr_h[i][0] = acc_clr_skewed[i];
    end

    for (j = 0; j < P; j = j + 1) begin : g_col_inject
      assign w_v[0][j]   = w_skewed[j*16 +: 16];
      assign acc_v[0][j] = {ACC_W{1'b0}};
    end

    for (i = 0; i < P; i = i + 1) begin : g_row
      for (j = 0; j < P; j = j + 1) begin : g_col
        pe #(
          .ACC_W        (ACC_W),
          .USE_ICG      (USE_ICG),
          .ZERO_GATE_EN (ZERO_GATE_EN)
        ) u_pe (
          .clk            (clk),
          .rst_n          (rst_n),
          .test_en        (test_en),
          .mode           (mode),
          .valid_in       (vld_h[i][j]),
          .acc_clr        (clr_h[i][j]),
          .shift_en       (shift_en),
          .a_in           (a_h[i][j]),
          .w_in           (w_v[i][j]),
          .acc_from_above (acc_v[i][j]),
          .a_out          (a_h[i][j+1]),
          .w_out          (w_v[i+1][j]),
          .acc_to_below   (acc_v[i+1][j]),
          .brick_active   (brick_active[(i*P+j)*4 +: 4]),
          .acc_ovf        (ovf_flat[i*P+j]),
          .valid_out      (vld_h[i][j+1]),
          .acc_clr_out    (clr_h[i][j+1])
        );
      end
    end

    // Column drains emerge from the bottom row.
    for (j = 0; j < P; j = j + 1) begin : g_drain
      assign drain_out[j*ACC_W +: ACC_W] = acc_v[P][j];
    end
  endgenerate

  assign acc_ovf_any = |ovf_flat;

endmodule

`default_nettype wire
