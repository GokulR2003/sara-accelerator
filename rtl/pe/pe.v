// Output-stationary systolic processing element.
//
// The PE owns one output element C[i][j] and streams the k index. Activations
// march left to right, weights march top to bottom, and the partial sum never
// leaves - which is why there is no psum bus in this array.
//
// Two register layers with distinct roles:
//
//   Transit registers  clocked unconditionally, every cycle, forever. Array
//                      correctness depends on operands arriving on schedule,
//                      so these can NEVER be gated. Their switching is the
//                      irreducible cost of systolic dataflow.
//
//   MAC internals      gated freely - see mac_precision.
//
// The accumulator doubles as one stage of a vertical shift register. Reading
// 16 accumulators in parallel would need 384 wires; shifting them down the
// column reuses the north-south adjacency the weights already use and costs
// one 24-bit 2:1 mux per PE.

`default_nettype none

module pe #(
  parameter ACC_W        = 24,
  parameter USE_ICG      = 1,
  parameter ZERO_GATE_EN = 1
)(
  input  wire             clk,
  input  wire             rst_n,
  input  wire             test_en,
  input  wire [1:0]       mode,
  input  wire             valid_in,
  input  wire             acc_clr,
  input  wire             shift_en,

  input  wire [15:0]      a_in,            // from left neighbour
  input  wire [15:0]      w_in,            // from PE above
  input  wire [ACC_W-1:0] acc_from_above,

  output wire [15:0]      a_out,           // to right neighbour
  output wire [15:0]      w_out,           // to PE below
  output wire [ACC_W-1:0] acc_to_below,

  output wire [3:0]       brick_active,
  output wire             acc_ovf,

  // Control propagates rightward alongside A. Each PE needs valid and
  // acc_clr aligned with its own operands at t = k+i+j, and because A and B
  // are aligned by construction, one control stream following A is enough -
  // B needs none of its own.
  output wire             valid_out,
  output wire             acc_clr_out
);

  // ---------------------------------------------------------------------
  // Systolic transit registers. Ungated, unconditional, no enable.
  // ---------------------------------------------------------------------
  reg [15:0] a_q, w_q;
  reg        valid_q, acc_clr_q;
  reg  [1:0] mode_q;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      a_q       <= 16'b0;
      w_q       <= 16'b0;
      valid_q   <= 1'b0;
      acc_clr_q <= 1'b0;
      mode_q    <= 2'b00;
    end else begin
      a_q       <= a_in;
      w_q       <= w_in;
      valid_q   <= valid_in;
      acc_clr_q <= acc_clr;
      mode_q    <= mode;
    end
  end

  assign a_out = a_q;
  assign w_out = w_q;
  assign valid_out   = valid_q;
  assign acc_clr_out = acc_clr_q;

  // ---------------------------------------------------------------------
  // MAC. The shift chain drives acc_load, so the accumulator stays inside
  // the MAC while the PE controls readout.
  // ---------------------------------------------------------------------
  mac_precision #(
    .ACC_W        (ACC_W),
    .USE_ICG      (USE_ICG),
    .ZERO_GATE_EN (ZERO_GATE_EN)
  ) u_mac (
    .clk           (clk),
    .rst_n         (rst_n),
    .test_en       (test_en),
    .mode          (mode_q),
    .a_in          (a_q),
    .w_in          (w_q),
    .valid_in      (valid_q),
    .acc_clr       (acc_clr_q),
    .acc_load      (shift_en),
    .acc_load_data (acc_from_above),
    .acc_out       (acc_to_below),
    .acc_ovf       (acc_ovf),
    .brick_active  (brick_active)
  );

endmodule

`default_nettype wire
