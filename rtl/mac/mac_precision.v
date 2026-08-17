// Precision-scalable multiply-accumulate unit.
//
// Four 4x4 bricks either cooperate on one wide product or split into
// independent narrow products, depending on mode:
//
//   W8A8 (2'b00)  4 bricks -> 1 MAC/cycle
//   W4A8 (2'b01)  2 bricks -> 2 MAC/cycle
//   W4A4 (2'b10)  1 brick  -> 4 MAC/cycle
//   2'b11         reserved, decodes as W8A8
//
// In the multi-MAC modes the products are consecutive k-steps of the SAME dot
// product, so summing them in the adder tree is arithmetically correct. That
// is only true because the array is output-stationary - see spec section 2.
//
// Pipeline: S1 registers the brick outputs, S2 does shift-add and accumulate.
// Operands presented at cycle N update acc_out at cycle N+2.

`default_nettype none

module mac_precision #(
  parameter ACC_W        = 24,
  parameter USE_ICG      = 1,
  parameter ZERO_GATE_EN = 1
)(
  input  wire             clk,
  input  wire             rst_n,
  input  wire             test_en,
  input  wire [1:0]       mode,
  input  wire [15:0]      a_in,
  input  wire [15:0]      w_in,
  input  wire             valid_in,
  input  wire             acc_clr,
  input  wire             acc_load,
  input  wire [ACC_W-1:0] acc_load_data,
  output wire [ACC_W-1:0] acc_out,
  output wire             acc_ovf,
  output wire [3:0]       brick_active
);

  // W8A8 is 2'b00 and the reserved encoding is 2'b11. Neither needs a named
  // constant: both fall through to the default branches below, which carry the
  // W8A8 routing. Only the two modes that override the default are named.
  localparam [1:0] MODE_W4A8 = 2'b01;
  localparam [1:0] MODE_W4A4 = 2'b10;

  localparam integer TREE_W = 18;

  // ---------------------------------------------------------------------
  // Operand nibbles
  // ---------------------------------------------------------------------
  wire [3:0] a_n0 = a_in[3:0];
  wire [3:0] a_n1 = a_in[7:4];
  wire [3:0] a_n2 = a_in[11:8];
  wire [3:0] a_n3 = a_in[15:12];

  wire [3:0] w_n0 = w_in[3:0];
  wire [3:0] w_n1 = w_in[7:4];
  wire [3:0] w_n2 = w_in[11:8];
  wire [3:0] w_n3 = w_in[15:12];

  // ---------------------------------------------------------------------
  // Nibble-wise zero detection: four NOR4 gates per operand.
  //
  // Regenerating this locally in each PE is cheaper than carrying the mask
  // through the systolic array (8 gates beats 8 flops) and adds no wires to
  // the operand bus.
  // ---------------------------------------------------------------------
  wire [3:0] a_z = {~|a_n3, ~|a_n2, ~|a_n1, ~|a_n0};
  wire [3:0] w_z = {~|w_n3, ~|w_n2, ~|w_n1, ~|w_n0};

  // ---------------------------------------------------------------------
  // Operand router. Shift codes: 0 => <<0, 1 => <<4, 2 => <<8.
  // ---------------------------------------------------------------------
  reg [3:0] ba0, ba1, ba2, ba3;
  reg [3:0] bb0, bb1, bb2, bb3;
  reg [3:0] a_sgn;
  reg [3:0] b_sgn;
  reg [1:0] sh0, sh1, sh2, sh3;

  always @(*) begin
    // Default is W8A8, which also covers the reserved encoding 2'b11.
    ba0 = a_n0; bb0 = w_n0; a_sgn[0] = 1'b0; b_sgn[0] = 1'b0; sh0 = 2'd0;
    ba1 = a_n0; bb1 = w_n1; a_sgn[1] = 1'b0; b_sgn[1] = 1'b1; sh1 = 2'd1;
    ba2 = a_n1; bb2 = w_n0; a_sgn[2] = 1'b1; b_sgn[2] = 1'b0; sh2 = 2'd1;
    ba3 = a_n1; bb3 = w_n1; a_sgn[3] = 1'b1; b_sgn[3] = 1'b1; sh3 = 2'd2;

    case (mode)
      MODE_W4A8: begin
        ba0 = a_n0; bb0 = w_n0; a_sgn[0] = 1'b0; b_sgn[0] = 1'b1; sh0 = 2'd0;
        ba1 = a_n1; bb1 = w_n0; a_sgn[1] = 1'b1; b_sgn[1] = 1'b1; sh1 = 2'd1;
        ba2 = a_n2; bb2 = w_n1; a_sgn[2] = 1'b0; b_sgn[2] = 1'b1; sh2 = 2'd0;
        ba3 = a_n3; bb3 = w_n1; a_sgn[3] = 1'b1; b_sgn[3] = 1'b1; sh3 = 2'd1;
      end
      MODE_W4A4: begin
        ba0 = a_n0; bb0 = w_n0; a_sgn[0] = 1'b1; b_sgn[0] = 1'b1; sh0 = 2'd0;
        ba1 = a_n1; bb1 = w_n1; a_sgn[1] = 1'b1; b_sgn[1] = 1'b1; sh1 = 2'd0;
        ba2 = a_n2; bb2 = w_n2; a_sgn[2] = 1'b1; b_sgn[2] = 1'b1; sh2 = 2'd0;
        ba3 = a_n3; bb3 = w_n3; a_sgn[3] = 1'b1; b_sgn[3] = 1'b1; sh3 = 2'd0;
      end
      // W8A8 (2'b00) and the reserved encoding (2'b11) use the defaults
      // assigned above, so there is nothing to override here.
      default: ;
    endcase
  end

  // ---------------------------------------------------------------------
  // Per-brick zero gating.
  //
  // A gate fires only when that brick's product is provably zero, so gating
  // can never change the arithmetic result. Granularity follows the mode:
  // in W4A4 a single zero activation shuts off one brick while the other
  // three keep working, which whole-PE gating could never do.
  // ---------------------------------------------------------------------
  reg [3:0] gate;

  always @(*) begin
    case (mode)
      MODE_W4A8: begin
        gate[0] = (a_z[0] & a_z[1]) | w_z[0];
        gate[1] = (a_z[0] & a_z[1]) | w_z[0];
        gate[2] = (a_z[2] & a_z[3]) | w_z[1];
        gate[3] = (a_z[2] & a_z[3]) | w_z[1];
      end
      MODE_W4A4: begin
        gate[0] = a_z[0] | w_z[0];
        gate[1] = a_z[1] | w_z[1];
        gate[2] = a_z[2] | w_z[2];
        gate[3] = a_z[3] | w_z[3];
      end
      default: begin
        gate = {4{(a_z[0] & a_z[1]) | (w_z[0] & w_z[1])}};
      end
    endcase
  end

  wire [3:0] gate_eff = (ZERO_GATE_EN != 0) ? gate : 4'b0000;

  assign brick_active = {4{valid_in}} & ~gate_eff;

  // ---------------------------------------------------------------------
  // Operand isolation, then the bricks.
  //
  // Forcing gated operands to zero costs 16 AND gates and no flops. Holding
  // previous values would need a third register layer - 32 flops per PE -
  // for a benefit that mostly disappears on sparse data, where runs of zeros
  // keep the multiplier inputs stable anyway.
  // ---------------------------------------------------------------------
  wire [3:0] ga0 = ba0 & {4{~gate_eff[0]}};
  wire [3:0] gb0 = bb0 & {4{~gate_eff[0]}};
  wire [3:0] ga1 = ba1 & {4{~gate_eff[1]}};
  wire [3:0] gb1 = bb1 & {4{~gate_eff[1]}};
  wire [3:0] ga2 = ba2 & {4{~gate_eff[2]}};
  wire [3:0] gb2 = bb2 & {4{~gate_eff[2]}};
  wire [3:0] ga3 = ba3 & {4{~gate_eff[3]}};
  wire [3:0] gb3 = bb3 & {4{~gate_eff[3]}};

  wire signed [9:0] p0, p1, p2, p3;

  mult_brick u_b0 (.a(ga0), .b(gb0), .a_signed(a_sgn[0]), .b_signed(b_sgn[0]), .p(p0));
  mult_brick u_b1 (.a(ga1), .b(gb1), .a_signed(a_sgn[1]), .b_signed(b_sgn[1]), .p(p1));
  mult_brick u_b2 (.a(ga2), .b(gb2), .a_signed(a_sgn[2]), .b_signed(b_sgn[2]), .p(p2));
  mult_brick u_b3 (.a(ga3), .b(gb3), .a_signed(a_sgn[3]), .b_signed(b_sgn[3]), .p(p3));

  // ---------------------------------------------------------------------
  // S1: register brick outputs and the control that travels with them.
  // ---------------------------------------------------------------------
  wire s1_clk;
  clock_gate #(.USE_ICG(USE_ICG)) u_cg_s1 (
    .clk     (clk),
    .en      (valid_in),
    .test_en (test_en),
    .gclk    (s1_clk)
  );

  reg signed [9:0] p_q0, p_q1, p_q2, p_q3;
  reg        [1:0] sh_q0, sh_q1, sh_q2, sh_q3;
  reg              valid_q;
  reg              acc_clr_q;

  always @(posedge s1_clk or negedge rst_n) begin
    if (!rst_n) begin
      p_q0 <= 10'sd0; p_q1 <= 10'sd0; p_q2 <= 10'sd0; p_q3 <= 10'sd0;
      sh_q0 <= 2'd0; sh_q1 <= 2'd0; sh_q2 <= 2'd0; sh_q3 <= 2'd0;
      acc_clr_q <= 1'b0;
    end else if (valid_in) begin
      p_q0 <= p0; p_q1 <= p1; p_q2 <= p2; p_q3 <= p3;
      sh_q0 <= sh0; sh_q1 <= sh1; sh_q2 <= sh2; sh_q3 <= sh3;
      acc_clr_q <= acc_clr;
    end
  end

  // valid_q must advance every cycle, so it is on the ungated clock.
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) valid_q <= 1'b0;
    else        valid_q <= valid_in;
  end

  // ---------------------------------------------------------------------
  // S2: shift, reduce, accumulate.
  //
  // Shift amounts are static per mode - B0 never shifts, B1 and B2 need a
  // 2:1 mux, B3 a 3:1. No barrel shifter, which is why recombination here is
  // far cheaper than in a general bit-composable multiplier.
  // ---------------------------------------------------------------------
  function signed [TREE_W-1:0] shift_apply;
    input signed [9:0] prod;
    input        [1:0] sh;
    begin
      case (sh)
        2'd1:    shift_apply = {{4{prod[9]}}, prod, 4'b0};
        2'd2:    shift_apply = {prod, 8'b0};
        default: shift_apply = {{8{prod[9]}}, prod};
      endcase
    end
  endfunction

  wire signed [TREE_W-1:0] t0 = shift_apply(p_q0, sh_q0);
  wire signed [TREE_W-1:0] t1 = shift_apply(p_q1, sh_q1);
  wire signed [TREE_W-1:0] t2 = shift_apply(p_q2, sh_q2);
  wire signed [TREE_W-1:0] t3 = shift_apply(p_q3, sh_q3);

  // Maximum |tree| is 16384 (verified exhaustively); the widest single term is
  // 225 << 8 = 57600, needing 17 bits. TREE_W = 18 covers both with margin.
  wire signed [TREE_W-1:0] tree = t0 + t1 + t2 + t3;

  reg signed [ACC_W-1:0] acc_q;
  reg                    ovf_q;

  wire signed [ACC_W-1:0] acc_base = acc_clr_q ? {ACC_W{1'b0}} : acc_q;

  wire signed [ACC_W-1:0] sat_sum;
  wire                    sat_ovf;

  sat_add #(.ACC_W(ACC_W), .ADD_W(TREE_W)) u_sat (
    .acc    (acc_base),
    .addend (tree),
    .sum    (sat_sum),
    .ovf    (sat_ovf)
  );

  wire acc_en = valid_q | acc_load;

  wire acc_clk;
  clock_gate #(.USE_ICG(USE_ICG)) u_cg_acc (
    .clk     (clk),
    .en      (acc_en),
    .test_en (test_en),
    .gclk    (acc_clk)
  );

  always @(posedge acc_clk or negedge rst_n) begin
    if (!rst_n) begin
      acc_q <= {ACC_W{1'b0}};
      ovf_q <= 1'b0;
    end else if (acc_load) begin
      // Shift-chain load takes priority; it is a readout operation, not a
      // computation, so it clears the overflow flag with the value.
      acc_q <= acc_load_data;
      ovf_q <= 1'b0;
    end else if (valid_q) begin
      acc_q <= sat_sum;
      ovf_q <= (acc_clr_q ? 1'b0 : ovf_q) | sat_ovf;
    end
  end

  assign acc_out = acc_q;
  assign acc_ovf = ovf_q;

endmodule

`default_nettype wire
