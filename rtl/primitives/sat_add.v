// Combinational saturating adder for the MAC accumulator.
//
// Wrapping would be a correctness bug, not a rounding artefact: a saturated
// positive activation sum that wraps becomes large and negative, silently
// inverting a classification result.
//
// The addition is performed one bit wider than the accumulator so the raw sum
// cannot itself overflow before the comparison is made.

`default_nettype none

module sat_add #(
  parameter ACC_W = 24,
  parameter ADD_W = 18
)(
  input  wire signed [ACC_W-1:0] acc,
  input  wire signed [ADD_W-1:0] addend,
  output reg  signed [ACC_W-1:0] sum,
  output reg                     ovf
);

  localparam integer EXT_W = ACC_W + 1;

  localparam signed [ACC_W-1:0] ACC_MAX = {1'b0, {(ACC_W-1){1'b1}}};
  localparam signed [ACC_W-1:0] ACC_MIN = {1'b1, {(ACC_W-1){1'b0}}};

  wire signed [EXT_W-1:0] acc_ext = {acc[ACC_W-1], acc};
  wire signed [EXT_W-1:0] add_ext = {{(EXT_W-ADD_W){addend[ADD_W-1]}}, addend};
  wire signed [EXT_W-1:0] raw     = acc_ext + add_ext;

  // Sign-extending the limits by one bit is exact, since EXT_W = ACC_W + 1.
  wire signed [EXT_W-1:0] max_ext = {1'b0, ACC_MAX};
  wire signed [EXT_W-1:0] min_ext = {1'b1, ACC_MIN};

  always @(*) begin
    if (raw > max_ext) begin
      sum = ACC_MAX;
      ovf = 1'b1;
    end else if (raw < min_ext) begin
      sum = ACC_MIN;
      ovf = 1'b1;
    end else begin
      sum = raw[ACC_W-1:0];
      ovf = 1'b0;
    end
  end

endmodule

`default_nettype wire
