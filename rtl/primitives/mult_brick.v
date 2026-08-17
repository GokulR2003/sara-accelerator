// 4x4 signed/unsigned multiplier - the primitive every precision mode is
// built from.
//
// Independent per-operand signedness is required because the W8A8 sub-word
// decomposition needs all four sign combinations at once: the high nibble of
// an 8-bit two's-complement value is signed, the low nibble is unsigned.
//
// multstyle="logic" prevents Quartus absorbing this into a Cyclone V hardened
// DSP block. Without it, FPGA results measure Intel's multiplier rather than
// this architecture, and stop correlating with the SKY130 numbers.

`default_nettype none

(* multstyle = "logic" *)
module mult_brick (
  input  wire        [3:0] a,
  input  wire        [3:0] b,
  input  wire              a_signed,
  input  wire              b_signed,
  output wire signed [9:0] p
);

  // Extend to 5 bits signed. The extension bit replicates the sign bit when
  // the operand is signed, and is zero when it is unsigned.
  wire signed [4:0] a_ext = {a_signed & a[3], a};
  wire signed [4:0] b_ext = {b_signed & b[3], b};

  // 5b x 5b signed -> 10b signed. True range is -120..225, so 10 bits is
  // lossless with margin; the spare bit costs one wire and removes a
  // truncation proof obligation.
  assign p = a_ext * b_ext;

endmodule

`default_nettype wire
