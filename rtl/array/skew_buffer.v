// Triangular skew network: lane i is delayed by i cycles.
//
// A systolic array requires both operands to reach PE(i,j) on the same cycle.
// Injecting A[i][k] into row i at time k+i and B[k][j] into column j at time
// k+j makes both arrive at t = k+i+j. This module produces those delays.
//
// Cost is P(P-1)/2 registers of width W - 6 at P=4 - and grows as P^2. It is
// the price of the operand reuse the array exists to provide.
//
// Instantiated three times per array: W=16 for A rows, W=16 for B columns,
// and W=1 for each control signal that must travel with A.

`default_nettype none

module skew_buffer #(
  parameter P = 4,
  parameter W = 16
)(
  input  wire            clk,
  input  wire            rst_n,
  input  wire [P*W-1:0]  din,
  output wire [P*W-1:0]  dout
);

  genvar i;
  generate
    for (i = 0; i < P; i = i + 1) begin : g_lane
      if (i == 0) begin : g_passthrough
        // Lane 0 needs no delay at all.
        assign dout[0 +: W] = din[0 +: W];
      end else begin : g_delay
        reg [W-1:0] pipe [0:i-1];
        integer n;

        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin
            for (n = 0; n < i; n = n + 1)
              pipe[n] <= {W{1'b0}};
          end else begin
            pipe[0] <= din[i*W +: W];
            for (n = 1; n < i; n = n + 1)
              pipe[n] <= pipe[n-1];
          end
        end

        assign dout[i*W +: W] = pipe[i-1];
      end
    end
  endgenerate

endmodule

`default_nettype wire
