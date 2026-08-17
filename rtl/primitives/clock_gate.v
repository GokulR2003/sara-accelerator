// Portable integrated clock gate.
//
// This module exists because `if (en) q <= d;` DOES NOT produce a clock gate.
// Yosys synthesises that as a feedback multiplexer: the flop is clocked every
// cycle and no clock power is saved. Clock power is typically 30-40% of
// dynamic power in a flop-heavy design, so the difference between this wrapper
// and a bare RTL enable is the difference between a power result worth
// publishing and one worth a shrug.
//
//   USE_ICG = 1  ASIC path. Instantiates the SKY130 latch-based clock gate.
//   USE_ICG = 0  FPGA and simulation path. Passes the clock through and relies
//                on the register clock-enable, which Quartus infers correctly.
//                Gated clocks on an FPGA fight the dedicated clock tree.
//
// test_en forces the clock on during scan shift, so gated domains remain
// controllable for DFT.
//
// Note: consumers keep their register enable expression in both configurations.
// Under USE_ICG=1 that enable is redundant with the gate and costs a small
// feedback mux. This is a deliberate trade of a little area for a single code
// path; quantify it in the Task 10 area report before optimising it away.

`default_nettype none

module clock_gate #(
  parameter USE_ICG = 1
)(
  input  wire clk,
  // verilator lint_off UNUSEDSIGNAL
  // en and test_en drive the ICG only when USE_ICG=1. In the bypass
  // configuration the consumer's register clock-enable performs the gating
  // instead, so these are legitimately dangling. The waiver is scoped to
  // exactly these two ports so it cannot mask a real dangling signal
  // elsewhere in the module.
  input  wire en,
  input  wire test_en,
  // verilator lint_on UNUSEDSIGNAL
  output wire gclk
);

  generate
    if (USE_ICG) begin : g_icg
      sky130_fd_sc_hd__dlclkp_1 u_icg (
        .CLK  (clk),
        .GATE (en | test_en),
        .GCLK (gclk)
      );
    end else begin : g_bypass
      assign gclk = clk;
    end
  endgenerate

endmodule

`default_nettype wire
