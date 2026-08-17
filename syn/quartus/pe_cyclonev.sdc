# Timing constraints for the PE smoke-test.
#
# 20 ns (50 MHz) is a deliberately relaxed starting target. The purpose is to
# obtain a baseline Fmax, not to close timing - real closure happens at M6 with
# the full array.

create_clock -name clk -period 20.000 [get_ports clk]
derive_clock_uncertainty

# The PE is a leaf block; I/O timing against the outside world is not
# meaningful when characterising it in isolation.
set_false_path -from [get_ports {rst_n test_en}] -to [all_registers]
