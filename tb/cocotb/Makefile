# One cocotb target per DUT, selected with TEST=<name>.
SIM           ?= icarus
TOPLEVEL_LANG ?= verilog

THIS_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
RTL      := $(THIS_DIR)../../rtl
TBRTL    := $(THIS_DIR)../rtl

# The golden model lives at the repo root, so tests can `import golden.*`.
export PYTHONPATH := $(THIS_DIR)../..

TEST ?= mult_brick

PRIMITIVES := $(RTL)/primitives/mult_brick.v \
              $(RTL)/primitives/sat_add.v \
              $(RTL)/primitives/clock_gate.v

ifeq ($(TEST),mult_brick)
  VERILOG_SOURCES = $(RTL)/primitives/mult_brick.v
  TOPLEVEL        = mult_brick
  MODULE          = test_mult_brick
endif

ifeq ($(TEST),sat_add)
  VERILOG_SOURCES = $(RTL)/primitives/sat_add.v
  TOPLEVEL        = sat_add
  MODULE          = test_sat_add
endif

ifeq ($(TEST),mac_precision)
  VERILOG_SOURCES = $(PRIMITIVES) $(RTL)/mac/mac_precision.v
  TOPLEVEL        = mac_precision
  MODULE          = test_mac_precision
endif

ifeq ($(TEST),pe)
  VERILOG_SOURCES = $(PRIMITIVES) $(RTL)/mac/mac_precision.v $(RTL)/pe/pe.v
  TOPLEVEL        = pe
  MODULE          = test_pe
endif

ifeq ($(TEST),pe_equiv)
  VERILOG_SOURCES = $(PRIMITIVES) $(RTL)/mac/mac_precision.v $(RTL)/pe/pe.v \
                    $(TBRTL)/pe_equiv_harness.v
  TOPLEVEL        = pe_equiv_harness
  MODULE          = test_pe_equiv
endif

# Keep build products separate so targets do not clobber each other.
SIM_BUILD := $(THIS_DIR)sim_build/$(TEST)

include $(shell cocotb-config --makefiles)/Makefile.sim
