"""Verification of the saturating adder.

Saturation is a correctness feature, not a nicety: a wrapping accumulator
turns a large positive activation sum into a large negative one and silently
corrupts a classification result.
"""
import random

import cocotb
from cocotb.triggers import Timer

from golden.mac_model import ACC_MAX, ACC_MIN, sat_add as golden_sat_add

ACC_W = 24
ADD_W = 18


def as_unsigned(val, bits):
    return val & ((1 << bits) - 1)


async def apply(dut, acc, addend):
    dut.acc.value = as_unsigned(acc, ACC_W)
    dut.addend.value = as_unsigned(addend, ADD_W)
    await Timer(1, units="ns")
    return dut.sum.value.signed_integer, int(dut.ovf.value)


@cocotb.test()
async def test_directed_corners(dut):
    """The cases that matter: exactly at, one past, and one short of saturation."""
    cases = [
        (0, 0),
        (0, 1),
        (0, -1),
        (ACC_MAX, 0),
        (ACC_MAX, 1),
        (ACC_MAX, (1 << (ADD_W - 1)) - 1),
        (ACC_MIN, 0),
        (ACC_MIN, -1),
        (ACC_MIN, -(1 << (ADD_W - 1))),
        (ACC_MAX - 5, 5),
        (ACC_MAX - 5, 6),
        (ACC_MIN + 5, -5),
        (ACC_MIN + 5, -6),
    ]
    for acc, addend in cases:
        got_sum, got_ovf = await apply(dut, acc, addend)
        exp_sum, exp_ovf = golden_sat_add(acc, addend)
        assert got_sum == exp_sum, f"acc={acc} addend={addend}: sum {got_sum} != {exp_sum}"
        assert got_ovf == int(exp_ovf), f"acc={acc} addend={addend}: ovf {got_ovf} != {exp_ovf}"


@cocotb.test()
async def test_addend_extremes_across_acc_range(dut):
    """Sweep the accumulator against both addend extremes and zero."""
    add_max = (1 << (ADD_W - 1)) - 1
    add_min = -(1 << (ADD_W - 1))
    for acc in range(ACC_MIN, ACC_MAX + 1, 65521):   # 65521 is prime: avoids aliasing
        for addend in (add_min, -1, 0, 1, add_max):
            got_sum, got_ovf = await apply(dut, acc, addend)
            exp_sum, exp_ovf = golden_sat_add(acc, addend)
            assert got_sum == exp_sum, f"acc={acc} addend={addend}"
            assert got_ovf == int(exp_ovf), f"acc={acc} addend={addend}"


@cocotb.test()
async def test_randomised(dut):
    random.seed(20260804)
    add_max = (1 << (ADD_W - 1)) - 1
    add_min = -(1 << (ADD_W - 1))
    for _ in range(5000):
        acc = random.randint(ACC_MIN, ACC_MAX)
        addend = random.randint(add_min, add_max)
        got_sum, got_ovf = await apply(dut, acc, addend)
        exp_sum, exp_ovf = golden_sat_add(acc, addend)
        assert got_sum == exp_sum, f"acc={acc} addend={addend}"
        assert got_ovf == int(exp_ovf), f"acc={acc} addend={addend}"


@cocotb.test()
async def test_never_wraps(dut):
    """The defining property: output stays inside the representable range."""
    random.seed(1)
    for _ in range(2000):
        acc = random.choice([ACC_MAX, ACC_MIN, ACC_MAX - 1, ACC_MIN + 1])
        addend = random.randint(-(1 << (ADD_W - 1)), (1 << (ADD_W - 1)) - 1)
        got_sum, _ = await apply(dut, acc, addend)
        assert ACC_MIN <= got_sum <= ACC_MAX
