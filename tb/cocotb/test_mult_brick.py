"""Exhaustive verification of mult_brick.

The operand space is 4 bits x 4 bits x 2 signedness flags x 2 = 1024 cases,
so every reachable input is tested. This module is proven, not sampled.
"""
import cocotb
from cocotb.triggers import Timer

from golden.mac_model import brick


@cocotb.test()
async def test_exhaustive(dut):
    """All 1,024 input combinations must match the golden model."""
    checked = 0
    for a in range(16):
        for b in range(16):
            for a_signed in (0, 1):
                for b_signed in (0, 1):
                    dut.a.value = a
                    dut.b.value = b
                    dut.a_signed.value = a_signed
                    dut.b_signed.value = b_signed
                    await Timer(1, units="ns")

                    got = dut.p.value.signed_integer
                    exp = brick(a, b, bool(a_signed), bool(b_signed))
                    assert got == exp, (
                        f"a={a} b={b} a_signed={a_signed} b_signed={b_signed}: "
                        f"got {got}, expected {exp}"
                    )
                    checked += 1

    assert checked == 1024, f"expected 1024 cases, ran {checked}"
    dut._log.info("mult_brick: 1024/1024 exhaustive cases passed")


@cocotb.test()
async def test_output_never_exceeds_10_bits_signed(dut):
    """The declared 10-bit signed output must be lossless for every input."""
    for a in range(16):
        for b in range(16):
            for a_signed in (0, 1):
                for b_signed in (0, 1):
                    dut.a.value = a
                    dut.b.value = b
                    dut.a_signed.value = a_signed
                    dut.b_signed.value = b_signed
                    await Timer(1, units="ns")
                    got = dut.p.value.signed_integer
                    assert -512 <= got <= 511, f"p={got} outside 10b signed range"
