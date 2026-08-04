"""Tests for the golden arithmetic model.

The model is the executable specification for the RTL, so it is itself
brute-force checked against plain Python integer arithmetic.
"""
import pytest

from golden.mac_model import (
    MODE_W8A8, MODE_W4A8, MODE_W4A4,
    ACC_MAX, ACC_MIN,
    to_signed, brick, tree_sum, sat_add, zero_mask, Accumulator,
)


def test_to_signed():
    assert to_signed(0x7F, 8) == 127
    assert to_signed(0x80, 8) == -128
    assert to_signed(0xFF, 8) == -1
    assert to_signed(0x8, 4) == -8
    assert to_signed(0x7, 4) == 7


def test_brick_signedness():
    # 0b1000 is 8 unsigned, -8 signed.
    assert brick(0b1000, 0b0001, False, False) == 8
    assert brick(0b1000, 0b0001, True, False) == -8
    assert brick(0b1000, 0b1000, True, True) == 64
    assert brick(0b1111, 0b1111, False, False) == 225


def test_brick_output_fits_10_bits_signed():
    lo, hi = 0, 0
    for a in range(16):
        for b in range(16):
            for asg in (False, True):
                for bsg in (False, True):
                    p = brick(a, b, asg, bsg)
                    lo, hi = min(lo, p), max(hi, p)
    assert lo >= -512 and hi <= 511, f"brick range [{lo},{hi}] exceeds 10b signed"


def test_w8a8_decomposition_exhaustive():
    """All 65,536 operand pairs must equal plain signed multiplication."""
    for a in range(256):
        for w in range(256):
            expected = to_signed(a, 8) * to_signed(w, 8)
            assert tree_sum(MODE_W8A8, a, w) == expected, f"a={a} w={w}"


def test_w4a8_decomposition_exhaustive():
    """Both lanes, all operand values."""
    for a0 in range(256):
        for w0 in range(16):
            got = tree_sum(MODE_W4A8, a0, w0)
            assert got == to_signed(a0, 8) * to_signed(w0, 4)
    # Both lanes active simultaneously.
    for a0 in range(0, 256, 7):
        for a1 in range(0, 256, 11):
            for w0 in range(16):
                for w1 in range(16):
                    a_in = (a1 << 8) | a0
                    w_in = (w1 << 4) | w0
                    expected = (to_signed(a0, 8) * to_signed(w0, 4)
                                + to_signed(a1, 8) * to_signed(w1, 4))
                    assert tree_sum(MODE_W4A8, a_in, w_in) == expected


def test_w4a4_decomposition_exhaustive():
    for a in range(16):
        for w in range(16):
            assert tree_sum(MODE_W4A4, a, w) == to_signed(a, 4) * to_signed(w, 4)
    # Four lanes at once.
    for a0 in range(16):
        for w0 in range(16):
            a_in = (a0 << 12) | (a0 << 8) | (a0 << 4) | a0
            w_in = (w0 << 12) | (w0 << 8) | (w0 << 4) | w0
            assert tree_sum(MODE_W4A4, a_in, w_in) == 4 * to_signed(a0, 4) * to_signed(w0, 4)


def test_reserved_mode_decodes_as_w8a8():
    for a in (0, 1, 0x7F, 0x80, 0xFF):
        for w in (0, 1, 0x7F, 0x80, 0xFF):
            assert tree_sum(3, a, w) == tree_sum(MODE_W8A8, a, w)


@pytest.mark.parametrize("mode", [MODE_W8A8, MODE_W4A8, MODE_W4A4])
def test_gating_is_functionally_invisible(mode):
    """Gating is a power optimisation. It must never change the result."""
    for a in range(0, 65536, 397):
        for w in range(0, 65536, 401):
            assert tree_sum(mode, a, w, gating=True) == tree_sum(mode, a, w, gating=False)


def test_zero_mask_only_fires_when_product_is_zero():
    """A gated brick must contribute zero, or gating would corrupt the result."""
    from golden.mac_model import route
    for mode in (MODE_W8A8, MODE_W4A8, MODE_W4A4):
        for a in range(0, 65536, 313):
            for w in range(0, 65536, 317):
                mask = zero_mask(mode, a, w)
                for i, (ba, bb, asg, bsg, _sh) in enumerate(route(mode, a, w)):
                    if mask[i]:
                        assert brick(ba, bb, asg, bsg) == 0


def test_saturation():
    assert sat_add(ACC_MAX, 1) == (ACC_MAX, True)
    assert sat_add(ACC_MIN, -1) == (ACC_MIN, True)
    assert sat_add(0, 100) == (100, False)
    assert sat_add(ACC_MAX - 5, 5) == (ACC_MAX, False)
    assert sat_add(ACC_MAX - 5, 6) == (ACC_MAX, True)


def test_accumulator_sequence():
    acc = Accumulator()
    acc.clear()
    total = 0
    for k in range(64):
        a, w = (k * 7) & 0xFF, (k * 13) & 0xFF
        acc.step(MODE_W8A8, a, w)
        total += to_signed(a, 8) * to_signed(w, 8)
    assert acc.value == total
    assert acc.ovf is False


def test_accumulator_saturates_positive():
    acc = Accumulator()
    acc.clear()
    # 127 * 127 = 16129 per step; 8388607 / 16129 ~= 520 steps to saturate.
    for _ in range(1000):
        acc.step(MODE_W8A8, 127, 127)
    assert acc.value == ACC_MAX
    assert acc.ovf is True


def test_accumulator_saturates_negative():
    acc = Accumulator()
    acc.clear()
    # 0x80 = -128, 0x7F = 127 -> -16256 per step.
    for _ in range(1000):
        acc.step(MODE_W8A8, 0x80, 0x7F)
    assert acc.value == ACC_MIN
    assert acc.ovf is True
