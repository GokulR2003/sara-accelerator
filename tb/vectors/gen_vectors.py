"""Generate test vectors for the ModelSim testbenches from the golden model.

Why vectors rather than a self-checking testbench that recomputes the answer:
a testbench that reimplements the DUT's algorithm shares its misunderstandings,
so a wrong shared assumption passes silently. Here all the intelligence lives in
golden/mac_model.py - which is written from the spec, independently of the RTL -
and the Verilog testbenches are dumb apply-and-compare loops.

This is the local ModelSim path. CI on Linux runs the same golden model through
cocotb. Both check identical arithmetic.

Usage:
    python tb/vectors/gen_vectors.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from golden.mac_model import (  # noqa: E402
    MODE_W8A8, MODE_W4A8, MODE_W4A4,
    ACC_MAX, ACC_MIN,
    brick, tree_sum, sat_add, Accumulator,
)

OUT = Path(__file__).resolve().parent


def u(val, bits):
    """Two's-complement bit pattern of `val` in `bits` bits."""
    return val & ((1 << bits) - 1)


def pack(fields):
    """Pack [(value, width), ...] MSB-first into one integer."""
    word = 0
    for value, width in fields:
        word = (word << width) | u(value, width)
    return word


def write_hex(name, words, width_bits, note):
    """Write one hex word per line, zero-padded to the packed width."""
    digits = (width_bits + 3) // 4
    path = OUT / name
    with open(path, "w") as fh:
        for w in words:
            fh.write(f"{w:0{digits}x}\n")
    print(f"{name:28s} {len(words):>7d} vectors  {width_bits:>3d} bits  ({note})")
    return len(words)


# ---------------------------------------------------------------------------
# mult_brick: {a[4], b[4], a_signed, b_signed, p[10]} = 20 bits
# ---------------------------------------------------------------------------
def gen_mult_brick():
    words = []
    for a in range(16):
        for b in range(16):
            for a_s in (0, 1):
                for b_s in (0, 1):
                    p = brick(a, b, bool(a_s), bool(b_s))
                    words.append(pack([(a, 4), (b, 4), (a_s, 1), (b_s, 1), (p, 10)]))
    return write_hex("mult_brick.hex", words, 20, "exhaustive")


# ---------------------------------------------------------------------------
# sat_add: {acc[24], addend[18], sum[24], ovf} = 67 bits
# ---------------------------------------------------------------------------
def gen_sat_add():
    add_max = (1 << 17) - 1
    add_min = -(1 << 17)

    cases = [
        (0, 0), (0, 1), (0, -1),
        (ACC_MAX, 0), (ACC_MAX, 1), (ACC_MAX, add_max),
        (ACC_MIN, 0), (ACC_MIN, -1), (ACC_MIN, add_min),
        (ACC_MAX - 5, 5), (ACC_MAX - 5, 6),
        (ACC_MIN + 5, -5), (ACC_MIN + 5, -6),
    ]
    # Sweep the accumulator range against the addend extremes.
    for acc in range(ACC_MIN, ACC_MAX + 1, 65521):      # prime step, no aliasing
        for addend in (add_min, -1, 0, 1, add_max):
            cases.append((acc, addend))

    words = []
    for acc, addend in cases:
        s, ovf = sat_add(acc, addend)
        words.append(pack([(acc, 24), (addend, 18), (s, 24), (int(ovf), 1)]))
    return write_hex("sat_add.hex", words, 67, "corners + range sweep")


# ---------------------------------------------------------------------------
# mac_precision / pe combinational check.
# One product per vector, accumulator cleared each time.
# {mode[2], a_in[16], w_in[16], expected[24]} = 58 bits
# ---------------------------------------------------------------------------
def _mac_words(pairs):
    words = []
    for mode, a, w in pairs:
        expected = tree_sum(mode, a, w)
        words.append(pack([(mode, 2), (a, 16), (w, 16), (expected, 24)]))
    return words


def gen_mac_w8a8():
    pairs = [(MODE_W8A8, a, w) for a in range(256) for w in range(256)]
    return write_hex("mac_w8a8.hex", _mac_words(pairs), 58, "exhaustive 65,536")


def gen_mac_w4a8():
    pairs = [(MODE_W4A8, a0, w0) for a0 in range(256) for w0 in range(16)]
    # Both lanes driven together.
    import random
    rng = random.Random(4816)
    for _ in range(3000):
        a = (rng.randrange(256) << 8) | rng.randrange(256)
        w = (rng.randrange(16) << 4) | rng.randrange(16)
        pairs.append((MODE_W4A8, a, w))
    return write_hex("mac_w4a8.hex", _mac_words(pairs), 58, "lane exhaustive + cross")


def gen_mac_w4a4():
    pairs = [(MODE_W4A4, a, w) for a in range(16) for w in range(16)]
    import random
    rng = random.Random(4444)
    for _ in range(4000):
        pairs.append((MODE_W4A4, rng.randrange(1 << 16), rng.randrange(1 << 16)))
    return write_hex("mac_w4a4.hex", _mac_words(pairs), 58, "lane exhaustive + 4-lane")


# ---------------------------------------------------------------------------
# Accumulation streams: {mode[2], acc_clr, a_in[16], w_in[16], expected[24], ovf}
#  = 60 bits. expected is the accumulator value AFTER this step.
# ---------------------------------------------------------------------------
def gen_mac_stream():
    import random
    rng = random.Random(2026)
    words = []

    def emit(mode, a, w, first, model):
        model.step(mode, a, w)
        words.append(pack([
            (mode, 2), (int(first), 1), (a, 16), (w, 16),
            (model.value, 24), (int(model.ovf), 1),
        ]))

    for mode in (MODE_W8A8, MODE_W4A8, MODE_W4A4):
        for k in (1, 2, 16, 64, 256):
            model = Accumulator()
            model.clear()
            for step in range(k):
                emit(mode, rng.randrange(1 << 16), rng.randrange(1 << 16),
                     step == 0, model)

    # Directed saturation, both directions.
    for a, w in ((0x7F, 0x7F), (0x80, 0x7F)):
        model = Accumulator()
        model.clear()
        for step in range(700):
            emit(MODE_W8A8, a, w, step == 0, model)

    # Heavy sparsity so zero gating fires on most cycles.
    for mode in (MODE_W8A8, MODE_W4A8, MODE_W4A4):
        model = Accumulator()
        model.clear()
        for step in range(400):
            a = rng.choice([0, 0, rng.randrange(1 << 16)])
            w = rng.choice([0, 0, rng.randrange(1 << 16)])
            emit(mode, a, w, step == 0, model)

    return write_hex("mac_stream.hex", words, 60, "accumulation + saturation + sparse")


if __name__ == "__main__":
    print("Generating ModelSim vectors from golden/mac_model.py\n")
    total = 0
    total += gen_mult_brick()
    total += gen_sat_add()
    total += gen_mac_w8a8()
    total += gen_mac_w4a8()
    total += gen_mac_w4a4()
    total += gen_mac_stream()
    print(f"\n{total:,} vectors written to {OUT}")
