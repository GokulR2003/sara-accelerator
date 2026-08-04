"""Golden arithmetic model for the precision-scalable MAC.

This is the executable specification. The RTL is checked against it at every
level, and it later serves as the reference for FPGA and post-layout results.

Nothing here knows about Verilog, clocks, or pipelines - it is pure integer
arithmetic describing what the hardware must compute.
"""

MODE_W8A8 = 0
MODE_W4A8 = 1
MODE_W4A4 = 2

ACC_W = 24
ACC_MAX = (1 << (ACC_W - 1)) - 1     # 8388607
ACC_MIN = -(1 << (ACC_W - 1))        # -8388608

TREE_W = 18


def to_signed(val, bits):
    """Interpret the low `bits` of `val` as a two's-complement signed integer."""
    mask = (1 << bits) - 1
    val &= mask
    if val & (1 << (bits - 1)):
        val -= (1 << bits)
    return val


def brick(a, b, a_signed, b_signed):
    """One 4x4 multiplier with independent per-operand signedness.

    Each operand is extended to 5 bits signed - replicating the sign bit when
    signed, zero otherwise - then multiplied. The result always fits in 10 bits
    signed (verified range: -120 to 225).
    """
    av = to_signed(a, 4) if a_signed else (a & 0xF)
    bv = to_signed(b, 4) if b_signed else (b & 0xF)
    return av * bv


def _nibbles(val):
    """Split a 16-bit word into four nibbles, least significant first."""
    return [(val >> (4 * i)) & 0xF for i in range(4)]


def route(mode, a_in, w_in):
    """Return four (a, b, a_signed, b_signed, shift) tuples for B0..B3.

    The shift is the left-shift applied to that brick's product before the
    adder tree. Shifts are static per mode, which is why recombination is cheap.
    """
    a = _nibbles(a_in)
    w = _nibbles(w_in)

    if mode == MODE_W4A8:
        return [
            (a[0], w[0], False, True, 0),
            (a[1], w[0], True,  True, 4),
            (a[2], w[1], False, True, 0),
            (a[3], w[1], True,  True, 4),
        ]
    if mode == MODE_W4A4:
        return [
            (a[0], w[0], True, True, 0),
            (a[1], w[1], True, True, 0),
            (a[2], w[2], True, True, 0),
            (a[3], w[3], True, True, 0),
        ]
    # MODE_W8A8 and the reserved encoding 3.
    return [
        (a[0], w[0], False, False, 0),
        (a[0], w[1], False, True,  4),
        (a[1], w[0], True,  False, 4),
        (a[1], w[1], True,  True,  8),
    ]


def zero_mask(mode, a_in, w_in):
    """Per-brick gate flags, derived from nibble-wise zero detection.

    A flag is True only when that brick's product is provably zero, so gating
    can never change the arithmetic result.
    """
    a = _nibbles(a_in)
    w = _nibbles(w_in)
    az = [n == 0 for n in a]
    wz = [n == 0 for n in w]

    if mode == MODE_W4A8:
        lane0 = (az[0] and az[1]) or wz[0]
        lane1 = (az[2] and az[3]) or wz[1]
        return [lane0, lane0, lane1, lane1]
    if mode == MODE_W4A4:
        return [az[i] or wz[i] for i in range(4)]
    # W8A8: the whole PE gates together.
    whole = (az[0] and az[1]) or (wz[0] and wz[1])
    return [whole] * 4


def tree_sum(mode, a_in, w_in, gating=True):
    """The shift-add tree output for one cycle of operands.

    With `gating=False` every brick computes normally. With `gating=True`
    gated bricks contribute zero. The two must always agree - that is the
    property the PE equivalence test checks in hardware.
    """
    routed = route(mode, a_in, w_in)
    mask = zero_mask(mode, a_in, w_in) if gating else [False] * 4

    total = 0
    for i, (ba, bb, a_signed, b_signed, shift) in enumerate(routed):
        if mask[i]:
            continue
        total += brick(ba, bb, a_signed, b_signed) << shift
    return total


def sat_add(acc, addend):
    """Add with saturation to ACC_W bits signed.

    Returns (sum, overflowed).
    """
    raw = acc + addend
    if raw > ACC_MAX:
        return ACC_MAX, True
    if raw < ACC_MIN:
        return ACC_MIN, True
    return raw, False


class Accumulator:
    """Models one PE's accumulator across a stream of operands."""

    def __init__(self):
        self.value = 0
        self.ovf = False

    def clear(self):
        self.value = 0
        self.ovf = False

    def step(self, mode, a_in, w_in, gating=True):
        """Consume one cycle of operands and accumulate."""
        addend = tree_sum(mode, a_in, w_in, gating=gating)
        self.value, overflowed = sat_add(self.value, addend)
        self.ovf = self.ovf or overflowed
        return self.value
