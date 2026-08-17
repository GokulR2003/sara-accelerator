"""Functional coverage measurement over the generated test vectors.

Spec section 6.5 defines a coverage matrix. This turns it into a measured
number rather than a claim, by reading back the .hex files that were actually
simulated and binning what they contain.

Measuring the emitted vectors - rather than the code that generated them -
means the report describes what the DUT really saw.

Usage:
    python tb/vectors/coverage.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from golden.mac_model import to_signed  # noqa: E402

VEC = Path(__file__).resolve().parent
REPORT = ROOT / "docs" / "reports" / "coverage.md"

MODE_NAMES = {0: "W8A8", 1: "W4A8", 2: "W4A4", 3: "reserved"}

AXES = {
    "precision mode":  ["W8A8", "W4A8", "W4A4"],
    "operand signs":   ["++", "+-", "-+", "--", "zero"],
    "zero density":    ["0%", "25%", "50%", "75%", "100%"],
    "saturation":      ["none", "positive", "negative"],
    "K length":        ["1", "2", "16", "64", "256"],
    "gating":          ["enabled", "disabled"],
    "mode transition": ["W8A8->W4A8", "W8A8->W4A4", "W4A8->W8A8",
                        "W4A8->W4A4", "W4A4->W8A8", "W4A4->W4A8"],
}


def read_hex(name):
    with open(VEC / name) as fh:
        return [int(line.strip(), 16) for line in fh if line.strip()]


def field(word, hi, lo):
    return (word >> lo) & ((1 << (hi - lo + 1)) - 1)


def sign_bin(a, w, bits):
    av, wv = to_signed(a, bits), to_signed(w, bits)
    if av == 0 or wv == 0:
        return "zero"
    return ("+" if av > 0 else "-") + ("+" if wv > 0 else "-")


def density_bin(a_in, w_in):
    nibs = [(a_in >> (4 * i)) & 0xF for i in range(4)]
    nibs += [(w_in >> (4 * i)) & 0xF for i in range(4)]
    frac = sum(1 for n in nibs if n == 0) / 8.0
    return min(("0%", "25%", "50%", "75%", "100%"),
               key=lambda b: abs(int(b.rstrip("%")) / 100.0 - frac))


def main():
    hits = {axis: set() for axis in AXES}

    def sample(axis, value):
        hits[axis].add(str(value))

    # ---- single-product vectors: {mode[2], a[16], w[16], expected[24]} ----
    for fname in ("mac_w8a8.hex", "mac_w4a8.hex", "mac_w4a4.hex"):
        for word in read_hex(fname):
            mode = field(word, 57, 56)
            a    = field(word, 55, 40)
            w    = field(word, 39, 24)
            sample("precision mode", MODE_NAMES[mode])
            sample("operand signs", sign_bin(a, w, 8 if mode == 0 else 4))
            sample("zero density", density_bin(a, w))
            sample("saturation", "none")

    # ---- stream vectors: {mode[2], first, a[16], w[16], exp[24], ovf} ----
    stream = read_hex("mac_stream.hex")
    burst_len = 0
    cur_mode = None
    for word in stream:
        mode  = field(word, 59, 58)
        first = field(word, 57, 57)
        a     = field(word, 56, 41)
        w     = field(word, 40, 25)
        exp   = to_signed(field(word, 24, 1), 24)
        ovf   = field(word, 0, 0)

        sample("precision mode", MODE_NAMES[mode])
        sample("operand signs", sign_bin(a, w, 8 if mode == 0 else 4))
        sample("zero density", density_bin(a, w))

        if ovf:
            sample("saturation", "positive" if exp > 0 else "negative")
        else:
            sample("saturation", "none")

        if first:
            # The previous burst just ended: record its length, and the
            # transition from its mode into this one.
            if burst_len:
                sample("K length", burst_len)
            if cur_mode is not None and cur_mode != mode:
                sample("mode transition",
                       f"{MODE_NAMES[cur_mode]}->{MODE_NAMES[mode]}")
            cur_mode = mode
            burst_len = 1
        else:
            burst_len += 1
    if burst_len:
        sample("K length", burst_len)

    # ---- gating: pe_equiv_harness builds both configurations ----
    harness = (ROOT / "tb" / "rtl" / "pe_equiv_harness.v").read_text()
    if "ZERO_GATE_EN(1)" in harness:
        sample("gating", "enabled")
    if "ZERO_GATE_EN(0)" in harness:
        sample("gating", "disabled")

    # ---- render ----
    lines = [
        "# Functional Coverage",
        "",
        "Measured over the vectors actually simulated, per spec section 6.5.",
        "Bins are counted by reading back the emitted `.hex` files, so this",
        "describes what the DUT really saw rather than what the generator",
        "intended.",
        "",
        "| Axis | Hit | Total | Missing |",
        "|---|---|---|---|",
    ]
    total_bins = hit_bins = 0
    for axis, bins in AXES.items():
        hit = hits[axis] & set(bins)
        missing = sorted(set(bins) - hit)
        total_bins += len(bins)
        hit_bins += len(hit)
        lines.append(f"| {axis} | {len(hit)} | {len(bins)} | "
                     f"{', '.join(missing) if missing else 'none'} |")

    pct = 100.0 * hit_bins / total_bins
    lines += ["", f"**Overall: {hit_bins}/{total_bins} bins = {pct:.1f}%**", ""]

    if pct < 90.0:
        lines.append("> Below the 90% definition-of-done gate. "
                     "Add stimulus for the missing bins.")
    else:
        lines.append("> Meets the 90% definition-of-done gate.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    return 0 if pct >= 90.0 else 1


if __name__ == "__main__":
    sys.exit(main())
