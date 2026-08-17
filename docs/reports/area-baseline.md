# PE Area and Timing Baseline

First synthesis data point for the precision-scalable PE, captured at the end
of M2 before any optimisation. Every later number is compared against this.

**Date:** 2026-08-17
**Configuration:** `ACC_W=24`, `USE_ICG=0`, `ZERO_GATE_EN=1`

---

## SKY130 — Yosys 0.67, generic mapping

| Metric | Value |
|---|---|
| Total cells (`pe`, including submodules) | **1,344** |
| Flip-flops | 107 (66 gated `$_DFFE_`, 41 plain `$_DFF_`) |
| `mac_precision` (local) | 562 cells |
| `sat_add` | 170 cells |
| `mult_brick` (each, ×4) | 144 cells |
| **Latches** | **0** — asserted, not merely observed |

Generic gate mapping only. Real standard-cell area arrives at M7 with the
SKY130 Liberty file and OpenLane.

### The flop count confirms a spec claim

The RTL instantiates 111 flip-flops. Synthesis produced **107**. The missing
four are exactly the constant shift-select bits: `sh_q0` is always `0` because
B0 never shifts, and `sh_q1`/`sh_q2` only ever take the values 0 or 1 so their
upper bit is constant.

This is independent evidence for spec §4.3's claim that recombination is cheap
*because the shift amounts are static per mode*. The synthesiser found and
removed the redundancy without being told.

### Implication for Tiny Tapeout

At ~1,344 cells per PE, a 4×4 array is roughly **21,500 cells**. A single Tiny
Tapeout tile is on the order of 1,000 cells, so a 4×4 array is a multi-tile
submission at minimum. This confirms the sizing warning recorded during
architecture review and should shape any tapeout plan.

---

## Cyclone V — Quartus Prime 20.1, 5CSEMA5F31C6

| Metric | Value |
|---|---|
| **ALMs** | **197** / 32,070 (< 1%) |
| Combinational ALUTs | 272 |
| Registers | 112 |
| **DSP blocks** | **0** / 87 — required, and achieved |
| Block memory bits | 0 |
| **Fmax (slow 1100 mV, 85 °C)** | **116.58 MHz** |
| Setup slack @ 20 ns target | **+11.422 ns** |
| Hold slack | +0.437 ns |
| Timing requirements met | Yes |

### Zero DSP blocks is the number that matters

Cyclone V has hardened variable-precision DSP blocks with a 9×9 mode, and
Quartus will absorb `mult_brick` into them given the chance. Had it done so,
the FPGA results would measure Intel's multiplier rather than this
architecture, and would no longer correlate with the SKY130 numbers at all.

The `(* multstyle = "logic" *)` attribute on `mult_brick` plus
`DSP_BLOCK_BALANCING "LOGIC ELEMENTS"` held. **This must be re-checked on every
future FPGA build.**

---

## Consequences for the design

### The 2-stage pipeline is sufficient — S2 does not need splitting

Spec §4.5 deliberately left pipeline depth as a post-synthesis decision rather
than a guess. Here is the data: at **116.58 MHz worst-case** against a 50 MHz
target, setup slack is **+11.4 ns** on a 20 ns period. The S2 path — shift-add
tree, 24-bit saturating adder, accumulator — is not the bottleneck anyone
feared.

**Decision: keep 2 stages.** Revisit only if the array-level clock tree at M3
erodes the margin.

### Array-level projections

| | 4×4 array | 8×8 array |
|---|---|---|
| ALMs (PE × N) | ~3,152 (10% of device) | ~12,608 (39%) |
| SKY130 cells | ~21,500 | ~86,000 |

An 8×8 array fits comfortably on the Cyclone V. The future extension recorded
in the spec is real, not aspirational.

### ECG workload, recalculated at measured Fmax

Spec §9.3 estimated latency at an assumed 50 MHz. At the measured 116.58 MHz,
with ~13 M MACs per inference:

| Mode | MACs/cycle (4×4) | Cycles | Latency | Inferences/s |
|---|---|---|---|---|
| W8A8 | 16 | ~810 k | **7.0 ms** | ~144 |
| W4A8 | 32 | ~405 k | **3.5 ms** | ~288 |
| W4A4 | 64 | ~203 k | **1.7 ms** | ~576 |

Arrhythmia detection needs roughly 1 inference/second. The design delivers
**144–576×** that. The real-time surplus that motivates the whole architecture
is larger than the spec assumed, which strengthens rather than weakens the
argument: there is even more headroom to trade for energy via precision
scaling and frequency reduction.

---

## Caveats

- `USE_ICG=0` in both flows, so the SKY130 ICG cell is not yet in the netlist.
  The redundant register enables that accompany the clock-gate wrapper are
  present in this build; their cost should be quantified before deciding
  whether to split the RTL into two code paths.
- Yosys uses generic gate mapping, not SKY130 standard cells. Cell count is
  indicative of complexity, not of area in µm².
- Quartus register count (112) differs slightly from Yosys (107). Different
  tools, different optimisation decisions. Neither is wrong.
