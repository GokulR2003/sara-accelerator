# Design Spec — Precision-Scalable MAC and Processing Element

**Project:** Self-Adaptive Reconfigurable Systolic AI Accelerator
**Sub-project:** 1 of 8 — Precision-Scalable MAC + PE
**Date:** 2026-08-03
**Status:** Approved for implementation

---

## 1. Context and Scope

### 1.1 Parent project

An edge AI accelerator IP core targeting TinyML workloads (ECG classification,
wearable inference, smart cameras), implemented in synthesizable Verilog,
validated on FPGA (Intel Cyclone V), and taken through an open-source
RTL-to-GDSII flow on SKY130.

### 1.2 Why this is decomposed

The full project spans roughly 500 engineering hours across 35 weeks. Attempting
all seven originally-proposed contributions in parallel produces seven
incomplete features, none verified. Work is therefore sequenced into eight
sub-projects, each with its own spec, plan, and definition of done.

| # | Sub-project | Weeks |
|---|---|---|
| 0 | Toolchain, repo, CI, golden model | 1–2 |
| **1** | **Precision-scalable MAC + PE (this spec)** | **3–8** |
| 2 | Reconfigurable array + controller | 9–14 |
| 3 | Memory subsystem + host interface | 15–18 |
| 4 | Adaptive precision controller | 19–21 |
| 5 | FPGA implementation | 22–25 |
| 6 | ASIC RTL-to-GDSII | 26–30 |
| 7 | Paper and documentation | 28–35 |

### 1.3 Explicitly out of scope

Deferred to future work, cited as extensions in the paper, **not** implemented:

- Approximate multiplier modes
- Activation/weight compression engine
- SPI, AXI-Lite, Wishbone interfaces (UART only)
- 8×8 array configuration
- INT6 precision (see §3.1 — architecturally unjustifiable)

Hooks are left in the RTL where deferred features would attach (§5.9), so the
paper's future-work claims are backed by visible structure rather than assertion.

### 1.4 Conditional scope: concurrent error detection

Prior work in `GokulR2003/zero-dsp-ced-fpga` implements modulo-9 residue
checking for pipelined FIR and MAC circuits on Cyclone IV E. That approach is
directly applicable here, and residue checking is cheap in area.

It is **not** on this sub-project's critical path, because residue checking a
*precision-scalable* MAC is materially harder than checking a fixed-width one —
the residue relationship differs per mode, and the W4A4 case checks four
independent products rather than one. That difficulty is also what would make it
publishable rather than derivative.

**Decision point: end of week 8.** If M2 completes on schedule, concurrent error
detection is added as a second contribution. If not, it stays future work. The
decision is scheduled rather than left open, so it cannot quietly consume
contingency.

The prior repository is a **reference to study, not a foundation to build on** —
it is heavily AI-assisted work whose residue checker must be re-derived and
understood before reuse. Any reuse is cited explicitly in the paper.

---

## 2. Dataflow: Output-Stationary

### 2.1 The choice is forced, not preferred

Sub-word decomposition splits an 8×8 signed multiply into four 4×4 sub-products:

```
A·B = (aH·bH << 8) + (aH·bL << 4) + (aL·bH << 4) + (aL·bL)
```

In INT8 mode the four sub-multipliers ("bricks") cooperate on one product. In
INT4 mode they compute four independent products. The question that determines
the dataflow is: **where do those four INT4 products go?**

**Output-stationary:** PE(i,j) owns output element `C[i][j]` and streams the `k`
index. The four INT4 products are four consecutive `k`-steps of the *same* dot
product, so they sum into the *same* accumulator via a 4-input reduction.
One accumulator, no mode-dependent plumbing, 4× throughput.

**Weight-stationary (TPU-style):** the PE holds a weight, so INT4 mode requires
four different weights per PE, growing a local weight file. The partial-sum
chain through the array then carries a value whose meaning changes with
precision mode, and places a wide adder chain on the critical path.

**Decision: output-stationary.** Secondary benefit — partial sums never leave
the PE, eliminating the psum bus entirely (less switching, shorter critical
path).

### 2.2 Consequence: gating vs skipping

In output-stationary dataflow, operands must march every cycle so downstream PEs
receive them on schedule. **A PE cannot skip a cycle without desynchronizing its
neighbors.** This is provable from the dataflow, not a design compromise.

Zero-handling therefore splits into two distinct mechanisms, reported separately:

| Tier | Mechanism | Scope | Saves cycles? | Saves power? | Sparsity type |
|---|---|---|---|---|---|
| **1** | Zero-**gating** | Per-brick | No | Yes | Unstructured |
| **2** | Zero-**skipping** | Per-wavefront | **Yes** | Yes | Structured |

Tier 1 is implemented in this sub-project. Tier 2 (controller advances the whole
array past an all-zero `k`-slice) belongs to sub-project 2.

Conflating these is a common defect in the literature: papers claim Tier 2's
latency benefit while implementing Tier 1. This design implements both and
measures them independently.

---

## 3. Precision Modes

### 3.1 INT6 is removed

Six bits splits as 4+2, so an INT6×INT6 product still requires all four bricks
to cooperate — **1× throughput, identical to INT8**. It costs mode-decode logic,
a third verification axis, and a results-table column, and returns only a few
percent of switching power. Removed.

### 3.2 Replaced by W4A8 mixed precision

TinyML models quantize weights more aggressively than activations, because
activations are more sensitive to quantization error. `W4A8` falls out of the
same decomposition for free:

```
A8 · W4 = (aH·W << 4) + (aL·W)      -- two bricks per product
```

| Mode | `mode[1:0]` | Bricks/MAC | MACs/cycle | Motivation |
|---|---|---|---|---|
| W8A8 | `2'b00` | 4 | **1×** | Baseline accuracy, unpruned layers |
| W4A8 | `2'b01` | 2 | **2×** | Standard TinyML quantization |
| W4A4 | `2'b10` | 1 | **4×** | Aggressive / QAT-trained layers |
| — | `2'b11` | — | — | Reserved; decodes as W8A8 |

Three distinct throughput points, each justified by real quantization practice.

---

## 4. MAC Datapath (`mac_precision`)

### 4.1 The brick primitive

```verilog
(* multstyle = "logic" *)
module mult_brick (
  input  [3:0]        a, b,
  input               a_signed, b_signed,
  output signed [9:0] p
);
```

Per-operand signedness control is required because W8A8 decomposition needs all
four sign combinations simultaneously:

| Sub-product | Signedness |
|---|---|
| `aH·bH` | signed × signed |
| `aH·bL` | signed × unsigned |
| `aL·bH` | unsigned × signed |
| `aL·bL` | unsigned × unsigned |

Implementation extends each 4-bit operand to 5-bit signed under control of its
flag, then multiplies. Output is **10 bits** though the true range needs 9; the
extra wire costs nothing and removes a truncation proof obligation.

The `multstyle = "logic"` attribute prevents Quartus from absorbing the brick
into a Cyclone V hardened DSP block. Without it, FPGA results measure Intel's
multiplier rather than this architecture, and do not correlate with SKY130.

### 4.2 Operand routing

```
   a_in[15:0]  w_in[15:0]   mode[1:0]
       │           │            │
       ▼           ▼            ▼
  ┌──────────────────────────────────┐
  │  OPERAND ROUTER  +  ZERO DETECT  │   S1
  └───┬──────┬──────┬──────┬─────────┘
      ▼      ▼      ▼      ▼
    [B0]   [B1]   [B2]   [B3]        four 4×4 bricks
      │      │      │      │
   ═══╪══════╪══════╪══════╪═══      pipeline register
      │      │      │      │
    <<0   <<0/4  <<0/4  <<0/4/8      shift mux (static per mode)   S2
      └──────┴───┬──┴──────┘
                 ▼
          4-input adder tree (18b)
                 ▼
        ┌────► accumulator add (24b) ────┐
        │              ▼                  │
        │        saturate + ovf           │
        │              ▼                  │
        └──────  ACC register  ───────────┘
                       ▼
                  acc_out[23:0]
```

| Mode | B0 | B1 | B2 | B3 |
|---|---|---|---|---|
| **W8A8** | `aL·bL` (u,u) `<<0` | `aL·bH` (u,s) `<<4` | `aH·bL` (s,u) `<<4` | `aH·bH` (s,s) `<<8` |
| **W4A8** | `a0L·w0` (u,s) `<<0` | `a0H·w0` (s,s) `<<4` | `a1L·w1` (u,s) `<<0` | `a1H·w1` (s,s) `<<4` |
| **W4A4** | `a0·w0` (s,s) `<<0` | `a1·w1` (s,s) `<<0` | `a2·w2` (s,s) `<<0` | `a3·w3` (s,s) `<<0` |

In rows 2 and 3 the products are consecutive `k`-steps of the same dot product,
so summing them in the adder tree is arithmetically correct.

### 4.3 Recombination cost

Shift amounts are few and **statically determined by mode**: B0 never shifts,
B1 and B2 need a 2:1 mux, B3 needs 3:1. No barrel shifter, no dynamic alignment.
This is why the design is cheaper than a general bit-composable multiplier.
Measured area overhead versus a fixed INT8 MAC is a paper result.

### 4.4 Bit widths

| Signal | Width | Reasoning |
|---|---|---|
| `a_in`, `w_in` | 16 | 1×8b, or 2×8b + 2×4b, or 4×4b depending on mode |
| brick product | 10, signed | Covers all four sign combinations losslessly |
| adder tree out | 18, signed | `B3<<8` reaches bit 17; true W8A8 range is 16b |
| accumulator | **24, signed, saturating** | 16b product + 8b headroom ⇒ K ≤ 256 safe |

### 4.5 Pipeline

Two stages initially: **S1** = route + multiply, **S2** = shift + reduce +
accumulate + saturate. S2 is the long path (adder tree + 24-bit adder +
saturation).

Depth is a parameter. **Whether S2 needs splitting is a post-synthesis decision
driven by the STA report, not a guess made during design.**

### 4.6 Interface

```verilog
module mac_precision #(
  parameter ACC_W = 24
)(
  input                    clk,
  input                    rst_n,
  input      [1:0]         mode,
  input      [15:0]        a_in,
  input      [15:0]        w_in,
  input                    valid_in,
  input                    acc_clr,
  output     [ACC_W-1:0]   acc_out,
  output                   acc_ovf,
  output                   active_o
);
```

`active_o` feeds utilization counters. Observability is designed in, not
retrofitted — measured gating rate and PE utilization are both paper figures.

---

## 5. Processing Element (`pe`)

### 5.1 Structure

```
              w_in[15:0]
                  │
                  ▼
          ┌───────────────┐
          │ w_transit_reg │──────────────► w_out (to PE below)
          └───────┬───────┘
                  │
   a_in     ┌─────┴──── lane zero-detect ───┐
  [15:0]    │      (4× NOR4 per operand)    │
     │      │                               │
     ▼      │                        gate[3:0] (per brick)
 ┌────────┐ │                               │
 │a_trans │─┼──────► a_out (to right)       │
 │  _reg  │ │                               │
 └────┬───┘ │                               │
      │     │                               ▼
      └─────┴──────► AND-gate operand isolation
                              │
                              ▼
              ┌───────────────────────────┐
              │   mac_precision (§4)      │
              └───────────┬───────────────┘
                          │
      acc_from_above ──►[2:1 mux]──► ACC reg ──► acc_to_below
                              ▲
                          shift_en
```

### 5.2 Two register layers, distinct roles

**Transit registers** (`a_transit_reg`, `w_transit_reg`) are clocked
unconditionally. Array correctness depends on data arriving on schedule; these
can never be gated. Their switching is the irreducible cost of systolic
dataflow.

**Brick operands** are derived combinationally from the transit register outputs
and may be gated.

### 5.3 Operand isolation: force-to-zero

Gated brick operands are forced to zero by AND gates (16 gates per PE, no
flops, no added pipeline stage).

The alternative — holding previous operand values via a gated register — would
require a **third** register layer: 32 flops per PE, 512 across a 4×4 array.
Force-to-zero captures most of the benefit because **runs of consecutive zeros
hold the multiplier inputs at zero anyway**, producing no toggling after the
first cycle. Isolated zeros cost two toggles versus zero, but a toggle was due
on the next non-zero operand regardless, so marginal loss is small.

`PE_GATE_STYLE` parameter retains the hold variant. Measuring both is an
optional additional paper figure if schedule allows.

### 5.4 Per-brick zero gating

The zero mask is **lane-wise** — four NOR4 gates per operand, eight per PE —
generated locally from transit register outputs. Regenerating locally is cheaper
than carrying the mask through the array (8 gates < 8 flops) and adds no wires
to the systolic bus.

Because the mask is per-nibble, gating is **per-brick, not per-PE**:

| Mode | Gating granularity |
|---|---|
| W8A8 | Whole PE (all four bricks together) |
| W4A8 | Brick pair |
| W4A4 | **Individual brick** |

Whole-PE gating would require all four lanes zero to save anything — a far rarer
event. This granularity is most of the difference between a modest and a
substantial power result.

### 5.5 Result readout: vertical shift chain

Output-stationary strands 16 results in 16 accumulators. Parallel readout needs
384 wires, impossible under a Tiny Tapeout 8-pin output budget.

Accumulators therefore double as a shift register down each column, reusing the
existing north–south adjacency. One 24-bit 2:1 mux per PE:

```verilog
acc_next = shift_en ? acc_from_above : (acc + sum);
```

Four cycles drains a 4×4 array to 4×24b at the bottom edge; an edge serializer
narrows it to the pin budget. Scales to 8×8 without redesign.

### 5.6 Clock gating

**`if (en) q <= d;` does not produce a clock gate.** Yosys synthesizes it as a
feedback multiplexer: the flop is clocked every cycle and no clock power is
saved. Clock power is typically 30–40% of dynamic power in a flop-heavy design.
Reporting "clock gating" while having synthesized this is a common and
detectable defect.

Real gating requires explicit ICG instantiation behind a portable wrapper:

```verilog
module clock_gate #(parameter USE_ICG = 1) (
  input clk, input en, input test_en, output gclk
);
generate if (USE_ICG) begin : g_icg
  sky130_fd_sc_hd__dlclkp_1 u_icg (.CLK(clk), .GATE(en | test_en), .GCLK(gclk));
end else begin : g_bypass
  assign gclk = clk;              // FPGA path: rely on register CE
end endgenerate
endmodule
```

`USE_ICG = 0` for Cyclone V — gated clocks fight the FPGA clock tree, and
Quartus infers clock enables correctly. `USE_ICG = 1` for OpenLane. `test_en`
forces the clock on during scan.

Gated domains in the PE: the **accumulator bank** (idle, draining, or fully
zero-gated) and the **MAC S1 pipeline register**.

### 5.7 Design contract: quasi-static mode

`mode[1:0]` is broadcast from the controller and registered locally per PE. It
changes **only at tile boundaries, with a pipeline flush between** — never
mid-tile. Precision is a per-layer decision, so this costs nothing in practice
and eliminates the class of bugs where operands from two precision modes coexist
in the pipeline. Asserted in the testbench.

### 5.8 Interface

```verilog
module pe #(
  parameter ACC_W = 24,
  parameter USE_ICG = 1,
  parameter PE_GATE_STYLE = 0     // 0 = force-to-zero, 1 = hold
)(
  input                  clk, rst_n,
  input      [1:0]       mode,
  input                  valid_in,
  input                  acc_clr,
  input                  shift_en,
  input                  test_en,

  input      [15:0]      a_in,             // from left
  input      [15:0]      w_in,             // from above
  input  [ACC_W-1:0]     acc_from_above,

  output     [15:0]      a_out,            // to right
  output     [15:0]      w_out,            // to below
  output [ACC_W-1:0]     acc_to_below,

  output     [3:0]       brick_active,     // feeds utilization counters
  output                 acc_ovf
);
```

### 5.9 Deferred-feature hooks

Fault detection is not implemented in this sub-project, and is subject to the
week-8 decision in §1.4. The PE is structured to admit it without redesign
either way: transit registers are the natural insertion point for parity or a
residue check, and `shift_en` already provides a bypass path around a dead PE.

This matters for the paper regardless of the decision. "The architecture admits
X, which we leave to future work" is a credible claim when the hook is visibly
present in the RTL, and an empty one when it is not.

---

## 6. Verification

### 6.1 Environment

> **Superseded during implementation (2026-08-17).** cocotb was removed. Its
> prebuilt Windows VPI module is MSVC-built and will not load into either
> available simulator here, and writing a second suite purely for CI would mean
> two things to keep in step.
>
> **What was built instead:** the golden model — the genuinely valuable part —
> stays in Python and generates test vectors. The testbenches are plain Verilog
> that apply those vectors and compare. One suite runs under **ModelSim**
> locally and **Icarus** in CI, and both produce identical results. The
> comparison below is retained because its reasoning about UVM still holds.

The original analysis, which selected cocotb:

| | cocotb + Icarus | Pure Verilog TB | SystemVerilog / UVM |
|---|---|---|---|
| Learning curve | Low (Python) | Medium | Very high |
| Golden model | numpy, directly | Pre-generated hex | DPI-C or SV |
| Exhaustive testing | A `for` loop | Awkward | Awkward |
| Open-source support | Full | Full | **None** |

UVM is unavailable regardless — no open-source simulator supports it.

**Known setup risk:** the installed Python is 3.14, likely ahead of cocotb wheel
support. A pinned **Python 3.11 or 3.12 virtualenv** is expected to be required.
Resolve in week 1 deliberately rather than week 6 by surprise.

### 6.2 Golden model

`golden/mac_model.py` implements the exact arithmetic — sub-word decomposition,
all four sign combinations, 24-bit saturation. Every test level checks against
it, and it later serves as reference for FPGA and post-layout gate-level
results.

**Written before the RTL.** It is the executable specification, and writing it
first surfaces the sign-extension questions while they are cheap to answer.

### 6.3 Test levels

**L0 — `mult_brick`: exhaustive and complete.**
4b × 4b × 4 signedness combinations = **1,024 cases**. Every possible input.
This module is *proven*, not sampled.

**L1 — `mac_precision`: exhaustive per mode.**
- W8A8: all **65,536** operand pairs — complete coverage of the signed
  decomposition, the hardest part of the design.
- W4A8 / W4A4: exhaustive per lane, plus randomized cross-lane combinations.
- Accumulation: random K-length streams versus the Python accumulator, including
  sequences engineered to saturate in both directions.

Exhaustive input-space coverage of an 8×8 signed multiplier is a claim that
survives review. It is available here only because the operands are small.

**L2 — `pe`: property-based.**

> For any stimulus, accumulator output with zero-gating **enabled** must be
> bit-identical to the same stimulus with gating **disabled**.

Gating is a power optimization and must be functionally invisible. This single
property catches nearly every gating defect — wrong lane masks, off-by-one
enables, incorrectly gated accumulator writes. Run under randomized sparsity
from 0% to 100%.

Also covered: transit-register timing, shift-chain drain ordering, and the
quasi-static mode contract (§5.7).

**L3 — array level:** sub-project 2.

### 6.4 Lint

```bash
verilator --lint-only -Wall --top-module pe rtl/**/*.v
```

Run on every commit, **zero warnings required**. Implicit bit-width mismatch is
the most common defect in beginner Verilog, produces silently wrong hardware
that simulates correctly, and is caught here for free.

### 6.5 Coverage matrix

| Axis | Bins |
|---|---|
| Precision mode | W8A8, W4A8, W4A4 |
| Operand signs | ++, +−, −+, −−, zero |
| Zero density | 0%, 25%, 50%, 75%, 100% |
| Saturation | none, positive, negative |
| Accumulation length K | 1, 2, 16, 64, 256 |
| Gating | enabled, disabled |
| Mode transition | all 6 ordered pairs, with flush |

Reported as a percentage in the verification document. Gaps are findings.

### 6.6 CI

GitHub Actions runs lint plus the full cocotb regression on every push, with a
status badge on the README. `make regress` reproduces it locally.

### 6.7 Optional stretch — formal

SymbiYosys k-induction on the sequential properties (saturation never wraps,
gating equivalence holds for *all* traces rather than sampled ones) would
upgrade "tested" to "proved" and is a strong differentiator.

**Not on the critical path.** Attempt only if ahead of schedule around month 5.

---

## 7. Toolchain and Repository

### 7.1 Staged installation

| Phase | Tools | Path |
|---|---|---|
| M0 | Icarus, Verilator, Yosys, GTKWave, SymbiYosys | **OSS CAD Suite** (prebuilt Windows) |
| M0 | cocotb | pip into pinned Python 3.11/3.12 venv |
| Have | Quartus Prime 20.1 (Cyclone V) | installed |
| M5+ | OpenLane 2 / SKY130 | WSL2 (Ubuntu) + Docker Desktop |

OSS CAD Suite avoids building Verilator and Yosys from source on Windows. WSL2
and Docker are not installed until month 5, so a Docker problem cannot block
week 2.

### 7.2 Layout

```
D:\ASIC\
├── rtl/
│   ├── primitives/    mult_brick.v  clock_gate.v  sat_add.v
│   ├── mac/           mac_precision.v
│   ├── pe/            pe.v
│   ├── array/         (sub-project 2)
│   └── common/        defines.vh
├── golden/            mac_model.py
├── quantize/          precision_sweep.py  layer_sensitivity.py
├── tb/cocotb/         test_*.py  Makefile
├── syn/
│   ├── quartus/
│   └── yosys/
├── asic/openlane/
├── docs/
│   ├── superpowers/specs/
│   ├── architecture/
│   └── reports/
├── scripts/
├── .github/workflows/ ci.yml
├── Makefile
└── README.md
```

---

## 8. Schedule

| Milestone | Weeks | Output |
|---|---|---|
| M0 Foundation | 1–2 | Toolchain, repo, CI green, golden model, `mult_brick` exhaustive |
| M1 MAC | 3–5 | `mac_precision`, three modes exhaustively verified |
| M2 PE | 6–8 | `pe.v`, gating equivalence proven — **this sub-project done** |
| M3 Array | 9–14 | 4×4 reconfigurable array + controller, GEMM vs numpy |
| M4 Memory + host | 15–18 | Buffers, address generation, UART, end-to-end inference |
| M5 Adaptive controller | 19–21 | Runtime precision selection — novelty spotlight |
| M6 FPGA | 22–25 | Quartus ALM/Fmax/PowerPlay, Cyclone V demo |
| M7 ASIC | 26–30 | OpenLane SKY130 RTL-to-GDSII, DRC/LVS clean, PPA |
| M8 Paper + docs | 28–35 | Manuscript, submission, documentation |

### 8.1 Parallel tracks

Two workstreams run alongside the RTL milestones rather than blocking them:

**Literature survey, weeks 1–6.** Reading is low-focus work suited to evenings;
serializing it as a phase wastes the best weeks.

**Quantization and precision sweep (§9.4), weeks 3–10.** This is Python and ML
work, not RTL, so it does not compete with M1–M2 for the same kind of attention —
and switching between the two is a genuine productivity benefit when one is
blocked. It must complete before M5, because the per-layer sensitivity data *is*
the adaptive controller's policy.

M8 overlaps M7 by three weeks. Related Work and Architecture sections are
written at month 6 when there is much to describe and nothing yet to report.

**There is almost no slack.** If schedule slips, the sacrifice order is decided
now: first M5 degrades to compiler-static precision (weakening the paper), then
the array shrinks to 2×2.

---

## 9. Target Workload and Accuracy Evaluation

### 9.1 The model

`GokulR2003/ECG-DKS-Attention` — a lightweight CNN with Dynamic Kernel Switching
and self-attention, developed under the MeitY Chips-to-Startup programme.

| Property | Value |
|---|---|
| Dataset | MIT-BIH Arrhythmia Database |
| Beats | 99,443 (79,554 train / 19,889 test) |
| Input shape | (188, 1) |
| Classes | 5 — F, N, Q, S, V |
| Existing quantization | INT8 via TensorFlow Lite |

```
Input → DKS block (kernels 3/5/7, 64 filters) → Self-Attention (128)
      → Conv1D(128, k=5) + MaxPool → Conv1D(256, k=5) + MaxPool
      → GlobalAvgPool → Dense(256) → Softmax
```

### 9.2 Hardware/software partition

The accelerator executes GEMM-mapped layers only. Everything else runs on the
host. This is standard edge-NPU partitioning, stated explicitly so that
accelerator throughput is never misread as end-to-end inference throughput.

| On accelerator | On host |
|---|---|
| DKS convolutions (3/5/7) | Softmax |
| Conv1D 128, Conv1D 256 | Max-pooling, global average pooling |
| Dense 256 | Attention normalisation |
| Attention Q/K/V projections | Layer normalisation |

Approximate GEMM shapes after im2col (**estimates, to be confirmed in
sub-project 3**):

| Layer | M | K | N | MACs |
|---|---|---|---|---|
| DKS block | 64 | 3/5/7 | 188 | ~0.18 M |
| Conv1D 128 | 128 | 320 | ~94 | ~3.9 M |
| Conv1D 256 | 256 | 640 | ~47 | ~7.7 M |
| Dense 256 | 256 | 256 | 1 | ~0.07 M |
| **Total** | | | | **~13 M** |

### 9.3 The workload has enormous real-time margin — and that is the thesis

A 4×4 array delivers 16 MACs/cycle in W8A8 and 64 in W4A4. At ~13 M MACs per
inference and 50 MHz:

| Mode | Cycles | Latency @ 50 MHz | Inferences/s |
|---|---|---|---|
| W8A8 | ~810 k | ~16 ms | ~60 |
| W4A4 | ~203 k | ~4 ms | ~245 |

ECG arrhythmia detection needs roughly **one inference per heartbeat — about
1 Hz**. The design therefore delivers 60–245× more throughput than the
application requires.

That surplus is the entire argument for this architecture. Excess throughput has
no value in a wearable; converting it into energy savings does. Precision
scaling, zero-gating, and clock gating are the mechanisms that perform the
conversion. This framing should open the paper's introduction — it motivates
every design decision that follows.

### 9.4 Precision sweep

`quantize/precision_sweep.py` performs post-training fake quantization at W8A8,
W4A8, and W4A4, producing:

1. **Whole-model accuracy per precision mode** — the paper figure that answers
   "what does W4A4 cost you?"
2. **Per-layer sensitivity analysis** — which layers tolerate W4A4 and which
   require W8A8.

Output (2) is dual-purpose: it is a paper figure *and* it is the policy the
adaptive precision controller implements in sub-project 4. The software analysis
and the hardware mechanism are derived from the same data.

### 9.5 Metrics: the dataset is severely imbalanced

Normal beats are **87.6%** of the data. Plain accuracy is misleading — a
classifier that always predicts N scores 87.6%. Reported metrics are therefore:

- **Macro-F1** as the headline number
- Per-class precision and recall, with **F (0.8%)** and **S (2.8%)** called out
- Full confusion matrix

### 9.6 Evaluation protocol: state it honestly

MIT-BIH admits two protocols. **Intra-patient** (random beat split) allows beats
from the same patient into both train and test, and substantially overstates
performance. **Inter-patient** (AAMI / de Chazal split) separates patients and is
the rigorous standard. Reviewers in biomedical signal processing check this.

Whichever protocol the model used **must be stated explicitly**. It is not a
blocker for this work: this is a hardware paper, and the claim is the
**degradation in accuracy across precision modes**, which is a delta and is
robust to protocol choice. Absolute accuracy is context; the delta is the result.
Saying so plainly in the methodology pre-empts the obvious objection.

### 9.7 Two levels of adaptivity

Dynamic Kernel Switching selects among 3/5/7 kernels at runtime. Different kernel
sizes produce different GEMM shapes, which is precisely what the reconfigurable
array adapts to. The model's runtime adaptivity and the hardware's runtime
adaptivity are the same idea at two levels of the stack.

This is the strongest available reading of "self-adaptive" in the project title,
and it is only available because the workload is the author's own model.

---

## 10. Research Positioning

Precision-scalable MAC design is prior art. Claiming otherwise invites
rejection. The defensible contributions are:

1. **Open, reproducible PPA on an open PDK.** No published SKY130 numbers exist
   for a precision-scalable systolic array with a released, runnable flow.
   Reproducibility is a citable contribution in its own right.
2. **Runtime self-adaptive precision selection in hardware**, driven by observed
   data statistics rather than set statically by a compiler. Underexplored at
   edge scale. This is the paper's spotlight (sub-project 4).
3. **Edge-scale co-design** — precision scaling, zero-gating, and clock gating
   characterized *together*, with interaction effects measured. Most published
   work isolates one mechanism.
4. **End-to-end validation on a real clinical workload** — accuracy, latency,
   and energy per inference measured on MIT-BIH arrhythmia classification rather
   than on synthetic GEMM. Most accelerator papers at this scale report only
   microbenchmarks.

Prior art to position against: Bit Fusion (ISCA'18), BitBlade (DAC'19), DVAFS
(DATE'17), Envision (ISSCC'17), Stripes (MICRO'16), Loom (DAC'18), Eyeriss
(JSSC'17), SCNN (ISCA'17), Cnvlutin (ISCA'16), Gemmini (DAC'21).

### 10.1 Self-citation obligations

Two of the author's own repositories feed this work and **must be cited
explicitly**, with the boundary of new contribution drawn clearly:

- `GokulR2003/ECG-DKS-Attention` — supplies the target model and the accuracy
  baseline. The model is prior work; its quantization to sub-8-bit precision and
  its mapping to this accelerator are new.
- `GokulR2003/zero-dsp-ced-fpga` — supplies the residue-checking approach, if
  §1.4's week-8 decision brings concurrent error detection into scope. The
  fixed-width residue checker is prior work; extending it across precision modes
  would be new.

Undisclosed reuse of one's own prior work is a research-integrity problem, not a
stylistic one. Disclosed reuse is ordinary and expected.

Target venue: IEEE regional or student-track conference (MWSCAS, ISCAS,
VLSID, TENCON, iSES). The MeitY C2S provenance of the ECG model is worth
mentioning in the acknowledgements.

---

## 11. Definition of Done

Binary and checkable. **Status as of 2026-08-17:**

- [x] `mult_brick` — **1,024 / 1,024** exhaustive cases pass
- [x] `mac_precision` W8A8 — **65,536 / 65,536** operand pairs pass
- [x] `mac_precision` W4A8, W4A4 — per-lane exhaustive + randomised cross-lane
- [x] Accumulation and saturation — K-streams vs golden, both saturation
      directions, run per-step *and* back-to-back at full throughput
- [x] `pe` — gating-equivalence passes at 0/25/50/75/100% sparsity, with a
      negative control confirming gating actually fires (400/400 cycles)
- [x] Mode-transition contract, all 6 ordered pairs
- [x] `verilator --lint-only -Wall` — **zero warnings**
- [x] Yosys → SKY130 — **1,344 cells, 107 flops, zero latches (asserted)**
- [x] Quartus → Cyclone V — **197 ALMs, 116.58 MHz, 0 / 87 DSP blocks**
- [x] Coverage matrix — **29 / 29 bins = 100%**
- [x] GitHub Actions CI green — lint, golden, coverage, synthesis, simulate
- [ ] `docs/architecture/` interface tables and block diagrams — **carried
      forward to M3**, where they are extracted from this spec alongside the
      array documentation

**Totals: 90,688 checks, 0 errors**, reproduced identically under two
independent simulators (ModelSim locally, Icarus in CI).

This list is also the skeleton of the verification report. Measured PPA is in
[`docs/reports/area-baseline.md`](../../reports/area-baseline.md); coverage is in
[`docs/reports/coverage.md`](../../reports/coverage.md).

### 11.1 Parallel quantization track (weeks 3–10)

- [ ] ECG model reproduced and FP32 baseline macro-F1 confirmed
- [ ] Evaluation protocol identified and documented (intra- vs inter-patient)
- [ ] Fake-quantized accuracy at W8A8, W4A8, W4A4 — macro-F1, per-class recall,
      confusion matrix
- [ ] Per-layer sensitivity table produced (which layers tolerate W4A4)
- [ ] GEMM shape table (§9.2) confirmed against the actual model, replacing
      the current estimates
- [ ] MAC-count and latency estimates (§9.3) recomputed from measured shapes

### 11.2 Scheduled decision, end of week 8

- [ ] Concurrent error detection (§1.4): **in scope** or **future work** —
      decided, recorded, and not revisited
