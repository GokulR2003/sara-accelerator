# Design Spec — Reconfigurable Systolic Array and Controller

**Project:** Self-Adaptive Reconfigurable Systolic AI Accelerator
**Sub-project:** 2 of 8 — Array, controller, and Tier-2 zero-skipping (milestone M3)
**Date:** 2026-08-17
**Status:** Approved for implementation
**Predecessor:** [2026-08-03 — Precision-scalable MAC and PE](2026-08-03-precision-scalable-mac-pe-design.md) (complete: 90,688 checks, 0 errors)

---

## 1. Scope

### 1.1 What this builds

A P×P output-stationary systolic array of the verified PE, its controller, and
the Tier-2 zero-skipping engine — a working GEMM accelerator checked against
numpy.

| Component | Purpose |
|---|---|
| `skew_buffer` | Triangular delay network aligning operands at each PE |
| `systolic_array` | P×P PE mesh, skew instances, column drain chains |
| `array_controller` | FSM, tile sequencing, partial-tile masking |
| `k_sequencer` | Tier-2 skip engine — the sub-project's research contribution |
| `array_top` | Integration boundary for sub-project 3 (memory subsystem) |

### 1.2 Deferred, each with a measured number

These were analysed and declined. The numbers are what make them defensible as
limitations rather than omissions.

| Deferred | Measured value | Reason |
|---|---|---|
| Accumulator double-buffering | **4.0%** runtime | Costs +22% flops; likely energy-negative in a design whose thesis is energy |
| Runtime dimension remapping | **≤2.9%** | Not cleanly implementable in a 2-D output-stationary array (§2.4) |
| Runtime array-size switching | **~0** for this workload | Compile-time parameterisation delivers the honest claim instead |
| Runtime activation-sparsity detection | **~12%** yield | Tier-1 gating already exploits it for power (§5.2) |

### 1.3 Not in scope

Memory subsystem and address generation (sub-project 3), adaptive precision
control (sub-project 4), concurrent error detection (see §8.3).

---

## 2. Why "reconfigurable" means compile-time, not runtime

### 2.1 The original brief

The project brief specified runtime-selectable 2×2 / 4×4 / 8×8 array modes,
"scaling according to workload size." Mapping the target ECG model onto a 4×4
array shows this cannot be justified on performance grounds.

### 2.2 Per-layer utilisation, weighted by work

| Layer | M | K | N | MACs | Share | 4×4 utilisation |
|---|---|---|---|---|---|---|
| DKS block | 64 | 3–7 | 188 | 0.18 M | 1.4% | Poor — K is tiny |
| Conv1D 128 | 128 | 320 | 94 | 3.9 M | **30%** | Good |
| Conv1D 256 | 256 | 640 | 47 | 7.7 M | **59%** | Good |
| Dense 256 | 256 | 256 | 1 | 0.07 M | 0.5% | Poor — one column active |

**The two badly-utilised layers are 1.9% of the workload.** The two that map
cleanly are 89%. Leaving the poor cases unoptimised costs ≈2.9% of total
runtime.

### 2.3 Analysis discipline

Both figures in §2.2 were initially assessed *without* weighting by MAC count,
which made reconfiguration look valuable. Weighting reversed the conclusion.
Every performance claim in this spec is weighted before it is made.

### 2.4 Split-K is not implementable here

A 2-D systolic array provides two spatial dimensions plus time. GEMM needs
three, and output-stationary already spends them on M (rows), N (columns), and
K (time). Placing K on a column axis as well requires P independent A streams
instead of one per row — extra input bandwidth that destroys the operand reuse
the array exists to provide.

### 2.5 What is claimed instead

**Compile-time parameterisation.** `P` is a build-time parameter, verified at
2, 4, and 8, with PPA characterised at each size on both SKY130 and Cyclone V.
This is the reusability claim that matters for an IP core, it is truthful, and
it produces measured scaling curves rather than an assertion.

---

## 3. Array structure

### 3.1 Skew

Operands must reach PE(i,j) simultaneously. Injecting `A[i][k]` into row `i` at
time `k+i`, and `B[k][j]` into column `j` at time `k+j`, makes both arrive at
`t = k+i+j`. Verified by hand for P=2 across all four PEs.

Row `i` therefore needs `i` delay stages and column `j` needs `j`. Cost is
`P(P-1)/2` 16-bit registers per operand — 6 each at P=4, 192 flops total,
growing as P².

```
        B skew: col j delayed by j
         0     1     2     3
         │     │     │     │
  A skew ▼     ▼     ▼     ▼
row0 ─0─▶[0,0]▶[0,1]▶[0,2]▶[0,3]
         │     │     │     │
row1 ─1─▶[1,0]▶[1,1]▶[1,2]▶[1,3]
         │     │     │     │
row2 ─2─▶[2,0]▶[2,1]▶[2,2]▶[2,3]
         │     │     │     │
row3 ─3─▶[3,0]▶[3,1]▶[3,2]▶[3,3]
         │     │     │     │
         ▼     ▼     ▼     ▼      ← drain: P shifts down
      P × 24b at the bottom edge
```

`skew_buffer` is a separate module so sub-project 3 can replace it if the
memory subsystem produces pre-skewed streams.

### 3.2 Required change to verified RTL

The PE consumes `valid_in` and `acc_clr` but does not forward them. Each PE
needs them aligned with *its* operands at `t = k+i+j`, not at injection time.

**Add `valid_out` and `acc_clr_out` to `pe`**, registered in the existing
transit stage and propagated right alongside A. Because A and B are aligned by
construction, one control stream following A is sufficient; B needs none.

`mode` and `shift_en` remain broadcast — mode is quasi-static per predecessor
spec §5.7, and drain is global.

**The M2 regression is a gate on this change.** It must be re-run and stay at
90,688 checks / 0 errors before the new ports are used anywhere.

### 3.3 Parameterisation

`P` is compile-time, generate-loop instantiated, verified at 2, 4, 8. Edge
cases the generate must handle: row 0 and column 0 take zero skew stages, and
PE(0,j) has no neighbour above so its `acc_from_above` ties to zero.

---

## 4. Controller

### 4.1 Tile loop and cost

```
for m_tile in 0 .. ceil(M/P)-1:
  for n_tile in 0 .. ceil(N/P)-1:
      acc_clr; stream k = 0 .. K-1;  drain P cycles
```

Per tile: `K` useful + `2(P-1)` fill + 3 PE latency + `P` drain = **K + 13** at
P=4.

| Layer | Tiles | K | Cycles | Ideal | Overhead |
|---|---|---|---|---|---|
| Conv1D 256 | 768 | 640 | 501,504 | 491,520 | 2% |
| Conv1D 128 | 768 | 320 | 255,744 | 245,760 | 4% |
| DKS block | 752 | 3 | 12,032 | 2,256 | 433% |
| Dense 256 | 64 | 256 | 17,216 | 16,384 | 5% |
| **Total** | | | **786,496** | **755,920** | **4.0%** |

The DKS block's 433% costs 10 k cycles out of 786 k. This is the weighting trap
in one line.

Tile ordering is **n_tile innermost**, so consecutive tiles reuse the same A
rows. Sub-project 3 exploits this; M3 only establishes it.

### 4.2 FSM

```
IDLE ──start──▶ CONFIG ──▶ FILL ──▶ STREAM ──k done──▶ DRAIN
                                      ▲                   │
                                      └──more tiles───────┘
                                                          │
                                                     last tile
                                                          ▼
                                                        DONE
```

| State | Action |
|---|---|
| `CONFIG` | Latch M, N, K, mode; compute tile counts |
| `FILL` | `2(P-1)+3` cycles for the wavefront to reach PE(P-1,P-1) |
| `STREAM` | `valid=1`, `acc_clr` on first k, advance k via `k_sequencer` |
| `DRAIN` | `shift_en=1` for P cycles; `drain_valid` marks output |
| `DONE` | Pulse `done`, return to IDLE |

Counters: `k_cnt`, `n_tile_cnt`, `m_tile_cnt`.

### 4.3 Partial tiles

`M` and `N` are frequently not multiples of `P` — Conv1D 256 has N=47. The
controller rounds tile counts up and asserts a `partial_tile` lane mask so the
drain path discards padding. Getting this wrong silently corrupts the last tile
of most layers, so it has a dedicated test written before the feature.

### 4.4 Interface — sequencing separated from data

The controller emits indices and control, never data. The testbench supplies
operands in M3; sub-project 3's address generator replaces it without touching
the controller.

```verilog
module array_controller #(
  parameter P     = 4,
  parameter DIM_W = 16          // max M, N, K = 65535
)(
  input  wire              clk, rst_n,
  input  wire              start,
  input  wire [DIM_W-1:0]  cfg_m, cfg_n, cfg_k,
  input  wire [1:0]        cfg_mode,

  output wire [DIM_W-1:0]  k_idx,
  output wire [DIM_W-1:0]  m_tile_base, n_tile_base,

  output wire              valid, acc_clr, shift_en,
  output wire [1:0]        mode,
  output wire [P-1:0]      partial_mask,

  output wire              drain_valid,
  output wire              busy, done
);
```

---

## 5. Tier-2 zero-skipping

### 5.1 What can be skipped

At step `k` the array consumes `A[m_tile..+P][k]` and `B[k][n_tile..+P]`. Every
product is zero, and no accumulator changes, if **either** slice is entirely
zero. Only then can `k` be skipped without spending a cycle.

| Sparsity type | P(skippable), P=4 | at s=0.5 | at s=0.75 |
|---|---|---|---|
| Unstructured (per-element) | ≈ 2·s⁴ | **12%** | 32% |
| Structured (whole k-row of B pruned) | = s | **50%** | 75% |

Unstructured sparsity is nearly worthless to Tier-2: four independent zeros
must align. Structured sparsity converts one-for-one.

### 5.2 Each sparsity type gets the mechanism that fits it

| Sparsity | Origin | Structure | Mechanism | Saves |
|---|---|---|---|---|
| Activations | ReLU, ~50% zero | Unstructured | **Tier-1 per-brick gating** (built, verified M2) | Power |
| Weights | Channel pruning | Structured | **Tier-2 k-skipping** (this section) | **Cycles** |

This pairing is the project's core sparsity claim. It explains *why* two
mechanisms exist rather than presenting them as unrelated features.

### 5.3 Weighted benefit

Structured pruning on the Conv1D layers (89% of MACs):

| Pruning rate | Total cycles | Speedup |
|---|---|---|
| 0% (M3 baseline) | 786,496 | 1.00× |
| 50% | 407,872 | **1.93×** |
| 75% | 218,560 | **3.60×** |

Compared with everything deferred in §1.2 (≤4%), this is the lever.

### 5.4 Design: precomputed mask, not runtime detection

Runtime detection needs a lookahead buffer and P-way comparators, and would
mostly catch activation sparsity — 12% yield. Weight sparsity is static and
known before inference, so the decision is precomputed.

```verilog
module k_sequencer #(
  parameter DIM_W = 16,
  parameter W     = 8            // zeros skippable per cycle
)(
  input  wire              clk, rst_n,
  input  wire              start,
  input  wire              skip_en,      // 0 disables skipping, for A/B measurement
  input  wire [DIM_W-1:0]  k_total,
  input  wire [W-1:0]      mask_window,  // 1 = skippable
  output wire [DIM_W-1:0]  mask_addr,
  output wire [DIM_W-1:0]  k_idx,
  output wire              k_valid,
  output wire              k_done,
  output wire [DIM_W-1:0]  k_effective   // count actually issued
);
```

A priority encoder over a W-bit window finds the next non-zero `k` and jumps to
it, skipping up to W zeros per cycle. **The array and controller need no
changes** — the controller streams `k_effective` steps and takes `k_idx` from
the sequencer instead of a counter.

Storage is one bit per k: 640 bits for the largest layer.

`k_effective` is exported deliberately. **Measured speedup = k_total /
k_effective**, read from hardware rather than inferred.

### 5.5 Limitations, stated up front

1. **Weight sparsity only.** Activation sparsity is Tier-1's job.
2. **Requires k-granular structured pruning.** Unstructured collapses yield to ~12%.
3. **Window width W bounds skips per cycle.** Runs longer than W take multiple
   cycles — measured, not assumed.
4. **The accuracy cost of structured pruning is unmeasured.** This is a real
   external dependency on the quantisation track defined in the
   [predecessor spec §9.4](2026-08-03-precision-scalable-mac-pe-design.md).
   A 1.93× speedup costing 5 points of macro-F1 is not a win. **Speedup and
   accuracy must be published together.**

---

## 6. Verification

### 6.1 The testbench is a memory model, not a schedule driver

A testbench that computes skew timing and injects on the right cycles would
reimplement the dataflow it is checking, and any shared misunderstanding passes
silently.

Instead the testbench answers questions:

```
controller ──k_idx, m_tile_base, n_tile_base──▶ testbench
testbench  ──A[m..m+P][k], B[k][n..n+P]──────▶ array edge ports
                                                (hardware performs the skew)
array      ──drain output───────────────────▶ testbench collects
testbench  ──compare full C matrix───────────▶ numpy
```

The controller owns the schedule, `skew_buffer` owns the timing, numpy owns the
answer, the testbench owns none of them. It is a memory model — and the same
interface sub-project 3's address generator will implement, so this testbench
doubles as an executable specification for the next sub-project.

### 6.2 Golden model

`golden/gemm_model.py` — numpy GEMM wrapping the existing `mac_model`
arithmetic so quantisation, saturation, and the three precision modes stay
identical to what M2 verified. Emits `A.hex`, `B.hex`, `C_expected.hex`, a
config descriptor, and skip masks.

Matrices rather than per-cycle vectors: more compact, and it keeps the schedule
out of the data.

### 6.3 Test matrix

| # | Case | Catches |
|---|---|---|
| 1 | M=N=K=4, single tile | Basic dataflow, skew alignment |
| 2 | M=8, N=8, K=8 — four tiles | Tile sequencing, accumulator clear between tiles |
| 3 | M=6, N=7, K=5 — partial tiles | Padding-lane masking |
| 4 | K < P (K=2, P=4) | Fill/drain dominating; the DKS case |
| 5 | K=1 | Degenerate: single accumulate |
| 6 | All three precision modes | Mode propagation through the array |
| 7 | P = 2, 4, 8 | Generate-loop edge cases at both extremes |
| 8 | Skip masks 0/25/50/75% | `k_sequencer` correctness |
| 9 | Skip equivalence | The property in §6.4 |
| 10 | Skip negative control | Prevents #9 passing vacuously |
| 11 | Engineered saturation | Saturation survives tiling and drain |
| 12 | Realistic shape (M=64, K=320, N=16) | **Cycle measurement**, not correctness |

Tests 1–11 verify. Test 12 measures.

### 6.4 The two properties carrying the most weight

**Skip equivalence.** For any GEMM and any correct mask, the result with
`skip_en=1` must be bit-identical to `skip_en=0`. Skipping is a performance
optimisation; if it changes a number it is a bug. Identical in form to the
Tier-1 gating property proven in M2.

**Negative control.** If `k_effective == k_total` on a sparse input, the skip
engine is dead and every equivalence check passed for the wrong reason. The M2
equivalent reported 400/400 and earned its place.

### 6.5 Unit tests before integration

`skew_buffer` and `k_sequencer` get standalone testbenches first.
`k_sequencer` is a priority encoder over a sliding window — cheap to test
**exhaustively over all 2^W = 256 window patterns** against a Python reference,
and painful to debug inside a full array run.

### 6.6 Coverage — new axes

Extending the predecessor spec's §6.5 matrix; the existing seven axes remain.

| Axis | Bins |
|---|---|
| Array size P | 2, 4, 8 |
| Tile shape | single, multi, partial-M, partial-N, partial-both |
| K vs P | K<P, K=P, K>P |
| Sparsity | 0%, 25%, 50%, 75% |
| Skip enable | on, off |
| Skip run length | 1, 2..W, >W |

Same 90% gate.

### 6.7 PPA scaling

Synthesise at P = 2, 4, 8 on both flows:

| | Yosys / SKY130 | Quartus / Cyclone V |
|---|---|---|
| Cells / ALMs | yes | yes |
| Registers | yes | yes |
| Fmax | — | yes |
| DSP blocks | — | **must remain 0** |

Three points per curve. The question worth answering is whether area scales as
**P²** (PE count) or worse — the skew network is `P(P-1)/2` registers per
operand and grows faster. Superlinear scaling would be a genuine finding about
systolic scaling limits on an open PDK.

P=8 is 64 PEs ≈ 12,600 ALMs. Synthesis is slow at that size and should run once
at the end, not in the development loop.

---

## 7. Files

```
rtl/array/skew_buffer.v        Triangular delay network
rtl/array/systolic_array.v     P×P mesh + skew + drain chains (no FSM)
rtl/array/array_controller.v   FSM, tile sequencing, partial-tile masking
rtl/array/k_sequencer.v        Tier-2 skip engine
rtl/array/array_top.v          Integration boundary for sub-project 3
rtl/pe/pe.v                    MODIFIED: adds valid_out, acc_clr_out
golden/gemm_model.py           numpy GEMM + tiling + skip masks
tb/modelsim/tb_skew_buffer.v
tb/modelsim/tb_k_sequencer.v
tb/modelsim/tb_array.v         Full integration
docs/architecture/             Block diagrams, carried forward from M2
```

`systolic_array` holds no counters, so it can be driven by the controller, a
testbench, or anything sub-project 3 substitutes.

---

## 8. Schedule and risk

### 8.1 Weeks 9–14

| Week | Work |
|---|---|
| 9 | Golden GEMM model, `skew_buffer` + unit test, PE modification, **M2 regression gate** |
| 10 | `systolic_array` mesh, single-tile GEMM passing |
| 11 | `array_controller`, multi-tile and partial tiles |
| 12 | `k_sequencer`, skip integration, equivalence property |
| 13 | P sweep, coverage closure, PPA runs |
| 14 | `docs/architecture/` diagrams, slack |

Week 14 is deliberate slack. M3 carries more integration risk than M2, and the
overall schedule has none elsewhere.

### 8.2 Risks, highest first

1. **Systolic timing.** An off-by-one in skew gives a wrong answer with no
   obvious symptom. Mitigation: `skew_buffer` unit-tested standalone, then
   single-tile GEMM before anything multi-tile. Do not start week 11 until test
   #1 passes.
2. **The PE modification.** Two additive ports on a module with 90,688 passing
   checks. Mitigation: M2 regression is a gate, run before the new ports are
   used. If red, stop.
3. **Partial tiles.** Silent corruption of every layer's last tile. Mitigation:
   dedicated test written before the feature.
4. **External dependency.** Structured-pruning accuracy cost is unknown and
   Tier-2's value is conditional on it. Sits on the quantisation track in the
   predecessor spec §9.4 and must land before M5.

### 8.3 Concurrent error detection stays out

The predecessor spec §1.4 scheduled a week-8 decision on adding residue-based
CED. **Recommendation: not in M3.** CED is a PE-level change, and M3 already
modifies the PE once while depending on it staying verified. Revisit after M3
closes, when the PE is stable and the schedule position is known.

---

## 9. Definition of Done

- [ ] `skew_buffer` — delay depths verified for P = 2, 4, 8
- [ ] `k_sequencer` — exhaustive over all 256 window patterns vs Python reference
- [ ] GEMM vs numpy — all 12 test cases pass
- [ ] Partial tiles (M=6, N=7, K=5) correct, padding lanes discarded
- [ ] K < P and K = 1 degenerate cases correct
- [ ] All three precision modes correct through the array
- [ ] P = 2, 4, 8 all verified
- [ ] Skip equivalence — bit-identical with `skip_en` on and off
- [ ] Skip negative control fires (`k_effective < k_total` on sparse input)
- [ ] **M2 regression green — 90,688 checks, 0 errors**
- [ ] `verilator --lint-only -Wall` — zero warnings
- [ ] Coverage ≥ 90% including the six new axes
- [ ] GitHub Actions CI green
- [ ] PPA captured at P = 2, 4, 8 on both flows; **DSP blocks = 0 at every size**
- [ ] Measured speedup-vs-sparsity curve (0/25/50/75%) from hardware `k_effective`
- [ ] `docs/architecture/` block diagrams committed

This list is also the skeleton of the M3 verification report.
