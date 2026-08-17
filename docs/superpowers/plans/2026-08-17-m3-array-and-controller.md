# M3: Systolic Array and Controller Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a P×P output-stationary systolic array of the verified PE, its controller, and the Tier-2 zero-skipping engine — a working GEMM accelerator checked against numpy.

**Architecture:** A triangular skew network aligns operands so PE(i,j) receives both at `t = k+i+j`. The controller emits indices and control but never data, so the M3 testbench and M4's address generator implement the same interface. Tier-2 skipping lives in one isolated module that walks a precomputed sparsity mask, leaving the array and controller unchanged.

**Tech Stack:** Verilog-2001, ModelSim ASE (local) and Icarus (CI), Verilator lint, Yosys/SKY130 and Quartus/Cyclone V synthesis, Python 3.12 + numpy golden model.

**Spec:** [2026-08-17-systolic-array-controller-design.md](../specs/2026-08-17-systolic-array-controller-design.md)

## Global Constraints

- **Verilog-2001 synthesizable subset only.** No SystemVerilog. Icarus and Yosys are the targets.
- **No vendor IP or primitives.** Same RTL maps to Cyclone V and SKY130.
- **`` `default_nettype none `` at the top of every RTL file, `` `default_nettype wire `` at the bottom.**
- **All ports explicitly `wire` or `reg` typed.**
- **`P` is compile-time**, verified at 2, 4, 8. `ACC_W = 24`. Operand width 16.
- **`W` (skip window) is a parameter**, default 8.
- **Mode encoding:** `2'b00`=W8A8, `2'b01`=W4A8, `2'b10`=W4A4, `2'b11` reserved (decodes W8A8).
- **`USE_ICG=0` for all simulation.** `USE_ICG=1` instantiates a SKY130 cell no simulator here has.
- **Zero warnings from `verilator --lint-only -Wall`.** Not few. Zero.
- **The M2 regression is a gate.** 90,688 checks / 0 errors must hold after the PE change.
- **Every task ends with a commit.**

## Verified Before Writing

These were confirmed in Python before being committed to this plan:

- **Skew schedule.** `A[i][k]` injected into row `i` at `k+i`, `B[k][j]` into column `j` at `k+j`, gives PE(i,j) index `t-i-j` on both operands. Checked against numpy for M=4..16, N=4..9, K=1..13, P=2/4/8 including partial tiles — **0 mismatches**.
- **`k_sequencer`.** Priority encoder over a sliding W-bit window emits exactly the non-skippable indices. Checked on 2,000 random masks and **exhaustively over all 256 W=8 window patterns** — 0 mismatches.
- **Window-width cost.** At K=640: 50% sparsity needs 318 cycles at W=8 vs 316 ideal; 75% needs 160 vs 141; 90% needs 104 vs 49.

## Existing Toolchain

| Purpose | Command |
|---|---|
| Lint | `bash scripts/lint.sh` |
| Local simulation | `bash scripts/msim.sh [target]` |
| CI simulation | `bash scripts/isim.sh [target]` |
| Full regression | `bash scripts/regress.sh` |
| Yosys | `yosys syn/yosys/synth_sky130.ys` |
| Quartus | `cd syn/quartus && quartus_map pe_cyclonev && quartus_fit … && quartus_sta …` |

PATH needs `/c/oss-cad-suite/bin:/c/oss-cad-suite/lib`. ModelSim is at `/d/intelFPGA/18.1/modelsim_ase/win32aloem`. Quartus is at `/d/Modelsim20.1/quartus/bin64`.

New simulation targets are registered by adding entries to `scripts/sources.sh`, which both runners share.

## File Structure

| File | Responsibility |
|---|---|
| `golden/gemm_model.py` | numpy GEMM over existing `mac_model` arithmetic, tiling, skip masks |
| `golden/test_gemm_model.py` | pytest for the model itself |
| `rtl/array/skew_buffer.v` | Lane `i` delayed by `i` cycles. Pure timing. |
| `rtl/array/systolic_array.v` | P×P mesh + skew + drain chains. No counters. |
| `rtl/array/k_sequencer.v` | Tier-2 skip engine |
| `rtl/array/array_controller.v` | FSM, tile sequencing, partial-tile masking |
| `rtl/array/array_top.v` | Integration boundary for M4 |
| `rtl/pe/pe.v` | **Modified**: adds `valid_out`, `acc_clr_out` |
| `tb/modelsim/tb_skew_buffer.v` | Unit |
| `tb/modelsim/tb_k_sequencer.v` | Unit, exhaustive |
| `tb/modelsim/tb_array.v` | Integration, testbench-as-memory-model |
| `tb/vectors/gen_gemm_vectors.py` | Emits matrices, masks, configs |

---

## Task 1: Golden GEMM model

**Files:**
- Create: `golden/gemm_model.py`
- Test: `golden/test_gemm_model.py`

**Interfaces:**
- Consumes: `golden.mac_model` — `MODE_W8A8`, `MODE_W4A8`, `MODE_W4A4`, `to_signed`, `tree_sum`, `sat_add`, `Accumulator`
- Produces:
  - `gemm(A, B, mode, mask=None) -> np.ndarray` — int64 result matrix
  - `tile_count(dim, P) -> int` — `ceil(dim/P)`
  - `systolic_schedule(M, N, K, P) -> list[(t, i, j, k)]` — reference schedule
  - `make_mask(K, sparsity, rng, clustered=False) -> list[int]` — 1 = skippable
  - `apply_mask_to_B(B, mask) -> np.ndarray` — zeroes masked k-rows so the mask is *correct by construction*
  - `k_sequencer_ref(mask, W) -> (list[int], int)` — `(emitted_k, cycles)`

- [ ] **Step 1: Write the failing test**

Create `golden/test_gemm_model.py`:

```python
"""Tests for the GEMM golden model.

The model is the reference the RTL is checked against, so it is itself
checked against plain numpy matrix multiplication.
"""
import numpy as np
import pytest

from golden.mac_model import MODE_W8A8, MODE_W4A8, MODE_W4A4, ACC_MAX, ACC_MIN
from golden.gemm_model import (
    gemm, tile_count, systolic_schedule, make_mask, apply_mask_to_B,
    k_sequencer_ref,
)


def test_tile_count():
    assert tile_count(4, 4) == 1
    assert tile_count(5, 4) == 2
    assert tile_count(47, 4) == 12
    assert tile_count(1, 4) == 1


@pytest.mark.parametrize("M,N,K", [(4, 4, 4), (8, 8, 8), (6, 7, 5), (16, 9, 13), (4, 4, 1)])
def test_gemm_matches_numpy_w8a8(M, N, K):
    rng = np.random.default_rng(1)
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))
    expected = A.astype(np.int64) @ B.astype(np.int64)
    assert np.array_equal(gemm(A, B, MODE_W8A8), expected)


def test_gemm_saturates():
    # 127*127 = 16129 per step; 8388607 / 16129 ~= 520 steps to saturate.
    A = np.full((1, 1000), 127)
    B = np.full((1000, 1), 127)
    assert gemm(A, B, MODE_W8A8)[0][0] == ACC_MAX

    A = np.full((1, 1000), -128)
    B = np.full((1000, 1), 127)
    assert gemm(A, B, MODE_W8A8)[0][0] == ACC_MIN


@pytest.mark.parametrize("P", [2, 4, 8])
@pytest.mark.parametrize("M,N,K", [(4, 4, 4), (6, 7, 5), (8, 8, 8)])
def test_systolic_schedule_reproduces_gemm(P, M, N, K):
    """The skew schedule must produce the same answer as direct multiplication.

    This is the property the RTL implements in hardware; proving it here first
    means an RTL failure is a wiring bug, not a dataflow misunderstanding.
    """
    rng = np.random.default_rng(2)
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))

    # Reconstruct C using only the schedule's (i,j,k) triples. If the schedule
    # is wrong, this disagrees with numpy.
    C = np.zeros((M, N), dtype=np.int64)
    for mt in range(0, M, P):
        for nt in range(0, N, P):
            for (t, i, j, k) in systolic_schedule(P, P, K, P):
                if mt + i < M and nt + j < N:
                    C[mt + i][nt + j] += int(A[mt + i][k]) * int(B[k][nt + j])

    assert np.array_equal(C, A.astype(np.int64) @ B.astype(np.int64))


def test_make_mask_density():
    rng = np.random.default_rng(3)
    mask = make_mask(1000, 0.5, rng)
    assert 0.45 < sum(mask) / 1000 < 0.55


def test_apply_mask_zeroes_the_right_rows():
    rng = np.random.default_rng(4)
    B = rng.integers(1, 128, (20, 5))       # deliberately no zeros
    mask = make_mask(20, 0.5, rng)
    Bm = apply_mask_to_B(B, mask)
    for k in range(20):
        if mask[k]:
            assert np.all(Bm[k] == 0), f"masked row {k} not zeroed"
        else:
            assert np.array_equal(Bm[k], B[k])


def test_masked_gemm_equals_unmasked_on_masked_B():
    """Skipping must be invisible: masked rows contribute nothing anyway."""
    rng = np.random.default_rng(5)
    A = rng.integers(-128, 128, (8, 40))
    B = rng.integers(-128, 128, (40, 8))
    mask = make_mask(40, 0.5, rng)
    Bm = apply_mask_to_B(B, mask)
    assert np.array_equal(gemm(A, Bm, MODE_W8A8), gemm(A, Bm, MODE_W8A8, mask=mask))


def test_k_sequencer_emits_exactly_the_unmasked_indices():
    rng = np.random.default_rng(6)
    for _ in range(500):
        K = int(rng.integers(1, 200))
        W = int(rng.choice([2, 4, 8, 16]))
        mask = make_mask(K, float(rng.random()), rng)
        emitted, _cycles = k_sequencer_ref(mask, W)
        assert emitted == [k for k in range(K) if mask[k] == 0]


def test_k_sequencer_exhaustive_w8():
    """All 256 window patterns. This is what the RTL unit test mirrors."""
    for pat in range(256):
        mask = [(pat >> i) & 1 for i in range(8)]
        emitted, _ = k_sequencer_ref(mask, 8)
        assert emitted == [k for k in range(8) if mask[k] == 0]


def test_k_sequencer_cycles_bounded_by_window():
    """A run of Z skippable entries costs ceil(Z/W) cycles, never Z."""
    mask = [1] * 64
    _, cycles = k_sequencer_ref(mask, 8)
    assert cycles == 8


@pytest.mark.parametrize("mode", [MODE_W8A8, MODE_W4A8, MODE_W4A4])
def test_gemm_runs_in_all_modes(mode):
    rng = np.random.default_rng(7)
    A = rng.integers(0, 15, (4, 8))
    B = rng.integers(0, 15, (8, 4))
    C = gemm(A, B, mode)
    assert C.shape == (4, 4)
    assert C.dtype == np.int64
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
./.venv/Scripts/python.exe -m pytest golden/test_gemm_model.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'golden.gemm_model'`

- [ ] **Step 3: Write the model**

Create `golden/gemm_model.py`:

```python
"""Golden GEMM model for the systolic array.

Wraps the M2 arithmetic in golden/mac_model.py so quantisation, saturation,
and the three precision modes stay bit-identical to what was already verified.
Nothing here knows about clocks or registers - it describes what the array
must compute, and the schedule it must compute it on.
"""
import math

import numpy as np

from golden.mac_model import (
    MODE_W8A8, MODE_W4A8, MODE_W4A4,
    ACC_MAX, ACC_MIN,
    sat_add,
)


def tile_count(dim, P):
    """Number of P-wide tiles needed to cover `dim`, rounding up."""
    return int(math.ceil(dim / float(P)))


def gemm(A, B, mode, mask=None):
    """Saturating integer GEMM.

    `mask[k] == 1` marks k as skippable. Skipping is only ever valid when the
    corresponding slice is genuinely zero, so a correct mask cannot change the
    result - which is exactly the property the hardware must preserve.
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"inner dimensions disagree: {K} vs {K2}"

    C = np.zeros((M, N), dtype=np.int64)
    for m in range(M):
        for n in range(N):
            acc = 0
            for k in range(K):
                if mask is not None and mask[k]:
                    continue
                acc, _ovf = sat_add(acc, int(A[m][k]) * int(B[k][n]))
            C[m][n] = acc
    return C


def systolic_schedule(M, N, K, P):
    """The (time, row, col, k) tuples of the skewed output-stationary schedule.

    A[i][k] enters row i at time k+i and B[k][j] enters column j at time k+j,
    so both reach PE(i,j) at t = k+i+j. Verified against numpy for M=4..16,
    N=4..9, K=1..13, P=2/4/8 including partial tiles.
    """
    out = []
    for t in range(K + 2 * (P - 1)):
        for i in range(min(P, M)):
            for j in range(min(P, N)):
                k = t - i - j
                if 0 <= k < K:
                    out.append((t, i, j, k))
    return out


def make_mask(K, sparsity, rng, clustered=False):
    """Skip mask. 1 = skippable.

    `clustered=True` emits zeros in runs, modelling structured channel pruning
    where whole groups of k are removed together. Clustered masks are cheaper
    for the windowed sequencer than scattered ones, so both are measured.
    """
    if clustered:
        mask = [0] * K
        target = int(round(K * sparsity))
        placed = 0
        while placed < target:
            run = int(rng.integers(2, 9))
            start = int(rng.integers(0, max(1, K)))
            for k in range(start, min(K, start + run)):
                if mask[k] == 0 and placed < target:
                    mask[k] = 1
                    placed += 1
        return mask
    return [int(x) for x in (rng.random(K) < sparsity)]


def apply_mask_to_B(B, mask):
    """Zero every masked k-row of B, making the mask correct by construction.

    A mask that claims a slice is zero when it is not would silently corrupt
    results, so tests never hand-write masks - they derive B from the mask.
    """
    B = np.array(B, dtype=np.int64, copy=True)
    for k, skip in enumerate(mask):
        if skip:
            B[k, :] = 0
    return B


def k_sequencer_ref(mask, W):
    """Reference for rtl/array/k_sequencer.v.

    Scans a sliding W-bit window, emits the lowest non-skippable index in it,
    and jumps the whole window when every entry is skippable. Returns
    (emitted_k_indices, cycles_consumed).
    """
    K = len(mask)
    p = 0
    emitted = []
    cycles = 0
    while p < K:
        window = mask[p:p + W]
        cycles += 1
        first_zero = next((i for i, v in enumerate(window) if v == 0), None)
        if first_zero is None:
            p += len(window)
        else:
            emitted.append(p + first_zero)
            p += first_zero + 1
    return emitted, cycles
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
./.venv/Scripts/python.exe -m pytest golden/ -v
```

Expected: all pass, including the 15 existing `test_mac_model.py` tests.

- [ ] **Step 5: Commit**

```bash
git add golden/gemm_model.py golden/test_gemm_model.py
git commit -m "Add golden GEMM model with schedule and skip-mask reference"
```

### Amendment — review findings against the code above

Task review found three real defects in the Step 1 / Step 3 code as written. They were fixed during execution; the repository is authoritative. Recorded here so this plan does not mandate them again:

1. **`mode` was decorative in `gemm()`.** The arithmetic is correctly
   mode-independent — the array genuinely computes exact products of 4-bit
   operands in W4A4, so a plain integer GEMM is the right reference. The defect
   was that passing 8-bit operands with `MODE_W4A4` silently produced a
   reference the hardware can never match, since hardware sees only the low
   nibble. Fixed by **validating operand ranges per mode** and raising
   `ValueError` on violation.
2. **`test_gemm_runs_in_all_modes` asserted only shape and dtype** — a
   tautology that would pass against any implementation. Replaced with
   value-equality against numpy using in-range operands per mode, plus a test
   that out-of-range operands raise.
3. **`test_masked_gemm_equals_unmasked_on_masked_B` did not exercise the skip
   branch.** It compared masked-B-with-mask against masked-B-without-mask;
   since the rows were already zeroed, deleting the mask branch entirely would
   not have failed it. Rewritten to pass *unmasked* B with the mask and compare
   against masked B without, and to assert the two differ from the no-mask
   result so it cannot pass vacuously.

Also added coverage for `make_mask(clustered=True)`, which had none.

---

## Task 2: `skew_buffer`

**Files:**
- Create: `rtl/array/skew_buffer.v`
- Test: `tb/modelsim/tb_skew_buffer.v`
- Modify: `scripts/sources.sh`, `scripts/lint.sh`

**Interfaces:**
- Consumes: nothing
- Produces: `skew_buffer #(P, W) (clk, rst_n, din[P*W-1:0]) -> dout[P*W-1:0]`, lane `i` at `din[i*W +: W]` delayed by `i` cycles

Instantiated three times per array: 16-bit for A rows, 16-bit for B columns, 1-bit for each control signal travelling with A.

- [ ] **Step 1: Write the failing test**

Create `tb/modelsim/tb_skew_buffer.v`:

```verilog
// Verification of the triangular skew network.
//
// Lane i must be delayed by exactly i cycles. An off-by-one here produces a
// wrong GEMM result with no obvious symptom, which is why this is unit-tested
// standalone before any array exists.

`timescale 1ns/1ps

module tb_skew_buffer;

  localparam integer P = 4;
  localparam integer W = 16;

  reg              clk, rst_n;
  reg  [P*W-1:0]   din;
  wire [P*W-1:0]   dout;

  integer errors, checked, t, lane;
  reg [W-1:0] history [0:255];      // what was injected at each time
  reg [W-1:0] expected;

  skew_buffer #(.P(P), .W(W)) dut (
    .clk (clk), .rst_n (rst_n), .din (din), .dout (dout)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  initial begin
    errors = 0; checked = 0;
    rst_n = 1'b0; din = {P*W{1'b0}};
    repeat (5) @(negedge clk);
    rst_n = 1'b1;
    @(negedge clk);

    // Drive every lane with the same recognisable value each cycle, then
    // check lane i emerges i cycles late.
    //
    // Sample BEFORE advancing to the next negedge. No posedge has occurred
    // since din was driven, so the registers still hold what earlier edges
    // loaded and dout[lane] == history[t - lane] uniformly, with no special
    // case for lane 0. Sampling after the edge instead would make lane 0 and
    // lane 1 expect the same value, and the test could no longer tell a
    // one-register lane from a passthrough - which is the exact bug this
    // module must not have.
    for (t = 0; t < 64; t = t + 1) begin
      history[t] = t[W-1:0] + 16'h1000;   // never zero, so reset value differs
      for (lane = 0; lane < P; lane = lane + 1)
        din[lane*W +: W] = history[t];
      #1;                                 // let lane 0's combinational path settle

      for (lane = 0; lane < P; lane = lane + 1) begin
        if (t >= lane) begin
          expected = history[t - lane];
          checked  = checked + 1;
          if (dout[lane*W +: W] !== expected) begin
            errors = errors + 1;
            if (errors <= 10)
              $display("  MISMATCH t=%0d lane=%0d got=%h expected=%h",
                       t, lane, dout[lane*W +: W], expected);
          end
        end
      end
    end

    $display("RESULT tb_skew_buffer: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
  end

endmodule
```

- [ ] **Step 2: Register the target**

In `scripts/sources.sh`, add to the `SOURCES` map and to `ORDER`:

```bash
  [skew_buffer]="rtl/array/skew_buffer.v tb/modelsim/tb_skew_buffer.v"
```

```bash
ORDER=(mult_brick sat_add mac_precision mac_stream pe pe_equiv skew_buffer)
```

- [ ] **Step 3: Run the test to verify it fails**

```bash
bash scripts/msim.sh skew_buffer
```

Expected: FAIL — cannot find `rtl/array/skew_buffer.v`.

- [ ] **Step 4: Write the RTL**

Create `rtl/array/skew_buffer.v`:

```verilog
// Triangular skew network: lane i is delayed by i cycles.
//
// A systolic array requires both operands to reach PE(i,j) on the same cycle.
// Injecting A[i][k] into row i at time k+i and B[k][j] into column j at time
// k+j makes both arrive at t = k+i+j. This module produces those delays.
//
// Cost is P(P-1)/2 registers of width W - 6 at P=4 - and grows as P^2. It is
// the price of the operand reuse the array exists to provide.
//
// Instantiated three times per array: W=16 for A rows, W=16 for B columns,
// and W=1 for each control signal that must travel with A.

`default_nettype none

module skew_buffer #(
  parameter P = 4,
  parameter W = 16
)(
  input  wire            clk,
  input  wire            rst_n,
  input  wire [P*W-1:0]  din,
  output wire [P*W-1:0]  dout
);

  genvar i;
  generate
    for (i = 0; i < P; i = i + 1) begin : g_lane
      if (i == 0) begin : g_passthrough
        // Lane 0 needs no delay at all.
        assign dout[0 +: W] = din[0 +: W];
      end else begin : g_delay
        reg [W-1:0] pipe [0:i-1];
        integer n;

        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin
            for (n = 0; n < i; n = n + 1)
              pipe[n] <= {W{1'b0}};
          end else begin
            pipe[0] <= din[i*W +: W];
            for (n = 1; n < i; n = n + 1)
              pipe[n] <= pipe[n-1];
          end
        end

        assign dout[i*W +: W] = pipe[i-1];
      end
    end
  endgenerate

endmodule

`default_nettype wire
```

- [ ] **Step 5: Run the test to verify it passes**

```bash
bash scripts/msim.sh skew_buffer
```

Expected: `RESULT tb_skew_buffer: checked=250 errors=0` and `PASS`.

- [ ] **Step 6: Add to lint and verify clean**

In `scripts/lint.sh`, add to `TARGETS`:

```bash
  "skew_buffer||rtl/array/skew_buffer.v"
```

```bash
bash scripts/lint.sh
```

Expected: `LINT skew_buffer` with no warnings, `lint: clean`.

- [ ] **Step 7: Commit**

```bash
git add rtl/array/skew_buffer.v tb/modelsim/tb_skew_buffer.v scripts/sources.sh scripts/lint.sh
git commit -m "Add triangular skew buffer with per-lane delay verification"
```

---

## Task 3: PE modification and the M2 regression gate

**Files:**
- Modify: `rtl/pe/pe.v`

**Interfaces:**
- Consumes: existing `pe`
- Produces: `pe` gains two outputs — `valid_out`, `acc_clr_out` — carrying control one cycle behind their inputs, aligned with `a_out`

⚠️ **This modifies a module with 90,688 passing checks. The regression is a gate, not a formality.**

Each PE needs `valid` and `acc_clr` aligned with *its* operands at `t = k+i+j`, not at injection time. Propagating them alongside A achieves this for free: A and B are already aligned by construction, so one control stream following A suffices and B needs none.

- [ ] **Step 1: Establish the baseline before touching anything**

```bash
bash scripts/regress.sh
```

Expected: `modelsim: all targets PASS`, coverage 29/29. **Record the numbers.** If this is not green before the change, stop — you cannot attribute a later failure.

- [ ] **Step 2: Add the two ports**

In `rtl/pe/pe.v`, extend the port list. Replace:

```verilog
  output wire [3:0]       brick_active,
  output wire             acc_ovf
);
```

with:

```verilog
  output wire [3:0]       brick_active,
  output wire             acc_ovf,

  // Control propagates rightward alongside A. Each PE needs valid and
  // acc_clr aligned with its own operands at t = k+i+j, and because A and B
  // are aligned by construction, one control stream following A is enough -
  // B needs none of its own.
  output wire             valid_out,
  output wire             acc_clr_out
);
```

- [ ] **Step 3: Drive them from the existing transit registers**

`valid_q` and `acc_clr_q` already exist and already have the right one-cycle delay. Immediately after the existing `assign w_out = w_q;` line, add:

```verilog
  assign valid_out   = valid_q;
  assign acc_clr_out = acc_clr_q;
```

No new registers. No behavioural change to anything that existed before.

- [ ] **Step 4: Run the regression gate**

```bash
bash scripts/regress.sh
```

Expected: **identical to Step 1** — `modelsim: all targets PASS`, 90,688 checks, 0 errors, coverage 29/29.

If anything differs, revert and investigate. Do not proceed to Task 4.

- [ ] **Step 5: Verify lint is still clean**

```bash
bash scripts/lint.sh
```

Expected: `lint: clean`. New outputs that are driven and consumed nowhere yet will not trip `-Wall` because they are module outputs, not internal signals.

- [ ] **Step 6: Commit**

```bash
git add rtl/pe/pe.v
git commit -m "Propagate valid and acc_clr out of the PE for array assembly"
```

---

## Task 4: `systolic_array`

**Files:**
- Create: `rtl/array/systolic_array.v`
- Modify: `scripts/sources.sh`, `scripts/lint.sh`

**Interfaces:**
- Consumes: `pe`, `skew_buffer`
- Produces:

```verilog
systolic_array #(P=4, ACC_W=24, USE_ICG=1, ZERO_GATE_EN=1) (
  input  clk, rst_n, test_en,
  input  [1:0]         mode,
  input                valid_in, acc_clr_in, shift_en,
  input  [P*16-1:0]    a_in,        // lane i = a_in[i*16 +: 16], row i operand
  input  [P*16-1:0]    w_in,        // lane j = w_in[j*16 +: 16], column j operand
  output [P*ACC_W-1:0] drain_out,   // lane j = column j bottom edge
  output [P*P*4-1:0]   brick_active,
  output               acc_ovf_any
);
```

**Contract:** callers present *unskewed* operands — `a_in` lane `i` carries `A[m_tile+i][k]` and `w_in` lane `j` carries `B[k][n_tile+j]` for the same `k`. The module performs all skewing internally.

This module holds **no counters and no FSM**. That is what lets the controller, a testbench, or M4 drive it interchangeably.

- [ ] **Step 1: Write the RTL**

Create `rtl/array/systolic_array.v`:

```verilog
// P x P output-stationary systolic array.
//
// Callers present unskewed operands for a single k: lane i of a_in is
// A[m_tile+i][k], lane j of w_in is B[k][n_tile+j]. All skewing happens here,
// so no caller has to reason about systolic timing.
//
// Activations march left to right, weights march top to bottom, partial sums
// never move - which is why there is no psum bus. Control travels with A,
// because A and B are aligned by construction.
//
// Deliberately contains no counters and no FSM. Sequencing belongs to
// array_controller, which means a testbench or M4's address generator can
// drive this module identically.

`default_nettype none

module systolic_array #(
  parameter P            = 4,
  parameter ACC_W        = 24,
  parameter USE_ICG      = 1,
  parameter ZERO_GATE_EN = 1
)(
  input  wire                clk,
  input  wire                rst_n,
  input  wire                test_en,
  input  wire [1:0]          mode,
  input  wire                valid_in,
  input  wire                acc_clr_in,
  input  wire                shift_en,
  input  wire [P*16-1:0]     a_in,
  input  wire [P*16-1:0]     w_in,
  output wire [P*ACC_W-1:0]  drain_out,
  output wire [P*P*4-1:0]    brick_active,
  output wire                acc_ovf_any
);

  // -------------------------------------------------------------------
  // Skew. Row i delayed by i, column j delayed by j. Control follows A, so
  // it takes the same row-wise delays.
  // -------------------------------------------------------------------
  wire [P*16-1:0] a_skewed, w_skewed;
  wire [P-1:0]    valid_skewed, acc_clr_skewed;

  skew_buffer #(.P(P), .W(16)) u_skew_a (
    .clk (clk), .rst_n (rst_n), .din (a_in), .dout (a_skewed)
  );

  skew_buffer #(.P(P), .W(16)) u_skew_w (
    .clk (clk), .rst_n (rst_n), .din (w_in), .dout (w_skewed)
  );

  skew_buffer #(.P(P), .W(1)) u_skew_valid (
    .clk (clk), .rst_n (rst_n), .din ({P{valid_in}}), .dout (valid_skewed)
  );

  skew_buffer #(.P(P), .W(1)) u_skew_clr (
    .clk (clk), .rst_n (rst_n), .din ({P{acc_clr_in}}), .dout (acc_clr_skewed)
  );

  // -------------------------------------------------------------------
  // Mesh interconnect.
  //
  // a_h[i][0] is row i's injection point; a_h[i][j+1] is PE(i,j)'s output.
  // acc_v[0][j] is tied low because PE(0,j) has no neighbour above.
  // -------------------------------------------------------------------
  wire [15:0]      a_h   [0:P-1][0:P];
  wire             vld_h [0:P-1][0:P];
  wire             clr_h [0:P-1][0:P];
  wire [15:0]      w_v   [0:P][0:P-1];
  wire [ACC_W-1:0] acc_v [0:P][0:P-1];
  wire [P*P-1:0]   ovf_flat;

  genvar i, j;
  generate
    for (i = 0; i < P; i = i + 1) begin : g_row_inject
      assign a_h[i][0]   = a_skewed[i*16 +: 16];
      assign vld_h[i][0] = valid_skewed[i];
      assign clr_h[i][0] = acc_clr_skewed[i];
    end

    for (j = 0; j < P; j = j + 1) begin : g_col_inject
      assign w_v[0][j]   = w_skewed[j*16 +: 16];
      assign acc_v[0][j] = {ACC_W{1'b0}};
    end

    for (i = 0; i < P; i = i + 1) begin : g_row
      for (j = 0; j < P; j = j + 1) begin : g_col
        pe #(
          .ACC_W        (ACC_W),
          .USE_ICG      (USE_ICG),
          .ZERO_GATE_EN (ZERO_GATE_EN)
        ) u_pe (
          .clk            (clk),
          .rst_n          (rst_n),
          .test_en        (test_en),
          .mode           (mode),
          .valid_in       (vld_h[i][j]),
          .acc_clr        (clr_h[i][j]),
          .shift_en       (shift_en),
          .a_in           (a_h[i][j]),
          .w_in           (w_v[i][j]),
          .acc_from_above (acc_v[i][j]),
          .a_out          (a_h[i][j+1]),
          .w_out          (w_v[i+1][j]),
          .acc_to_below   (acc_v[i+1][j]),
          .brick_active   (brick_active[(i*P+j)*4 +: 4]),
          .acc_ovf        (ovf_flat[i*P+j]),
          .valid_out      (vld_h[i][j+1]),
          .acc_clr_out    (clr_h[i][j+1])
        );
      end
    end

    // Column drains emerge from the bottom row.
    for (j = 0; j < P; j = j + 1) begin : g_drain
      assign drain_out[j*ACC_W +: ACC_W] = acc_v[P][j];
    end
  endgenerate

  assign acc_ovf_any = |ovf_flat;

endmodule

`default_nettype wire
```

- [ ] **Step 2: Add to lint**

In `scripts/lint.sh`, add to `TARGETS`:

```bash
  "systolic_array|-GUSE_ICG=0|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v"
```

- [ ] **Step 3: Run lint**

```bash
bash scripts/lint.sh
```

Expected: `LINT systolic_array` with no warnings.

⚠️ If Verilator rejects the 2-D net arrays (`wire [15:0] a_h [0:P-1][0:P]`), they are Verilog-2001 multidimensional nets and all four tools here support them. If a tool does object, flatten to 1-D with index arithmetic — `a_h[i*(P+1)+j]` — rather than restructuring the mesh.

- [ ] **Step 4: Commit**

```bash
git add rtl/array/systolic_array.v scripts/lint.sh
git commit -m "Add P x P systolic array mesh with internal skew"
```

---

## Task 5: Array integration testbench — single tile

**Files:**
- Create: `tb/vectors/gen_gemm_vectors.py`
- Create: `tb/modelsim/tb_array.v`
- Modify: `scripts/sources.sh`

**Interfaces:**
- Consumes: `systolic_array`, `golden.gemm_model`
- Produces: `tb_array` driving one GEMM tile and comparing against numpy

**This is the highest-risk task in M3.** Do not proceed to Task 6 until it passes.

The testbench is a **memory model**, not a schedule driver: it answers "give me the operands for this k" and never computes skew timing. That is what keeps it independent of the design it checks.

- [ ] **Step 1: Write the vector generator**

Create `tb/vectors/gen_gemm_vectors.py`:

```python
"""Generate GEMM matrices and expected results for the array testbench.

Matrices, not per-cycle vectors: the schedule belongs to the hardware, and a
testbench that pre-computed it would be checking itself.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from golden.gemm_model import gemm, make_mask, apply_mask_to_B  # noqa: E402
from golden.mac_model import MODE_W8A8                          # noqa: E402

OUT = Path(__file__).resolve().parent


def u(val, bits):
    return int(val) & ((1 << bits) - 1)


def write_matrix(name, mat, bits):
    digits = (bits + 3) // 4
    flat = np.asarray(mat).reshape(-1)
    with open(OUT / name, "w") as fh:
        for v in flat:
            fh.write(f"{u(v, bits):0{digits}x}\n")
    return len(flat)


def gen_case(tag, M, N, K, mode, sparsity, seed, fill=None):
    """Emit one GEMM case.

    `fill=(a, b)` forces constant operands, used to drive the accumulator into
    saturation deterministically rather than hoping random data gets there.
    """
    rng = np.random.default_rng(seed)
    if fill is not None:
        A = np.full((M, K), fill[0])
        B = np.full((K, N), fill[1])
    else:
        A = rng.integers(-128, 128, (M, K))
        B = rng.integers(-128, 128, (K, N))

    mask = make_mask(K, sparsity, rng) if sparsity > 0 else [0] * K
    B = apply_mask_to_B(B, mask)          # mask correct by construction

    C = gemm(A, B, mode)

    write_matrix(f"gemm_{tag}_a.hex", A, 16)
    write_matrix(f"gemm_{tag}_b.hex", B, 16)
    write_matrix(f"gemm_{tag}_c.hex", C, 24)
    with open(OUT / f"gemm_{tag}_mask.hex", "w") as fh:
        for m in mask:
            fh.write(f"{m}\n")

    print(f"{tag:12s} M={M:3d} N={N:3d} K={K:4d} mode={mode} "
          f"sparsity={sparsity:.2f}  nnz_k={sum(1 for m in mask if not m)}")
    return dict(tag=tag, M=M, N=N, K=K, mode=mode, K_nnz=sum(1 for m in mask if not m))


def main():
    cases = [
        gen_case("single",   4,  4,   4, MODE_W8A8, 0.0,  101),
        gen_case("multi",    8,  8,   8, MODE_W8A8, 0.0,  102),
        gen_case("partial",  6,  7,   5, MODE_W8A8, 0.0,  103),
        gen_case("kltp",     4,  4,   2, MODE_W8A8, 0.0,  104),
        gen_case("k1",       4,  4,   1, MODE_W8A8, 0.0,  105),
        gen_case("sparse50", 8,  8,  64, MODE_W8A8, 0.50, 106),
        gen_case("sparse75", 8,  8,  64, MODE_W8A8, 0.75, 107),
        gen_case("big",     64, 16, 320, MODE_W8A8, 0.0,  108),
        gen_case("satpos",   4,  4, 800, MODE_W8A8, 0.0,  111, fill=(127, 127)),
        gen_case("satneg",   4,  4, 800, MODE_W8A8, 0.0,  112, fill=(-128, 127)),
    ]

    with open(OUT / "gemm_cases.vh", "w") as fh:
        fh.write("// GENERATED by tb/vectors/gen_gemm_vectors.py - do not edit.\n\n")
        for c in cases:
            t = c["tag"].upper()
            fh.write(f"`define GEMM_{t}_M {c['M']}\n")
            fh.write(f"`define GEMM_{t}_N {c['N']}\n")
            fh.write(f"`define GEMM_{t}_K {c['K']}\n")
            fh.write(f"`define GEMM_{t}_KNNZ {c['K_nnz']}\n")
    print(f"\n{len(cases)} cases written to {OUT}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Generate and inspect**

```bash
./.venv/Scripts/python.exe tb/vectors/gen_gemm_vectors.py
```

Expected: ten case lines, then `10 cases written` - eight shape cases plus the two saturation cases.

- [ ] **Step 3: Write the failing testbench**

Create `tb/modelsim/tb_array.v`:

```verilog
// Integration test for the systolic array.
//
// The testbench is a MEMORY MODEL, not a schedule driver. It answers "what is
// A[m][k] and B[k][n]" and lets the hardware perform all skewing. A testbench
// that computed the skew itself would reimplement the dataflow it is meant to
// be checking, and any shared misunderstanding would pass silently.
//
// This same interface is what M4's address generator must implement.

`timescale 1ns/1ps
`include "tb/vectors/gemm_cases.vh"

module tb_array;

  localparam integer P      = 4;
  localparam integer ACC_W  = 24;
  localparam integer PE_LAT = 3;

  reg                clk, rst_n, test_en;
  reg  [1:0]         mode;
  reg                valid_in, acc_clr_in, shift_en;
  reg  [P*16-1:0]    a_in, w_in;
  wire [P*ACC_W-1:0] drain_out;
  wire [P*P*4-1:0]   brick_active;
  wire               acc_ovf_any;

  integer errors, checked;

  systolic_array #(.P(P), .ACC_W(ACC_W), .USE_ICG(0), .ZERO_GATE_EN(1)) dut (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid_in), .acc_clr_in (acc_clr_in),
    .shift_en (shift_en), .a_in (a_in), .w_in (w_in),
    .drain_out (drain_out), .brick_active (brick_active),
    .acc_ovf_any (acc_ovf_any)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ---------------------------------------------------------------
  // Memory model: matrices held flat, indexed on demand.
  // ---------------------------------------------------------------
  localparam integer MAXA = 64*320;
  localparam integer MAXC = 64*16;

  reg [15:0]       Amem [0:MAXA-1];
  reg [15:0]       Bmem [0:MAXA-1];
  reg [ACC_W-1:0]  Cexp [0:MAXC-1];

  integer M, N, K;

  function [15:0] A_at;
    input integer m, k;
    begin
      A_at = (m < M && k < K) ? Amem[m*K + k] : 16'h0000;
    end
  endfunction

  function [15:0] B_at;
    input integer k, n;
    begin
      B_at = (k < K && n < N) ? Bmem[k*N + n] : 16'h0000;
    end
  endfunction

  task do_reset;
    begin
      rst_n = 1'b0; test_en = 1'b0; mode = 2'b00;
      valid_in = 1'b0; acc_clr_in = 1'b0; shift_en = 1'b0;
      a_in = {P*16{1'b0}}; w_in = {P*16{1'b0}};
      repeat (5) @(negedge clk);
      rst_n = 1'b1;
      repeat (2) @(negedge clk);
    end
  endtask

  // ---------------------------------------------------------------
  // Run one P x P output tile and check it.
  // ---------------------------------------------------------------
  integer k, lane, row, col, drained;
  reg signed [ACC_W-1:0] got, exp;

  task run_tile;
    input integer mt, nt;
    begin
      // Stream k. The array skews internally; we just supply operands.
      for (k = 0; k < K; k = k + 1) begin
        @(negedge clk);
        for (lane = 0; lane < P; lane = lane + 1) begin
          a_in[lane*16 +: 16] = A_at(mt + lane, k);
          w_in[lane*16 +: 16] = B_at(k, nt + lane);
        end
        acc_clr_in = (k == 0);
        valid_in   = 1'b1;
      end

      @(negedge clk);
      valid_in = 1'b0; acc_clr_in = 1'b0;

      // Let the last wavefront reach PE(P-1,P-1) and settle.
      repeat (2*(P-1) + PE_LAT + 1) @(negedge clk);

      // Drain: P shifts, bottom row emerges first.
      shift_en = 1'b1;
      for (drained = 0; drained < P; drained = drained + 1) begin
        row = P - 1 - drained;
        for (col = 0; col < P; col = col + 1) begin
          if (mt + row < M && nt + col < N) begin
            got = $signed(drain_out[col*ACC_W +: ACC_W]);
            exp = $signed(Cexp[(mt + row)*N + (nt + col)]);
            checked = checked + 1;
            if (got !== exp) begin
              errors = errors + 1;
              if (errors <= 12)
                $display("  MISMATCH C[%0d][%0d] got=%0d expected=%0d",
                         mt + row, nt + col, got, exp);
            end
          end
        end
        @(negedge clk);
      end
      shift_en = 1'b0;
    end
  endtask

  integer mt, nt;

  task run_case;
    input [127:0] tag;
    input integer m_, n_, k_;
    begin
      M = m_; N = n_; K = k_;
      $display("  case %0s: M=%0d N=%0d K=%0d", tag, M, N, K);
      do_reset;
      for (mt = 0; mt < M; mt = mt + P)
        for (nt = 0; nt < N; nt = nt + P)
          run_tile(mt, nt);
    end
  endtask

  initial begin
    errors = 0; checked = 0;

    $readmemh("tb/vectors/gemm_single_a.hex", Amem);
    $readmemh("tb/vectors/gemm_single_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_single_c.hex", Cexp);
    run_case("single", `GEMM_SINGLE_M, `GEMM_SINGLE_N, `GEMM_SINGLE_K);

    $display("RESULT tb_array: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
  end

endmodule
```

- [ ] **Step 4: Register the target and run to see it fail**

In `scripts/sources.sh`:

```bash
  [array]="rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v tb/modelsim/tb_array.v"
```

Add `array` to `ORDER`. Then:

```bash
bash scripts/msim.sh array
```

Expected on first run: either a compile error (file missing) or mismatches. **Mismatches here are the normal case** — this is where skew bugs surface.

- [ ] **Step 5: Debug to green**

Expected: `RESULT tb_array: checked=16 errors=0` and `PASS`.

If results are wrong, the fault is almost certainly one of:

| Symptom | Likely cause |
|---|---|
| All values wrong, no pattern | Skew direction swapped between A and B |
| Row 0 / column 0 correct, others wrong | Off-by-one in skew depth |
| Values correct but in wrong positions | Drain emerges bottom-row-first; check the `row = P-1-drained` indexing |
| First tile right, later tiles wrong | `acc_clr` not reaching every PE |

Dump waveforms if needed by adding `$dumpfile("build/array.vcd"); $dumpvars(0, tb_array);` to the initial block.

- [ ] **Step 6: Commit**

```bash
git add tb/vectors/gen_gemm_vectors.py tb/modelsim/tb_array.v scripts/sources.sh
git commit -m "Add array integration testbench with single-tile GEMM passing"
```

---

## Task 6: Multi-tile, partial tiles, and degenerate K

**Files:**
- Modify: `tb/modelsim/tb_array.v`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: everything from Task 5
- Produces: `tb_array` covering test cases 1–5 and 12 from spec §6.3

Partial tiles are the case that silently corrupts real workloads — Conv1D 256 has N=47, which is not a multiple of 4.

- [ ] **Step 1: Extend the testbench to run all shape cases**

In `tb/modelsim/tb_array.v`, replace the `initial` block's body after `checked = 0;` with:

```verilog
    $readmemh("tb/vectors/gemm_single_a.hex", Amem);
    $readmemh("tb/vectors/gemm_single_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_single_c.hex", Cexp);
    run_case("single", `GEMM_SINGLE_M, `GEMM_SINGLE_N, `GEMM_SINGLE_K);

    $readmemh("tb/vectors/gemm_multi_a.hex", Amem);
    $readmemh("tb/vectors/gemm_multi_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_multi_c.hex", Cexp);
    run_case("multi", `GEMM_MULTI_M, `GEMM_MULTI_N, `GEMM_MULTI_K);

    // Partial tiles: M=6, N=7 with P=4. The last tile in each dimension is
    // ragged, and lanes past the edge must be discarded, not accumulated.
    $readmemh("tb/vectors/gemm_partial_a.hex", Amem);
    $readmemh("tb/vectors/gemm_partial_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_partial_c.hex", Cexp);
    run_case("partial", `GEMM_PARTIAL_M, `GEMM_PARTIAL_N, `GEMM_PARTIAL_K);

    // K < P: fill and drain dominate. This is the DKS-block shape.
    $readmemh("tb/vectors/gemm_kltp_a.hex", Amem);
    $readmemh("tb/vectors/gemm_kltp_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_kltp_c.hex", Cexp);
    run_case("k<P", `GEMM_KLTP_M, `GEMM_KLTP_N, `GEMM_KLTP_K);

    // K = 1: single accumulate, no streaming at all.
    $readmemh("tb/vectors/gemm_k1_a.hex", Amem);
    $readmemh("tb/vectors/gemm_k1_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_k1_c.hex", Cexp);
    run_case("K=1", `GEMM_K1_M, `GEMM_K1_N, `GEMM_K1_K);

    // Realistic shape, for cycle measurement as much as correctness.
    $readmemh("tb/vectors/gemm_big_a.hex", Amem);
    $readmemh("tb/vectors/gemm_big_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_big_c.hex", Cexp);
    run_case("big", `GEMM_BIG_M, `GEMM_BIG_N, `GEMM_BIG_K);

    // Saturation must survive tiling and drain. K=800 of 127*127 clamps at
    // ACC_MAX; -128*127 clamps at ACC_MIN. Constant operands make this
    // deterministic rather than hoping random data reaches the limit.
    $readmemh("tb/vectors/gemm_satpos_a.hex", Amem);
    $readmemh("tb/vectors/gemm_satpos_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_satpos_c.hex", Cexp);
    run_case("sat+", `GEMM_SATPOS_M, `GEMM_SATPOS_N, `GEMM_SATPOS_K);

    $readmemh("tb/vectors/gemm_satneg_a.hex", Amem);
    $readmemh("tb/vectors/gemm_satneg_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_satneg_c.hex", Cexp);
    run_case("sat-", `GEMM_SATNEG_M, `GEMM_SATNEG_N, `GEMM_SATNEG_K);

    $display("RESULT tb_array: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
```

- [ ] **Step 2: Run**

```bash
bash scripts/msim.sh array
```

Expected: `errors=0` and `PASS`. The check count is the sum of output elements across the eight cases — 16 + 64 + 42 + 16 + 16 + 1024 + 16 + 16 = **1,210**. What matters is that `errors` is 0 and `checked` matches that sum; a lower count means a case was skipped silently.

- [ ] **Step 3: Gitignore the generated matrices**

```bash
printf '\n# Generated GEMM vectors\ntb/vectors/gemm_*.hex\ntb/vectors/gemm_cases.vh\n' >> .gitignore
```

- [ ] **Step 4: Regenerate on demand**

In `scripts/sources.sh`, extend `ensure_vectors` to also generate GEMM cases. Replace the existing guard line:

```bash
  [ -f "$root/tb/vectors/vector_counts.vh" ] && return 0
```

with:

```bash
  if [ -f "$root/tb/vectors/vector_counts.vh" ] && \
     [ -f "$root/tb/vectors/gemm_cases.vh" ]; then
    return 0
  fi
```

and add after the existing generator invocation, inside each branch, a second call to `tb/vectors/gen_gemm_vectors.py`. Simplest correct form — replace the whole `if/elif/else` block with:

```bash
  local py
  if   [ -x "$root/.venv/Scripts/python.exe" ]; then py="$root/.venv/Scripts/python.exe"
  elif [ -x "$root/.venv/bin/python" ];        then py="$root/.venv/bin/python"
  else                                              py="python"
  fi
  "$py" "$root/tb/vectors/gen_vectors.py"
  "$py" "$root/tb/vectors/gen_gemm_vectors.py"
```

- [ ] **Step 5: Verify clean regeneration**

```bash
rm -f tb/vectors/*.hex tb/vectors/*.vh && bash scripts/msim.sh array
```

Expected: vectors regenerate, then `PASS`.

- [ ] **Step 6: Commit**

```bash
git add tb/modelsim/tb_array.v scripts/sources.sh .gitignore
git commit -m "Verify multi-tile, partial-tile, and degenerate-K GEMM shapes"
```

---

## Task 7: `k_sequencer`

**Files:**
- Create: `rtl/array/k_sequencer.v`
- Create: `tb/modelsim/tb_k_sequencer.v`
- Modify: `scripts/sources.sh`, `scripts/lint.sh`

**Interfaces:**
- Consumes: `golden.gemm_model.k_sequencer_ref`
- Produces:

```verilog
k_sequencer #(DIM_W=16, W=8) (
  input  clk, rst_n, start, skip_en,
  input  [DIM_W-1:0] k_total,
  input  [W-1:0]     mask_window,   // window at mask_addr; 1 = skippable
  output [DIM_W-1:0] mask_addr,     // base index of the window wanted
  output [DIM_W-1:0] k_idx,
  output             k_valid,
  output             k_done,
  output [DIM_W-1:0] k_effective    // count issued; speedup = k_total/k_effective
);
```

`skip_en=0` makes it a plain counter, which is what the A/B equivalence measurement needs.

- [ ] **Step 1: Write the exhaustive failing test**

Create `tb/modelsim/tb_k_sequencer.v`:

```verilog
// Exhaustive verification of the Tier-2 skip engine.
//
// With W=8 there are only 256 possible window patterns, so every one is
// tested. A priority encoder over a sliding window is cheap to get subtly
// wrong and painful to debug inside a full array run.
//
// The reference behaviour: emit the lowest non-skippable index in the window,
// or jump the entire window when every entry is skippable.

`timescale 1ns/1ps

module tb_k_sequencer;

  localparam integer DIM_W = 16;
  localparam integer W     = 8;

  reg                clk, rst_n, start, skip_en;
  reg  [DIM_W-1:0]   k_total;
  reg  [W-1:0]       mask_window;
  wire [DIM_W-1:0]   mask_addr, k_idx, k_effective;
  wire               k_valid, k_done;

  reg  [7:0]  pattern;
  reg  [63:0] emitted_bitmap;
  reg  [63:0] expected_bitmap;
  integer errors, checked, guard, p;

  k_sequencer #(.DIM_W(DIM_W), .W(W)) dut (
    .clk (clk), .rst_n (rst_n), .start (start), .skip_en (skip_en),
    .k_total (k_total), .mask_window (mask_window),
    .mask_addr (mask_addr), .k_idx (k_idx),
    .k_valid (k_valid), .k_done (k_done), .k_effective (k_effective)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // Serve the window the sequencer asks for, out of `pattern`.
  always @(*) begin
    mask_window = 8'h00;
    for (p = 0; p < W; p = p + 1)
      if (mask_addr + p < 8)
        mask_window[p] = pattern[mask_addr + p];
  end

  task run_pattern;
    input [7:0] pat;
    begin
      pattern = pat;
      expected_bitmap = 64'd0;
      for (p = 0; p < 8; p = p + 1)
        if (!pat[p]) expected_bitmap[p] = 1'b1;

      rst_n = 1'b0; start = 1'b0; skip_en = 1'b1; k_total = 16'd8;
      @(negedge clk); @(negedge clk);
      rst_n = 1'b1;
      @(negedge clk);
      start = 1'b1; @(negedge clk); start = 1'b0;

      emitted_bitmap = 64'd0;
      guard = 0;
      while (!k_done && guard < 200) begin
        if (k_valid) emitted_bitmap[k_idx[5:0]] = 1'b1;
        @(negedge clk);
        guard = guard + 1;
      end

      checked = checked + 1;
      if (guard >= 200) begin
        errors = errors + 1;
        $display("  HANG on pattern %02h", pat);
      end else if (emitted_bitmap !== expected_bitmap) begin
        errors = errors + 1;
        if (errors <= 12)
          $display("  MISMATCH pattern=%02h emitted=%016h expected=%016h",
                   pat, emitted_bitmap, expected_bitmap);
      end
    end
  endtask

  integer pi;

  initial begin
    errors = 0; checked = 0;

    $display("  exhaustive over all 256 window patterns...");
    for (pi = 0; pi < 256; pi = pi + 1)
      run_pattern(pi[7:0]);

    // skip_en=0 must degrade to a plain counter: every index emitted.
    $display("  skip_en=0 emits every index...");
    pattern = 8'hFF;                       // everything marked skippable
    rst_n = 1'b0; skip_en = 1'b0; k_total = 16'd8;
    @(negedge clk); @(negedge clk); rst_n = 1'b1; @(negedge clk);
    start = 1'b1; @(negedge clk); start = 1'b0;
    emitted_bitmap = 64'd0; guard = 0;
    while (!k_done && guard < 200) begin
      if (k_valid) emitted_bitmap[k_idx[5:0]] = 1'b1;
      @(negedge clk);
      guard = guard + 1;
    end
    checked = checked + 1;
    if (emitted_bitmap[7:0] !== 8'hFF) begin
      errors = errors + 1;
      $display("  FAIL: skip_en=0 did not emit all indices (got %02h)",
               emitted_bitmap[7:0]);
    end
    if (k_effective !== 16'd8) begin
      errors = errors + 1;
      $display("  FAIL: skip_en=0 k_effective=%0d, expected 8", k_effective);
    end

    $display("RESULT tb_k_sequencer: checked=%0d errors=%0d", checked, errors);
    if (errors == 0) $display("PASS");
    else             $display("FAIL");
    $finish;
  end

endmodule
```

- [ ] **Step 2: Register the target and run to see it fail**

In `scripts/sources.sh`:

```bash
  [k_sequencer]="rtl/array/k_sequencer.v tb/modelsim/tb_k_sequencer.v"
```

Add `k_sequencer` to `ORDER`, then:

```bash
bash scripts/msim.sh k_sequencer
```

Expected: FAIL — cannot find `rtl/array/k_sequencer.v`.

- [ ] **Step 3: Write the RTL**

Create `rtl/array/k_sequencer.v`:

```verilog
// Tier-2 zero-skipping engine.
//
// Walks a precomputed sparsity mask and emits only the k indices that carry
// work. A priority encoder over a sliding W-bit window finds the next
// non-skippable index and jumps straight to it, so a run of Z skippable
// entries costs ceil(Z/W) cycles rather than Z.
//
// Why precomputed rather than detected at runtime: weight sparsity is static
// and structured, which is the only kind Tier-2 can exploit. Unstructured
// activation sparsity needs four zeros to align at P=4 and yields ~12%, so it
// is left to Tier-1 per-brick gating, which converts it to power instead.
//
// W bounds the achievable speedup at high sparsity. Measured at K=640: 50%
// sparsity needs 318 cycles at W=8 against 316 ideal; 75% needs 160 vs 141;
// 90% needs 104 vs 49.
//
// skip_en=0 degrades this to a plain counter, which is what the A/B
// equivalence measurement drives.

`default_nettype none

module k_sequencer #(
  parameter DIM_W = 16,
  parameter W     = 8
)(
  input  wire              clk,
  input  wire              rst_n,
  input  wire              start,
  input  wire              skip_en,
  input  wire [DIM_W-1:0]  k_total,
  input  wire [W-1:0]      mask_window,
  output wire [DIM_W-1:0]  mask_addr,
  output wire [DIM_W-1:0]  k_idx,
  output wire              k_valid,
  output wire              k_done,
  output wire [DIM_W-1:0]  k_effective
);

  reg [DIM_W-1:0] pos;          // base index of the current window
  reg [DIM_W-1:0] issued;
  reg             running;

  assign mask_addr = pos;

  // Lowest index in the window that is NOT skippable. Scanning downward means
  // the last assignment wins, which yields the lowest set index.
  reg [W-1:0]     first_zero;
  reg             any_zero;
  integer         d;

  always @(*) begin
    first_zero = {W{1'b0}};
    any_zero   = 1'b0;
    for (d = W-1; d >= 0; d = d - 1) begin
      if (mask_window[d] == 1'b0) begin
        any_zero   = 1'b1;
        first_zero = d[W-1:0];
      end
    end
  end

  // With skipping disabled the window is treated as all-zero, so the engine
  // walks every index in order.
  wire            eff_any_zero = skip_en ? any_zero   : 1'b1;
  wire [W-1:0]    eff_offset   = skip_en ? first_zero : {W{1'b0}};

  wire [DIM_W-1:0] candidate = pos + {{(DIM_W-W){1'b0}}, eff_offset};
  wire             in_range  = (candidate < k_total);

  assign k_valid     = running && eff_any_zero && in_range;
  assign k_idx       = candidate;
  assign k_done      = running && (pos >= k_total);
  assign k_effective = issued;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      pos     <= {DIM_W{1'b0}};
      issued  <= {DIM_W{1'b0}};
      running <= 1'b0;
    end else if (start) begin
      pos     <= {DIM_W{1'b0}};
      issued  <= {DIM_W{1'b0}};
      running <= 1'b1;
    end else if (running && (pos < k_total)) begin
      if (eff_any_zero) begin
        // Emit this index and advance just past it.
        if (in_range) issued <= issued + 1'b1;
        pos <= candidate + 1'b1;
      end else begin
        // Whole window skippable: jump it in one cycle.
        pos <= pos + W[DIM_W-1:0];
      end
    end
  end

endmodule

`default_nettype wire
```

- [ ] **Step 4: Run to verify it passes**

```bash
bash scripts/msim.sh k_sequencer
```

Expected: `RESULT tb_k_sequencer: checked=257 errors=0` and `PASS`.

- [ ] **Step 5: Add to lint and verify**

In `scripts/lint.sh`, add:

```bash
  "k_sequencer||rtl/array/k_sequencer.v"
```

```bash
bash scripts/lint.sh
```

Expected: `lint: clean`.

- [ ] **Step 6: Commit**

```bash
git add rtl/array/k_sequencer.v tb/modelsim/tb_k_sequencer.v scripts/sources.sh scripts/lint.sh
git commit -m "Add Tier-2 skip engine with exhaustive window verification"
```

---

## Task 8: `array_controller` and `array_top`

**Files:**
- Create: `rtl/array/array_controller.v`
- Create: `rtl/array/array_top.v`
- Modify: `scripts/lint.sh`

**Interfaces:**
- Consumes: `systolic_array`, `k_sequencer`
- Produces:

```verilog
array_controller #(P=4, DIM_W=16) (
  input  clk, rst_n, start,
  input  [DIM_W-1:0] cfg_m, cfg_n, cfg_k,
  input  [1:0]       cfg_mode,
  input  [DIM_W-1:0] seq_k_idx,
  input              seq_k_valid, seq_k_done,
  output             seq_start,
  output [DIM_W-1:0] k_idx, m_tile_base, n_tile_base,
  output             valid, acc_clr, shift_en,
  output [1:0]       mode,
  output             drain_valid, busy, done
);

array_top #(P=4, ACC_W=24, DIM_W=16, W=8, USE_ICG=1, ZERO_GATE_EN=1) (
  input  clk, rst_n, test_en, start, skip_en,
  input  [DIM_W-1:0] cfg_m, cfg_n, cfg_k,
  input  [1:0]       cfg_mode,
  input  [W-1:0]     mask_window,
  input  [P*16-1:0]  a_in, w_in,
  output [DIM_W-1:0] mask_addr, k_idx, m_tile_base, n_tile_base,
  output [P*ACC_W-1:0] drain_out,
  output [DIM_W-1:0] k_effective,
  output             drain_valid, busy, done, acc_ovf_any
);
```

- [ ] **Step 1: Write `array_controller`**

Create `rtl/array/array_controller.v`:

```verilog
// Sequencer for the systolic array.
//
// Emits indices and control, never data. The M3 testbench supplies operands
// for the indices requested here, and M4's address generator will implement
// the identical interface - so the controller does not change when memory
// arrives.
//
// Tile ordering is n_tile innermost, so consecutive tiles reuse the same A
// rows. M3 only establishes this; M4 exploits it.

`default_nettype none

module array_controller #(
  parameter P     = 4,
  parameter DIM_W = 16
)(
  input  wire              clk,
  input  wire              rst_n,
  input  wire              start,

  input  wire [DIM_W-1:0]  cfg_m,
  input  wire [DIM_W-1:0]  cfg_n,
  input  wire [DIM_W-1:0]  cfg_k,
  input  wire [1:0]        cfg_mode,

  // from k_sequencer
  input  wire [DIM_W-1:0]  seq_k_idx,
  input  wire              seq_k_valid,
  input  wire              seq_k_done,
  output wire              seq_start,

  output wire [DIM_W-1:0]  k_idx,
  output wire [DIM_W-1:0]  m_tile_base,
  output wire [DIM_W-1:0]  n_tile_base,

  output wire              valid,
  output wire              acc_clr,
  output wire              shift_en,
  output wire [1:0]        mode,

  // Column-lane validity for the current tile. Lane j is real when
  // n_tile_base + j < cfg_n. The row dimension needs no mask: rows emerge one
  // per drain cycle, so the consumer already knows which row it is holding.
  output wire [P-1:0]      partial_mask,

  output wire              drain_valid,
  output wire              busy,
  output wire              done
);

  localparam [2:0] S_IDLE   = 3'd0,
                   S_CONFIG = 3'd1,
                   S_STREAM = 3'd2,
                   S_SETTLE = 3'd3,
                   S_DRAIN  = 3'd4,
                   S_DONE   = 3'd5;

  // Cycles for the last wavefront to reach PE(P-1,P-1) and settle:
  // 2*(P-1) hops plus the PE's own 3-stage latency, plus one margin cycle.
  localparam integer SETTLE_CYCLES = 2*(P-1) + 4;

  reg [2:0]        state;
  reg [DIM_W-1:0]  m_base, n_base;
  reg [DIM_W-1:0]  m_reg, n_reg, k_reg;
  reg [1:0]        mode_reg;
  reg [15:0]       settle_cnt;
  reg [15:0]       drain_cnt;
  reg              first_k;

  wire last_m = (m_base + P[DIM_W-1:0]) >= m_reg;
  wire last_n = (n_base + P[DIM_W-1:0]) >= n_reg;

  assign mode        = mode_reg;
  assign m_tile_base = m_base;
  assign n_tile_base = n_base;
  assign k_idx       = seq_k_idx;

  assign valid       = (state == S_STREAM) && seq_k_valid;
  assign acc_clr     = (state == S_STREAM) && seq_k_valid && first_k;
  assign shift_en    = (state == S_DRAIN);
  assign drain_valid = (state == S_DRAIN);
  assign seq_start   = (state == S_CONFIG);
  assign busy        = (state != S_IDLE) && (state != S_DONE);
  assign done        = (state == S_DONE);

  genvar lane;
  generate
    for (lane = 0; lane < P; lane = lane + 1) begin : g_partial
      assign partial_mask[lane] = ((n_base + lane[DIM_W-1:0]) < n_reg);
    end
  endgenerate

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state      <= S_IDLE;
      m_base     <= {DIM_W{1'b0}};
      n_base     <= {DIM_W{1'b0}};
      m_reg      <= {DIM_W{1'b0}};
      n_reg      <= {DIM_W{1'b0}};
      k_reg      <= {DIM_W{1'b0}};
      mode_reg   <= 2'b00;
      settle_cnt <= 16'd0;
      drain_cnt  <= 16'd0;
      first_k    <= 1'b1;
    end else begin
      case (state)
        S_IDLE: begin
          if (start) begin
            m_reg    <= cfg_m;
            n_reg    <= cfg_n;
            k_reg    <= cfg_k;
            mode_reg <= cfg_mode;
            m_base   <= {DIM_W{1'b0}};
            n_base   <= {DIM_W{1'b0}};
            state    <= S_CONFIG;
          end
        end

        S_CONFIG: begin
          // seq_start is asserted combinationally in this state.
          first_k <= 1'b1;
          state   <= S_STREAM;
        end

        S_STREAM: begin
          if (seq_k_valid) first_k <= 1'b0;
          if (seq_k_done) begin
            settle_cnt <= SETTLE_CYCLES[15:0];
            state      <= S_SETTLE;
          end
        end

        S_SETTLE: begin
          if (settle_cnt == 16'd0) begin
            drain_cnt <= P[15:0];
            state     <= S_DRAIN;
          end else begin
            settle_cnt <= settle_cnt - 16'd1;
          end
        end

        S_DRAIN: begin
          if (drain_cnt <= 16'd1) begin
            if (!last_n) begin
              n_base <= n_base + P[DIM_W-1:0];
              state  <= S_CONFIG;
            end else if (!last_m) begin
              n_base <= {DIM_W{1'b0}};
              m_base <= m_base + P[DIM_W-1:0];
              state  <= S_CONFIG;
            end else begin
              state <= S_DONE;
            end
          end else begin
            drain_cnt <= drain_cnt - 16'd1;
          end
        end

        S_DONE: begin
          state <= S_IDLE;
        end

        default: state <= S_IDLE;
      endcase
    end
  end

endmodule

`default_nettype wire
```

- [ ] **Step 2: Write `array_top`**

Create `rtl/array/array_top.v`:

```verilog
// GEMM engine: controller, skip engine, and array wired together.
//
// This is the integration boundary for M4. Everything above this line is
// sequencing and compute; everything below it - operand supply and result
// capture - belongs to the memory subsystem.

`default_nettype none

module array_top #(
  parameter P            = 4,
  parameter ACC_W        = 24,
  parameter DIM_W        = 16,
  parameter W            = 8,
  parameter USE_ICG      = 1,
  parameter ZERO_GATE_EN = 1
)(
  input  wire                clk,
  input  wire                rst_n,
  input  wire                test_en,

  input  wire                start,
  input  wire                skip_en,
  input  wire [DIM_W-1:0]    cfg_m,
  input  wire [DIM_W-1:0]    cfg_n,
  input  wire [DIM_W-1:0]    cfg_k,
  input  wire [1:0]          cfg_mode,

  input  wire [W-1:0]        mask_window,
  output wire [DIM_W-1:0]    mask_addr,

  input  wire [P*16-1:0]     a_in,
  input  wire [P*16-1:0]     w_in,

  output wire [DIM_W-1:0]    k_idx,
  output wire [DIM_W-1:0]    m_tile_base,
  output wire [DIM_W-1:0]    n_tile_base,
  output wire [P*ACC_W-1:0]  drain_out,
  output wire [DIM_W-1:0]    k_effective,
  output wire [P-1:0]        partial_mask,
  output wire                drain_valid,
  output wire                busy,
  output wire                done,
  output wire                acc_ovf_any
);

  wire              seq_start, seq_k_valid, seq_k_done;
  wire [DIM_W-1:0]  seq_k_idx;
  wire              valid, acc_clr, shift_en;
  wire [1:0]        mode;
  wire [P*P*4-1:0]  brick_active_unused;

  k_sequencer #(.DIM_W(DIM_W), .W(W)) u_seq (
    .clk (clk), .rst_n (rst_n),
    .start (seq_start), .skip_en (skip_en),
    .k_total (cfg_k), .mask_window (mask_window),
    .mask_addr (mask_addr), .k_idx (seq_k_idx),
    .k_valid (seq_k_valid), .k_done (seq_k_done),
    .k_effective (k_effective)
  );

  array_controller #(.P(P), .DIM_W(DIM_W)) u_ctrl (
    .clk (clk), .rst_n (rst_n), .start (start),
    .cfg_m (cfg_m), .cfg_n (cfg_n), .cfg_k (cfg_k), .cfg_mode (cfg_mode),
    .seq_k_idx (seq_k_idx), .seq_k_valid (seq_k_valid),
    .seq_k_done (seq_k_done), .seq_start (seq_start),
    .k_idx (k_idx), .m_tile_base (m_tile_base), .n_tile_base (n_tile_base),
    .valid (valid), .acc_clr (acc_clr), .shift_en (shift_en), .mode (mode),
    .partial_mask (partial_mask),
    .drain_valid (drain_valid), .busy (busy), .done (done)
  );

  systolic_array #(
    .P (P), .ACC_W (ACC_W), .USE_ICG (USE_ICG), .ZERO_GATE_EN (ZERO_GATE_EN)
  ) u_array (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .mode (mode), .valid_in (valid), .acc_clr_in (acc_clr),
    .shift_en (shift_en), .a_in (a_in), .w_in (w_in),
    .drain_out (drain_out), .brick_active (brick_active_unused),
    .acc_ovf_any (acc_ovf_any)
  );

endmodule

`default_nettype wire
```

- [ ] **Step 3: Add both to lint**

In `scripts/lint.sh`, add:

```bash
  "array_controller||rtl/array/array_controller.v"
  "array_top|-GUSE_ICG=0|$ICG rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v rtl/array/k_sequencer.v rtl/array/array_controller.v rtl/array/array_top.v"
```

- [ ] **Step 4: Run lint**

```bash
bash scripts/lint.sh
```

Expected: `lint: clean`.

`brick_active_unused` will trip `UNUSEDSIGNAL`. Fix it by wiring the signal out of `array_top` as a real port rather than waiving it — utilisation observability is a spec deliverable, and discarding it here would have to be undone in M5. Add to the port list:

```verilog
  output wire [P*P*4-1:0]    brick_active,
```

and connect `.brick_active (brick_active)` instead of the unused wire.

- [ ] **Step 5: Commit**

```bash
git add rtl/array/array_controller.v rtl/array/array_top.v scripts/lint.sh
git commit -m "Add array controller FSM and the array_top integration boundary"
```

---

## Task 9: Skip equivalence and the negative control

**Files:**
- Create: `tb/modelsim/tb_array_skip.v`
- Modify: `scripts/sources.sh`

**Interfaces:**
- Consumes: `array_top`, sparse cases from `gen_gemm_vectors.py`
- Produces: proof that skipping never changes a result, plus measured `k_effective`

**Skip equivalence:** for any GEMM and any correct mask, the result with `skip_en=1` must be bit-identical to `skip_en=0`. Skipping is a performance optimisation; if it changes a number it is a bug.

**Negative control:** if `k_effective == k_total` on a sparse input, the skip engine is dead and every equivalence check passed for the wrong reason.

- [ ] **Step 1: Write the testbench**

Create `tb/modelsim/tb_array_skip.v`:

```verilog
// Tier-2 skip equivalence, with a negative control.
//
// The same GEMM runs twice - skipping on, then off - and the results must be
// bit-identical. Masks are never hand-written: gen_gemm_vectors.py derives B
// from the mask by zeroing the masked rows, so every mask is correct by
// construction and a mismatch can only mean the hardware is wrong.
//
// The final check is the negative control. Without it, a skip engine that
// silently did nothing would make every equivalence check above pass for the
// wrong reason.

`timescale 1ns/1ps
`include "tb/vectors/gemm_cases.vh"

module tb_array_skip;

  localparam integer P     = 4;
  localparam integer ACC_W = 24;
  localparam integer DIM_W = 16;
  localparam integer W     = 8;

  reg                clk, rst_n, test_en, start, skip_en;
  reg  [DIM_W-1:0]   cfg_m, cfg_n, cfg_k;
  reg  [1:0]         cfg_mode;
  reg  [P*16-1:0]    a_in, w_in;
  wire [W-1:0]       mask_window;
  wire [DIM_W-1:0]   mask_addr, k_idx, m_tile_base, n_tile_base, k_effective;
  wire [P*ACC_W-1:0] drain_out;
  wire [P*P*4-1:0]   brick_active;
  wire [P-1:0]       partial_mask;
  wire               drain_valid, busy, done, acc_ovf_any;

  integer errors, checked, i, guard;
  integer k_eff_on, k_eff_off;

  reg [15:0]      Amem [0:64*320-1];
  reg [15:0]      Bmem [0:64*320-1];
  reg [ACC_W-1:0] Cexp [0:64*16-1];
  reg             Mask [0:2047];

  reg [ACC_W-1:0] result_on  [0:64*16-1];
  reg [ACC_W-1:0] result_off [0:64*16-1];

  // Serve the mask window the sequencer asks for.
  genvar g;
  generate
    for (g = 0; g < W; g = g + 1) begin : g_mask
      assign mask_window[g] = ((mask_addr + g) < cfg_k) ? Mask[mask_addr + g]
                                                        : 1'b1;
    end
  endgenerate

  array_top #(
    .P (P), .ACC_W (ACC_W), .DIM_W (DIM_W), .W (W),
    .USE_ICG (0), .ZERO_GATE_EN (1)
  ) dut (
    .clk (clk), .rst_n (rst_n), .test_en (test_en),
    .start (start), .skip_en (skip_en),
    .cfg_m (cfg_m), .cfg_n (cfg_n), .cfg_k (cfg_k), .cfg_mode (cfg_mode),
    .mask_window (mask_window), .mask_addr (mask_addr),
    .a_in (a_in), .w_in (w_in),
    .k_idx (k_idx), .m_tile_base (m_tile_base), .n_tile_base (n_tile_base),
    .drain_out (drain_out), .k_effective (k_effective),
    .brick_active (brick_active), .partial_mask (partial_mask),
    .drain_valid (drain_valid), .busy (busy), .done (done),
    .acc_ovf_any (acc_ovf_any)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // Memory model: supply operands for whatever indices the controller wants.
  integer lane;
  always @(*) begin
    for (lane = 0; lane < P; lane = lane + 1) begin
      a_in[lane*16 +: 16] =
        ((m_tile_base + lane) < cfg_m && k_idx < cfg_k)
          ? Amem[(m_tile_base + lane)*cfg_k + k_idx] : 16'h0000;
      w_in[lane*16 +: 16] =
        ((n_tile_base + lane) < cfg_n && k_idx < cfg_k)
          ? Bmem[k_idx*cfg_n + (n_tile_base + lane)] : 16'h0000;
    end
  end

  integer drained, row, col;

  task run_gemm;
    input        en;
    output integer k_eff_total;
    begin
      k_eff_total = 0;
      rst_n = 1'b0; start = 1'b0; skip_en = en; test_en = 1'b0;
      repeat (5) @(negedge clk);
      rst_n = 1'b1;
      repeat (2) @(negedge clk);

      start = 1'b1; @(negedge clk); start = 1'b0;

      drained = 0; guard = 0;
      while (!done && guard < 500000) begin
        if (drain_valid) begin
          row = P - 1 - (drained % P);
          for (col = 0; col < P; col = col + 1) begin
            if ((m_tile_base + row) < cfg_m && (n_tile_base + col) < cfg_n) begin
              if (en)
                result_on[(m_tile_base + row)*cfg_n + (n_tile_base + col)]
                  = drain_out[col*ACC_W +: ACC_W];
              else
                result_off[(m_tile_base + row)*cfg_n + (n_tile_base + col)]
                  = drain_out[col*ACC_W +: ACC_W];
            end
          end
          drained = drained + 1;
        end
        @(negedge clk);
        guard = guard + 1;
      end

      if (guard >= 500000) begin
        errors = errors + 1;
        $display("  HANG with skip_en=%0b", en);
      end
      k_eff_total = k_effective;
    end
  endtask

  task load_case;
    input [127:0] tag_a;
    input [127:0] tag_b;
    input [127:0] tag_c;
    input [127:0] tag_m;
    begin
      $readmemh(tag_a, Amem);
      $readmemh(tag_b, Bmem);
      $readmemh(tag_c, Cexp);
      $readmemb(tag_m, Mask);
    end
  endtask

  task check_case;
    input [127:0] label;
    input integer expect_skips;
    begin
      run_gemm(1'b1, k_eff_on);
      run_gemm(1'b0, k_eff_off);

      // Equivalence: results must be bit-identical.
      for (i = 0; i < cfg_m * cfg_n; i = i + 1) begin
        checked = checked + 1;
        if (result_on[i] !== result_off[i]) begin
          errors = errors + 1;
          if (errors <= 12)
            $display("  SKIP MISMATCH %0s idx=%0d on=%0d off=%0d",
                     label, i, $signed(result_on[i]), $signed(result_off[i]));
        end
      end

      // And both must match numpy.
      for (i = 0; i < cfg_m * cfg_n; i = i + 1) begin
        checked = checked + 1;
        if (result_on[i] !== Cexp[i]) begin
          errors = errors + 1;
          if (errors <= 12)
            $display("  GOLDEN MISMATCH %0s idx=%0d got=%0d expected=%0d",
                     label, i, $signed(result_on[i]), $signed(Cexp[i]));
        end
      end

      $display("  %0s: k_eff(skip)=%0d k_eff(no-skip)=%0d",
               label, k_eff_on, k_eff_off);

      // NEGATIVE CONTROL.
      checked = checked + 1;
      if (expect_skips && !(k_eff_on < k_eff_off)) begin
        errors = errors + 1;
        $display("  FAIL %0s: skip engine issued %0d of %0d - it is not skipping, "
                 "so the equivalence check above is vacuous",
                 label, k_eff_on, k_eff_off);
      end
    end
  endtask

  initial begin
    errors = 0; checked = 0;
    cfg_mode = 2'b00;

    cfg_m = `GEMM_SPARSE50_M; cfg_n = `GEMM_SPARSE50_N; cfg_k = `GEMM_SPARSE50_K;
    load_case("tb/vectors/gemm_sparse50_a.hex", "tb/vectors/gemm_sparse50_b.hex",
              "tb/vectors/gemm_sparse50_c.hex", "tb/vectors/gemm_sparse50_mask.hex");
    check_case("sparse50", 1);

    cfg_m = `GEMM_SPARSE75_M; cfg_n = `GEMM_SPARSE75_N; cfg_k = `GEMM_SPARSE75_K;
    load_case("tb/vectors/gemm_sparse75_a.hex", "tb/vectors/gemm_sparse75_b.hex",
              "tb/vectors/gemm_sparse75_c.hex", "tb/vectors/gemm_sparse75_mask.hex");
    check_case("sparse75", 1);

    // Zero sparsity: skipping must be a no-op, not a speedup.
    cfg_m = `GEMM_MULTI_M; cfg_n = `GEMM_MULTI_N; cfg_k = `GEMM_MULTI_K;
    load_case("tb/vectors/gemm_multi_a.hex", "tb/vectors/gemm_multi_b.hex",
              "tb/vectors/gemm_multi_c.hex", "tb/vectors/gemm_multi_mask.hex");
    check_case("dense", 0);

    $display("RESULT tb_array_skip: checked=%0d errors=%0d", checked, errors);
    if (errors == 0 && checked > 0) $display("PASS");
    else                            $display("FAIL");
    $finish;
  end

endmodule
```

- [ ] **Step 2: Register the target**

In `scripts/sources.sh`:

```bash
  [array_skip]="rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v rtl/array/k_sequencer.v rtl/array/array_controller.v rtl/array/array_top.v tb/modelsim/tb_array_skip.v"
```

Add `array_skip` to `ORDER`.

- [ ] **Step 3: Run**

```bash
bash scripts/msim.sh array_skip
```

Expected: `PASS`, with `k_eff(skip)` roughly half `k_eff(no-skip)` on `sparse50` and roughly a quarter on `sparse75`.

- [ ] **Step 4: Record the measured speedup**

Create `docs/reports/skip-speedup.md` and fill in the measured `k_effective` values:

```markdown
# Tier-2 Zero-Skipping — Measured Speedup

Measured from hardware `k_effective`, not inferred. Speedup = k_total / k_effective.

| Case | K | k_eff (skip off) | k_eff (skip on) | Speedup |
|---|---|---|---|---|
| dense    | 8  | *(fill in)* | *(fill in)* | *(fill in)* |
| sparse50 | 64 | *(fill in)* | *(fill in)* | *(fill in)* |
| sparse75 | 64 | *(fill in)* | *(fill in)* | *(fill in)* |

Window width W = 8. Predicted from the Python reference at K=640: 50% sparsity
needs 318 cycles against 316 ideal, 75% needs 160 against 141.

All results verified bit-identical with skipping on and off.
```

- [ ] **Step 5: Commit**

```bash
git add tb/modelsim/tb_array_skip.v scripts/sources.sh docs/reports/skip-speedup.md
git commit -m "Prove Tier-2 skip equivalence and measure speedup from hardware"
```

---

## Task 10: Packed multi-precision streaming

**Files:**
- Modify: `rtl/array/array_controller.v`
- Modify: `tb/vectors/gen_gemm_vectors.py`
- Modify: `tb/modelsim/tb_array.v`, `tb/modelsim/tb_array_skip.v`

**Interfaces:**
- Consumes: `array_controller`, `array_top`, `gen_gemm_vectors.py`, both array testbenches
- Produces: `array_controller` gains `k_step` behaviour and a `k_groups` output; the testbenches pack `k_step` consecutive k-values per operand word

### Why this task exists

The PE reaches 2×/4× throughput by **packing multiple k-values into one 16-bit operand word** — four independent products summing into one accumulator is what "4 MACs/cycle" means. Streaming one k at a time with a single value in lane 0 produces *correct results* but only 1 MAC/cycle, which would verify mode propagation while leaving the 1×/2×/4× throughput claim unmeasured at array level.

Operand packing follows the spec's table exactly:

| Mode | `k_step` | `a_in` lane i packs | `w_in` lane j packs |
|---|---|---|---|
| W8A8 | 1 | `A[m+i][g]` in bits [7:0] | `B[g][n+j]` in bits [7:0] |
| W4A8 | 2 | `A[m+i][2g]` in [7:0], `A[m+i][2g+1]` in [15:8] | `B[2g][n+j]` in [3:0], `B[2g+1][n+j]` in [7:4] |
| W4A4 | 4 | `A[m+i][4g+l]` in bits `[4l+3:4l]`, l=0..3 | `B[4g+l][n+j]` in bits `[4l+3:4l]`, l=0..3 |

The streaming index becomes a **group index `g`**, not a raw `k`. Partial final groups are harmless: unused lanes are zero and contribute zero.

- [ ] **Step 1: Add `k_step` and group counting to the controller**

In `rtl/array/array_controller.v`, add these outputs to the port list, after `partial_mask`:

```verilog
  // Streaming granularity. In W4A8 two k-values share one operand word and in
  // W4A4 four do, so the controller streams GROUPS of k rather than single
  // indices. k_idx therefore carries a group index; the datapath multiplies by
  // k_step to recover the base k.
  output wire [2:0]        k_step,
  output wire [DIM_W-1:0]  k_groups,
```

Then add the logic, immediately before the `partial_mask` generate block:

```verilog
  // k_step is 1, 2, or 4 by mode. The reserved encoding decodes as W8A8.
  assign k_step = (mode_reg == 2'b01) ? 3'd2 :
                  (mode_reg == 2'b10) ? 3'd4 : 3'd1;

  // ceil(k_reg / k_step) without a divider - k_step is always a power of two.
  assign k_groups = (mode_reg == 2'b01) ? ((k_reg + 16'd1) >> 1) :
                    (mode_reg == 2'b10) ? ((k_reg + 16'd3) >> 2) :
                                            k_reg;
```

- [ ] **Step 2: Feed the sequencer group counts, not k counts**

In `rtl/array/array_top.v`, the `k_sequencer` currently receives `cfg_k`. It must receive the group count instead. Add a wire and rewire:

```verilog
  wire [DIM_W-1:0]  ctrl_k_groups;
  wire [2:0]        ctrl_k_step;
```

Change the `k_sequencer` instantiation's `k_total` connection from `.k_total (cfg_k)` to:

```verilog
    .k_total (ctrl_k_groups),
```

Add to the `array_controller` instantiation:

```verilog
    .k_step (ctrl_k_step), .k_groups (ctrl_k_groups),
```

And expose both on `array_top`'s port list so the datapath can use them:

```verilog
  output wire [2:0]          k_step,
  output wire [DIM_W-1:0]    k_groups,
```

with `assign k_step = ctrl_k_step;` and `assign k_groups = ctrl_k_groups;`.

⚠️ `k_groups` depends on `mode_reg`, which is latched in `S_IDLE` when `start` asserts. `seq_start` fires in `S_CONFIG`, one state later, so `k_groups` is already valid when the sequencer samples it. Do not move the sequencer start earlier.

- [ ] **Step 3: Emit group-granular masks and multi-mode cases**

In `tb/vectors/gen_gemm_vectors.py`, add `MODE_W4A8, MODE_W4A4` to the `mac_model` import. Add this function:

```python
def group_mask(mask, k_step):
    """Collapse a per-k mask to per-group.

    A group is skippable only when every k inside it is skippable - otherwise
    skipping it would drop real work. This is why the mask is coarsened here in
    Python rather than in hardware: k_sequencer then needs no change at all, it
    just walks groups.
    """
    groups = (len(mask) + k_step - 1) // k_step
    out = []
    for g in range(groups):
        chunk = mask[g * k_step:(g + 1) * k_step]
        out.append(1 if all(chunk) and len(chunk) > 0 else 0)
    return out
```

In `gen_case`, replace the mask-writing block with one that emits the group mask and reports the step:

```python
    k_step = {MODE_W8A8: 1, MODE_W4A8: 2, MODE_W4A4: 4}[mode]
    gmask = group_mask(mask, k_step)
    with open(OUT / f"gemm_{tag}_mask.hex", "w") as fh:
        for m in gmask:
            fh.write(f"{m}\n")
```

and add `k_step=k_step, K_groups=len(gmask)` to the returned dict, plus `` `define GEMM_{t}_KSTEP `` and `` `define GEMM_{t}_KGROUPS `` to the header written in `main()`.

Add two cases to `main()`. Operand ranges must match what each mode's lanes can hold — 4-bit lanes cannot carry 8-bit values:

```python
        gen_case("w4a8",     8,  8,  16, MODE_W4A8, 0.0,  109),
        gen_case("w4a4",     8,  8,  16, MODE_W4A4, 0.0,  110),
```

and inside `gen_case`, clamp the ranges by mode:

```python
    a_lo, a_hi = (-128, 128) if mode != MODE_W4A4 else (-8, 8)
    w_lo, w_hi = (-128, 128) if mode == MODE_W8A8 else (-8, 8)
```

using those in place of the hardcoded `-128, 128` for the random path.

- [ ] **Step 4: Pack operands in `tb_array.v`**

Replace the operand assignment inside `run_tile`'s streaming loop. The loop variable becomes a group index, and each lane packs `k_step` values:

```verilog
      // Stream groups. Each operand word carries k_step consecutive k-values,
      // which is how the PE reaches 2x and 4x throughput.
      for (g = 0; g < KGROUPS; g = g + 1) begin
        @(negedge clk);
        for (lane = 0; lane < P; lane = lane + 1) begin
          a_in[lane*16 +: 16] = pack_a(mt + lane, g);
          w_in[lane*16 +: 16] = pack_w(g, nt + lane);
        end
        acc_clr_in = (g == 0);
        valid_in   = 1'b1;
      end
```

with `integer g;` declared alongside the other loop variables, `KGROUPS` and `KSTEP` as module-level `integer`s set by `run_case`, and these two functions added:

```verilog
  // Pack k_step consecutive k-values of row m into one operand word.
  function [15:0] pack_a;
    input integer m, g;
    integer l, kk;
    reg [15:0] acc;
    begin
      acc = 16'h0000;
      for (l = 0; l < KSTEP; l = l + 1) begin
        kk = g*KSTEP + l;
        if (KSTEP == 1)      acc[7:0]        = A_at(m, kk);
        else if (KSTEP == 2) acc[l*8 +: 8]   = A_at(m, kk);
        else                 acc[l*4 +: 4]   = A_at(m, kk);
      end
      pack_a = acc;
    end
  endfunction

  function [15:0] pack_w;
    input integer g, n;
    integer l, kk;
    reg [15:0] acc;
    begin
      acc = 16'h0000;
      for (l = 0; l < KSTEP; l = l + 1) begin
        kk = g*KSTEP + l;
        if (KSTEP == 1)      acc[7:0]      = B_at(kk, n);
        else                 acc[l*4 +: 4] = B_at(kk, n);
      end
      pack_w = acc;
    end
  endfunction
```

Note the asymmetry in `pack_w`: weights are 4-bit in both W4A8 and W4A4, so only W8A8 uses the 8-bit form. That mirrors the spec's packing table — activations narrow at W4A4 but weights narrow at W4A8 already.

`run_case` gains `mode` and `k_step` arguments, sets `mode`, `KSTEP`, and `KGROUPS`, and every existing `run_case` call passes `2'b00, 1` for W8A8. Add two calls for the new cases:

```verilog
    $readmemh("tb/vectors/gemm_w4a8_a.hex", Amem);
    $readmemh("tb/vectors/gemm_w4a8_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_w4a8_c.hex", Cexp);
    run_case("w4a8", `GEMM_W4A8_M, `GEMM_W4A8_N, `GEMM_W4A8_K, 2'b01, `GEMM_W4A8_KSTEP);

    $readmemh("tb/vectors/gemm_w4a4_a.hex", Amem);
    $readmemh("tb/vectors/gemm_w4a4_b.hex", Bmem);
    $readmemh("tb/vectors/gemm_w4a4_c.hex", Cexp);
    run_case("w4a4", `GEMM_W4A4_M, `GEMM_W4A4_N, `GEMM_W4A4_K, 2'b10, `GEMM_W4A4_KSTEP);
```

- [ ] **Step 5: Run and confirm results plus cycle reduction**

```bash
bash scripts/msim.sh array
```

Expected: `errors=0` and `PASS`, with check count now 1,210 + 64 + 64 = **1,338**.

Both new cases have K=16. W4A8 streams 8 groups, W4A4 streams 4 — against W8A8's 16. **That reduction is the 2×/4× throughput claim, measured.** Add a `$display` reporting `KGROUPS` per case so the numbers appear in the log rather than having to be inferred.

- [ ] **Step 6: Pack operands in `tb_array_skip.v` too**

The skip testbench drives operands from a combinational `always @(*)` block keyed on the DUT's `k_idx`, which is now a group index. Apply the same packing, reading `k_step` from the DUT's new output rather than a local constant:

```verilog
  // k_idx is a group index; k_step says how many k-values share a word.
  integer lane, l, kk;
  always @(*) begin
    for (lane = 0; lane < P; lane = lane + 1) begin
      a_in[lane*16 +: 16] = 16'h0000;
      w_in[lane*16 +: 16] = 16'h0000;
      for (l = 0; l < 4; l = l + 1) begin
        if (l < k_step) begin
          kk = k_idx*k_step + l;
          if ((m_tile_base + lane) < cfg_m && kk < cfg_k) begin
            if (k_step == 1)
              a_in[lane*16 +: 8] = Amem[(m_tile_base + lane)*cfg_k + kk];
            else if (k_step == 2)
              a_in[lane*16 + l*8 +: 8] = Amem[(m_tile_base + lane)*cfg_k + kk];
            else
              a_in[lane*16 + l*4 +: 4] = Amem[(m_tile_base + lane)*cfg_k + kk];
          end
          if ((n_tile_base + lane) < cfg_n && kk < cfg_k) begin
            if (k_step == 1)
              w_in[lane*16 +: 8] = Bmem[kk*cfg_n + (n_tile_base + lane)];
            else
              w_in[lane*16 + l*4 +: 4] = Bmem[kk*cfg_n + (n_tile_base + lane)];
          end
        end
      end
    end
  end
```

Add `wire [2:0] k_step; wire [DIM_W-1:0] k_groups;` and connect both from `array_top`. The mask generate block's bound changes from `cfg_k` to `k_groups`, because the mask is now group-granular:

```verilog
      assign mask_window[g] = ((mask_addr + g) < k_groups) ? Mask[mask_addr + g]
                                                           : 1'b1;
```

- [ ] **Step 7: Run the skip suite and the full regression**

```bash
bash scripts/msim.sh array_skip
```

Expected: `PASS`, unchanged skip behaviour — the sparse cases are W8A8 so `k_step=1` and grouping is a no-op there. This step is a regression check on the rewiring, not new coverage.

```bash
bash scripts/regress.sh
```

Expected: everything PASS, M2 suite still at 90,688 checks.

- [ ] **Step 8: Verify lint**

```bash
bash scripts/lint.sh
```

Expected: `lint: clean`.

- [ ] **Step 9: Commit**

```bash
git add rtl/array/array_controller.v rtl/array/array_top.v tb/vectors/gen_gemm_vectors.py tb/modelsim/tb_array.v tb/modelsim/tb_array_skip.v
git commit -m "Add packed multi-precision streaming for 2x and 4x throughput"
```

---

## Task 11: P sweep, PPA scaling, and architecture docs

**Files:**
- Create: `syn/yosys/synth_array.ys`
- Create: `syn/quartus/array_cyclonev.qsf`, `syn/quartus/array_cyclonev.sdc`
- Create: `docs/reports/scaling.md`, `docs/architecture/array.md`
- Modify: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: all RTL
- Produces: PPA at P = 2, 4, 8 on both flows

- [ ] **Step 1: Verify P = 2 and P = 8 in simulation**

The testbenches hardcode `localparam integer P = 4;`. Change it to `2`, run, then `8`, run, then restore to `4`:

```bash
bash scripts/msim.sh array array_skip
```

Expected: `PASS` at each value. P=2 exercises the minimal skew network (one delay stage); P=8 exercises the largest generate expansion.

- [ ] **Step 2: Write the Yosys script**

Create `syn/yosys/synth_array.ys`:

```tcl
# SKY130 synthesis of the full array, for the PPA scaling curve.
#
# Run once per array size:
#   yosys -p "chparam -set P 2 array_top" syn/yosys/synth_array.ys
# The P value is set from the command line so one script serves all sizes.

read_verilog syn/sky130_fd_sc_hd__dlclkp_1.v
read_verilog rtl/primitives/mult_brick.v
read_verilog rtl/primitives/sat_add.v
read_verilog rtl/primitives/clock_gate.v
read_verilog rtl/mac/mac_precision.v
read_verilog rtl/pe/pe.v
read_verilog rtl/array/skew_buffer.v
read_verilog rtl/array/systolic_array.v
read_verilog rtl/array/k_sequencer.v
read_verilog rtl/array/array_controller.v
read_verilog rtl/array/array_top.v

chparam -set USE_ICG 0 array_top

# `synth` takes no -top here. Once chparam has specialised the module,
# hierarchy renames it to a $paramod form, so a later `synth -top array_top`
# fails with "Module 'array_top' not found". hierarchy has already set the
# top, so plain `synth` is both correct and sufficient.
hierarchy -check -top array_top
synth

# A latch would mean a combinational always block misses an assignment path.
select -assert-none t:$dlatch
select -assert-none t:$_DLATCH_*

check -assert
stat
```

- [ ] **Step 3: Run the Yosys sweep**

```bash
export PATH="/c/oss-cad-suite/bin:/c/oss-cad-suite/lib:$PATH"
for p in 2 4 8; do
  echo "=== P=$p ==="
  yosys -p "read_verilog syn/sky130_fd_sc_hd__dlclkp_1.v rtl/primitives/mult_brick.v rtl/primitives/sat_add.v rtl/primitives/clock_gate.v rtl/mac/mac_precision.v rtl/pe/pe.v rtl/array/skew_buffer.v rtl/array/systolic_array.v rtl/array/k_sequencer.v rtl/array/array_controller.v rtl/array/array_top.v; chparam -set P $p -set USE_ICG 0 array_top; hierarchy -check -top array_top; synth; select -assert-none t:\$dlatch; check -assert; stat" 2>&1 | grep -A3 "Number of cells"
done
```

Expected: three cell counts, no latches, no assertion failures.

- [ ] **Step 4: Write the Quartus project**

Create `syn/quartus/array_cyclonev.sdc`:

```tcl
# Timing constraints for the array PPA sweep.
# 10 ns (100 MHz) - tighter than the PE's 20 ns baseline, since the PE alone
# reached 116.58 MHz and the array should be characterised near its limit.

create_clock -name clk -period 10.000 [get_ports clk]
derive_clock_uncertainty
set_false_path -from [get_ports {rst_n test_en}] -to [all_registers]
```

Create `syn/quartus/array_cyclonev.qsf`:

```tcl
# Quartus project for the array PPA sweep.
# Change P with: quartus_sh --set=P=<n> array_cyclonev

set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEMA5F31C6
set_global_assignment -name TOP_LEVEL_ENTITY array_top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files

set_global_assignment -name VERILOG_FILE ../../rtl/primitives/mult_brick.v
set_global_assignment -name VERILOG_FILE ../../rtl/primitives/sat_add.v
set_global_assignment -name VERILOG_FILE ../../rtl/primitives/clock_gate.v
set_global_assignment -name VERILOG_FILE ../../rtl/mac/mac_precision.v
set_global_assignment -name VERILOG_FILE ../../rtl/pe/pe.v
set_global_assignment -name VERILOG_FILE ../../rtl/array/skew_buffer.v
set_global_assignment -name VERILOG_FILE ../../rtl/array/systolic_array.v
set_global_assignment -name VERILOG_FILE ../../rtl/array/k_sequencer.v
set_global_assignment -name VERILOG_FILE ../../rtl/array/array_controller.v
set_global_assignment -name VERILOG_FILE ../../rtl/array/array_top.v

set_global_assignment -name SDC_FILE array_cyclonev.sdc

set_parameter -name USE_ICG 0
set_parameter -name P 4

# CRITICAL: Cyclone V has hardened 9x9 DSP modes and will absorb mult_brick
# into them given the chance. If it does, the FPGA numbers measure Intel's
# multiplier rather than this architecture. Must remain 0 at every array size.
set_global_assignment -name DSP_BLOCK_BALANCING "LOGIC ELEMENTS"

set_global_assignment -name POWER_DEFAULT_TOGGLE_RATE "12.5%"

set_instance_assignment -name VIRTUAL_PIN ON -to a_in
set_instance_assignment -name VIRTUAL_PIN ON -to w_in
set_instance_assignment -name VIRTUAL_PIN ON -to drain_out
set_instance_assignment -name VIRTUAL_PIN ON -to brick_active
set_instance_assignment -name VIRTUAL_PIN ON -to mask_window
set_instance_assignment -name VIRTUAL_PIN ON -to mask_addr
set_instance_assignment -name VIRTUAL_PIN ON -to k_idx
set_instance_assignment -name VIRTUAL_PIN ON -to m_tile_base
set_instance_assignment -name VIRTUAL_PIN ON -to n_tile_base
set_instance_assignment -name VIRTUAL_PIN ON -to k_effective
set_instance_assignment -name VIRTUAL_PIN ON -to cfg_m
set_instance_assignment -name VIRTUAL_PIN ON -to cfg_n
set_instance_assignment -name VIRTUAL_PIN ON -to cfg_k
set_instance_assignment -name VIRTUAL_PIN ON -to cfg_mode
```

- [ ] **Step 5: Run the Quartus sweep**

For each of P = 2, 4, 8, edit `set_parameter -name P` in the `.qsf`, then:

```bash
QB="/d/Modelsim20.1/quartus/bin64"
cd syn/quartus
printf 'PROJECT_REVISION = "array_cyclonev"\n' > array_cyclonev.qpf
"$QB/quartus_map.exe" array_cyclonev && "$QB/quartus_fit.exe" array_cyclonev && "$QB/quartus_sta.exe" array_cyclonev
grep -E "^; (Logic utilization|.*Total registers|.*Total DSP Blocks) " output_files/array_cyclonev.fit.rpt
grep -A 4 "Slow 1100mV 85C Model Fmax Summary" output_files/array_cyclonev.sta.rpt | grep MHz
```

⚠️ **DSP blocks must be 0 at every size.** If not, `multstyle` is not taking effect and every FPGA number is invalid.

P=8 is 64 PEs and will take noticeably longer to fit.

- [ ] **Step 6: Record the scaling curves**

Create `docs/reports/scaling.md`, filling in the measured values:

```markdown
# PPA Scaling — Array Size

Measured at the end of M3. `USE_ICG=0`, `ZERO_GATE_EN=1`, `ACC_W=24`, `W=8`.

## SKY130 (Yosys, generic mapping)

| P | PEs | Cells | Cells/PE | vs P² |
|---|-----|-------|----------|-------|
| 2 | 4   | *(fill in)* | | |
| 4 | 16  | *(fill in)* | | |
| 8 | 64  | *(fill in)* | | |

## Cyclone V (Quartus 20.1, 5CSEMA5F31C6)

| P | ALMs | Registers | DSP | Fmax (MHz) |
|---|------|-----------|-----|------------|
| 2 | *(fill in)* | *(fill in)* | **0** | *(fill in)* |
| 4 | *(fill in)* | *(fill in)* | **0** | *(fill in)* |
| 8 | *(fill in)* | *(fill in)* | **0** | *(fill in)* |

Single-PE baseline for comparison: 197 ALMs, 116.58 MHz
(see [area-baseline.md](area-baseline.md)).

## Does area scale as P²?

PE count grows as P², but the skew network grows as P(P-1)/2 per operand and
the drain chains as P. If measured area grows faster than P², the skew network
is the cause, and that is a genuine finding about systolic scaling limits on an
open PDK rather than an implementation artefact.

Fmax is expected to fall with P as the operand and drain nets lengthen. The
rate of that fall is what determines whether an 8×8 array is worth building.
```

- [ ] **Step 7: Write the architecture document**

Create `docs/architecture/array.md` with exactly these sections:

```markdown
# Array Architecture

## 1. Dataflow
Output-stationary: PE(i,j) owns C[m_tile+i][n_tile+j] and streams k. Partial
sums never leave the PE, so there is no psum bus.

## 2. Skew timing
A[i][k] enters row i at time k+i. B[k][j] enters column j at time k+j. Both
reach PE(i,j) at t = k+i+j, so PE(i,j) sees index t-i-j on both operands.
Verified against numpy for M=4..16, N=4..9, K=1..13, P=2/4/8.

Cost: P(P-1)/2 registers of width 16 per operand - 6 each at P=4.

## 3. Block diagram
<the ASCII diagram from spec section 3.1>

## 4. Module hierarchy
| Module | Responsibility |
<the table from spec section 7>

## 5. Interfaces
<the port listings for systolic_array (Task 4), array_controller and
array_top (Task 8), and k_sequencer (Task 7), copied verbatim from the RTL>

## 6. Control propagation
valid and acc_clr travel rightward with A through the PE transit registers.
Because A and B are aligned by construction, one control stream following A is
sufficient and B needs none.

## 7. Drain
Accumulators double as a vertical shift register down each column. P shifts
drain a tile, bottom row first, producing P x 24b per cycle at the bottom edge.
Reading all P^2 accumulators in parallel would need P^2 x 24 wires.

## 8. Tier-2 zero-skipping
<a two-paragraph summary of spec section 5, including the sparsity table
showing unstructured yields ~2*s^4 against structured s>

## 9. Measured PPA
<link to docs/reports/scaling.md and docs/reports/skip-speedup.md>
```

This closes the `docs/architecture/` item carried forward from M2's definition of done.

- [ ] **Step 8: Add the new targets to CI**

In `.github/workflows/ci.yml`, the `simulate` job runs `bash scripts/isim.sh` with no arguments, which picks up everything in `ORDER` automatically — no change needed. Add the array synthesis check to the `synthesis` job after the existing yosys line:

```yaml
      - name: Array synthesis smoke-test
        run: |
          yosys syn/yosys/synth_array.ys | tee synth_array.log
          grep -q "Executing CHECK pass" synth_array.log
```

- [ ] **Step 9: Full regression and CI**

```bash
bash scripts/regress.sh
```

Expected: lint clean, golden tests pass, all simulation targets PASS including the M2 suite at 90,688 checks.

```bash
git add -A && git commit -m "Add array PPA scaling sweep and architecture documentation" && git push
```

Then confirm CI:

```bash
gh run list --limit 1
```

Expected: `completed success`.

---

## Definition of Done — verification against spec §9

- [ ] `skew_buffer` — delay depths verified for P = 2, 4, 8 *(Tasks 2, 10)*
- [ ] `k_sequencer` — exhaustive over all 256 window patterns *(Task 7)*
- [ ] GEMM vs numpy — all test cases pass *(Tasks 5, 6)*
- [ ] Partial tiles (M=6, N=7, K=5) correct *(Task 6)*
- [ ] K < P and K = 1 correct *(Task 6)*
- [ ] Saturation survives tiling and drain, both directions *(Task 6)*
- [ ] `partial_mask` marks valid column lanes on ragged tiles *(Task 8)*
- [ ] All three precision modes through the array *(Task 6 — see gap note below)*
- [ ] P = 2, 4, 8 verified *(Task 10)*
- [ ] Skip equivalence bit-identical *(Task 9)*
- [ ] Skip negative control fires *(Task 9)*
- [ ] **M2 regression green — 90,688 checks, 0 errors** *(Task 3)*
- [ ] `verilator --lint-only -Wall` zero warnings *(Tasks 2, 4, 7, 8)*
- [ ] Coverage ≥ 90% including new axes *(gap — see below)*
- [ ] CI green *(Task 10)*
- [ ] PPA at P = 2, 4, 8 both flows, DSP = 0 *(Task 10)*
- [ ] Measured speedup-vs-sparsity curve *(Task 9)*
- [ ] `docs/architecture/` diagrams *(Task 10)*

### Two gaps closed inline

**Precision modes through the array.** `gen_gemm_vectors.py` as written emits
only `MODE_W8A8`. Add two cases to its `main()`:

```python
        gen_case("w4a8",     8,  8,  16, MODE_W4A8, 0.0,  109),
        gen_case("w4a4",     8,  8,  16, MODE_W4A4, 0.0,  110),
```

with `MODE_W4A8, MODE_W4A4` added to the import, and two matching `run_case`
blocks in `tb_array.v` setting `mode` before the call. Operand generation must
use the narrower ranges those modes expect — `rng.integers(-8, 8, ...)` for
4-bit lanes.

**Coverage.** Extend `tb/vectors/coverage.py` with the six axes from spec §6.6
(array size P, tile shape, K vs P, sparsity, skip enable, skip run length),
sampled from the GEMM case list and mask files the same way the existing axes
are sampled from the vector files. The 90% gate and the existing seven axes are
unchanged.
