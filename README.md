# Self-Adaptive Reconfigurable Systolic AI Accelerator

[![CI](https://github.com/GokulR2003/sara-accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/GokulR2003/sara-accelerator/actions/workflows/ci.yml)

A precision-scalable systolic AI accelerator IP core for ultra-low-power edge
inference, implemented in synthesizable Verilog and taken through both FPGA
(Intel Cyclone V) and an open-source RTL-to-GDSII flow (SKY130 / OpenLane).

> **Status:** early development — sub-project 1 of 8 (precision-scalable MAC + PE).
> See [`docs/superpowers/specs/`](docs/superpowers/specs/) for the current design spec.

---

## What this is

A reusable semiconductor IP core targeting TinyML workloads — ECG
classification, wearable inference, smart cameras, industrial IoT — where energy
per inference is the binding constraint.

The core contribution is a **precision-scalable MAC** built from four 4×4
signed multiplier "bricks" that recombine at runtime into three modes:

| Mode | Bricks per MAC | MACs/cycle | Motivation |
|------|----------------|------------|------------|
| **W8A8** | 4 | **1×** | Baseline accuracy, unpruned layers |
| **W4A8** | 2 | **2×** | Standard TinyML quantization |
| **W4A4** | 1 | **4×** | Aggressive / QAT-trained layers |

Precision scaling delivers *throughput*, not just power savings — the four
sub-multipliers become four independent MACs at low precision, and because the
array is output-stationary, their products are consecutive `k`-steps of the same
dot product and sum into a single accumulator.

## Target workload, and why the architecture looks like this

The accelerator is evaluated end-to-end on
[ECG-DKS-Attention](https://github.com/GokulR2003/ECG-DKS-Attention) — a
lightweight CNN with Dynamic Kernel Switching and self-attention, trained on the
MIT-BIH Arrhythmia Database (99,443 beats, 5 AAMI classes), developed under the
MeitY Chips-to-Startup programme.

One inference costs roughly **13 M MACs**. A 4×4 array at 50 MHz delivers:

| Mode | Latency | Inferences/s |
|------|---------|--------------|
| W8A8 | ~16 ms | ~60 |
| W4A4 | ~4 ms | ~245 |

Arrhythmia detection needs about **one inference per heartbeat — roughly 1 Hz.**
The design therefore has 60–245× more throughput than the application needs.

That surplus is the whole argument. Excess throughput is worthless in a wearable;
converting it into energy savings is not. Precision scaling, zero-gating, and
clock gating exist to perform that conversion — and the accompanying per-layer
sensitivity analysis determines how far each layer can be pushed before accuracy
degrades.

Because the model already switches kernels (3/5/7) at runtime and the array
reconfigures at runtime, adaptivity appears at both the model and hardware
levels of the same system.

## Architecture at a glance

- **Output-stationary systolic array** — partial sums never leave the PE,
  eliminating the psum bus
- **Per-brick zero gating** — lane-wise zero detection gates individual
  sub-multipliers, not whole PEs
- **Real clock gating** — explicit ICG instantiation on SKY130, clock-enable on
  FPGA, behind one portable wrapper
- **Shift-chain readout** — accumulators double as a vertical shift register,
  fitting a narrow pin budget

## On "zero-skipping"

Output-stationary dataflow requires operands to march every cycle so downstream
PEs receive them on schedule. A PE **cannot** skip a cycle without
desynchronizing its neighbours. Zero-handling therefore splits into two
mechanisms, which this project implements and measures **separately**:

| Tier | Mechanism | Scope | Saves cycles? | Saves power? | Sparsity |
|------|-----------|-------|---------------|--------------|----------|
| 1 | Zero-**gating** | Per-brick | No | Yes | Unstructured |
| 2 | Zero-**skipping** | Per-wavefront | **Yes** | Yes | Structured |

Conflating these is a common defect in the literature — claiming Tier 2's
latency benefit while implementing Tier 1.

## Verification — current status

A Python golden model, written *before* the RTL, is the single source of truth.
It generates test vectors; plain Verilog testbenches apply them and compare.
The testbenches contain no arithmetic of their own, because a testbench that
recomputes the DUT's algorithm shares its misunderstandings and passes when
both are wrong.

The same suite runs under **ModelSim** locally and **Icarus** in CI.

| Testbench | Checks | Result | Coverage |
|-----------|--------|--------|----------|
| `mult_brick` | 1,024 | ✅ 0 errors | **Exhaustive** — every reachable input |
| `sat_add` | 1,298 | ✅ 0 errors | Saturation corners + range sweep |
| `mac_precision` | 77,144 | ✅ 0 errors | **All 65,536 W8A8 pairs exhaustively** |
| `mac_stream` | 3,841 | ✅ 0 errors | Accumulation, saturation, sparsity, mode transitions |
| `pe` | 563 | ✅ 0 errors | Transit registers, shift chain, observability |
| `pe_equiv` | 6,818 | ✅ 0 errors | Gating equivalence, 3 modes × 5 sparsity levels |
| **Total** | **90,688** | **✅ 0 errors** | **Functional coverage 29/29 bins = 100%** |

Plus `verilator --lint-only -Wall` at **zero warnings**.

Two things worth calling out:

**The gating equivalence property.** Zero gating is a power optimisation, so it
must be functionally invisible. Two PEs — gating on and off — are driven from
identical stimulus and their accumulators must match bit-for-bit on every
cycle. The last test in that suite is a **negative control**: without it,
gating logic that was accidentally dead would make every equivalence check
pass vacuously.

**`mac_stream` runs its vectors twice, deliberately.** Per-step draining
localises an error to the step that caused it; back-to-back streaming
exercises pipeline overlap, which per-step never does. A design can pass the
first and fail the second — that is exactly a pipelining bug.

## Synthesis results — one PE

| | SKY130 (Yosys) | Cyclone V (Quartus 20.1) |
|---|---|---|
| Size | 1,344 cells | **197 ALMs** (< 1%), 272 ALUTs |
| Registers | 107 | 112 |
| **DSP blocks** | — | **0 / 87** ✅ |
| **Fmax** | — | **116.58 MHz** (slow, 85 °C) |
| Latches | **0** (asserted) | — |
| Timing | — | Met, +11.4 ns slack |

Zero DSP blocks is the number that matters: Cyclone V would otherwise absorb
`mult_brick` into a hardened 9×9 DSP, and the FPGA results would measure
Intel's multiplier instead of this architecture.

At 116.58 MHz a 4×4 array runs the target ECG model in **7.0 ms (W8A8)** to
**1.7 ms (W4A4)** — 144–576× more throughput than 1 Hz arrhythmia detection
needs. That surplus is what precision scaling converts into energy savings.

See [`docs/reports/area-baseline.md`](docs/reports/area-baseline.md).

## Repository layout

```
rtl/primitives/   mult_brick.v  clock_gate.v  sat_add.v
rtl/mac/          mac_precision.v
rtl/pe/           pe.v
rtl/array/        (sub-project 2)
golden/           mac_model.py          <- executable specification
tb/cocotb/        test_*.py
syn/quartus/      Cyclone V synthesis, timing, PowerPlay
syn/yosys/        SKY130 synthesis, area
asic/openlane/    RTL-to-GDSII
docs/             specs, architecture, reports
```

## Toolchain

| Purpose | Tool |
|---------|------|
| Simulation (local) | ModelSim ASE |
| Simulation (CI) | Icarus Verilog |
| Golden model / vectors | Python 3.12 + numpy |
| Lint | Verilator |
| ASIC synthesis | Yosys (SKY130) |
| Physical design | OpenLane 2 *(M7)* |
| FPGA | Quartus Prime 20.1, Cyclone V |
| Waveforms | GTKWave |

The open-source tools ship prebuilt in
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build).

```bash
bash scripts/regress.sh
```

Runs lint, the golden model tests, the full RTL regression, and coverage.
Test vectors are generated on demand — deterministic, so they are not
committed.

## Roadmap

| Milestone | Output |
|-----------|--------|
| M0 | Toolchain, CI, golden model, `mult_brick` |
| M1 | `mac_precision` — three modes, exhaustively verified |
| M2 | `pe` — gating equivalence proven |
| M3 | 4×4 reconfigurable array + controller |
| M4 | Memory subsystem + UART host interface |
| M5 | Adaptive runtime precision controller |
| M6 | FPGA implementation and hardware demo |
| M7 | SKY130 RTL-to-GDSII, DRC/LVS clean |
| M8 | Paper and documentation |

## Related work

Bit Fusion (ISCA'18), BitBlade (DAC'19), DVAFS (DATE'17), Envision (ISSCC'17),
Stripes (MICRO'16), Loom (DAC'18), Eyeriss (JSSC'17), SCNN (ISCA'17),
Cnvlutin (ISCA'16), Gemmini (DAC'21).

## Licence

To be selected before first public release — Apache 2.0 with an explicit patent
grant is the likely choice for a hardware IP core.
