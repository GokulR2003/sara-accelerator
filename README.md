# Self-Adaptive Reconfigurable Systolic AI Accelerator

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

## Verification

Testbenches are written in Python with [cocotb](https://www.cocotb.org/),
checked against a numpy golden model that is written *before* the RTL.

Because operands are small, key modules are verified **exhaustively** rather
than sampled:

- `mult_brick` — all **1,024** input combinations
- `mac_precision` (W8A8) — all **65,536** operand pairs
- `pe` — property-based: gated output must be **bit-identical** to ungated

Plus `verilator --lint-only -Wall` at zero warnings on every commit, and full
regression in CI.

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
| Simulation | Icarus Verilog + cocotb |
| Lint | Verilator |
| ASIC synthesis | Yosys (SKY130) |
| Physical design | OpenLane 2 |
| FPGA | Quartus Prime 20.1, Cyclone V |
| Waveforms | GTKWave |

All of the open-source tools ship prebuilt in
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build).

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
