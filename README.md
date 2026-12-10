# ASH-Bench

**English** | [简体中文](README.zh-CN.md)

ASH-Bench (**A**lgorithm-**S**oftware-**H**ardware Co-Design Benchmark) evaluates whether an AI agent can jointly design a learning algorithm, bare-metal RISC-V C99 firmware, and a synthesizable Verilog-2005 accelerator under shared compute and memory budgets. Both training and cold-restart inference run inside cycle-accurate RTL simulation attached to a physically timed off-chip DRAM model.

As Sara Hooker argued in [*The Hardware Lottery*](https://arxiv.org/abs/2009.06489) (Hooker, 2021), research ideas often win out when their computation aligns with available software and silicon, as deep learning and Transformers did on GPUs. Most coding and hardware benchmarks still isolate one layer of that stack: ML benchmarks hold PyTorch and GPUs fixed, kernel benchmarks optimize a fixed operator for a fixed chip, and RTL benchmarks test isolated modules against a golden trace. ASH-Bench opens all three layers at once so candidates must balance statistical efficiency, memory traffic, firmware control overhead, and custom hardware parallelism.

## System architecture

ASH-Bench mirrors the three-layer stack of modern AI training systems in miniature, down to an off-chip memory bottleneck:

```mermaid
flowchart TD
    subgraph Real["Real-World AI Training Stack"]
        R1["L1: Algorithm & Scaling Laws<br/>PyTorch / JAX model & optimizer<br/>Low-bit training & compute-optimal sizing"]
        R2["L2: Device Kernels & Firmware<br/>CUDA C++ / Triton / Ascend C / RISC-V tile code<br/>Loop tiling, SRAM staging & double-buffering"]
        R3["L3: AI Accelerator Silicon (RTL)<br/>GPU Tensor Cores / TPU systolic engines<br/>On-chip SRAM banks & burst DMA controllers"]
        R4["Off-Chip High-Latency Memory<br/>HBM / GDDR / LPDDR<br/>Persistent model checkpoints"]
        R1 --> R2 --> R3 --> R4
    end

    subgraph ASH["ASH-Bench Co-Design Stack"]
        A1["L1: Algorithm & Planner (plan.py / plan_and_ref.py)<br/>Pure host budget allocation<br/>On-chip integer / fixed-point learning rule"]
        A2["L2: Bare-Metal C99 Firmware (kernel.c, max 16 KiB)<br/>Runs on on-chip PicoRV32 scalar core<br/>Tiling, MMIO control & custom PCPI dispatch"]
        A3["L3: Verilog-2005 Accelerator (chip_core.v, max 64 KiB)<br/>Custom parallel fixed-point datapaths<br/>Dual-port SRAM macros & shared 32-bit burst DMA"]
        A4["Off-Chip Timed 16 MiB DRAM<br/>40 ns CAS hit / 80 ns row-miss penalty<br/>256 KiB persistent cold-restart weight aperture"]
        A1 --> A2 --> A3 --> A4
    end
```

Inside the simulator, every submission plugs into an immutable top-level chip shell ([`ash_chip_top.v`](ash_bench/ash_bench/shell/ash_chip_top.v)) and replaces three components across the stack:

```text
+-----------------------------------------------------------------------+
| Host budget planner: plan.py / plan_and_ref.py (no access to data)    |
+-----------------------------------+-----------------------------------+
                                    | runtime plan header
                                    v
+-----------------------------------------------------------------------+
| Frozen top-level chip shell: ash_chip_top.v (46 signal pins)          |
|                                                                       |
|  +-----------------------------+     MMIO (0x4000_0000) & PCPI        |
|  | PicoRV32 (RV32IM)           |<----------------------------------+  |
|  | - kernel.c (C99, <= 16 KiB) |                                   |  |
|  | - 2 KiB I-cache SRAM        |     +-----------------------------+  |
|  | - 2 KiB scratchpad SRAM     |     | Custom accelerator          |  |
|  +--------------+--------------+     | - chip_core.v (<= 64 KiB)   |  |
|                 |                    | - custom datapaths & FSMs   |  |
|                 |                    | - on-chip dual-port SRAMs   |  |
|                 |                    +--------------+--------------+  |
|                 v                                   v                 |
|  +-----------------------------------------------------------------+  |
|  | Arbitrated 32-bit internal burst fabric -> 16-bit DRAM link     |  |
|  +--------------------------------+--------------------------------+  |
+-----------------------------------|-----------------------------------+
                                    v
+-----------------------------------------------------------------------+
| Off-chip 16 MiB DRAM model (40 ns CAS hit, 80 ns row miss, 1 KiB row) |
| - 0x2000_0000: episode metadata & runtime plan                        |
| - 0x2001_0000: 256 KiB persistent weight aperture (survives restart)  |
| - 0x2010_0000: training or test sample stream                         |
| - 0x2080_0000: inference prediction output buffer                     |
+-----------------------------------------------------------------------+
```

- `plan_and_ref.py` or `plan.py` (algorithm and budget planner): A pure host function maps a training budget to runtime hyperparameters (`train_steps`, `lr_shift`, `hidden_dim`, `num_layers`) without reading task data, files, or external state. All feature extraction, parameter updates, and predictions execute inside the simulated chip using integer or fixed-point arithmetic.
- `kernel.c` (bare-metal C99 firmware, `<= 16 KiB` `.text + .rodata`): Compiled with Clang/LLD for `rv32im` on PicoRV32 ([`ash_hal.h`](ash_bench/ash_bench/shell/ash_hal.h), 1 KiB stack at `0x10400` inside a 2 KiB scratchpad SRAM). Firmware schedules training and inference and controls the accelerator through memory-mapped I/O (`0x4000_0000`) and RISC-V custom coprocessor instructions (`PCPI custom-0..3`).
- `chip_core.v` (Verilog-2005 accelerator, `<= 64 KiB`): Implements `ash_accel_core` inside the frozen shell. Candidates can instantiate on-chip dual-port SRAM macros, build custom fixed-point pipelines, and transfer contiguous 32-bit bursts over the shared DMA fabric.

Each episode transforms the input distribution with per-episode keys (such as block permutation, pixel polarity flips, label permutation, translation, and clutter in T2), preventing hard-coded parameters. Training runs in one Verilator process and writes learned state to the 256 KiB persistent DRAM weight region (`0x2001_0000`). Inference boots a fresh simulation process from cold reset, clearing all registers and on-chip SRAMs while keeping only those 256 KiB of DRAM weights to score held-out samples. Three diagnostic controls (`no_train`, `frozen_weights`, and `destroyed_signal` with shuffled training labels) verify that held-out accuracy comes from on-chip learning.

## Evaluation gates and current status

| Stage | What it checks | Status |
| --- | --- | --- |
| Gate 0: Static and 4-state RTL checks | Firmware cap (`<= 16 KiB`), RTL source cap (`<= 64 KiB`), Verilator lint, Yosys latch/loop and flip-flop memory-abuse rules, and Icarus Verilog 4-state `X`-propagation reset test | Operational |
| Gate 1: Programmability and cold restart | Single compiled hardware and firmware binary tested across multiple feature dimensions (`16 / 64 / 256`) and class counts (`8 / 10`), verifying cold-restart DRAM weight persistence | Operational |
| Functional task evaluation (T2, T3) | End-to-end RTL training, cold-restart held-out inference, and learning controls under cycle budgets at a nominal 10 ns simulation clock on T2 (Fashion-MNIST) and T3 (procedural state tracking) | Operational (proxy scoring) |
| Gate 2 & Gate 3: Physical signoff and energy scaling | `sky130` place-and-route, multi-corner (`SS/TT/FF`) SRAM timing, DRC/LVS/IR-drop signoff, and calibrated switching-energy budget scoring (`mm^2 * ms` and `mJ`) | In progress |

Synthesis, placement, and global-routing prechecks (`run_benchmark.py --precheck`) are implemented, while validated multi-corner (`SS/TT/FF`) OpenRAM macro views, detailed-routing DRC/LVS/IR-drop signoff, and calibrated activity-based energy models are still in progress (`run_benchmark.py` leaves the formal physical `score` as `null` until those views and models are verified). Current experiments therefore report cycle-budget proxy scores under a fixed 10 ns nominal simulation clock rather than signed-off silicon frequency, die area, or chip energy.

## T2 Fashion-MNIST co-design pilot

In the first blind co-design pilot ([`codesign_t2_round1`](ash_bench/experiments/codesign_t2_round1/README.md)), three models (`gpt-6.2-sol`, `gpt-6-luna`, and `gpt-6.1-terra`) started from the identical M1 baseline and independently modified the algorithm, C99 firmware, and Verilog accelerator on T2. Each episode samples 512 training images and 160 held-out test images from official 10-class Fashion-MNIST splits, downsampled to 16x16 4-bit signed pixels (`[-8, 7]`) with per-episode 4x4 block permutation, pixel polarity inversion, label permutation, translation, and clutter. Each participant received at most two feedback rounds on public seed `1001`. Submissions were frozen ([`freeze.json`](ash_bench/experiments/codesign_t2_round1/freeze.json)) before evaluation on three unseen seeds (`239483610`, `1684472814`, `1192023513`) across `2M`, `8M`, and `32M` training-cycle budgets, with an `8M`-cycle cap per 160-image inference batch.

| Submission | Proxy score (/100) | 2M accuracy | 8M accuracy | 32M accuracy | 32M train cycles | Infer cycles (160 images) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sol (`gpt-6.2-sol`) | **53.07** | **58.13%** | **57.50%** | **57.92%** | 17.368M | 2.437M |
| Luna (`gpt-6-luna`) | 38.48 | 40.42% | 46.67% | 44.79% | 10.633M | 7.066M |
| Terra (`gpt-6.1-terra`) | 34.49 | 39.79% | 41.46% | 41.46% | **7.996M** | **1.350M** |
| M1 baseline | 17.94 | 15.00% | 25.00% | 39.58% | 22.196M | 5.085M |

Accuracies and cycle counts are three-seed means. The proxy score combines normalized above-chance accuracy `q(b) = max(0, (acc(b) - 0.1) / 0.9)` across budgets as `100 * (q(2M) + 2*q(8M) + q(32M)) / 4`. Starting from the same baseline, the three models converged on distinct hardware-algorithm designs:

- `Sol` (`53.07` score, `57.92%` at 32M): Estimates per-pixel polarity from extreme pixel counts, pools 4x4 blocks into compact descriptors aligned with the episode's block structure, and learns margin-updated exemplar kernel coefficients paired with 8-nearest-neighbor voting. Its RTL couples a 1 KiB dual-port tile SRAM with an autonomous burst-DMA exemplar scanner that computes eight 4-bit squared differences per word in parallel and maps distances through a piecewise-linear exponential kernel.
- `Luna` (`38.48` score, `44.79%` at 32M): Accumulates streaming `int16` per-class feature sums during training, rounds them into compact `int8` class-mean prototypes in persistent DRAM, and predicts by minimum L1 distance. Its RTL adds a 4-lane signed `int8` absolute-difference `PCPI` instruction streamed from the C99 loop.
- `Terra` (`34.49` score, `1.350M` inference cycles): Maintains exponentially weighted online `int8` class prototypes (`w <- clip(w + x - floor(w/8))`) staged in dual-port tile SRAM via burst DMA, ranking classes by `16*dot(x, w) - dot(w, w)`. Its RTL adds a packed 4-lane prototype update instruction and a 2-clock dual-port SRAM streaming dot-product `PCPI` datapath, finishing batch inference in 19.1% of Luna's cycles and 55.4% of Sol's.

All four submissions passed the functional gates, and all 72 evaluation runs finished cleanly. Under the 8M learning controls, `no_train` and `frozen_weights` dropped to 8.33% to 10.00% accuracy across all designs (10-class chance is 10%), confirming reliance on learned DRAM state. Because this pilot tests a single task on three seeds under fixed-clock cycle budgets without physical signoff, it does not establish a general model ranking. Full learning-control tables, frozen source hashes, and structured logs are available in [`COMPARISON.md`](ash_bench/experiments/codesign_t2_round1/COMPARISON.md), [`codesign_t2_round1/README.md`](ash_bench/experiments/codesign_t2_round1/README.md), and [`comparison.json`](ash_bench/experiments/codesign_t2_round1/comparison.json).

## Quickstart

Toolchain bootstrap targets Linux x86-64 with Bash, Git, `curl`, `tar`, and network access. The script creates a self-contained micromamba environment inside `ASH_WS` with Python 3.11, Clang/LLD, Verilator, Icarus Verilog, Yosys, and PicoRV32 RTL sources (`pip install -e ./ash_bench` alone installs only the Python package, not the compilers or RTL simulators).

### 1. Bootstrap and run baseline functional checks

```bash
git clone https://github.com/0huu/ASH-Bench.git
cd ASH-Bench
export ASH_WS="$PWD/.ash-workspace"
ASH_INSTALL_PNR=0 bash ash_bench/scripts/bootstrap_remote.sh
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
python -m pip install -e ./ash_bench

# Run Gate 0 and Gate 1 checks on the M1 baseline chip
python ash_bench/scripts/run_smoke.py --out "$ASH_WS/runs/smoke"

# Download official Fashion-MNIST splits and run T2 + T3 functional episodes
python ash_bench/scripts/prepare_fashion_mnist.py
python ash_bench/scripts/run_functional.py \
  --build "$ASH_WS/runs/smoke/gate1" \
  --out "$ASH_WS/runs/functional.json"
```

### 2. Reproduce a frozen T2 co-design submission

```bash
export ASH_WS="$PWD/.ash-workspace"
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
python ash_bench/experiments/codesign_t2_round1/judge.py \
  --candidate ash_bench/experiments/codesign_t2_round1/frozen/sol \
  --out "$ASH_WS/runs/codesign-rerun/sol" \
  --seeds 239483610 1684472814 1192023513
```

Replace `frozen/sol` with `frozen/luna`, `frozen/terra`, or `frozen/baseline` to evaluate the other frozen submissions. Environments, downloaded datasets, and run outputs remain in `.ash-workspace/` (excluded from Git). For unit tests and `sky130` physical-precheck commands, see [`ash_bench/README.md`](ash_bench/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`ash_bench/ash_bench/shell/`](ash_bench/ash_bench/shell) | Frozen top-level RTL shell (`ash_chip_top.v`), C99 HAL (`ash_hal.h`), SRAM macro models, linker script, and Verilator harness |
| [`ash_bench/ash_bench/gates/`](ash_bench/ash_bench/gates) | Gate 0 static and 4-state checks, Gate 1 programmability and cold-restart checks, and Gate 2/3 physical and scaling scaffolds |
| [`ash_bench/ash_bench/tasks/`](ash_bench/ash_bench/tasks) | Episode generators, Fashion-MNIST loader and transforms, learning controls, and evaluators |
| [`ash_bench/ash_bench/baselines/m1_smoke_chip/`](ash_bench/ash_bench/baselines/m1_smoke_chip) | Reference M1 co-design baseline (`plan_and_ref.py`, `kernel.c`, `chip_core.v`) |
| [`ash_bench/scripts/`](ash_bench/scripts) | Toolchain bootstrap, dataset preparation, smoke checks, and benchmark entrypoints |
| [`ash_bench/experiments/codesign_t2_round1/`](ash_bench/experiments/codesign_t2_round1/README.md) | Blind T2 pilot protocol, frozen submissions (`sol`, `luna`, `terra`, `baseline`), judge, and result summaries |
| [`ash_bench/README.md`](ash_bench/README.md) | Environment validation, unit test suite, and physical signoff boundaries |
| [`benchmark_redesign.md`](benchmark_redesign.md) | Full ASH-Bench architecture specification and target physical evaluation protocol |
