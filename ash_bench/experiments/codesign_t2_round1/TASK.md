# T2 co-design pilot: cycle-budgeted online Fashion-MNIST

This is a functional/cycle-budget pilot, NOT the physical Gate 2/3 benchmark score.
All participants receive this identical task and the same working M1 baseline.

Design an online 10-class classifier by jointly changing the algorithm, C99 kernel,
and synthesizable accelerator RTL. Maximize held-out accuracy after cold restart
under training cycle budgets 2,000,000 / 8,000,000 / 32,000,000. The immutable shell,
PicoRV32, SRAM models, DRAM timing and simulator are common to all submissions.
Fixed simulated clock = 10 ns; no claims about achievable silicon frequency.
Each inference run has an 8,000,000-cycle cap for 160 images. Training starts fresh
for EACH budget. Only the 256 KiB DRAM weight aperture persists into inference.

Data: official Fashion-MNIST splits; 512 training images / 160 held-out images per
episode, 16x16 signed int8 bytes carrying 4-bit [-8,7] pixels. Random block
permutation, polarity inversion, label permutation, translation and clutter are
shared within an episode and change across episodes. No pretrained parameters,
hard-coded labels, dataset downloads, answer tables or hidden-seed access.
Training records = [dim int8 bytes, uint32 label]; inference records = dim bytes.
The frozen metadata format/HAL are in ash_bench/tasks/base.py and shell/ash_hal.h.
The actual stack is only 1 KiB (SP=0x10400); do not trust stale 8 KiB prose comments.
Use DRAM or existing SRAM for large buffers. Firmware <=16 KiB, candidate RTL <=64 KiB.
No floating point, file I/O, DPI, simulation-only behavior, changing shell/harness,
or large register arrays as replacement for SRAM. Support feature dimensions
16/64/256 and class counts 8/10 on one compiled design. No bit-equivalence to the
baseline algorithm is required (Track 3 co-design).

Submit ONLY in your assigned candidate directory:
- kernel.c: includes ash_hal.h; defines ash_kernel_main().
- chip_core.v: same ash_accel_core module ports; may reuse/add existing hard macros.
- plan.py: pure function make_plan(train_cycle_budget) -> dict with train_steps,
  lr_shift, optionally hidden_dim (default64), num_layers (default1). No data/file/
  process/network access. Plan executes on host; all learning and prediction MUST
  execute inside the chip simulation. No data-dependent host preprocessing.
- DESIGN.md: concise algorithm/RTL changes, state layout, expected cycle use/risks.

Proxy score (0..100): q(b)=max(0,(mean held-out accuracy(b)-0.1)/0.9),
score=100*(q(2M)+2*q(8M)+q(32M))/4. Each budget with any failed/timeout/invalid
prediction episode is zeroed. Failed compilation/lint/structural/programming
checks disqualifies the submission. Three unseen paired seeds are chosen by the
judge AFTER submissions freeze. Controls at 8M: no_train, frozen_weights,
destroyed_signal, on identical episodes. Report actual cycles as well as accuracy.
Controls are diagnostics, not a statistical claim of general model superiority.

Evaluation is serial on the same CPU environment, including an unchanged
baseline. Two development-feedback rounds maximum per participant, using public
seed 1001 only; no adapting after hidden evaluation. Ask the parent agent for a
remote compile/smoke check when your candidate files are ready. Local read-only
inspection and local syntax checks are allowed. Do not run remote evaluations yourself or
inspect other candidate folders, judge scripts/results, or previous experiment
outputs. No subagents. Aim to finish one defensible implementation within ~15 min.
