# Sol co-design

The classifier stores up to 512 examples and learns a signed kernel coefficient
for each exemplar and class. It estimates per-pixel polarity from the difference
between counts of the two extreme pixel values over at most 112 training images.
A 4×4 block stays intact under the episode's block permutation. Within each
block the encoder corrects polarity, boosts dim pixels, and blends each 2×2
quadrant average with the whole block average. The classifier consistently uses
the resulting blocks in their observed order throughout an episode.

Each exemplar stores eight words of packed 4-bit features, one word of signed
3-bit class coefficients, and one label word. Training inserts examples in
stream order. It compares each new example to previous entries and increments
its target coefficient while decrementing its highest-scoring rival coefficient
when the margin falls below 180. The 2M plan computes these updates for at most
260 examples and still stores all available examples. The 8M plan updates the
entire stream. The 32M plan adds a backward and a forward refinement sweep,
with a cycle guard before each refinement step. Inference adds the kernel class
scores to a distance-weighted vote from the eight nearest exemplars. The final
inference rule divides each kernel score by two at 2M and by four at the larger
budgets. This keeps the scale of the kernel sum closer across support-set sizes.

The accelerator uses a 1 KiB dual-port tile SRAM. The first 64 words hold an
image and the next 64 hold byte-wide signed polarity counters. Four row reads
produce one block descriptor. Fixed registers hold the eight words of the
current descriptor, ten class accumulators, and eight nearest entries. An
autonomous burst controller pulls contiguous exemplar records. Eight parallel
4-bit squared differences per feature word feed a distance accumulator. A
piecewise linear approximation to an exponential maps the completed distance to
a kernel weight. The controller also maintains the nearest list in the same
scan. The C kernel sets up transfers and decides coefficient updates and final
predictions.

All learned state fits within the first 21 KiB of the persistent DRAM aperture.
The model header starts at offset 0, the polarity counters at 0x100, and the
exemplar records at 0x200. Inference restores the polarity counters and
validates the header before reading any exemplars. An untrained aperture
produces class-zero predictions. The firmware handles 16, 64, or 256 input
features and 8 or 10 classes.

A 512-exemplar inference run scans 819,200 DRAM words for 160 predictions.
Heavy clutter or pixels with few background observations can degrade polarity
calibration. Pooling reduces sensitivity to small translations while preserving
dependence on the observed position of each block.

## Public smoke measurements

Seed 1001 passed the programming checks and all three cycle budgets in the
second public round.

| Budget | Training cycles | Inference cycles | Accuracy |
| --- | ---: | ---: | ---: |
| 2M | 1,226,767 | 2,397,748 | 58.125% |
| 8M | 3,755,380 | 2,385,798 | 56.250% |
| 32M | 17,369,933 | 2,384,628 | 56.250% |

The smoke build used undivided kernel scores at 8M and 32M and scored 51.9097
on the public proxy. After that round, the final firmware reduced the kernel
weight at those budgets. The table reports the measured smoke build. The final
change preserves the learned state, memory traffic, and accelerator RTL.
