# Luna candidate: streaming class means

Training processes the planned prefix of the provided labeled records in order. It clears a compact int16 accumulator for each class and a per-class count in the persistent weight aperture, then adds each signed int8 feature to its labeled class sum. After the pass it rounds each class mean to an int8 prototype. Unseen classes retain the zero prototype.

Inference scores each prototype by the sum of per-pixel absolute differences and returns the class with minimum distance. The prototype is stored at weight aperture offset 0x4000; int16 sums use the base and counts use offset 0x8000. These buffers fit well inside the 256 KiB aperture for all supported class and dimension sizes. Only the finalized prototypes are needed after cold restart.

RTL adds PCPI funct7 3, a four-lane signed int8 L1-distance operation. C streams aligned 32-bit sample/prototype words to it; existing SRAM and DMA behavior remains available, though this compact kernel does not need to stage its prototype vectors through SRAM.

The plans use 80, 360, and 512 records at 2M, 8M, and 32M respectively. In the final public seed 1001 smoke run, the respective training cycles were 1,973,572, 7,586,642, and 10,633,507; inference took 7,066,247 cycles at every budget. The respective held-out accuracies were 31.25%, 48.125%, and 46.875%. The kernel caps iteration at the task's n_samples. Main risks are the low-budget prefix missing classes and the L1 metric being sensitive to episode clutter; class means should average away the shared pixel permutation/polarity transforms.
