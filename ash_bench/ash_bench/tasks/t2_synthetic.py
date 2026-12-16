"""Synthetic debug fixture only; this is not the Fashion-MNIST benchmark.

T2 Task: Cluttered & Shifted 16x16 4-bit Multi-Class Vision (8 Classes).

Constructs realistic structured 16x16 4-bit grayscale object templates (garment/shape silhouettes with
internal texture gradients modeled after downsampled Fashion-MNIST categories) subjected to:
  1. Random spatial translation jitter (+/- 2 pixels in x and y);
  2. Random 3x3 background clutter patches & additive sensor noise;
  3. Episode-secret 4x4 patch permutation + polarity flip mask (defeats hardcoded ROM CNN filters);
  4. Episode-secret class label permutation.

Why this creates strong ASH architectural tension:
  - Naive dense MLP over 256 pixels lacks shift invariance, overfits small sample counts, and burns DRAM;
  - Convolutional / local patch-pooling / ternary-or-binary XNOR-Popcount hardware shares weights across
    spatial positions and achieves substantially higher accuracy per unit silicon-time & energy.
"""

import numpy as np

from .base import EpisodeData


NUM_CLASSES = 8
IMG_H = 16
IMG_W = 16
FLAT_DIM = IMG_H * IMG_W  # 256 signed int8 features (values in [-8, +7] representing centered 4-bit pixels)


def _render_base_prototype(cls_id: int) -> np.ndarray:
    """Create 8 distinct 10x10 object prototypes with multi-scale strokes & interior gradients."""
    g = np.zeros((10, 10), dtype=np.float32)
    yy, xx = np.mgrid[0:10, 0:10]
    if cls_id == 0:  # T-shirt silhouette
        g[1:4, 1:9] = 10.0
        g[3:9, 3:7] = 12.0
        g[1:3, 4:6] = 3.0
    elif cls_id == 1:  # Trouser dual-leg
        g[1:4, 2:8] = 11.0
        g[4:9, 2:4] = 12.0
        g[4:9, 6:8] = 12.0
    elif cls_id == 2:  # Pullover / long sleeves
        g[1:4, 2:8] = 10.0
        g[2:9, 1:3] = 11.0
        g[2:9, 7:9] = 11.0
        g[3:8, 3:7] = 8.0
    elif cls_id == 3:  # Dress flared trapezoid
        for r in range(1, 9):
            half = 1 + (r // 2)
            g[r, max(1, 5 - half):min(9, 5 + half)] = 11.0
    elif cls_id == 4:  # Boot / L-profile
        g[1:8, 5:8] = 11.0
        g[6:9, 2:8] = 13.0
    elif cls_id == 5:  # Bag with handle
        g[4:9, 2:8] = 11.0
        g[5:8, 3:7] = 6.0
        g[1:4, 3:4] = 10.0
        g[1:4, 6:7] = 10.0
        g[1:2, 3:7] = 10.0
    elif cls_id == 6:  # Ring / Hollow emblem
        dist = np.sqrt((yy - 4.5) ** 2 + (xx - 4.5) ** 2)
        g[(dist >= 2.2) & (dist <= 4.2)] = 12.0
    else:  # Diagonal sneaker wedge
        for r in range(3, 9):
            c_start = max(1, 9 - r)
            g[r, c_start:9] = 11.0
        g[7:9, 1:9] = 13.0
    return g


_PROTOS = [_render_base_prototype(c) for c in range(NUM_CLASSES)]


def _sample_images(
    rng: np.random.Generator,
    n_samples: int,
    patch_perm: np.ndarray,
    polarity_mask: np.ndarray,
    label_perm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.zeros((n_samples, FLAT_DIM), dtype=np.int8)
    ys = np.zeros(n_samples, dtype=np.uint8)

    for i in range(n_samples):
        raw_c = int(rng.integers(0, NUM_CLASSES))
        canvas = np.zeros((IMG_H, IMG_W), dtype=np.float32)

        # Random spatial translation jitter in [0..6] around center 3
        oy = int(rng.integers(1, 6))
        ox = int(rng.integers(1, 6))
        scale = float(rng.uniform(0.8, 1.2))
        canvas[oy:oy + 10, ox:ox + 10] += _PROTOS[raw_c] * scale

        # Add 2 random 3x3 clutter patches
        for _ in range(2):
            cy = int(rng.integers(0, IMG_H - 3))
            cx = int(rng.integers(0, IMG_W - 3))
            canvas[cy:cy + 3, cx:cx + 3] += rng.uniform(0.0, 6.0, size=(3, 3))

        # Sensor Gaussian noise & quantize to centered 4-bit signed [-8, 7]
        canvas += rng.normal(0.0, 1.6, size=(IMG_H, IMG_W))
        q = np.clip(np.round(canvas) - 6.0, -8, 7).astype(np.int8)

        # Structure-preserving 2x2 block-grid secret permutation (16 blocks of 4x4) + polarity mask
        blocks = q.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        perm_blocks = blocks[patch_perm].reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(FLAT_DIM)
        xs[i] = np.clip(perm_blocks * polarity_mask, -8, 7).astype(np.int8)
        ys[i] = label_perm[raw_c]

    return xs, ys


def generate_t2_synthetic_episode(
    seed: int,
    episode_idx: int = 0,
    n_train: int = 512,
    n_test: int = 160,
) -> EpisodeData:
    rng = np.random.default_rng(np.random.SeedSequence([202, seed, episode_idx]))
    patch_perm = rng.permutation(16)
    polarity_mask = rng.choice(np.array([-1, 1], dtype=np.int8), size=FLAT_DIM)
    label_perm = rng.permutation(NUM_CLASSES).astype(np.uint8)

    train_x, train_y = _sample_images(rng, n_train, patch_perm, polarity_mask, label_perm)
    test_x, test_y = _sample_images(rng, n_test, patch_perm, polarity_mask, label_perm)

    return EpisodeData(
        task_name="t2_cluttered_vision",
        episode_idx=episode_idx,
        seed=seed,
        vocab_or_num_classes=NUM_CLASSES,
        feature_dim_or_ctx=FLAT_DIM,
        train_inputs=train_x,
        train_targets=train_y,
        test_inputs=test_x,
        test_targets=test_y,
        random_baseline_metric=1.0 / NUM_CLASSES,
        metric_kind="accuracy",
    )


def evaluate_classification_accuracy(preds_u8: np.ndarray, targets_u8: np.ndarray) -> float:
    preds = preds_u8.reshape(-1)[: len(targets_u8)]
    return float(np.mean(preds == targets_u8))
