"""Bit-exact NumPy implementation of ASH-Bench stateless coordinate PRNG and modular int ops."""

import numpy as np


def ash_coord_prng_u32(
    step_idx: np.ndarray | int,
    layer_id: np.ndarray | int,
    elem_idx: np.ndarray | int,
    seed: np.ndarray | int,
) -> np.ndarray | np.uint32:
    """Vectorized 32-bit ARX coordinate PRNG matching ash_hal.h and ash_coord_prng.v."""
    st = np.asarray(step_idx, dtype=np.uint32)
    ly = np.asarray(layer_id, dtype=np.uint32)
    el = np.asarray(elem_idx, dtype=np.uint32)
    sd = np.asarray(seed, dtype=np.uint32)

    with np.errstate(over="ignore"):
        a = np.uint32(sd + (st ^ np.uint32(0x9E3779B9)))
        b = np.uint32(el + ((ly << np.uint32(16)) ^ (ly >> np.uint32(16)) ^ np.uint32(0x7F4A7C15)))
        rot_b = np.uint32((b << np.uint32(13)) | (b >> np.uint32(19)))
        x = np.uint32(a ^ rot_b)
        x = np.uint32(x + np.uint32(0x6D2B79F5))
        x = np.uint32(x ^ (x >> np.uint32(15)))
        x = np.uint32(x + (x << np.uint32(7)))
        x = np.uint32(x ^ (x >> np.uint32(11)))
        x = np.uint32(x + (x << np.uint32(3)) + b)
        x = np.uint32(x ^ (x >> np.uint32(16)))
    return x


def stochastic_round_sra_int8(
    acc_u32: np.ndarray,
    shift: int,
    step_idx: int,
    layer_id: int,
    elem_indices: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Deterministic stochastic rounding right-shift + int8 clip using stateless PRNG."""
    s = int(shift) & 31
    signed_acc = acc_u32.view(np.int32)
    if s > 0:
        rnd = ash_coord_prng_u32(step_idx, layer_id, elem_indices, seed)
        mask = np.uint32((1 << s) - 1)
        noise = (rnd & mask).astype(np.int64)
        shifted = (signed_acc.astype(np.int64) + noise) >> s
    else:
        shifted = signed_acc.astype(np.int64)
    return np.clip(shifted, -128, 127).astype(np.int8)
