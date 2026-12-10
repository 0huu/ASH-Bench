"""L1 Scaling Planner & Bit-Exact Reference for M1 Smoke / Baseline SIMD-Dot Chip."""

import numpy as np


def make_plan(silicon_budget_mm2_ms: float, energy_budget_mj: float, task_name: str = "t2_cluttered_vision") -> dict:
    """Compute-optimal step budget planner for任意 given (silicon_budget, energy_budget).

    Adapts smoothly even to unseen sealed extrapolation budgets (e.g. 32B..64B).
    """
    # Conservative cycle & energy per step estimate for 4-lane SIMD + 1KB Tile SRAM chip
    est_die_mm2 = 0.95
    est_step_ms = 0.018
    est_step_mj = 0.0025

    max_by_silicon = int((silicon_budget_mm2_ms * 0.80) / max(1e-6, est_die_mm2 * est_step_ms))
    max_by_energy = int((energy_budget_mj * 0.80) / max(1e-6, est_step_mj))
    planned_steps = max(16, min(max_by_silicon, max_by_energy, 32768))

    # Anneal learning-rate shift slightly for larger step budgets
    if planned_steps < 128:
        lr_shift = 1
    elif planned_steps < 512:
        lr_shift = 2
    else:
        lr_shift = 3

    return {
        "hidden_dim": 64,
        "num_layers": 1,
        "train_steps": planned_steps,
        "lr_shift": lr_shift,
    }


def reference_single_step_t2(
    weights_i8: np.ndarray,
    sample_x_i8: np.ndarray,
    target_cls: int,
    lr_shift: int,
) -> np.ndarray:
    """Bit-exact uint32 modular single-step update matching m1_smoke_chip/kernel.c."""
    n_classes, dim = weights_i8.shape
    scores = np.zeros(n_classes, dtype=np.int32)

    for c in range(n_classes):
        # 32-bit two's-complement modular dot product
        prod = weights_i8[c].astype(np.int32) * sample_x_i8.astype(np.int32)
        with np.errstate(over="ignore"):
            acc_u32 = np.uint32(0)
            for v in prod.view(np.uint32):
                acc_u32 = np.uint32(acc_u32 + v)
        scores[c] = acc_u32.view(np.int32)

    pred_cls = int(np.argmax(scores))
    best_sc = int(scores[pred_cls])

    out_w = weights_i8.copy()
    if pred_cls != target_cls or (int(scores[target_cls]) - best_sc) < 64:
        pairs = [(target_cls, 1)]
        if pred_cls != target_cls:
            pairs.append((pred_cls, -1))
        s = int(lr_shift) & 31
        for c, direction in pairs:
            for j in range(dim):
                xi = int(sample_x_i8[j])
                wi = int(out_w[c, j])
                val = direction * xi
                delta = (val >> s) if s > 0 else val
                if delta == 0 and xi != 0:
                    delta = 1 if val > 0 else -1
                out_w[c, j] = int(np.clip(wi + delta, -128, 127))
    return out_w
