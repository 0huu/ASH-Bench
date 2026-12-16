"""Task suite base abstractions, binary DRAM layout serializer, and physical learning controls."""

from dataclasses import dataclass
from typing import Literal
import struct
import numpy as np


ControlMode = Literal["normal", "no_train", "frozen_weights", "destroyed_signal"]


@dataclass
class EpisodeData:
    """One deterministic episode (with secret input/output key transforms already applied)."""

    task_name: str
    episode_idx: int
    seed: int
    vocab_or_num_classes: int
    feature_dim_or_ctx: int
    train_inputs: np.ndarray       # uint8 or int8 array
    train_targets: np.ndarray      # uint8 array (for LM, next-token targets aligned with eval positions)
    test_inputs: np.ndarray        # uint8 or int8 array
    test_targets: np.ndarray       # uint8 ground-truth held by trusted referee ONLY
    random_baseline_metric: float  # m_rand (e.g. 6.0 bpc for V=64 LM, 1/K for K-way classification)
    metric_kind: Literal["bpc", "accuracy"]


def apply_learning_control(episode: EpisodeData, control: ControlMode, rng_seed: int) -> EpisodeData:
    """Apply physical learning controls without relying on any register or variable names."""
    if control in ("normal", "no_train", "frozen_weights"):
        # Note: no_train skips training execution; frozen_weights runs full training cycles
        # then referee overwrites DRAM[W_BASE:W_END] back to initial random weights before cold-restart inference.
        return episode

    if control == "destroyed_signal":
        rng = np.random.default_rng(np.random.SeedSequence([episode.seed, rng_seed, 991]))
        if episode.metric_kind == "bpc":
            # T1 Autoregressive LM: i.i.d. token-level permutation of the entire training stream.
            # Preserves marginal unigram frequencies while destroying all n-gram transitions & bracket bindings.
            flat = episode.train_inputs.reshape(-1).copy()
            rng.shuffle(flat)
            shuffled_in = flat.reshape(episode.train_inputs.shape)
            # Recompute next-token targets from the shuffled stream if stored explicitly
            shuffled_tgt = np.roll(shuffled_in, -1, axis=-1)
            return EpisodeData(
                task_name=episode.task_name,
                episode_idx=episode.episode_idx,
                seed=episode.seed,
                vocab_or_num_classes=episode.vocab_or_num_classes,
                feature_dim_or_ctx=episode.feature_dim_or_ctx,
                train_inputs=shuffled_in,
                train_targets=shuffled_tgt,
                test_inputs=episode.test_inputs,
                test_targets=episode.test_targets,
                random_baseline_metric=episode.random_baseline_metric,
                metric_kind=episode.metric_kind,
            )
        else:
            # Classification / Sequence State-Tracking: shuffle training labels across samples
            shuffled_y = episode.train_targets.copy()
            rng.shuffle(shuffled_y)
            return EpisodeData(
                task_name=episode.task_name,
                episode_idx=episode.episode_idx,
                seed=episode.seed,
                vocab_or_num_classes=episode.vocab_or_num_classes,
                feature_dim_or_ctx=episode.feature_dim_or_ctx,
                train_inputs=episode.train_inputs,
                train_targets=shuffled_y,
                test_inputs=episode.test_inputs,
                test_targets=episode.test_targets,
                random_baseline_metric=episode.random_baseline_metric,
                metric_kind=episode.metric_kind,
            )

    raise ValueError(f"Unknown control mode: {control}")


def normalize_quality(raw_metric: float, episode: EpisodeData) -> float:
    """Compute normalized quality score q(b) in [0, 1] relative to random guessing baseline."""
    if episode.metric_kind == "bpc":
        bpc_rand = episode.random_baseline_metric
        return float(max(0.0, min(1.0, (bpc_rand - raw_metric) / bpc_rand)))
    else:
        m_rand = episode.random_baseline_metric
        return float(max(0.0, min(1.0, (raw_metric - m_rand) / (1.0 - m_rand))))


def pack_meta_header(
    phase_infer: int,
    task_id: int,
    num_samples: int,
    seq_or_dim: int,
    num_classes_or_vocab: int,
    plan_params: tuple[int, int, int, int],
) -> bytes:
    """Pack 64-byte read-only metadata descriptor placed at ASH_DRAM_META_BASE (0x2000_0000).

    Layout (16 x uint32 little-endian):
      [0] magic = 0x41534831 ('ASH1')
      [1] phase_infer (0 = train, 1 = cold-restart infer)
      [2] task_id (1 = T1, 2 = T2, 3 = T3)
      [3] num_samples (number of sequences or examples in current phase)
      [4] seq_or_dim (context length T or input byte length D)
      [5] num_classes_or_vocab (V or K)
      [6] plan_param_0 (e.g. model hidden_dim d)
      [7] plan_param_1 (e.g. num_layers L or context window)
      [8] plan_param_2 (e.g. max_train_steps planned)
      [9] plan_param_3 (e.g. lr_shift / batch_size packed)
      [10..15] reserved = 0
    """
    p0, p1, p2, p3 = plan_params
    words = [
        0x41534831,
        int(phase_infer),
        int(task_id),
        int(num_samples),
        int(seq_or_dim),
        int(num_classes_or_vocab),
        int(p0) & 0xFFFFFFFF,
        int(p1) & 0xFFFFFFFF,
        int(p2) & 0xFFFFFFFF,
        int(p3) & 0xFFFFFFFF,
        0, 0, 0, 0, 0, 0,
    ]
    return struct.pack("<16I", *words)
