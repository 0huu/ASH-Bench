"""Task registry for ASH-Bench (T1, T2, T3)."""

from .base import ControlMode, EpisodeData, apply_learning_control, normalize_quality, pack_meta_header
from .t1_struct_lm import evaluate_t1_bpc, generate_t1_episode
from .t2_cluttered_vision import evaluate_classification_accuracy, generate_t2_episode
from .t3_state_tracking import generate_t3_episode


TASK_IDS = {
    "t1_struct_lm": 1,
    "t2_cluttered_vision": 2,
    "t3_state_tracking": 3,
}


def generate_episode(task_name: str, seed: int, episode_idx: int = 0) -> EpisodeData:
    if task_name == "t1_struct_lm":
        return generate_t1_episode(seed=seed, episode_idx=episode_idx)
    if task_name == "t2_cluttered_vision":
        return generate_t2_episode(seed=seed, episode_idx=episode_idx)
    if task_name == "t3_state_tracking":
        return generate_t3_episode(seed=seed, episode_idx=episode_idx)
    raise ValueError(f"Unknown task_name: {task_name}")


def evaluate_predictions(episode: EpisodeData, raw_pred_bytes: bytes) -> float:
    if episode.task_name == "t1_struct_lm":
        n = len(episode.test_targets)
        need = n * 64
        arr = memoryview(raw_pred_bytes)[:need]
        import numpy as np
        logits = np.frombuffer(arr, dtype=np.int8)
        return evaluate_t1_bpc(logits, episode.test_targets)
    else:
        n = len(episode.test_targets)
        import numpy as np
        preds = np.frombuffer(memoryview(raw_pred_bytes)[:n], dtype=np.uint8)
        return evaluate_classification_accuracy(preds, episode.test_targets)
