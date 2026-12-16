"""T1 Flagship Task: Structured Long-Range Character Language Modeling (Vocab=64, Context=64).

Combines realistic narrative English micro-stories with structured nested bracket & variable-binding
expressions (e.g., `[let a=7; ... (recall a=7)]`) where recalling bound symbols across 20-50 tokens
requires genuine stateful/attentive sequence modeling rather than small-context n-gram tables.

Anti-pretraining: Every episode applies a secret random permutation pi over all 64 token IDs.
Evaluation metric: Held-out cross-entropy in bits-per-character (bpc) computed from int8/uint8 log-probs
or quantized Q8.8 / uint8 probability mass predictions written by the chip to DRAM[ASH_DRAM_PRED_BASE].
"""

import math
import numpy as np

from .base import EpisodeData


VOCAB_SIZE = 64
CONTEXT_LEN = 64

# 64-character base alphabet (lowercase, digits, brackets, operators, punctuation, space, newline)
BASE_ALPHABET = (
    " abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    "()[]{}<>+-=*:;,._?!'\n"
    "@#$%^&"
)[:64]
assert len(BASE_ALPHABET) == VOCAB_SIZE
CHAR_TO_ID = {ch: idx for idx, ch in enumerate(BASE_ALPHABET)}

# Curated public-domain TinyStories-style micro-clauses for rich natural character transitions
_STORY_SUBJECTS = ["lily", "tom", "ben", "mia", "sam", "anna", "max", "lucy"]
_STORY_VERBS = ["found", "built", "opened", "watched", "carried", "fixed", "drew", "hid"]
_STORY_ADJS = ["small", "bright", "quiet", "warm", "fast", "clean", "tiny", "old"]
_STORY_NOUNS = ["box", "clock", "stone", "lamp", "boat", "book", "key", "bell"]
_STORY_PLACES = ["in the room", "near the river", "under the tree", "on the hill", "by the door"]


def _generate_hybrid_stream(rng: np.random.Generator, target_chars: int) -> np.ndarray:
    """Synthesize deterministic stream mixing natural narrative clauses & long-range bracket/variable bindings."""
    chunks: list[str] = []
    total = 0
    vars_pool = ["x", "y", "z", "k", "m", "n", "p", "q"]
    open_close = [("(", ")"), ("[", "]"), ("{", "}")]

    while total < target_chars + 256:
        mode = int(rng.integers(0, 10))
        if mode < 5:
            # Natural narrative sentence + embedded state reference
            subj = _STORY_SUBJECTS[int(rng.integers(len(_STORY_SUBJECTS)))]
            verb = _STORY_VERBS[int(rng.integers(len(_STORY_VERBS)))]
            adj = _STORY_ADJS[int(rng.integers(len(_STORY_ADJS)))]
            noun = _STORY_NOUNS[int(rng.integers(len(_STORY_NOUNS)))]
            place = _STORY_PLACES[int(rng.integers(len(_STORY_PLACES)))]
            s = f"{subj} {verb} a {adj} {noun} {place}. "
        else:
            # Nested bracket + long-range variable binding across 25-48 characters of narrative filler
            v1 = vars_pool[int(rng.integers(len(vars_pool)))]
            v2 = vars_pool[int(rng.integers(len(vars_pool)))]
            while v2 == v1:
                v2 = vars_pool[int(rng.integers(len(vars_pool)))]
            val1 = int(rng.integers(0, 10))
            val2 = int(rng.integers(0, 10))
            b_outer = open_close[int(rng.integers(len(open_close)))]
            b_inner = open_close[int(rng.integers(len(open_close)))]
            subj = _STORY_SUBJECTS[int(rng.integers(len(_STORY_SUBJECTS)))]
            noun = _STORY_NOUNS[int(rng.integers(len(_STORY_NOUNS)))]
            filler = f"{subj} kept the {noun} safe while "
            out_sum = (val1 + val2) % 10
            s = (
                f"{b_outer[0]}def {v1}={val1};{v2}={val2}: "
                f"{b_inner[0]}{filler}check {v1}={val1},{v2}={val2}{b_inner[1]} "
                f"=> {out_sum}{b_outer[1]}\n"
            )
        chunks.append(s)
        total += len(s)

    text = "".join(chunks)[:target_chars]
    ids = np.fromiter((CHAR_TO_ID.get(c, 0) for c in text), dtype=np.uint8, count=len(text))
    return ids


def generate_t1_episode(
    seed: int,
    episode_idx: int = 0,
    train_tokens: int = 8192,
    test_windows: int = 128,
    context_len: int = CONTEXT_LEN,
) -> EpisodeData:
    """Generate one T1 episode with secret 64-symbol vocabulary permutation."""
    rng = np.random.default_rng(np.random.SeedSequence([101, seed, episode_idx]))

    # Secret token-ID bijection pi: {0..63} -> {0..63}
    perm = rng.permutation(VOCAB_SIZE).astype(np.uint8)

    raw_train = _generate_hybrid_stream(rng, train_tokens + 1)
    perm_train = perm[raw_train]
    train_x = perm_train[:-1].reshape(-1, context_len)
    train_y = perm_train[1:].reshape(-1, context_len)

    raw_test = _generate_hybrid_stream(rng, test_windows * (context_len + 1))
    perm_test = perm[raw_test].reshape(test_windows, context_len + 1)
    test_x = perm_test[:, :context_len].copy()     # Shape: (test_windows, context_len)
    test_y = perm_test[:, context_len].copy()      # Predict 65th token given 64-token context

    return EpisodeData(
        task_name="t1_struct_lm",
        episode_idx=episode_idx,
        seed=seed,
        vocab_or_num_classes=VOCAB_SIZE,
        feature_dim_or_ctx=context_len,
        train_inputs=train_x,
        train_targets=train_y,
        test_inputs=test_x,
        test_targets=test_y,
        random_baseline_metric=math.log2(VOCAB_SIZE),  # 6.000 bpc
        metric_kind="bpc",
    )


def evaluate_t1_bpc(pred_logits_int8: np.ndarray, targets_u8: np.ndarray) -> float:
    """Evaluate exact cross-entropy in bits-per-character from chip's int8 logits output.

    For each test window i in 0..N-1, the chip writes 64 signed int8 logits (scaled by 1/16 temperature,
    i.e. Q4.4 fixed-point logits in [-8.0, +7.9375]) to DRAM[ASH_DRAM_PRED_BASE + i*64 : + (i+1)*64].
    This gives smooth, unambiguous probabilistic bpc without requiring floating-point exp() on chip!
    """
    n = len(targets_u8)
    logits = pred_logits_int8.reshape(n, VOCAB_SIZE).astype(np.float64) / 16.0
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = logits_shifted - np.log(np.sum(np.exp(logits_shifted), axis=1, keepdims=True))
    target_log_probs = log_probs[np.arange(n), targets_u8.astype(np.int64)]
    bpc = float(-np.mean(target_log_probs) / math.log(2.0))
    return bpc
