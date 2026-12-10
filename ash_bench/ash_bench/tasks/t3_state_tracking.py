"""T3 Task: Multi-Step State Tracking & Compositional Modular Sequence Prediction (8 States/Classes).

Each sample is a length-16 token sequence representing random register/accumulator commands over Z_8
with gated conditional resets and swaps (4 opcodes + 8 operand values + noise no-ops, all token IDs
permuted by an episode-secret bijection). The target is the final latent state in {0..7}.

Why this creates strong ASH architectural tension:
  - Bag-of-tokens or linear models cannot represent non-commutative state transitions (accuracy ~12.5-25%);
  - Multi-step recurrent / gated state-transition networks trained for sufficient gradient/search steps
    learn the transition table and climb sharply toward >85% accuracy when hardware throughput enables
    enough training iterations within budget.
"""

import numpy as np

from .base import EpisodeData


NUM_STATES = 8
SEQ_LEN = 16
TOKEN_VOCAB = 32


def _sample_state_sequences(
    rng: np.random.Generator,
    n_samples: int,
    token_perm: np.ndarray,
    state_perm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.zeros((n_samples, SEQ_LEN), dtype=np.uint8)
    ys = np.zeros(n_samples, dtype=np.uint8)

    for i in range(n_samples):
        state = int(rng.integers(0, NUM_STATES))
        raw_tokens = [state]  # t=0 encodes initial state symbol (0..7)
        for _ in range(1, SEQ_LEN):
            op = int(rng.integers(0, 4))
            arg = int(rng.integers(0, 6))
            tok = 8 + op * 6 + arg  # in 8..31
            raw_tokens.append(tok)
            if op == 0:
                # Modular addition
                state = (state + arg + 1) % NUM_STATES
            elif op == 1:
                # Gated affine reflection
                state = (NUM_STATES - 1 - state + (arg & 1)) % NUM_STATES
            elif op == 2:
                # Conditional latch overwrite when arg >= 3
                if arg >= 3:
                    state = arg % NUM_STATES
            else:
                # No-op distractor step (tests memory retention across time)
                pass

        raw_arr = np.array(raw_tokens, dtype=np.uint8)
        xs[i] = token_perm[raw_arr]
        ys[i] = state_perm[state]

    return xs, ys


def generate_t3_episode(
    seed: int,
    episode_idx: int = 0,
    n_train: int = 768,
    n_test: int = 160,
) -> EpisodeData:
    rng = np.random.default_rng(np.random.SeedSequence([303, seed, episode_idx]))
    token_perm = rng.permutation(TOKEN_VOCAB).astype(np.uint8)
    state_perm = rng.permutation(NUM_STATES).astype(np.uint8)

    train_x, train_y = _sample_state_sequences(rng, n_train, token_perm, state_perm)
    test_x, test_y = _sample_state_sequences(rng, n_test, token_perm, state_perm)

    return EpisodeData(
        task_name="t3_state_tracking",
        episode_idx=episode_idx,
        seed=seed,
        vocab_or_num_classes=NUM_STATES,
        feature_dim_or_ctx=SEQ_LEN,
        train_inputs=train_x,
        train_targets=train_y,
        test_inputs=test_x,
        test_targets=test_y,
        random_baseline_metric=1.0 / NUM_STATES,
        metric_kind="accuracy",
    )
