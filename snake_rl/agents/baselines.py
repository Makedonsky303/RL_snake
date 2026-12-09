"""Hand-written baseline policies: random and one-cell greedy."""

from __future__ import annotations

import numpy as np

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2
ACTIONS = (STRAIGHT, TURN_RIGHT, TURN_LEFT)
DIR_TO_FOOD = np.array([0, 3, 1, 2], dtype=np.int64)  # abs dir -> food flag index (up,down,left,right)


class RandomAgent:
    """Uniform random legal actions (lower bound / sanity check)."""

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        obs = np.asarray(obs)
        size = 1 if obs.ndim == 1 else len(obs)
        actions = rng.integers(0, len(ACTIONS), size=size)
        return actions[0] if obs.ndim == 1 else actions


class GreedyAgent:
    """Move toward the food; avoid immediately deadly cells when possible.

    Uses only the 11 binary features, so this is the non-learned ceiling that
    tabular Q-learning is expected to match but not exceed.
    """

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        features = np.asarray(obs, dtype=np.int64)
        single = features.ndim == 1
        if single:
            features = features[None, :]
        n = features.shape[0]
        danger = features[:, :3].astype(bool)
        food = features[:, 7:11]
        # food flags are ordered up, down, left, right; map them to actions
        # (straight, right, left) using the heading one-hot (indices 3:7).
        heading = features[:, 3:7].argmax(axis=1)
        wants = np.zeros((n, len(ACTIONS)), dtype=bool)
        wants[:, STRAIGHT] = food[np.arange(n), DIR_TO_FOOD[heading]]
        wants[:, TURN_RIGHT] = food[np.arange(n), DIR_TO_FOOD[(heading + 1) % 4]]
        wants[:, TURN_LEFT] = food[np.arange(n), DIR_TO_FOOD[(heading + 3) % 4]]

        actions = np.empty(n, dtype=np.int64)
        for i in range(n):
            safe = np.flatnonzero(~danger[i])
            safe_want = safe[wants[i, safe]]
            if safe_want.size:
                actions[i] = safe_want[0]
            elif safe.size:
                actions[i] = safe[0]
            elif rng is not None:
                actions[i] = int(rng.integers(0, len(ACTIONS)))
            else:
                actions[i] = STRAIGHT
        return actions[0] if single else actions
