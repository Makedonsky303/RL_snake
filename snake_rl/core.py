"""Vectorized Snake engine.

All game logic lives here and runs on a whole batch of boards at once with
NumPy, so thousands of steps per second are cheap. The Gymnasium wrappers in
`env.py` are thin layers on top of this class (the single env is just a batch
of size 1), so there is exactly one implementation of the rules to test and
to explain in the defense.

Board representation
--------------------
`body[i, r, c]` is 0 for an empty cell and k > 0 for a snake cell that will
disappear in k steps if the snake does not eat. The head always holds the
current length, the tail holds 1. Moving one step without eating is then a
single vectorized operation: decrement every positive cell, write `length` at
the new head. Eating skips the decrement, which grows the snake by one.

A useful consequence: the tail cell (value 1) is about to vanish, so moving
into it is legal (the classic "chasing your own tail" move). Only cells with a
value > 1 are deadly.

Coordinates are (row, col); row 0 is the top of the board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Absolute directions and their (d_row, d_col) deltas.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DIR_DELTA = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.int64)

# Relative actions. Relative (not absolute) actions make "reverse into your own
# neck" impossible by construction, so every action is meaningful.
STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2
N_ACTIONS = 3
_TURN = np.array([0, 1, 3], dtype=np.int64)  # added to the direction, mod 4

# Why an episode ended. Stored as small ints so they vectorize.
CAUSE_NONE, CAUSE_WALL, CAUSE_BODY, CAUSE_STARVATION, CAUSE_WIN = 0, 1, 2, 3, 4
CAUSE_NAMES = ("none", "wall", "body", "starvation", "win")

# Order of the 11 compact features returned by `SnakeCore.features()`.
FEATURE_NAMES = (
    "danger_straight", "danger_right", "danger_left",
    "dir_up", "dir_right", "dir_down", "dir_left",
    "food_up", "food_down", "food_left", "food_right",
)
N_FEATURES = len(FEATURE_NAMES)
_FEATURE_WEIGHTS = (1 << np.arange(N_FEATURES)).astype(np.int64)


def features_to_index(features: np.ndarray) -> np.ndarray:
    """Map binary feature vectors (..., 11) to integer states in [0, 2048).

    Handy as a row index into a tabular Q-table.
    """
    return np.asarray(features, dtype=np.int64) @ _FEATURE_WEIGHTS


@dataclass
class RewardConfig:
    """Reward function. Keep `gamma` equal to the agent's discount factor.

    shaping:
        "none"      - only food / death / step rewards.
        "distance"  - +scale when the head gets closer to the food (Manhattan),
                      -scale when it moves away. Simple, but NOT guaranteed to
                      preserve the optimal policy.
        "potential" - potential-based shaping F = gamma * phi(s') - phi(s) with
                      phi(s) = -scale * dist(head, food) / max_dist and
                      phi(terminal) = 0. Provably preserves the optimal policy
                      (Ng, Harada & Russell, 1999).
    """

    food: float = 1.0
    death: float = -1.0
    step: float = 0.0
    win: float = 0.0          # bonus on top of `food` for filling the board
    shaping: str = "none"
    shaping_scale: float = 0.1
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if self.shaping not in ("none", "distance", "potential"):
            raise ValueError(f"unknown shaping {self.shaping!r}")


class SnakeCore:
    """A batch of `n_envs` independent Snake games stepped in lockstep.

    Episodes end when the snake hits a wall or its body (terminated), fills
    the board (terminated, a win), or goes `max_steps_without_food` steps
    without eating (truncated: starvation is a time limit, so learners should
    still bootstrap from the final state).
    """

    def __init__(
        self,
        n_envs: int = 1,
        grid_size: int = 10,
        init_length: int = 3,
        max_steps_without_food: int | None = None,
        reward: RewardConfig | None = None,
        random_start: bool = False,
        seed: int | None = None,
    ) -> None:
        n_side = min(grid_size // 2, grid_size - 1 - grid_size // 2)
        if init_length < 1 or n_side < init_length - 1:
            raise ValueError(
                f"grid_size={grid_size} is too small for init_length={init_length}"
            )
        self.n = n_envs
        self.size = grid_size
        self.init_length = init_length
        # Long enough to cross the board several times, short enough to stop
        # agents that learn to circle forever.
        self.max_hunger = max_steps_without_food or 2 * grid_size * grid_size
        self.reward_cfg = reward or RewardConfig()
        self.random_start = random_start
        self.rng = np.random.default_rng(seed)

        n, s = n_envs, grid_size
        self.body = np.zeros((n, s, s), dtype=np.int32)
        self.head = np.zeros((n, 2), dtype=np.int64)
        self.direction = np.zeros(n, dtype=np.int64)
        self.length = np.zeros(n, dtype=np.int64)
        self.food = np.zeros((n, 2), dtype=np.int64)
        self.hunger = np.zeros(n, dtype=np.int64)  # steps since last food
        self.steps = np.zeros(n, dtype=np.int64)   # steps this episode
        self._max_dist = 2 * (s - 1)
        self.reset()

    # ------------------------------------------------------------------ reset

    def reset(self, idx: np.ndarray | None = None) -> None:
        """Reset the given env indices (all of them by default)."""
        idx = np.arange(self.n) if idx is None else np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return
        s, length = self.size, self.init_length
        self.body[idx] = 0
        if self.random_start:
            self.direction[idx] = self.rng.integers(0, 4, size=idx.size)
        else:
            self.direction[idx] = RIGHT
        self.head[idx] = s // 2
        self.length[idx] = length
        self.hunger[idx] = 0
        self.steps[idx] = 0
        # Lay the body out straight behind the head.
        behind = -DIR_DELTA[self.direction[idx]]
        for k in range(length):
            cells = self.head[idx] + k * behind
            self.body[idx, cells[:, 0], cells[:, 1]] = length - k
        self._spawn_food(idx)

    def set_state(
        self,
        i: int,
        cells: list[tuple[int, int]],
        direction: int,
        food: tuple[int, int],
    ) -> None:
        """Place a hand-made position in env `i` (for tests and evaluation).

        `cells` runs from head to tail; `direction` is the absolute heading.
        """
        self.body[i] = 0
        length = len(cells)
        for k, (r, c) in enumerate(cells):
            self.body[i, r, c] = length - k
        self.head[i] = cells[0]
        self.direction[i] = direction
        self.length[i] = length
        self.food[i] = food
        self.hunger[i] = 0
        self.steps[i] = 0

    def _spawn_food(self, idx: np.ndarray) -> np.ndarray:
        """Put food on a uniformly random empty cell. Returns `has_space`."""
        if idx.size == 0:
            return np.zeros(0, dtype=bool)
        s = self.size
        empty = (self.body[idx] == 0).reshape(idx.size, -1)
        # Random score per cell; occupied cells can never win the argmax.
        scores = self.rng.random(empty.shape)
        scores[~empty] = -1.0
        flat = scores.argmax(axis=1)
        self.food[idx, 0] = flat // s
        self.food[idx, 1] = flat % s
        return empty.any(axis=1)

    # ------------------------------------------------------------------- step

    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance every env by one step.

        Returns (reward, terminated, truncated, cause). Envs that finished are
        left in their final state; the caller decides when to `reset` them.
        """
        actions = np.asarray(actions, dtype=np.int64).reshape(self.n)
        if ((actions < 0) | (actions >= N_ACTIONS)).any():
            raise ValueError(f"actions must be in [0, {N_ACTIONS})")
        cfg = self.reward_cfg
        s, ar = self.size, np.arange(self.n)

        dist_before = self._food_distance()

        self.direction = (self.direction + _TURN[actions]) % 4
        target = self.head + DIR_DELTA[self.direction]
        hit_wall = ((target < 0) | (target >= s)).any(axis=1)
        target = np.clip(target, 0, s - 1)  # safe indexing; wall hits are dead anyway
        eat = ~hit_wall & (target == self.food).all(axis=1)

        # Tail moves for everyone who did not eat (decrement positive cells).
        self.body -= (~eat)[:, None, None] & (self.body > 0)

        hit_body = ~hit_wall & (self.body[ar, target[:, 0], target[:, 1]] > 0)
        dead = hit_wall | hit_body
        alive = ~dead

        self.length += eat
        self.body[ar[alive], target[alive, 0], target[alive, 1]] = self.length[alive]
        self.head[alive] = target[alive]
        self.steps += 1
        self.hunger = np.where(eat, 0, self.hunger + 1)

        eat_idx = np.flatnonzero(eat)
        has_space = self._spawn_food(eat_idx)
        win = np.zeros(self.n, dtype=bool)
        win[eat_idx[~has_space]] = True

        terminated = dead | win
        truncated = ~terminated & (self.hunger >= self.max_hunger)

        cause = np.full(self.n, CAUSE_NONE, dtype=np.int64)
        cause[hit_wall] = CAUSE_WALL
        cause[hit_body] = CAUSE_BODY
        cause[truncated] = CAUSE_STARVATION
        cause[win] = CAUSE_WIN

        reward = (
            cfg.step
            + cfg.food * eat
            + cfg.death * dead
            + cfg.win * win
        ).astype(np.float32)

        if cfg.shaping == "distance":
            # Only when the snake moved without eating and is still alive.
            moved = alive & ~eat
            closer = self._food_distance() < dist_before
            reward += np.where(moved, np.where(closer, 1.0, -1.0), 0.0) * cfg.shaping_scale
        elif cfg.shaping == "potential":
            phi_before = -cfg.shaping_scale * dist_before / self._max_dist
            phi_after = -cfg.shaping_scale * self._food_distance() / self._max_dist
            phi_after = np.where(terminated, 0.0, phi_after)
            reward += cfg.gamma * phi_after - phi_before

        return reward.astype(np.float32), terminated, truncated, cause

    # ---------------------------------------------------------- observations

    def _food_distance(self) -> np.ndarray:
        return np.abs(self.head - self.food).sum(axis=1)

    @property
    def score(self) -> np.ndarray:
        """Food eaten this episode."""
        return self.length - self.init_length

    def features(self) -> np.ndarray:
        """Compact binary features, shape (n, 11), order = FEATURE_NAMES.

        Danger means "moving there next step kills you". This view cannot see
        the body beyond one cell, which is exactly the limitation the grid
        observation fixes.
        """
        s, ar = self.size, np.arange(self.n)
        out = np.zeros((self.n, N_FEATURES), dtype=np.int8)
        for j, turn in enumerate(_TURN):  # straight, right, left
            cell = self.head + DIR_DELTA[(self.direction + turn) % 4]
            wall = ((cell < 0) | (cell >= s)).any(axis=1)
            cell = np.clip(cell, 0, s - 1)
            # > 1, not > 0: the tail (value 1) moves away this step.
            body = self.body[ar, cell[:, 0], cell[:, 1]] > 1
            out[:, j] = wall | body
        out[ar, 3 + self.direction] = 1
        out[:, 7] = self.food[:, 0] < self.head[:, 0]
        out[:, 8] = self.food[:, 0] > self.head[:, 0]
        out[:, 9] = self.food[:, 1] < self.head[:, 1]
        out[:, 10] = self.food[:, 1] > self.head[:, 1]
        return out

    def grid(self) -> np.ndarray:
        """Board tensor, shape (n, 4, size + 2, size + 2), float32.

        Channels: 0 head, 1 body (k / length, so it fades toward the tail and
        encodes which way the snake is moving), 2 food, 3 wall. The board is
        padded with a 1-cell wall border so the walls are visible to a CNN and
        the same fully-convolutional network can run on any board size.
        """
        n, s, ar = self.n, self.size, np.arange(self.n)
        obs = np.zeros((n, 4, s + 2, s + 2), dtype=np.float32)
        inner = (slice(None), slice(1, s + 1), slice(1, s + 1))
        body = self.body / self.length[:, None, None].astype(np.float32)
        body[ar, self.head[:, 0], self.head[:, 1]] = 0.0
        obs[:, 1][inner] = body
        obs[ar, 0, self.head[:, 0] + 1, self.head[:, 1] + 1] = 1.0
        obs[ar, 2, self.food[:, 0] + 1, self.food[:, 1] + 1] = 1.0
        obs[:, 3] = 1.0
        obs[:, 3][inner] = 0.0
        return obs

    def rgb(self, cell: int = 4, idx: np.ndarray | None = None) -> np.ndarray:
        """RGB images, shape (k, (size + 2) * cell, (size + 2) * cell, 3), uint8.

        Renders the envs in `idx` (all of them by default).
        """
        idx = np.arange(self.n) if idx is None else np.atleast_1d(idx)
        body, length = self.body[idx], self.length[idx]
        head, food = self.head[idx], self.food[idx]
        k, s, ar = idx.size, self.size, np.arange(idx.size)
        img = np.empty((k, s + 2, s + 2, 3), dtype=np.float32)
        img[:] = _COLORS["wall"]
        img[:, 1:-1, 1:-1] = _COLORS["background"]

        frac = (body / length[:, None, None])[..., None]  # 1 at head
        gradient = _COLORS["tail"] + frac * (_COLORS["neck"] - _COLORS["tail"])
        inner = img[:, 1:-1, 1:-1]
        inner[:] = np.where(body[..., None] > 0, gradient, inner)
        inner[ar, head[:, 0], head[:, 1]] = _COLORS["head"]
        inner[ar, food[:, 0], food[:, 1]] = _COLORS["food"]

        img = img.astype(np.uint8)
        return img.repeat(cell, axis=1).repeat(cell, axis=2)


_COLORS = {
    "background": np.array([24, 26, 33], dtype=np.float32),
    "wall": np.array([90, 94, 110], dtype=np.float32),
    "tail": np.array([30, 110, 60], dtype=np.float32),
    "neck": np.array([70, 200, 110], dtype=np.float32),
    "head": np.array([230, 240, 90], dtype=np.float32),
    "food": np.array([235, 70, 70], dtype=np.float32),
}
