"""Gymnasium interfaces to the Snake engine.

* `SnakeEnv` - a standard single-board `gymnasium.Env`. Use it for evaluation,
  the live demo, and anything that expects the usual Gymnasium API.
* `VecSnakeEnv` - many boards stepped at once in NumPy. Use it for training;
  it is much faster than wrapping `SnakeEnv` in a Python loop.

Observation modes (`obs_mode`):
    "features" - int8 vector of 11 binary features (see core.FEATURE_NAMES).
                 Use `core.features_to_index` for a tabular state id.
    "grid"     - float32 tensor (4, size + 2, size + 2): head, body, food, wall.
    "pixels"   - uint8 RGB image (H, W, 3), `pixel_cell` pixels per cell.

Actions: 0 = straight, 1 = turn right, 2 = turn left (relative to heading).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .core import (
    CAUSE_NAMES,
    N_ACTIONS,
    N_FEATURES,
    RewardConfig,
    SnakeCore,
)

OBS_MODES = ("features", "grid", "pixels")


def _observation_space(mode: str, size: int, pixel_cell: int) -> spaces.Space:
    if mode == "features":
        return spaces.Box(0, 1, shape=(N_FEATURES,), dtype=np.int8)
    if mode == "grid":
        return spaces.Box(0.0, 1.0, shape=(4, size + 2, size + 2), dtype=np.float32)
    if mode == "pixels":
        side = (size + 2) * pixel_cell
        return spaces.Box(0, 255, shape=(side, side, 3), dtype=np.uint8)
    raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {mode!r}")


def _observe(core: SnakeCore, mode: str, pixel_cell: int) -> np.ndarray:
    if mode == "features":
        return core.features()
    if mode == "grid":
        return core.grid()
    return core.rgb(pixel_cell)


class SnakeEnv(gym.Env):
    """Single-board Snake with the standard Gymnasium API.

    `info` always contains `score`, `length` and `steps`; on the last step of
    an episode it also contains `death_cause` ("wall", "body", "starvation",
    or "win").
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 12}

    def __init__(
        self,
        grid_size: int = 10,
        obs_mode: str = "grid",
        reward: RewardConfig | None = None,
        init_length: int = 3,
        max_steps_without_food: int | None = None,
        random_start: bool = False,
        pixel_cell: int = 4,
        render_mode: str | None = None,
        render_cell: int = 32,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.obs_mode = obs_mode
        self.pixel_cell = pixel_cell
        self.render_mode = render_mode
        self.render_cell = render_cell
        self.core = SnakeCore(
            n_envs=1,
            grid_size=grid_size,
            init_length=init_length,
            max_steps_without_food=max_steps_without_food,
            reward=reward,
            random_start=random_start,
        )
        self.observation_space = _observation_space(obs_mode, grid_size, pixel_cell)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self._window = None
        self._clock = None

    def _obs(self) -> np.ndarray:
        return _observe(self.core, self.obs_mode, self.pixel_cell)[0]

    def _info(self) -> dict:
        c = self.core
        return {"score": int(c.score[0]), "length": int(c.length[0]), "steps": int(c.steps[0])}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Share Gymnasium's seeded generator so `reset(seed=...)` is reproducible.
        self.core.rng = self.np_random
        self.core.reset()
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    def step(self, action):
        reward, terminated, truncated, cause = self.core.step([action])
        info = self._info()
        if terminated[0] or truncated[0]:
            info["death_cause"] = CAUSE_NAMES[cause[0]]
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward[0]), bool(terminated[0]), bool(truncated[0]), info

    def render(self):
        if self.render_mode is None:
            return None
        frame = self.core.rgb(self.render_cell)[0]
        if self.render_mode == "rgb_array":
            return frame
        import pygame  # only needed for on-screen rendering

        if self._window is None:
            pygame.init()
            pygame.display.set_caption("Snake RL")
            self._window = pygame.display.set_mode(frame.shape[1::-1])
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        self._window.blit(surface, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
        return None

    def close(self):
        if self._window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._window = None


class VecSnakeEnv:
    """`n_envs` boards stepped together, with automatic reset.

    reset(seed) -> obs, info
    step(actions) -> obs, reward, terminated, truncated, info

    All returned arrays have a leading batch dimension of size `n_envs`.
    When an env finishes, it is reset in the same call: `obs` already shows
    the new episode, and the observation of the state it ended in is in
    `info["final_obs"]` (needed to bootstrap correctly on truncation).

    info keys (all arrays of length n_envs):
        final_obs     - obs before auto-reset (equal to obs where not done)
        done          - terminated | truncated
        score, length - for finished envs, the values of the finished episode
        steps         - episode length, same convention
        cause         - int cause code, see core.CAUSE_NAMES (0 if not done)
    """

    def __init__(
        self,
        n_envs: int = 64,
        grid_size: int = 10,
        obs_mode: str = "grid",
        reward: RewardConfig | None = None,
        init_length: int = 3,
        max_steps_without_food: int | None = None,
        random_start: bool = False,
        pixel_cell: int = 4,
        seed: int | None = None,
    ) -> None:
        self.n_envs = n_envs
        self.obs_mode = obs_mode
        self.pixel_cell = pixel_cell
        self.core = SnakeCore(
            n_envs=n_envs,
            grid_size=grid_size,
            init_length=init_length,
            max_steps_without_food=max_steps_without_food,
            reward=reward,
            random_start=random_start,
            seed=seed,
        )
        self.single_observation_space = _observation_space(obs_mode, grid_size, pixel_cell)
        self.single_action_space = spaces.Discrete(N_ACTIONS)

    def _obs(self) -> np.ndarray:
        return _observe(self.core, self.obs_mode, self.pixel_cell)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
        self.core.reset()
        c = self.core
        info = {"score": c.score.copy(), "length": c.length.copy(), "steps": c.steps.copy()}
        return self._obs(), info

    def step(self, actions):
        c = self.core
        reward, terminated, truncated, cause = c.step(actions)
        done = terminated | truncated
        final_obs = self._obs()
        info = {
            "final_obs": final_obs,
            "done": done,
            "score": c.score.copy(),
            "length": c.length.copy(),
            "steps": c.steps.copy(),
            "cause": cause,
        }
        if done.any():
            c.reset(np.flatnonzero(done))
            obs = self._obs()
        else:
            obs = final_obs.copy()
        return obs, reward, terminated, truncated, info

    def render(self, i: int = 0, cell: int = 32) -> np.ndarray:
        """RGB frame of board `i`."""
        return self.core.rgb(cell, idx=i)[0]
