"""Shared helpers for agents: seeding, batched evaluation and metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from snake_rl.core import CAUSE_NAMES
from snake_rl.env import VecSnakeEnv


def set_seed(seed: int) -> np.random.Generator:
    """Return a fresh, independently seeded NumPy generator."""
    return np.random.default_rng(seed)


@dataclass
class EpisodeStats:
    """Aggregated episode outcomes from one evaluation run."""

    seeds: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    steps: list[float] = field(default_factory=list)
    causes: dict[str, int] = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0

    @property
    def std_score(self) -> float:
        return float(np.std(self.scores)) if self.scores else 0.0

    def as_dict(self) -> dict:
        return {
            "seeds": list(self.seeds),
            "score_mean": self.mean_score,
            "score_std": self.std_score,
            "steps_mean": float(np.mean(self.steps)) if self.steps else 0.0,
            "causes": dict(self.causes),
        }


def _policy_actions(agent, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ask an agent for a batch of actions, accepting either API shape."""
    actions = agent.act(obs, rng)
    actions = np.asarray(actions, dtype=np.int64)
    if actions.shape == ():
        actions = np.full(len(obs), int(actions))
    return actions


def evaluate(
    agent,
    *,
    episodes: int = 100,
    grid_size: int = 10,
    obs_mode: str = "features",
    n_envs: int = 32,
    seed: int = 0,
) -> EpisodeStats:
    """Evaluate `agent` greedily on fresh episodes and collect basic metrics.

    Uses `VecSnakeEnv` for speed. Finished envs auto-reset, so each completed
    env contributes one episode; `info["score"]` and `info["cause"]` describe
    the episode that just ended.
    """
    rng = set_seed(seed)
    env = VecSnakeEnv(
        n_envs=min(n_envs, episodes),
        grid_size=grid_size,
        obs_mode=obs_mode,
        seed=seed,
    )
    obs, _ = env.reset()
    stats = EpisodeStats(seeds=[seed])
    while len(stats.scores) < episodes:
        actions = _policy_actions(agent, obs, rng)
        obs, _, _, _, info = env.step(actions)
        for i in np.flatnonzero(info["done"]):
            if len(stats.scores) >= episodes:
                break
            stats.scores.append(float(info["score"][i]))
            stats.steps.append(float(info["steps"][i]))
            cause = CAUSE_NAMES[int(info["cause"][i])]
            stats.causes[cause] = stats.causes.get(cause, 0) + 1
    return stats


def evaluate_seeds(
    agent_factory,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    episodes: int = 100,
    grid_size: int = 10,
    obs_mode: str = "features",
    n_envs: int = 32,
) -> list[EpisodeStats]:
    """Evaluate one agent configuration independently for each seed."""
    return [
        evaluate(
            agent_factory(seed),
            episodes=episodes,
            grid_size=grid_size,
            obs_mode=obs_mode,
            n_envs=n_envs,
            seed=seed,
        )
        for seed in seeds
    ]
