"""Tabular Q-learning agent on the 11-feature observation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from snake_rl import VecSnakeEnv, features_to_index
from snake_rl.agents.common import set_seed

N_STATES = 2048
N_ACTIONS = 3


@dataclass
class QLearningConfig:
    episodes_steps: int = 10_000
    n_envs: int = 32
    grid_size: int = 10
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_fraction: float = 0.5
    seed: int = 0
    # Greedy evaluation during training (learning curve). 0 disables it.
    eval_every: int = 0
    eval_episodes: int = 100


class QLearningAgent:
    def __init__(self, q_table: np.ndarray | None = None):
        self.q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64) if q_table is None else q_table
        # (transitions_seen, greedy_eval_mean_score) pairs filled during training.
        self.eval_curve: list[tuple[int, float]] = []

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None, epsilon: float = 0.0):
        features = np.asarray(obs)
        single = features.ndim == 1
        if single:
            features = features[None, :]
        states = features_to_index(features)
        greedy = self.q[states].argmax(axis=1)
        if epsilon > 0.0:
            if rng is None:
                raise ValueError("rng is required when epsilon > 0")
            explore = rng.random(len(states)) < epsilon
            random_actions = rng.integers(0, N_ACTIONS, size=len(states))
            actions = np.where(explore, random_actions, greedy)
        else:
            actions = greedy
        return int(actions[0]) if single else actions.astype(np.int64)

    def save(self, path: str) -> None:
        np.save(path, self.q)

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        return cls(np.load(path))


def linear_epsilon(step: int, total_steps: int, start: float, end: float, decay_fraction: float) -> float:
    decay_steps = max(1, int(total_steps * decay_fraction))
    if step >= decay_steps:
        return end
    frac = step / decay_steps
    return start + frac * (end - start)


def q_update(
    q: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_states: np.ndarray,
    bootstrap: np.ndarray,
    alpha: float,
    gamma: float,
) -> None:
    """In-place Q-learning update for a batch of transitions, applied in order.

    Q(s,a) <- Q(s,a) + alpha * (r + gamma * bootstrap * max_a' Q(s',a') - Q(s,a))

    The updates are applied one after another. A single vectorized
    `q[states, actions] += ...` would silently keep only one of them when two
    boards visit the same (state, action) in the same step, which is common
    with only 2048 states and 32 boards.
    """
    for s, a, r, s2, b in zip(states, actions, rewards, next_states, bootstrap):
        target = r + gamma * b * q[s2].max()
        q[s, a] += alpha * (target - q[s, a])


def _greedy_score(agent: QLearningAgent, cfg: QLearningConfig) -> float:
    """Mean greedy score on held-out evaluation seeds (never the training seed)."""
    from snake_rl.agents.common import evaluate

    stats = evaluate(
        agent,
        episodes=cfg.eval_episodes,
        grid_size=cfg.grid_size,
        obs_mode="features",
        n_envs=32,
        seed=10_000 + cfg.seed,
    )
    return stats.mean_score


def train_q_learning(config: QLearningConfig | None = None) -> tuple[QLearningAgent, np.ndarray]:
    """Train tabular Q-learning on feature observations.

    Returns the trained agent and a (n_finished_episodes, 2) array of
    [transition_index, score] recorded when episodes finish.
    """
    cfg = config or QLearningConfig()
    rng = set_seed(cfg.seed)
    env = VecSnakeEnv(
        n_envs=cfg.n_envs,
        grid_size=cfg.grid_size,
        obs_mode="features",
        seed=cfg.seed,
    )
    agent = QLearningAgent()
    obs, _ = env.reset()
    states = features_to_index(obs)
    history: list[tuple[int, float]] = []

    for t in range(cfg.episodes_steps):
        epsilon = linear_epsilon(
            t,
            cfg.episodes_steps,
            cfg.epsilon_start,
            cfg.epsilon_end,
            cfg.epsilon_decay_fraction,
        )
        actions = agent.act(obs, rng=rng, epsilon=epsilon)
        obs, reward, terminated, truncated, info = env.step(actions)

        next_states = features_to_index(info["final_obs"])
        # Terminal states have no future value; truncation does (time limit).
        bootstrap = (~terminated).astype(np.float64)
        q_update(agent.q, states, actions, reward, next_states, bootstrap, cfg.alpha, cfg.gamma)

        states = features_to_index(obs)
        done_scores = info["score"][info["done"]]
        for score in done_scores:
            history.append((t * cfg.n_envs, float(score)))

        if cfg.eval_every and ((t + 1) % cfg.eval_every == 0 or t + 1 == cfg.episodes_steps):
            agent.eval_curve.append(((t + 1) * cfg.n_envs, _greedy_score(agent, cfg)))

    return agent, np.array(history, dtype=np.float64)
