"""Double DQN agent for grid observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from snake_rl import VecSnakeEnv
from snake_rl.agents.common import set_seed
from snake_rl.agents.networks import QNetwork
from snake_rl.agents.replay_buffer import ReplayBuffer

N_ACTIONS = 3


@dataclass
class DDQNConfig:
    total_steps: int = 100_000
    n_envs: int = 32
    grid_size: int = 10
    gamma: float = 0.99
    lr: float = 1e-3
    buffer_size: int = 100_000
    batch_size: int = 64
    learning_starts: int = 2_000
    train_freq: int = 4
    target_update_freq: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.5
    seed: int = 0

    def obs_shape(self) -> tuple[int, int, int]:
        return (4, self.grid_size + 2, self.grid_size + 2)


def _epsilon(step: int, cfg: DDQNConfig) -> float:
    decay_steps = max(1, int(cfg.total_steps * cfg.epsilon_decay_fraction))
    if step >= decay_steps:
        return cfg.epsilon_end
    frac = step / decay_steps
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


class DDQNAgent:
    def __init__(self, cfg: DDQNConfig):
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.online = QNetwork(in_channels=4, n_actions=N_ACTIONS).to(self.device)
        self.target = QNetwork(in_channels=4, n_actions=N_ACTIONS).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_shape(), seed=cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.steps = 0

    def act(
        self,
        obs: np.ndarray,
        rng: np.random.Generator | None = None,
        epsilon: float = 0.0,
    ):
        """Greedy action by default; epsilon-greedy when `epsilon > 0`.

        Accepts a single observation or a batch. Same second-positional `rng`
        argument as the other agents, so shared evaluation helpers work.
        """
        obs_batch = obs[None, ...] if obs.ndim == 3 else obs
        if epsilon > 0.0:
            rng = rng if rng is not None else self.rng
            if rng.random() < epsilon:
                return int(rng.integers(N_ACTIONS))
        with torch.no_grad():
            x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            q = self.online(x)
        return int(q.argmax(dim=1)[0]) if obs.ndim == 3 else q.argmax(dim=1).numpy()

    def act_batch(self, obs: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        """Epsilon-greedy actions for a batch of grid observations (N, 4, H, W)."""
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            actions = self.online(x).argmax(dim=1).numpy().astype(np.int64)
        if epsilon > 0.0:
            explore = self.rng.random(len(actions)) < epsilon
            actions[explore] = self.rng.integers(N_ACTIONS, size=int(explore.sum()))
        return actions

    def _train_step(self) -> float | None:
        if len(self.buffer) < self.cfg.batch_size:
            return None
        batch = self.buffer.sample(self.cfg.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.float32, device=self.device)

        q = self.online(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target(next_obs).gather(1, next_actions).squeeze(1)
            target = rewards + self.cfg.gamma * (1.0 - terminated) * next_q
        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def _sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: str) -> None:
        torch.save(self.online.state_dict(), path)

    def load(self, path: str) -> None:
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self._sync_target()


def train_ddqn(config: DDQNConfig | None = None) -> tuple[DDQNAgent, np.ndarray]:
    cfg = config or DDQNConfig()
    torch.manual_seed(cfg.seed)
    env = VecSnakeEnv(n_envs=cfg.n_envs, grid_size=cfg.grid_size, obs_mode="grid", seed=cfg.seed)
    agent = DDQNAgent(cfg)
    obs, _ = env.reset()
    history: list[tuple[int, float]] = []

    for step in range(cfg.total_steps):
        epsilon = _epsilon(step, cfg)
        actions = agent.act_batch(obs, epsilon=epsilon)
        next_obs_all, reward, terminated, truncated, info = env.step(actions)
        final_obs = info["final_obs"]

        for i in range(cfg.n_envs):
            agent.buffer.add(
                obs[i],
                int(actions[i]),
                float(reward[i]),
                final_obs[i],
                bool(terminated[i]),
            )
        obs = next_obs_all

        if step % cfg.train_freq == 0:
            agent._train_step()
        if step % cfg.target_update_freq == 0:
            agent._sync_target()

        for score in info["score"][info["done"]]:
            history.append((step * cfg.n_envs, float(score)))

        agent.steps = step + 1

    return agent, np.array(history, dtype=np.float64)
