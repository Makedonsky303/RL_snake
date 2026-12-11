"""Double DQN agent for grid observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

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
    network: str = "egocentric"  # "egocentric", "spatial" or "avgpool" (see QNetwork)
    # Greedy evaluation during training (learning curve). 0 disables it.
    eval_every: int = 0
    eval_episodes: int = 100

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
        board = cfg.grid_size + 2
        self.online = QNetwork(4, N_ACTIONS, head=cfg.network, board=board).to(self.device)
        self.target = QNetwork(4, N_ACTIONS, head=cfg.network, board=board).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_shape(), seed=cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.steps = 0
        # (transitions_seen, greedy_eval_mean_score) pairs filled during training.
        self.eval_curve: list[tuple[int, float]] = []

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
        single = obs.ndim == 3
        obs_batch = obs[None, ...] if single else obs
        with torch.no_grad():
            x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
            actions = self.online(x).argmax(dim=1).numpy().astype(np.int64)
        if epsilon > 0.0:
            rng = rng if rng is not None else self.rng
            explore = rng.random(len(actions)) < epsilon
            actions[explore] = rng.integers(N_ACTIONS, size=int(explore.sum()))
        return int(actions[0]) if single else actions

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
        if len(self.buffer) < max(self.cfg.batch_size, self.cfg.learning_starts):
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
        """Save weights together with the config, so the network can be rebuilt."""
        torch.save({"config": asdict(self.cfg), "state_dict": self.online.state_dict()}, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.online.load_state_dict(state)
        self._sync_target()

    @classmethod
    def from_checkpoint(cls, path: str) -> "DDQNAgent":
        """Build an agent with the architecture stored in the checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        known = {f.name for f in fields(DDQNConfig)}
        if isinstance(checkpoint, dict) and "config" in checkpoint:
            cfg = DDQNConfig(**{k: v for k, v in checkpoint["config"].items() if k in known})
        else:  # old format: bare state_dict of the global-average-pool network
            cfg = DDQNConfig(network="avgpool")
        agent = cls(cfg)
        agent.load(path)
        return agent


def _greedy_score(agent: DDQNAgent, cfg: DDQNConfig) -> float:
    """Mean greedy score on held-out evaluation seeds (never the training seed)."""
    from snake_rl.agents.common import evaluate

    stats = evaluate(
        agent,
        episodes=cfg.eval_episodes,
        grid_size=cfg.grid_size,
        obs_mode="grid",
        n_envs=32,
        seed=10_000 + cfg.seed,
    )
    return stats.mean_score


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
        # Next state is final_obs: for finished envs it is the last frame of the
        # old episode, not the first frame of the auto-reset one.
        agent.buffer.add_batch(obs, actions, reward, info["final_obs"], terminated)
        obs = next_obs_all

        if step % cfg.train_freq == 0:
            agent._train_step()
        if step % cfg.target_update_freq == 0:
            agent._sync_target()

        for score in info["score"][info["done"]]:
            history.append((step * cfg.n_envs, float(score)))

        agent.steps = step + 1
        if cfg.eval_every and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.total_steps):
            agent.eval_curve.append(((step + 1) * cfg.n_envs, _greedy_score(agent, cfg)))

    return agent, np.array(history, dtype=np.float64)
