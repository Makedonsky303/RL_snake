"""PPO agent for grid observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from snake_rl import VecSnakeEnv
from snake_rl.agents.networks import ActorCritic

N_ACTIONS = 3


@dataclass
class PPOConfig:
    total_steps: int = 200_000
    n_envs: int = 32
    grid_size: int = 10
    rollout_steps: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2.5e-4
    clip_range: float = 0.2
    epochs: int = 4
    minibatch_size: int = 256
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    shaping: str = "potential"
    shaping_scale: float = 0.1
    seed: int = 0

    def obs_shape(self) -> tuple[int, int, int]:
        return (4, self.grid_size + 2, self.grid_size + 2)

    def reward_config(self):
        from snake_rl import RewardConfig

        return RewardConfig(shaping=self.shaping, shaping_scale=self.shaping_scale, gamma=self.gamma)


class RolloutBuffer:
    def __init__(self, rollout_steps: int, n_envs: int, obs_shape: tuple[int, ...]):
        self.obs = np.zeros((rollout_steps, n_envs, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((rollout_steps, n_envs), dtype=np.int64)
        self.log_probs = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.terminated = np.zeros((rollout_steps, n_envs), dtype=np.bool_)
        self.truncated = np.zeros((rollout_steps, n_envs), dtype=np.bool_)
        self.values = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.final_obs = np.zeros((rollout_steps, n_envs, *obs_shape), dtype=np.float32)
        self.pos = 0

    def add(self, *, obs, actions, log_probs, rewards, terminated, truncated, values, final_obs):
        self.obs[self.pos] = obs
        self.actions[self.pos] = actions
        self.log_probs[self.pos] = log_probs
        self.rewards[self.pos] = rewards
        self.terminated[self.pos] = terminated
        self.truncated[self.pos] = truncated
        self.values[self.pos] = values
        self.final_obs[self.pos] = final_obs
        self.pos += 1

    def reset(self):
        self.pos = 0


class PPOAgent:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.net = ActorCritic(in_channels=4, n_actions=N_ACTIONS).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.rng = np.random.default_rng(cfg.seed)

    @torch.no_grad()
    def _predict(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits, values = self.net(x)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return actions.numpy(), log_probs.numpy(), values.numpy()

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None):
        single = obs.ndim == 3
        batch = obs[None, ...] if single else obs
        actions, _, _ = self._predict(batch)
        return int(actions[0]) if single else actions.astype(np.int64)

    def save(self, path: str) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        self.net.load_state_dict(torch.load(path, map_location=self.device))

    def _compute_gae(self, buffer: RolloutBuffer, last_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T, N = buffer.rewards.shape
        advantages = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_values = last_values if t == T - 1 else buffer.values[t + 1]
            non_terminal = 1.0 - buffer.terminated[t].astype(np.float32)
            bootstrap = next_values
            trunc = buffer.truncated[t]
            if trunc.any():
                bootstrap = next_values.copy()
                bootstrap[trunc] = self._value(buffer.final_obs[t][trunc])
            delta = buffer.rewards[t] + self.cfg.gamma * non_terminal * bootstrap - buffer.values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_terminal * last_gae
            if trunc.any():
                last_gae = np.where(trunc, delta, last_gae)
            advantages[t] = last_gae
        returns = advantages + buffer.values
        return advantages, returns

    @torch.no_grad()
    def _value(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        _, values = self.net(x)
        return values.numpy().astype(np.float32)

    def _update(self, buffer: RolloutBuffer, last_values: np.ndarray) -> dict[str, float]:
        advantages, returns = self._compute_gae(buffer, last_values)
        T, N = buffer.rewards.shape
        b_obs = buffer.obs.reshape(T * N, *self.cfg.obs_shape())
        b_actions = buffer.actions.reshape(T * N)
        b_log_probs = buffer.log_probs.reshape(T * N)
        b_adv = advantages.reshape(T * N)
        b_returns = returns.reshape(T * N)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n = T * N
        idx = np.arange(n)
        metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        updates = 0
        for _ in range(self.cfg.epochs):
            self.rng.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb = idx[start : start + self.cfg.minibatch_size]
                obs = torch.as_tensor(b_obs[mb], dtype=torch.float32, device=self.device)
                actions = torch.as_tensor(b_actions[mb], dtype=torch.int64, device=self.device)
                old_log_probs = torch.as_tensor(b_log_probs[mb], dtype=torch.float32, device=self.device)
                adv = torch.as_tensor(b_adv[mb], dtype=torch.float32, device=self.device)
                ret = torch.as_tensor(b_returns[mb], dtype=torch.float32, device=self.device)

                logits, values = self.net(obs)
                dist = Categorical(logits=logits)
                log_probs = dist.log_prob(actions)
                entropy = dist.entropy().mean()
                ratio = (log_probs - old_log_probs).exp()
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, ret)
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                metrics["loss"] += float(loss.item())
                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.item())
                updates += 1
        return {k: v / max(1, updates) for k, v in metrics.items()}


def train_ppo(config: PPOConfig | None = None) -> tuple[PPOAgent, np.ndarray]:
    cfg = config or PPOConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    env = VecSnakeEnv(
        n_envs=cfg.n_envs,
        grid_size=cfg.grid_size,
        obs_mode="grid",
        reward=cfg.reward_config(),
        seed=cfg.seed,
    )
    agent = PPOAgent(cfg)
    buffer = RolloutBuffer(cfg.rollout_steps, cfg.n_envs, cfg.obs_shape())

    obs, _ = env.reset()
    history: list[tuple[int, float]] = []
    total = 0
    while total < cfg.total_steps:
        buffer.reset()
        for _ in range(cfg.rollout_steps):
            actions, log_probs, values = agent._predict(obs)
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            buffer.add(
                obs=obs,
                actions=actions,
                log_probs=log_probs,
                rewards=rewards,
                terminated=terminated,
                truncated=truncated,
                values=values,
                final_obs=info["final_obs"],
            )
            obs = next_obs
            total += cfg.n_envs
            for score in info["score"][info["done"]]:
                history.append((total, float(score)))
            if total >= cfg.total_steps:
                break
        last_values = agent._value(obs)
        agent._update(buffer, last_values)

    return agent, np.array(history, dtype=np.float64)
