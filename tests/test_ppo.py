import numpy as np

from snake_rl import SnakeEnv
from snake_rl.agents.ppo import PPOAgent, PPOConfig, train_ppo


def test_ppo_act_shape():
    cfg = PPOConfig(total_steps=10)
    agent = PPOAgent(cfg)
    env = SnakeEnv(grid_size=10, obs_mode="grid")
    obs, _ = env.reset(seed=0)
    action = agent.act(obs)
    assert action in (0, 1, 2)


def test_ppo_smoke_training():
    cfg = PPOConfig(total_steps=256, n_envs=2, rollout_steps=32, minibatch_size=32, epochs=1)
    agent, history = train_ppo(cfg)
    assert history.ndim == 2
    assert history.shape[1] == 2
