import numpy as np

from snake_rl import SnakeEnv
from snake_rl.agents.ddqn import DDQNAgent, DDQNConfig, train_ddqn
from snake_rl.agents.replay_buffer import ReplayBuffer


def test_replay_buffer_add_and_sample():
    buf = ReplayBuffer(capacity=10, obs_shape=(4, 12, 12), seed=0)
    obs = np.zeros((4, 12, 12), dtype=np.float32)
    for i in range(15):
        buf.add(obs, i % 3, float(i), obs, i % 2 == 0)
    assert len(buf) == 10
    batch = buf.sample(4)
    assert batch["obs"].shape == (4, 4, 12, 12)
    assert batch["actions"].shape == (4,)
    assert batch["terminated"].dtype == bool


def test_ddqn_act_shape():
    cfg = DDQNConfig(total_steps=10, grid_size=10)
    agent = DDQNAgent(cfg)
    env = SnakeEnv(grid_size=10, obs_mode="grid")
    obs, _ = env.reset(seed=0)
    action = agent.act(obs, epsilon=0.0)
    assert action in (0, 1, 2)


def test_ddqn_smoke_training():
    cfg = DDQNConfig(total_steps=20, n_envs=2, learning_starts=4, batch_size=4, train_freq=1, target_update_freq=5)
    agent, history = train_ddqn(cfg)
    assert history.ndim == 2
    assert history.shape[1] == 2
