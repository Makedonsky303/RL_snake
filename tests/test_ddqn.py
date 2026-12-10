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


def test_replay_buffer_add_batch_wraps_around():
    buf = ReplayBuffer(capacity=5, obs_shape=(1, 2, 2), seed=0)
    obs = np.arange(3, dtype=np.float32)[:, None, None, None] * np.ones((3, 1, 2, 2), dtype=np.float32)
    buf.add_batch(obs, np.array([0, 1, 2]), np.array([1.0, 2.0, 3.0]), obs, np.array([False, True, False]))
    buf.add_batch(obs, np.array([0, 1, 2]), np.array([4.0, 5.0, 6.0]), obs, np.array([False, False, True]))
    assert len(buf) == 5
    # The 6th transition overwrote slot 0.
    assert buf.rewards.tolist() == [6.0, 2.0, 3.0, 4.0, 5.0]
    assert buf.terminated.tolist() == [True, True, False, False, False]


def test_ddqn_checkpoint_roundtrip_keeps_architecture(tmp_path):
    for network in ("egocentric", "spatial", "avgpool"):
        agent = DDQNAgent(DDQNConfig(total_steps=10, network=network))
        path = tmp_path / f"{network}.pt"
        agent.save(str(path))
        loaded = DDQNAgent.from_checkpoint(str(path))
        assert loaded.cfg.network == network
        obs = np.random.default_rng(0).random((5, 4, 12, 12)).astype(np.float32)
        assert np.array_equal(agent.act(obs), loaded.act(obs))


def test_ddqn_batch_act_with_epsilon_returns_batch():
    agent = DDQNAgent(DDQNConfig(total_steps=10))
    obs = np.zeros((7, 4, 12, 12), dtype=np.float32)
    actions = agent.act(obs, np.random.default_rng(0), epsilon=0.5)
    assert actions.shape == (7,)
    assert set(np.unique(actions)) <= {0, 1, 2}


def test_egocentric_view_matches_env_features():
    """After heading_up + crop, the head is at the centre facing up: the neck is
    right below it and the cells ahead / right / left are exactly the env's
    danger_straight / danger_right / danger_left flags."""
    import torch

    from snake_rl import VecSnakeEnv
    from snake_rl.agents.networks import crop_around_head, heading_up

    env = VecSnakeEnv(n_envs=64, grid_size=10, obs_mode="grid", seed=3)
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(60):
        feats = env.core.features()
        length = env.core.length.astype(np.float32)
        x = heading_up(torch.as_tensor(obs))
        win = crop_around_head(x, x[:, 0]).numpy()
        c = obs.shape[-1] - 1
        assert np.all(win[:, 0, c, c] == 1.0)  # head at the centre
        neck = win[:, 1, c + 1, c]
        assert np.allclose(neck, (length - 1) / length)  # neck right behind the head

        def deadly(r, col):
            # wall, or a body cell that is not the vanishing tail (value 1/length)
            return (win[:, 3, r, col] == 1.0) | (win[:, 1, r, col] * length > 1.5)

        assert np.array_equal(deadly(c - 1, c), feats[:, 0] == 1)  # straight
        assert np.array_equal(deadly(c, c + 1), feats[:, 1] == 1)  # right
        assert np.array_equal(deadly(c, c - 1), feats[:, 2] == 1)  # left
        checked += len(obs)
        obs, *_ = env.step(rng.integers(0, 3, size=64))
    assert checked > 0
