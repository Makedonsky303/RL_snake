import numpy as np

from snake_rl.agents.common import evaluate
from snake_rl.agents.q_learning import (
    QLearningAgent,
    QLearningConfig,
    linear_epsilon,
    q_update,
    train_q_learning,
)


def test_linear_epsilon_decays_and_clamps():
    assert linear_epsilon(0, 100, 1.0, 0.1, 0.5) == 1.0
    mid = linear_epsilon(25, 100, 1.0, 0.1, 0.5)
    assert 0.1 < mid < 1.0
    assert linear_epsilon(50, 100, 1.0, 0.1, 0.5) == 0.1
    assert linear_epsilon(99, 100, 1.0, 0.1, 0.5) == 0.1


def test_q_learning_act_shape_and_range():
    agent = QLearningAgent()
    obs = np.zeros((6, 11), dtype=np.int8)
    actions = agent.act(obs, rng=np.random.default_rng(0), epsilon=0.2)
    assert actions.shape == (6,)
    assert set(np.unique(actions)) <= {0, 1, 2}


def test_q_learning_train_updates_table():
    cfg = QLearningConfig(episodes_steps=200, n_envs=4, grid_size=10, seed=0)
    agent, history = train_q_learning(cfg)
    assert agent.q.shape == (2048, 3)
    assert np.any(agent.q != 0)
    assert history.ndim == 2
    assert history.shape[1] == 2


def test_trained_q_learning_beats_random():
    agent, _ = train_q_learning(QLearningConfig(episodes_steps=2000, n_envs=16, grid_size=10, seed=0))
    stats = evaluate(agent, episodes=60, grid_size=10, obs_mode="features", n_envs=16, seed=100)
    assert stats.mean_score >= 3.0



def test_q_update_applies_duplicate_transitions_sequentially():
    q = np.zeros((4, 3))
    # Three parallel boards make the same transition (state 0, action 1, reward 1).
    q_update(q, np.array([0, 0, 0]), np.array([1, 1, 1]), np.ones(3), np.array([2, 2, 2]),
             np.ones(3), alpha=0.5, gamma=0.9)
    # 0 -> 0.5 -> 0.75 -> 0.875; a vectorized `+=` would stop at 0.5.
    assert q[0, 1] == 0.875


def test_q_update_does_not_bootstrap_terminal():
    q = np.zeros((4, 3))
    q[2] = 10.0
    q_update(q, np.array([0, 1]), np.array([0, 0]), np.array([-1.0, 0.0]), np.array([2, 2]),
             np.array([0.0, 1.0]), alpha=1.0, gamma=0.9)
    assert q[0, 0] == -1.0  # terminated: no future value
    assert q[1, 0] == 9.0   # truncated / ongoing: bootstraps 0.9 * 10
