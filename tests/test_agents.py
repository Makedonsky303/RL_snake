"""Tests for baseline agents and evaluation helpers."""

import numpy as np

from snake_rl.agents import GreedyAgent, RandomAgent, evaluate


def test_random_agent_shape_and_range():
    obs = np.zeros((8, 11), dtype=np.int8)
    actions = RandomAgent().act(obs, np.random.default_rng(0))
    assert actions.shape == (8,)
    assert set(np.unique(actions)) <= {0, 1, 2}


def test_greedy_takes_food_when_safe():
    agent = GreedyAgent()
    # heading right; food is to the right; straight is safe
    obs = np.zeros((1, 11), dtype=np.int8)
    obs[0, 4] = 1
    obs[0, 10] = 1
    assert agent.act(obs)[0] == 0


def test_greedy_avoids_danger():
    agent = GreedyAgent()
    # heading right; food to the right but straight/right are deadly; left is safe
    obs = np.zeros((1, 11), dtype=np.int8)
    obs[0, 4] = 1    # heading right
    obs[0, 10] = 1   # food right (would prefer straight)
    obs[0, 0] = 1    # danger straight
    obs[0, 1] = 1    # danger right
    obs[0, 2] = 0    # left safe
    assert agent.act(obs)[0] == 2


def test_evaluate_returns_expected_episode_count():
    stats = evaluate(RandomAgent(), episodes=20, n_envs=5, seed=0)
    assert len(stats.scores) == 20
    assert sum(stats.causes.values()) == 20
