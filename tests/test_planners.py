import numpy as np

from snake_rl import SnakeEnv
from snake_rl.agents import AStarAgent, HamiltonianAgent, evaluate
from snake_rl.agents.planners import _hamiltonian_cycle


def _grid_env(size=10):
    return SnakeEnv(grid_size=size, obs_mode="grid")


def test_astar_returns_valid_action():
    env = _grid_env()
    obs, _ = env.reset(seed=0)
    action = AStarAgent().act(obs)
    assert int(action) in (0, 1, 2)


def test_hamiltonian_cycle_covers_board():
    s = 10
    cycle = _hamiltonian_cycle(s)
    assert len(cycle) == s * s
    assert len(set(cycle)) == s * s
    for i in range(len(cycle)):
        a, b = cycle[i], cycle[(i + 1) % len(cycle)]
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def test_hamiltonian_never_dies():
    stats = evaluate(
        HamiltonianAgent(),
        episodes=6,
        grid_size=10,
        obs_mode="grid",
        n_envs=6,
        seed=0,
    )
    assert set(stats.causes) == {"win"}


def test_astar_beats_random():
    stats = evaluate(AStarAgent(), episodes=20, grid_size=10, obs_mode="grid", n_envs=20, seed=0)
    assert stats.mean_score > 5.0


def test_planners_batch_shapes():
    from snake_rl import VecSnakeEnv

    env = VecSnakeEnv(n_envs=4, grid_size=10, obs_mode="grid", seed=0)
    obs, _ = env.reset()
    for agent in (AStarAgent(), HamiltonianAgent()):
        actions = np.asarray(agent.act(obs))
        assert actions.shape == (4,)
        assert np.isin(actions, (0, 1, 2)).all()
