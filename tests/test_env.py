import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from snake_rl import (
    STRAIGHT,
    TURN_LEFT,
    TURN_RIGHT,
    RewardConfig,
    SnakeCore,
    SnakeEnv,
    VecSnakeEnv,
    features_to_index,
)
from snake_rl.core import (
    CAUSE_BODY,
    CAUSE_NONE,
    CAUSE_STARVATION,
    CAUSE_WALL,
    CAUSE_WIN,
    DOWN,
    LEFT,
    RIGHT,
    UP,
)


@pytest.mark.parametrize("mode", ["features", "grid", "pixels"])
def test_gymnasium_api(mode):
    env = SnakeEnv(obs_mode=mode)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_reset_seed_is_reproducible():
    def rollout(seed):
        env = SnakeEnv(obs_mode="grid")
        obs, _ = env.reset(seed=seed)
        frames = [obs]
        rng = np.random.default_rng(123)
        for _ in range(300):
            obs, _, term, trunc, _ = env.step(int(rng.integers(3)))
            frames.append(obs)
            if term or trunc:
                obs, _ = env.reset()
                frames.append(obs)
        return np.stack(frames)

    assert np.array_equal(rollout(7), rollout(7))
    assert not np.array_equal(rollout(7), rollout(8))


def test_initial_state():
    core = SnakeCore(grid_size=10, init_length=3, seed=0)
    assert core.length[0] == 3
    assert tuple(core.head[0]) == (5, 5)
    assert core.body[0, 5, 5] == 3 and core.body[0, 5, 4] == 2 and core.body[0, 5, 3] == 1
    assert core.body[0, core.food[0, 0], core.food[0, 1]] == 0


def test_relative_actions():
    core = SnakeCore(grid_size=10, seed=0)
    core.food[0] = (0, 0)
    core.step([TURN_RIGHT])  # heading right -> down
    assert core.direction[0] == DOWN and tuple(core.head[0]) == (6, 5)
    core.step([TURN_LEFT])   # down -> right
    assert core.direction[0] == RIGHT and tuple(core.head[0]) == (6, 6)
    core.step([STRAIGHT])
    assert tuple(core.head[0]) == (6, 7)


def test_moving_keeps_length_and_tail_follows():
    core = SnakeCore(grid_size=10, seed=0)
    core.food[0] = (0, 0)
    core.step([STRAIGHT])
    assert (core.body[0] > 0).sum() == 3
    assert core.body[0, 5, 3] == 0  # old tail freed
    assert core.body[0, 5, 6] == 3  # new head


def test_eating():
    core = SnakeCore(grid_size=10, reward=RewardConfig(food=1.0), seed=0)
    core.food[0] = (5, 6)
    r, term, trunc, _ = core.step([STRAIGHT])
    assert r[0] == 1.0 and not term[0] and not trunc[0]
    assert core.length[0] == 4 and core.score[0] == 1
    assert (core.body[0] > 0).sum() == 4
    assert core.body[0, 5, 3] == 1  # tail did not move
    assert core.body[0, core.food[0, 0], core.food[0, 1]] == 0  # new food on empty cell


def test_wall_death():
    core = SnakeCore(grid_size=10, reward=RewardConfig(death=-1.0), seed=0)
    core.food[0] = (0, 0)
    for _ in range(4):  # head (5,5) -> (5,9)
        _, term, _, _ = core.step([STRAIGHT])
        assert not term[0]
    r, term, _, cause = core.step([STRAIGHT])
    assert term[0] and cause[0] == CAUSE_WALL and r[0] == -1.0


def test_body_death():
    core = SnakeCore(grid_size=10, seed=0)
    # Head at (5,5) heading up, body curls so that turning left hits it.
    cells = [(5, 5), (6, 5), (6, 4), (5, 4), (4, 4)]
    core.set_state(0, cells, UP, food=(0, 9))
    _, term, _, cause = core.step([TURN_LEFT])  # into (5,4), value 2 -> deadly
    assert term[0] and cause[0] == CAUSE_BODY


def test_can_chase_own_tail():
    core = SnakeCore(grid_size=10, seed=0)
    # Length-4 snake filling a 2x2 block; its tail (0,1) is right in front
    # of the head. Moving into the tail is legal because the tail moves away.
    cells = [(1, 1), (1, 0), (0, 0), (0, 1)]
    core.set_state(0, cells, UP, food=(9, 9))
    for t in range(12):  # straight once, then circle the block forever
        _, term, _, _ = core.step([STRAIGHT if t == 0 else TURN_LEFT])
        assert not term[0]
    assert (core.body[0] > 0).sum() == 4


def test_starvation_truncates():
    core = SnakeCore(grid_size=10, max_steps_without_food=6, seed=0)
    # A length-2 snake circling a 2x2 block never reaches the food.
    core.set_state(0, [(5, 5), (5, 4)], RIGHT, food=(0, 0))
    for t in range(6):
        _, term, trunc, cause = core.step([TURN_RIGHT])
        assert not term[0]
        assert trunc[0] == (t == 5)
    assert cause[0] == CAUSE_STARVATION


def test_win_when_board_full():
    core = SnakeCore(grid_size=4, init_length=2, seed=0)
    # Snake fills a 4x4 board in a serpentine except (0,0); head at (0,1) heading up...
    # Build a snake path covering every cell except (0, 0), head at (0, 1).
    path = [(0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0),
            (2, 0), (2, 1), (2, 2), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0)]
    core.set_state(0, path, LEFT, food=(0, 0))
    r, term, trunc, cause = core.step([STRAIGHT])
    assert term[0] and not trunc[0] and cause[0] == CAUSE_WIN
    assert core.length[0] == 16


def test_features():
    core = SnakeCore(grid_size=10, seed=0)
    # Head in the top-left corner heading up, food down-right.
    core.set_state(0, [(0, 0), (1, 0), (2, 0)], UP, food=(5, 5))
    f = core.features()[0]
    assert f[0] == 1  # straight = wall
    assert f[1] == 0  # right = (0,1) free
    assert f[2] == 1  # left = wall
    assert list(f[3:7]) == [1, 0, 0, 0]
    assert list(f[7:11]) == [0, 1, 0, 1]  # food down and right
    idx = features_to_index(f)
    assert 0 <= idx < 2048


def test_feature_danger_ignores_tail():
    core = SnakeCore(grid_size=10, seed=0)
    cells = [(1, 1), (1, 0), (0, 0), (0, 1)]
    core.set_state(0, cells, UP, food=(9, 9))
    assert core.features()[0, 0] == 0  # tail ahead is safe


def test_grid_channels():
    core = SnakeCore(grid_size=10, seed=0)
    g = core.grid()[0]
    assert g.shape == (4, 12, 12)
    assert g[0].sum() == 1 and g[0, 6, 6] == 1          # head (5,5) + border
    assert g[2].sum() == 1                               # one food
    assert g[3, 0].all() and g[3, -1].all() and g[3, 1:-1, 1:-1].sum() == 0
    assert g[1, 6, 6] == 0 and g[1, 6, 5] > g[1, 6, 4] > 0  # fades toward tail


def test_potential_shaping_telescopes():
    gamma = 0.9
    plain = SnakeCore(grid_size=10, reward=RewardConfig(), seed=3)
    shaped = SnakeCore(grid_size=10, reward=RewardConfig(shaping="potential", gamma=gamma), seed=3)
    rng = np.random.default_rng(0)
    phi0 = -0.1 * np.abs(shaped.head - shaped.food).sum() / 18
    diff = 0.0
    for t in range(200):
        a = int(rng.integers(3))
        r1, term, trunc, _ = plain.step([a])
        r2, *_ = shaped.step([a])
        diff += gamma**t * (r2[0] - r1[0])
        if term[0] or trunc[0]:
            break
    assert term[0]  # random play dies quickly on 10x10
    # Discounted sum of F telescopes to gamma^T * phi(terminal) - phi(s0) = -phi(s0).
    assert np.isclose(diff, -phi0, atol=1e-4)


def test_vec_env_autoreset_and_final_obs():
    env = VecSnakeEnv(n_envs=8, obs_mode="features", seed=0)
    obs, _ = env.reset()
    assert obs.shape == (8, 11)
    finished = 0
    rng = np.random.default_rng(0)
    for _ in range(500):
        obs, r, term, trunc, info = env.step(rng.integers(0, 3, size=8))
        done = info["done"]
        assert np.array_equal(done, term | trunc)
        assert (info["cause"][done] != CAUSE_NONE).all()
        assert (info["cause"][~done] == CAUSE_NONE).all()
        # Fresh episodes after auto-reset have the initial length.
        assert (env.core.length[done] == 3).all()
        assert np.array_equal(info["final_obs"][~done], obs[~done])
        finished += done.sum()
    assert finished > 0


def test_vec_env_seeded():
    def run():
        env = VecSnakeEnv(n_envs=16, obs_mode="grid", seed=42)
        env.reset()
        rng = np.random.default_rng(1)
        out = []
        for _ in range(100):
            obs, r, *_ = env.step(rng.integers(0, 3, size=16))
            out.append(obs)
        return np.stack(out)

    assert np.array_equal(run(), run())


def test_render_rgb():
    env = SnakeEnv(render_mode="rgb_array", render_cell=10)
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (120, 120, 3) and frame.dtype == np.uint8
