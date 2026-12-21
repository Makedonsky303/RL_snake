"""The trap position shown at the defense, and the room bits of the tabular experiment."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from find_hidden_trap import after, longest_survival  # noqa: E402
from show_trap import TRAP, TWIN, board  # noqa: E402
from tabular_information import reachable_room, tight_bits  # noqa: E402
from snake_rl.agents import GreedyAgent  # noqa: E402
from snake_rl.agents.planners import _flood_size  # noqa: E402
from snake_rl.core import _TURN, DIR_DELTA, RIGHT, SnakeCore  # noqa: E402


def test_trap_and_twin_have_identical_features():
    a, b = board(TRAP), board(TWIN)
    assert (a.features() == b.features()).all()
    assert tight_bits(a)[0].tolist() == [False, True, False]
    assert not tight_bits(b).any()


def test_turning_right_is_fatal_only_on_the_trap_board():
    def steps(p, action):
        return longest_survival(after(p["cells"], RIGHT, action, p["food"]), 10, 100)

    assert steps(TRAP, 1) < 10
    assert steps(TRAP, 2) == 100
    assert steps(TWIN, 1) == 100


def test_room_matches_the_planner_flood_fill():
    core, agent = SnakeCore(n_envs=16, seed=1), GreedyAgent()
    for _ in range(120):
        room, legal = reachable_room(core)
        for i in range(core.n):
            blocked = core.body[i] > 1
            blocked[tuple(core.head[i])] = True
            for a in range(3):
                cell = core.head[i] + DIR_DELTA[(core.direction[i] + _TURN[a]) % 4]
                expected = _flood_size(tuple(int(v) for v in cell), blocked, core.size) if legal[i, a] else 0
                assert room[i, a] == expected
        _, terminated, truncated, _ = core.step(agent.act(core.features()))
        core.reset(np.flatnonzero(terminated | truncated))
