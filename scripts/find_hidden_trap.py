"""Find and verify a position where the 11 features hide a trap.

    python scripts/find_hidden_trap.py --out runs/hidden_trap.json

Plays games with the trained Q-table (runs/q.npy) and looks for a step where
the agent enters a pocket it can never leave, although another move was safe.
"Never leave" is proved by exhaustive search: every possible continuation after
the step is tried, with the most optimistic assumption (the snake never eats, so
its tail always moves away). A twin board with exactly the same 11 features,
where the same move is harmless, comes from the same games.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tabular_information import reachable_room  # noqa: E402
from snake_rl import features_to_index  # noqa: E402
from snake_rl.core import FEATURE_NAMES, SnakeCore  # noqa: E402

MOVES = ("straight", "right", "left")
STEPS4 = ((-1, 0), (0, 1), (1, 0), (0, -1))


def cells_of(core: SnakeCore, i: int) -> list[tuple[int, int]]:
    """Snake cells from head to tail."""
    b = core.body[i]
    rc = np.argwhere(b > 0)
    return [tuple(int(v) for v in x) for x in rc[np.argsort(-b[rc[:, 0], rc[:, 1]])]]


def longest_survival(cells, size: int, horizon: int, budget: int = 60_000) -> int | None:
    """Most steps the snake can survive without eating, by trying every path.

    Returns `horizon` if it can survive at least that long, None if the search
    budget runs out. Cells are head to tail; the tail moves away each step.
    """
    nodes = 0
    best = 0

    def go(body: tuple, depth: int) -> bool:
        nonlocal nodes, best
        best = max(best, depth)
        if depth >= horizon:
            return True
        nodes += 1
        if nodes > budget:
            raise TimeoutError
        r, c = body[0]
        blocked = set(body[:-1])  # the tail cell frees up
        for dr, dc in STEPS4:
            cell = (r + dr, c + dc)
            if 0 <= cell[0] < size and 0 <= cell[1] < size and cell not in blocked:
                if go((cell, *body[:-1]), depth + 1):
                    return True
        return False

    try:
        return horizon if go(tuple(cells), 0) else best
    except TimeoutError:
        return None


def after(cells, direction: int, action: int, food) -> list[tuple[int, int]]:
    d = STEPS4[(direction + (0, 1, 3)[action]) % 4]
    head = (cells[0][0] + d[0], cells[0][1] + d[1])
    return [head, *cells] if head == tuple(food) else [head, *cells[:-1]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sys.setrecursionlimit(10_000)
    q = np.load("runs/q.npy")
    core = SnakeCore(n_envs=64, seed=args.seed)
    horizon = 100  # longer than any snake here: then it can follow its own tail
    traps, roomy = [], {}
    for _ in range(args.steps):
        states = features_to_index(core.features())
        actions = q[states].argmax(axis=1)
        room, legal = reachable_room(core)
        for i in range(core.n):
            a, s, n = int(actions[i]), int(states[i]), int(core.length[i])
            if legal[i, a] and room[i, a] > 60 and n >= 6 and s not in roomy:
                roomy[s] = {"cells": cells_of(core, i), "direction": int(core.direction[i]), "food": core.food[i].tolist()}
            others = [b for b in range(3) if b != a and legal[i, b] and room[i, b] > 2 * n]
            if legal[i, a] and 4 <= room[i, a] < n // 2 and others and n <= 30:
                traps.append({"state": s, "action": a, "safe": others[0], "room": room[i].tolist(), "length": n,
                              "cells": cells_of(core, i), "direction": int(core.direction[i]), "food": core.food[i].tolist()})
        _, te, tr, _ = core.step(actions)
        core.reset(np.flatnonzero(te | tr))
    print(len(traps), "candidate steps")
    good = []
    for t in sorted(traps, key=lambda t: t["length"]):
        if t["state"] not in roomy:
            continue
        dead = longest_survival(after(t["cells"], t["direction"], t["action"], t["food"]), 10, horizon)
        if dead is None or dead >= horizon:
            continue
        alive = longest_survival(after(t["cells"], t["direction"], t["safe"], t["food"]), 10, horizon)
        if alive == horizon:
            good.append({**t, "max_steps_after_trap": dead, "twin": roomy[t["state"]]})
    print(len(good), "proved traps with a safe alternative and a twin board")
    for g in good[:12]:
        f = [n for n, v in zip(FEATURE_NAMES, SnakeCoreView(g).features()[0]) if v]
        print(g["length"], g["state"], MOVES[g["action"]], "room", g["room"], "safe:", MOVES[g["safe"]], "dies within", g["max_steps_after_trap"], f)
    if args.out:
        args.out.write_text(json.dumps(good, indent=1))


def SnakeCoreView(p) -> SnakeCore:
    core = SnakeCore(n_envs=1)
    core.set_state(0, [tuple(c) for c in p["cells"]], p["direction"], tuple(p["food"]))
    return core


if __name__ == "__main__":
    main()
