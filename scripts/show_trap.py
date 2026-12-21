"""Show the board position where the 11 features hide a trap (for the defense).

    python scripts/show_trap.py              # print both boards, features, Q-values
    python scripts/show_trap.py --window     # also open a window with the two boards

The position comes from a real game of our Q-learning agent (seed-4 table); see
scripts/find_hidden_trap.py for how it was found and proved.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from find_hidden_trap import MOVES, after, longest_survival  # noqa: E402
from tabular_information import reachable_room, tight_bits  # noqa: E402
from snake_rl import features_to_index  # noqa: E402
from snake_rl.agents.ddqn import DDQNAgent  # noqa: E402
from snake_rl.core import FEATURE_NAMES, RIGHT, SnakeCore  # noqa: E402

# Head first, tail last, as (row, column) with (0, 0) in the top left corner.
TRAP = {"cells": [(5, 5), (5, 4), (5, 3), (5, 2), (6, 2), (7, 2), (8, 2), (9, 2), (9, 3), (9, 4), (9, 5), (9, 6), (9, 7),
                  (8, 7), (8, 6), (7, 6), (7, 7), (6, 7), (6, 6), (5, 6), (5, 7), (5, 8), (4, 8), (3, 8), (3, 7), (3, 6),
                  (3, 5), (3, 4)], "food": (7, 5)}
TWIN = {"cells": [(1, 9), (1, 8), (1, 7), (1, 6), (1, 5), (1, 4)], "food": (3, 9)}


def board(p) -> SnakeCore:
    core = SnakeCore(n_envs=1)
    core.set_state(0, p["cells"], RIGHT, p["food"])
    return core


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    q, q_room = np.load(ROOT / "runs/q.npy"), np.load(ROOT / "runs/q_room.npy")
    ddqn = DDQNAgent.from_checkpoint(str(ROOT / "runs/ddqn.pt"))
    cores = {"TRAP": board(TRAP), "TWIN": board(TWIN)}
    for name, core in cores.items():
        p = TRAP if name == "TRAP" else TWIN
        f = core.features()[0]
        s = int(features_to_index(f))
        room, legal = reachable_room(core)
        s2 = s + 2048 * int(tight_bits(core)[0] @ [1, 2, 4])
        print(f"\n=== {name} board: snake length {len(p['cells'])}, facing right ===")
        grid = [["." for _ in range(10)] for _ in range(10)]
        for k, (r, c) in enumerate(p["cells"]):
            grid[r][c] = "H" if k == 0 else "t" if k == len(p["cells"]) - 1 else "o"
        grid[p["food"][0]][p["food"][1]] = "*"
        print("\n".join("   " + " ".join(row) for row in grid))
        print("features that are 1 :", ", ".join(n for n, v in zip(FEATURE_NAMES, f) if v), f"-> table row {s}")
        print(f"{'move':10s}{'Q, 11 feat.':>12s}{'Q, +room':>10s}{'free cells':>12s}{'can survive':>14s}")
        for a in range(3):
            if legal[0, a]:
                n = longest_survival(after(p["cells"], RIGHT, a, p["food"]), 10, 100)
                alive = "100+ steps" if n == 100 else f"max {n} steps"
            else:
                alive = "dies now"
            print(f"{MOVES[a]:10s}{q[s, a]:12.3f}{q_room[s2, a]:10.3f}{room[0, a]:12d}{alive:>14s}")
        print("choice: 11 features ->", MOVES[int(q[s].argmax())], "| with room bits ->", MOVES[int(q_room[s2].argmax())],
              "| Double DQN ->", MOVES[int(ddqn.act(core.grid()[0]))])
    same = (cores["TRAP"].features() == cores["TWIN"].features()).all()
    print("\nBoth boards have exactly the same 11 features:", bool(same))

    if args.window:
        import pygame

        pygame.init()
        a, b = (cores[k].rgb(40)[0] for k in ("TRAP", "TWIN"))
        image = np.concatenate([a, np.full((a.shape[0], 40, 3), 245, np.uint8), b], axis=1)
        screen = pygame.display.set_mode(image.shape[1::-1])
        pygame.display.set_caption("Same 11 features: trap (left), harmless (right). Esc to close")
        screen.blit(pygame.surfarray.make_surface(image.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        while not any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE) for e in [pygame.event.wait()]):
            pass


if __name__ == "__main__":
    main()
