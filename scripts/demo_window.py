"""Demo window for recording: agents play one after another, with a caption.

    python scripts/demo_window.py                 # greedy, Q-learning, DDQN x2, A*
    python scripts/demo_window.py --fps 20 --seed 7

One window for the whole sequence (easy to capture in OBS), with the agent's
name, the game number and the live score above the board. Close the window or
press Esc to stop.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl import SnakeEnv  # noqa: E402
from snake_rl.agents import AStarAgent, GreedyAgent, QLearningAgent  # noqa: E402
from snake_rl.agents.ddqn import DDQNAgent  # noqa: E402

TITLE = "Snake RL demo"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--cell", type=int, default=48)
    parser.add_argument("--q-table", type=Path, default=Path("runs/q.npy"))
    parser.add_argument("--model", type=Path, default=Path("runs/ddqn.pt"))
    parser.add_argument("--start-delay", type=float, default=3.0, help="seconds of title card before the first game")
    args = parser.parse_args()

    q_agent = QLearningAgent.load(args.q_table)
    ddqn = DDQNAgent.from_checkpoint(str(args.model))
    # (label, agent, observation mode, number of games)
    sequence = [
        ("Greedy heuristic (baseline)", GreedyAgent(), "features", 1),
        ("Tabular Q-learning", q_agent, "features", 1),
        ("Double DQN, egocentric CNN (main method)", ddqn, "grid", 2),
        ("A* + tail check (planner baseline)", AStarAgent(), "grid", 1),
    ]

    pygame.init()
    pygame.display.set_caption(TITLE)
    board_px = (args.size + 2) * args.cell
    header = 96
    screen = pygame.display.set_mode((board_px, board_px + header))
    big = pygame.font.SysFont("arial", 24, bold=True)
    small = pygame.font.SysFont("arial", 20)
    clock = pygame.time.Clock()
    rng = np.random.default_rng(args.seed)

    def draw(frame, line1, line2):
        screen.fill((250, 250, 250))
        screen.blit(big.render(line1, True, (25, 25, 25)), (14, 14))
        screen.blit(small.render(line2, True, (90, 90, 90)), (14, 52))
        if frame is not None:
            screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, header))
        pygame.display.flip()

    def pump() -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
        return True

    def hold(seconds, frame, line1, line2) -> bool:
        for _ in range(int(seconds * args.fps)):
            if not pump():
                return False
            draw(frame, line1, line2)
            clock.tick(args.fps)
        return True

    if not hold(args.start_delay, None, "Snake RL: trained agents on a 10x10 board",
                "Musabek Alan, Zhanazarov Iskander - RL26 endterm"):
        return
    game_seed = args.seed
    for label, agent, mode, games in sequence:
        env = SnakeEnv(grid_size=args.size, obs_mode=mode, render_mode="rgb_array", render_cell=args.cell)
        for g in range(games):
            obs, info = env.reset(seed=game_seed)
            game_seed += 1
            tag = f"game {g + 1} of {games}" if games > 1 else "1 game"
            frame = env.render()
            while True:
                if not pump():
                    return
                draw(frame, label, f"{tag}   |   score {info['score']}   |   steps {info['steps']}")
                clock.tick(args.fps)
                obs, _, term, trunc, info = env.step(int(agent.act(obs, rng)))
                frame = env.render()
                if term or trunc:
                    break
            end = f"{tag}   |   final score {info['score']}   |   ended by {info['death_cause']}"
            if not hold(2.0, frame, label, end):
                return
    pygame.quit()


if __name__ == "__main__":
    main()
