"""Play Snake yourself, or watch an agent.

    python scripts/play.py                 # you play: arrow keys, Esc to quit
    python scripts/play.py --agent random  # watch a random agent
    python scripts/play.py --agent greedy  # watch the greedy baseline
    python scripts/play.py --agent astar   # A* with tail check
    python scripts/play.py --agent hamiltonian  # safe fixed cycle
    python scripts/play.py --agent q_learning --q-table runs/q.npy
    python scripts/play.py --agent ddqn --model runs/ddqn.pt
    python scripts/play.py --agent ppo --model runs/ppo.pt
    python scripts/play.py --size 15 --fps 8
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl import SnakeEnv  # noqa: E402
from snake_rl.agents import AStarAgent, GreedyAgent, HamiltonianAgent, RandomAgent  # noqa: E402
from snake_rl.agents.q_learning import QLearningAgent, QLearningConfig, train_q_learning  # noqa: E402
from snake_rl.agents.ddqn import DDQNAgent, DDQNConfig, train_ddqn  # noqa: E402
from snake_rl.agents.ppo import PPOAgent, PPOConfig, train_ppo  # noqa: E402
from snake_rl.core import DOWN, LEFT, RIGHT, UP  # noqa: E402

KEY_TO_DIR = {pygame.K_UP: UP, pygame.K_RIGHT: RIGHT, pygame.K_DOWN: DOWN, pygame.K_LEFT: LEFT}
# (target - current) % 4 -> relative action; reversing (2) is ignored.
DIFF_TO_ACTION = {0: 0, 1: 1, 3: 2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        choices=["human", "random", "greedy", "astar", "hamiltonian", "q_learning", "ddqn", "ppo"],
        default="human",
    )
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--q-table", type=Path, default=None, help="Path to saved .npy Q-table")
    parser.add_argument("--model", type=Path, default=None, help="Path to saved .pt DDQN model")
    parser.add_argument("--train-steps", type=int, default=10_000, help="Train steps when no saved artifact is given")
    parser.add_argument("--n-envs", type=int, default=32)
    args = parser.parse_args()

    obs_mode = "grid" if args.agent in ("astar", "hamiltonian", "ddqn", "ppo") else "features"
    SnakeEnv.metadata["render_fps"] = args.fps
    env = SnakeEnv(grid_size=args.size, obs_mode=obs_mode, render_mode="human")
    rng = np.random.default_rng(args.seed)
    agents = {
        "random": RandomAgent(),
        "greedy": GreedyAgent(),
        "astar": AStarAgent(),
        "hamiltonian": HamiltonianAgent(),
    }
    if args.agent == "q_learning":
        if args.q_table is not None:
            q_agent = QLearningAgent.load(args.q_table)
            print(f"loaded q-table {args.q_table}")
        else:
            cfg = QLearningConfig(episodes_steps=args.train_steps, n_envs=args.n_envs, grid_size=args.size, seed=args.seed)
            q_agent, history = train_q_learning(cfg)
            print(f"trained q-learning: {len(history)} episodes over {args.train_steps} steps")
        agents["q_learning"] = q_agent
    elif args.agent == "ddqn":
        cfg = DDQNConfig(total_steps=args.train_steps, n_envs=args.n_envs, grid_size=args.size, seed=args.seed)
        ddqn_agent = DDQNAgent(cfg)
        if args.model is not None:
            ddqn_agent.load(str(args.model))
            print(f"loaded model {args.model}")
        else:
            ddqn_agent, history = train_ddqn(cfg)
            print(f"trained ddqn: {len(history)} episodes over {args.train_steps} steps")
        agents["ddqn"] = ddqn_agent
    elif args.agent == "ppo":
        cfg = PPOConfig(total_steps=args.train_steps, n_envs=args.n_envs, grid_size=args.size, seed=args.seed)
        ppo_agent = PPOAgent(cfg)
        if args.model is not None:
            ppo_agent.load(str(args.model))
            print(f"loaded model {args.model}")
        else:
            ppo_agent, history = train_ppo(cfg)
            print(f"trained ppo: {len(history)} episodes over {args.train_steps} steps")
        agents["ppo"] = ppo_agent

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            action = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    env.close()
                    return
                if args.agent == "human" and event.type == pygame.KEYDOWN and event.key in KEY_TO_DIR:
                    diff = (KEY_TO_DIR[event.key] - int(env.core.direction[0])) % 4
                    action = DIFF_TO_ACTION.get(diff, 0)
            if args.agent in agents:
                action = int(agents[args.agent].act(obs, rng))
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        print(f"episode {ep}: score={info['score']} steps={info['steps']} "
              f"cause={info['death_cause']}")
    env.close()


if __name__ == "__main__":
    main()
