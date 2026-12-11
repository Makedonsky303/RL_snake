"""Zero-shot generalization: run agents trained on 10x10 on a larger board.

Only the global-average-pool DDQN can do this (its network does not depend on
the board size); the egocentric/spatial heads have a fixed-size dense layer.
The 11-feature Q-table is size-independent too.

    python scripts/eval_generalization.py --size 15 --out runs/generalization.json
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents import AStarAgent, GreedyAgent, QLearningAgent, evaluate  # noqa: E402
from snake_rl.agents.ddqn import DDQNAgent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--avgpool-models", default="runs/parts/ddqn_avgpool_s*.pt")
    parser.add_argument("--q-table", type=Path, default=Path("runs/q.npy"))
    parser.add_argument("--out", type=Path, default=Path("runs/generalization.json"))
    args = parser.parse_args()

    results = {}

    def record(name, scores_per_model):
        results[name] = {
            "per_model": scores_per_model,
            "mean": float(np.mean(scores_per_model)),
            "std": float(np.std(scores_per_model)),
        }
        print(f"{name:28s} {results[name]['mean']:6.2f} +/- {results[name]['std']:.2f} ({len(scores_per_model)} models)")

    paths = sorted(glob.glob(args.avgpool_models))
    scores = []
    for i, path in enumerate(paths):
        agent = DDQNAgent.from_checkpoint(path)
        scores.append(evaluate(agent, episodes=args.episodes, grid_size=args.size, obs_mode="grid", seed=2000 + i).mean_score)
    if scores:
        record("DDQN avgpool (trained 10x10)", scores)
    if args.q_table.exists():
        q = QLearningAgent.load(args.q_table)
        record("Q-learning (trained 10x10)", [evaluate(q, episodes=args.episodes, grid_size=args.size, seed=2000).mean_score])
    record("Greedy", [evaluate(GreedyAgent(), episodes=args.episodes, grid_size=args.size, seed=2000).mean_score])
    record("A* + tail check", [evaluate(AStarAgent(), episodes=args.episodes, grid_size=args.size, obs_mode="grid", seed=2000).mean_score])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"size": args.size, "episodes": args.episodes, "results": results}, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
