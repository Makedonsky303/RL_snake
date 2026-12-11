"""Evaluate the hand-written baselines on fresh episodes.

    python scripts/evaluate_baselines.py
    python scripts/evaluate_baselines.py --episodes 500 --seeds 0 1 2 3 4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents import (  # noqa: E402
    AStarAgent,
    GreedyAgent,
    HamiltonianAgent,
    RandomAgent,
    evaluate_seeds,
)

# name -> (factory, observation mode)
BASELINES = (
    ("random", lambda seed: RandomAgent(), "features"),
    ("greedy", lambda seed: GreedyAgent(), "features"),
    ("astar", lambda seed: AStarAgent(), "grid"),
    ("hamiltonian", lambda seed: HamiltonianAgent(), "grid"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = {}
    for name, factory, obs_mode in BASELINES:
        stats = evaluate_seeds(
            factory,
            seeds=tuple(args.seeds),
            episodes=args.episodes,
            grid_size=args.size,
            obs_mode=obs_mode,
            n_envs=args.n_envs,
        )
        scores = [s.mean_score for s in stats]
        results[name] = {
            "per_seed": [s.as_dict() for s in stats],
            "mean_score": sum(scores) / len(scores),
            "std_score": float(np.std(scores)),
        }
        print(f"{name}: mean score {results[name]['mean_score']:.2f} "
              f"+/- {results[name]['std_score']:.2f} over {len(stats)} seeds")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
