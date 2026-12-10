"""Train tabular Q-learning and evaluate it.

    python scripts/train_q_learning.py --steps 10000 --n-envs 32 --seeds 0 1 2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents.common import evaluate  # noqa: E402
from snake_rl.agents.q_learning import QLearningConfig, train_q_learning  # noqa: E402


def binned_curve(history: np.ndarray, bins: int = 50) -> list[tuple[float, float]]:
    """Mean training-episode score (with exploration) in equal transition bins."""
    if len(history) == 0:
        return []
    edges = np.linspace(0, history[:, 0].max() + 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (history[:, 0] >= lo) & (history[:, 0] < hi)
        if mask.any():
            out.append((float(hi), float(history[mask, 1].mean())))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--decay-fraction", type=float, default=0.5)
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=0, help="vector steps between greedy evals (0 = off)")
    parser.add_argument("--curve-episodes", type=int, default=100, help="episodes per learning-curve point")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = []
    last_agent = None
    for seed in args.seeds:
        cfg = QLearningConfig(
            episodes_steps=args.steps,
            n_envs=args.n_envs,
            grid_size=args.size,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon_start=args.eps_start,
            epsilon_end=args.eps_end,
            epsilon_decay_fraction=args.decay_fraction,
            seed=seed,
            eval_every=args.eval_every,
            eval_episodes=args.curve_episodes,
        )
        agent, history = train_q_learning(cfg)
        last_agent = agent
        stats = evaluate(
            agent,
            episodes=args.eval_episodes,
            grid_size=args.size,
            obs_mode="features",
            n_envs=args.n_envs,
            seed=1000 + seed,
        )
        result = {
            "seed": seed,
            "train_episodes": int(len(history)),
            "eval": stats.as_dict(),
            "eval_scores": stats.scores,
            "eval_curve": agent.eval_curve,
            "train_curve": binned_curve(history),
        }
        results.append(result)
        print(
            f"seed {seed}: train episodes {len(history)}, "
            f"eval mean score {stats.mean_score:.2f} +/- {stats.std_score:.2f}"
        )

    means = [r["eval"]["score_mean"] for r in results]
    summary = {
        "agent": "q_learning",
        "config": {
            "steps": args.steps,
            "n_envs": args.n_envs,
            "size": args.size,
            "alpha": args.alpha,
            "gamma": args.gamma,
            "epsilon_start": args.eps_start,
            "epsilon_end": args.eps_end,
            "decay_fraction": args.decay_fraction,
            "eval_episodes": args.eval_episodes,
            "seeds": args.seeds,
        },
        "mean_score_across_seeds": float(np.mean(means)),
        "std_score_across_seeds": float(np.std(means)),
        "runs": results,
    }
    print(
        f"mean across seeds: {summary['mean_score_across_seeds']:.2f} "
        f"+/- {summary['std_score_across_seeds']:.2f}"
    )

    if args.save is not None and last_agent is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        last_agent.save(args.save)
        print(f"saved q-table {args.save}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
