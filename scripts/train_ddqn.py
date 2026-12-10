"""Train Double DQN on grid observations and evaluate it.

    python scripts/train_ddqn.py --steps 100000 --n-envs 32 --seeds 0 1 2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents.common import evaluate  # noqa: E402
from snake_rl.agents.ddqn import DDQNConfig, train_ddqn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_q_learning import binned_curve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=2_000)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--target-update-freq", type=int, default=1_000)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--decay-fraction", type=float, default=0.5)
    parser.add_argument("--network", choices=["egocentric", "spatial", "avgpool"], default="egocentric")
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=0, help="vector steps between greedy evals (0 = off)")
    parser.add_argument("--curve-episodes", type=int, default=100, help="episodes per learning-curve point")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.threads > 0:
        import torch

        torch.set_num_threads(args.threads)

    results = []
    last_agent = None
    for seed in args.seeds:
        cfg = DDQNConfig(
            total_steps=args.steps,
            n_envs=args.n_envs,
            grid_size=args.size,
            gamma=args.gamma,
            lr=args.lr,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            train_freq=args.train_freq,
            target_update_freq=args.target_update_freq,
            epsilon_start=args.eps_start,
            epsilon_end=args.eps_end,
            epsilon_decay_fraction=args.decay_fraction,
            seed=seed,
            network=args.network,
            eval_every=args.eval_every,
            eval_episodes=args.curve_episodes,
        )
        start = time.time()
        agent, history = train_ddqn(cfg)
        train_seconds = time.time() - start
        last_agent = agent
        stats = evaluate(
            agent,
            episodes=args.eval_episodes,
            grid_size=args.size,
            obs_mode="grid",
            n_envs=args.n_envs,
            seed=1000 + seed,
        )
        result = {
            "seed": seed,
            "train_episodes": int(len(history)),
            "train_seconds": train_seconds,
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
        "agent": "ddqn",
        "config": {
            "steps": args.steps,
            "n_envs": args.n_envs,
            "size": args.size,
            "gamma": args.gamma,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "train_freq": args.train_freq,
            "target_update_freq": args.target_update_freq,
            "epsilon_start": args.eps_start,
            "epsilon_end": args.eps_end,
            "decay_fraction": args.decay_fraction,
            "eval_episodes": args.eval_episodes,
            "seeds": args.seeds,
            "network": args.network,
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
        print(f"saved model {args.save} (seed {args.seeds[-1]})")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
