"""Train PPO on grid observations and evaluate it.

    python scripts/train_ppo.py --steps 200000 --n-envs 32 --seeds 0 1 2
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents.common import evaluate  # noqa: E402
from snake_rl.agents.ppo import PPOConfig, train_ppo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--shaping", choices=["none", "distance", "potential"], default="potential")
    parser.add_argument("--shaping-scale", type=float, default=0.1)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--eval-episodes", type=int, default=200)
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
        cfg = PPOConfig(
            total_steps=args.steps,
            n_envs=args.n_envs,
            grid_size=args.size,
            rollout_steps=args.rollout_steps,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            lr=args.lr,
            clip_range=args.clip_range,
            epochs=args.epochs,
            minibatch_size=args.minibatch_size,
            shaping=args.shaping,
            shaping_scale=args.shaping_scale,
            entropy_coef=args.entropy_coef,
            value_coef=args.value_coef,
            seed=seed,
        )
        agent, history = train_ppo(cfg)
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
            "eval": stats.as_dict(),
            "eval_scores": stats.scores,
        }
        results.append(result)
        print(
            f"seed {seed}: train episodes {len(history)}, "
            f"eval mean score {stats.mean_score:.2f} +/- {stats.std_score:.2f}"
        )

    means = [r["eval"]["score_mean"] for r in results]
    summary = {
        "agent": "ppo",
        "config": {
            "steps": args.steps,
            "n_envs": args.n_envs,
            "size": args.size,
            "rollout_steps": args.rollout_steps,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "lr": args.lr,
            "clip_range": args.clip_range,
            "epochs": args.epochs,
            "minibatch_size": args.minibatch_size,
            "shaping": args.shaping,
            "shaping_scale": args.shaping_scale,
            "eval_episodes": args.eval_episodes,
            "seeds": args.seeds,
        },
        "mean_score_across_seeds": sum(means) / len(means),
        "std_score_across_seeds": (sum((m - sum(means) / len(means)) ** 2 for m in means) / len(means)) ** 0.5,
        "runs": results,
    }
    print(f"mean across seeds: {summary['mean_score_across_seeds']:.2f}")
    if args.save is not None and last_agent is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        last_agent.save(args.save)
        print(f"saved model {args.save}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
