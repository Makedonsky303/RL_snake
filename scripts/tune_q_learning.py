"""Grid search for tabular Q-learning hyperparameters.

Tuning uses its own seeds (default 100 101 102) so the seeds reported in the
final experiment (0-4) are never used to pick hyperparameters.

Stage 1 is the full grid on 3 seeds. With so few seeds the ranking is noisy,
so stage 2 re-runs the top configurations on 5 *new* seeds and picks the
winner by stage-2 mean.

    python scripts/tune_q_learning.py --out runs/q_tuning.json
    python scripts/tune_q_learning.py --stage2-from runs/q_tuning.json --out runs/q_tuning_stage2.json
"""

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.agents.common import evaluate  # noqa: E402
from snake_rl.agents.q_learning import QLearningConfig, train_q_learning  # noqa: E402


def run_one(job: dict) -> dict:
    cfg = QLearningConfig(
        episodes_steps=job["steps"],
        n_envs=job["n_envs"],
        alpha=job["alpha"],
        gamma=job["gamma"],
        epsilon_decay_fraction=job["decay_fraction"],
        seed=job["seed"],
    )
    agent, _ = train_q_learning(cfg)
    stats = evaluate(agent, episodes=job["eval_episodes"], obs_mode="features", seed=5000 + job["seed"])
    return {**job, "score": stats.mean_score}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.8, 0.9, 0.95, 0.99])
    parser.add_argument("--steps", type=int, nargs="+", default=[10_000, 30_000])
    parser.add_argument("--decay-fractions", type=float, nargs="+", default=[0.3, 0.6])
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/q_tuning.json"))
    parser.add_argument("--stage2-from", type=Path, default=None, help="stage-1 JSON: re-test its top configs")
    parser.add_argument("--stage2-top", type=int, default=5)
    parser.add_argument("--stage2-seeds", type=int, nargs="+", default=[200, 201, 202, 203, 204])
    args = parser.parse_args()
    if args.stage2_from is not None:
        stage2(args)
        return

    jobs = [
        {
            "alpha": a,
            "gamma": g,
            "steps": s,
            "decay_fraction": d,
            "seed": seed,
            "n_envs": args.n_envs,
            "eval_episodes": args.eval_episodes,
        }
        for a, g, s, d, seed in itertools.product(
            args.alphas, args.gammas, args.steps, args.decay_fractions, args.seeds
        )
    ]
    print(f"{len(jobs)} runs on {args.workers} workers")
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, jobs))

    # Aggregate over seeds per configuration.
    keys = ("alpha", "gamma", "steps", "decay_fraction")
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row["score"])
    table = []
    for cfg, scores in groups.items():
        mean = sum(scores) / len(scores)
        std = (sum((x - mean) ** 2 for x in scores) / len(scores)) ** 0.5
        table.append({**dict(zip(keys, cfg)), "score_mean": mean, "score_std": std, "scores": scores})
    table.sort(key=lambda r: r["score_mean"], reverse=True)

    print(f"done in {time.time() - start:.0f}s; top 10:")
    for r in table[:10]:
        print(
            f"  alpha={r['alpha']:<5} gamma={r['gamma']:<5} steps={r['steps']:<6} "
            f"decay={r['decay_fraction']:<4} -> {r['score_mean']:.2f} +/- {r['score_std']:.2f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"tuning_seeds": args.seeds, "eval_episodes": args.eval_episodes, "results": table}, indent=2),
        encoding="utf-8",
    )
    print(f"saved {args.out}")


def stage2(args) -> None:
    keys = ("alpha", "gamma", "steps", "decay_fraction")
    top = json.loads(args.stage2_from.read_text(encoding="utf-8"))["results"][: args.stage2_top]
    jobs = [
        {**{k: t[k] for k in keys}, "seed": seed, "n_envs": args.n_envs, "eval_episodes": args.eval_episodes}
        for t in top
        for seed in args.stage2_seeds
    ]
    print(f"stage 2: {len(top)} configs x {len(args.stage2_seeds)} new seeds")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    table = []
    for t in top:
        scores = [r["score"] for r in rows if all(r[k] == t[k] for k in keys)]
        mean = sum(scores) / len(scores)
        std = (sum((x - mean) ** 2 for x in scores) / len(scores)) ** 0.5
        table.append({**{k: t[k] for k in keys}, "stage1_mean": t["score_mean"], "score_mean": mean,
                      "score_std": std, "scores": scores})
    table.sort(key=lambda r: r["score_mean"], reverse=True)
    for r in table:
        print(
            f"  alpha={r['alpha']:<5} gamma={r['gamma']:<5} steps={r['steps']:<6} decay={r['decay_fraction']:<4} "
            f"stage1 {r['stage1_mean']:.2f} -> stage2 {r['score_mean']:.2f} +/- {r['score_std']:.2f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"stage2_seeds": args.stage2_seeds, "eval_episodes": args.eval_episodes, "results": table}, indent=2),
        encoding="utf-8",
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
