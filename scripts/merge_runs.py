"""Merge per-seed result files (one train_*.py process per seed) into one file.

Training seeds in parallel processes is much faster on a multi-core CPU than
one process running the seeds in sequence. Each process writes its own JSON;
this joins them and recomputes the across-seed mean and std.

    python scripts/merge_runs.py runs/ddqn_results.json runs/parts/ddqn_s*.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    paths = sorted({p for pattern in args.inputs for p in glob.glob(pattern)})
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if not parts:
        raise SystemExit("no input files")
    configs = [{k: v for k, v in part["config"].items() if k != "seeds"} for part in parts]
    if any(c != configs[0] for c in configs):
        raise SystemExit("inputs were trained with different configs; refusing to merge")

    runs = sorted((r for part in parts for r in part["runs"]), key=lambda r: r["seed"])
    means = [r["eval"]["score_mean"] for r in runs]
    merged = {
        "agent": parts[0].get("agent"),
        "config": {**configs[0], "seeds": [r["seed"] for r in runs]},
        "mean_score_across_seeds": float(np.mean(means)),
        "std_score_across_seeds": float(np.std(means)),
        "runs": runs,
        "merged_from": [Path(p).name for p in paths],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"{len(runs)} seeds: {merged['mean_score_across_seeds']:.2f} +/- {merged['std_score_across_seeds']:.2f} -> {args.out}")


if __name__ == "__main__":
    main()
