"""Measure environment throughput (random actions) for each observation mode.

    python scripts/benchmark.py --n-envs 256 --steps 2000
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl import CAUSE_NAMES, VecSnakeEnv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--size", type=int, default=10)
    args = parser.parse_args()

    for mode in ("features", "grid", "pixels"):
        env = VecSnakeEnv(n_envs=args.n_envs, grid_size=args.size, obs_mode=mode, seed=0)
        env.reset()
        rng = np.random.default_rng(0)
        causes = np.zeros(len(CAUSE_NAMES), dtype=np.int64)
        start = time.perf_counter()
        for _ in range(args.steps):
            _, _, _, _, info = env.step(rng.integers(0, 3, size=args.n_envs))
            causes += np.bincount(info["cause"][info["done"]], minlength=len(CAUSE_NAMES))
        elapsed = time.perf_counter() - start
        sps = args.n_envs * args.steps / elapsed
        breakdown = ", ".join(f"{n}={c}" for n, c in zip(CAUSE_NAMES[1:], causes[1:]))
        print(f"{mode:>8}: {sps:>12,.0f} steps/s   episodes ended: {breakdown}")


if __name__ == "__main__":
    main()
