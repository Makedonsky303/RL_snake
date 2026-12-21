"""Does more information help tabular Q-learning? A controlled experiment.

    python scripts/tabular_information.py --seeds 0 1 2 3 4 --out runs/tabular_information.json

Same algorithm, hyperparameters, seeds and number of moves in every condition;
only the state that indexes the table changes:

    features  11 binary features (the original agent)
    room      11 features + 3 bits: "moving there leaves less free space than
              my body needs", for straight / right / left
    shuffled  the same 3 bits, but taken from a random other board of the batch:
              same table size and same bit frequency, no information about this board

room - shuffled is the effect of the information at equal table size;
shuffled - features is the cost of a bigger table alone.

`greedy_room` is a hand-written reference without learning: the greedy rule
that also avoids moves with the bit set (when it can).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl import VecSnakeEnv, features_to_index  # noqa: E402
from snake_rl.agents import GreedyAgent  # noqa: E402
from snake_rl.agents.q_learning import linear_epsilon, q_update  # noqa: E402
from snake_rl.core import _TURN, CAUSE_NAMES, DIR_DELTA, SnakeCore  # noqa: E402

CONDITIONS = ("features", "room", "shuffled")
# The tuned settings of the 11-feature agent, so any bias is in ITS favour.
STEPS, N_ENVS, ALPHA, GAMMA, EPS_END, DECAY = 30_000, 32, 0.05, 0.8, 0.01, 0.6


def reachable_room(core: SnakeCore) -> tuple[np.ndarray, np.ndarray]:
    """Free cells reachable after each of the 3 moves, and whether the move is legal.

    The same rule as the A* planner's check: the old head is blocked, the tail
    cell is free. Flood fill on rows stored as bit masks, all boards at once.
    """
    n, s = core.n, core.size
    powers = (1 << np.arange(s)).astype(np.int64)
    free = core.body <= 1  # empty or the tail, which moves away
    free[np.arange(n), core.head[:, 0], core.head[:, 1]] = False
    free_rows = (free * powers).sum(axis=2)  # (n, s)

    target = core.head[:, None, :] + DIR_DELTA[(core.direction[:, None] + _TURN[None, :]) % 4]
    inside = ((target >= 0) & (target < s)).all(axis=2)
    t = np.clip(target, 0, s - 1)
    ar = np.arange(n)[:, None]
    legal = inside & free[ar, t[:, :, 0], t[:, :, 1]]

    blocked_out = np.repeat(free_rows[:, None, :], 3, axis=1)  # (n, 3, s)
    fill = np.zeros_like(blocked_out)
    fill[ar, np.arange(3)[None, :], t[:, :, 0]] = np.where(legal, powers[t[:, :, 1]], 0)
    while True:
        new = fill | (fill << 1) | (fill >> 1)
        new[:, :, 1:] |= fill[:, :, :-1]
        new[:, :, :-1] |= fill[:, :, 1:]
        new &= blocked_out
        if (new == fill).all():
            break
        fill = new
    room = ((fill[..., None] >> np.arange(s)) & 1).sum(axis=(2, 3))
    return room, legal


def tight_bits(core: SnakeCore) -> np.ndarray:
    """(n, 3) bits: the move does not kill now, but leaves less room than the body."""
    room, legal = reachable_room(core)
    return legal & (room < core.length[:, None])


def states_of(core: SnakeCore, condition: str, shuffle_rng: np.random.Generator) -> np.ndarray:
    states = features_to_index(core.features())
    if condition == "features":
        return states
    bits = tight_bits(core)
    if condition == "shuffled":
        bits = bits[shuffle_rng.permutation(core.n)]
    return states + 2048 * (bits @ np.array([1, 2, 4]))


def play(policy, seed: int, episodes: int = 300) -> dict:
    """Same protocol as snake_rl.agents.common.evaluate. policy(core) -> actions."""
    core = VecSnakeEnv(n_envs=32, obs_mode="features", seed=seed).core
    core.reset()
    scores, steps, causes = [], [], {}
    while len(scores) < episodes:
        _, terminated, truncated, cause = core.step(policy(core))
        done = np.flatnonzero(terminated | truncated)
        for i in done[: episodes - len(scores)]:
            scores.append(int(core.score[i]))
            steps.append(int(core.steps[i]))
            name = CAUSE_NAMES[int(cause[i])]
            causes[name] = causes.get(name, 0) + 1
        core.reset(done)
    return {"mean_score": float(np.mean(scores)), "mean_steps": float(np.mean(steps)), "causes": causes, "eval_scores": scores}


def train(condition: str, seed: int) -> np.ndarray:
    """The loop of train_q_learning with a different state index."""
    rng, shuffle_rng = np.random.default_rng(seed), np.random.default_rng(50_000 + seed)
    core = VecSnakeEnv(n_envs=N_ENVS, obs_mode="features", seed=seed).core
    core.reset()
    q = np.zeros((2048 if condition == "features" else 2048 * 8, 3))
    states = states_of(core, condition, shuffle_rng)
    for t in range(STEPS):
        eps = linear_epsilon(t, STEPS, 1.0, EPS_END, DECAY)
        explore = rng.random(N_ENVS) < eps
        actions = np.where(explore, rng.integers(0, 3, size=N_ENVS), q[states].argmax(axis=1))
        reward, terminated, truncated, _ = core.step(actions)
        next_states = states_of(core, condition, shuffle_rng)
        q_update(q, states, actions, reward, next_states, (~terminated).astype(float), ALPHA, GAMMA)
        done = np.flatnonzero(terminated | truncated)
        if done.size:
            core.reset(done)
            fresh = states_of(core, condition, shuffle_rng)
            states = next_states.copy()
            states[done] = fresh[done]
        else:
            states = next_states
    return q


def run(job: tuple[str, int]) -> dict:
    condition, seed = job
    start = time.time()
    if condition == "greedy_room":
        greedy = GreedyAgent()

        def policy(core):
            f = core.features()
            danger = f[:, :3].astype(bool)
            avoid = danger | tight_bits(core)
            some_left = ~avoid.all(axis=1)
            f[some_left, :3] = avoid[some_left]
            return greedy.act(f)

        rows = None
    else:
        q = train(condition, seed)
        shuffle_rng = np.random.default_rng(60_000 + seed)
        rows = int((np.abs(q).sum(axis=1) > 0).sum())

        def policy(core):
            return q[states_of(core, condition, shuffle_rng)].argmax(axis=1)

    result = play(policy, seed=1000 + seed)
    if condition == "room" and seed == 0:
        np.save(Path(__file__).resolve().parents[1] / "runs" / "q_room.npy", q)
    print(f"{condition:12s} seed {seed}: {result['mean_score']:.2f}  ({time.time() - start:.0f} s)", flush=True)
    return {"condition": condition, "seed": seed, "rows_used": rows, **result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    jobs = [(c, s) for s in args.seeds for c in (*CONDITIONS, "greedy_room")]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(run, jobs))
    summary = {}
    for c in (*CONDITIONS, "greedy_room"):
        means = [r["mean_score"] for r in runs if r["condition"] == c]
        summary[c] = {"mean": float(np.mean(means)), "std": float(np.std(means)), "per_seed": means}
        print(f"{c:12s} {np.mean(means):6.2f} +/- {np.std(means):.2f}  {np.round(means, 2).tolist()}")
    if args.out:
        config = {"steps": STEPS, "n_envs": N_ENVS, "alpha": ALPHA, "gamma": GAMMA, "epsilon_end": EPS_END,
                  "decay_fraction": DECAY, "eval_episodes": 300, "seeds": args.seeds}
        args.out.write_text(json.dumps({"config": config, "summary": summary, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
