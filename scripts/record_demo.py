"""Record a side-by-side demo GIF of several agents (backup for the live demo).

    python scripts/record_demo.py --seed 3 --out runs/demo/demo.gif

Each panel is one agent playing one game on its own board (same seed). A
finished game keeps its last frame with the cause of death.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl import SnakeEnv  # noqa: E402
from snake_rl.agents import AStarAgent, GreedyAgent, QLearningAgent  # noqa: E402
from snake_rl.agents.ddqn import DDQNAgent  # noqa: E402


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--cell", type=int, default=22)
    parser.add_argument("--q-table", type=Path, default=Path("runs/q.npy"))
    parser.add_argument("--model", type=Path, default=Path("runs/ddqn.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/demo/demo.gif"))
    args = parser.parse_args()

    players = [
        ("Greedy", GreedyAgent(), "features"),
        ("Q-learning", QLearningAgent.load(args.q_table), "features"),
        ("DDQN (egocentric)", DDQNAgent.from_checkpoint(str(args.model)), "grid"),
        ("A* + tail check", AStarAgent(), "grid"),
    ]
    rng = np.random.default_rng(args.seed)
    envs, obs, done, score, cause = [], [], [], [], []
    for _, _, mode in players:
        env = SnakeEnv(grid_size=args.size, obs_mode=mode, render_mode="rgb_array", render_cell=args.cell)
        o, _ = env.reset(seed=args.seed)
        envs.append(env)
        obs.append(o)
        done.append(False)
        score.append(0)
        cause.append("")

    title_font, label_font = font(16), font(14)
    board = (args.size + 2) * args.cell
    pad, header = 12, 46
    width = len(players) * board + (len(players) + 1) * pad
    height = board + header + pad
    frames = []
    for _ in range(args.max_steps):
        canvas = Image.new("RGB", (width, height), (250, 250, 250))
        draw = ImageDraw.Draw(canvas)
        for i, (name, agent, _) in enumerate(players):
            x = pad + i * (board + pad)
            canvas.paste(Image.fromarray(envs[i].render()), (x, header))
            draw.text((x, 6), name, fill=(25, 25, 25), font=title_font)
            status = f"score {score[i]}" + (f"  ({cause[i]})" if done[i] else "")
            draw.text((x, 26), status, fill=(102, 102, 102), font=label_font)
        frames.append(canvas)
        if all(done):
            break
        for i, (_, agent, _) in enumerate(players):
            if done[i]:
                continue
            action = int(agent.act(obs[i], rng))
            obs[i], _, term, trunc, info = envs[i].step(action)
            score[i] = info["score"]
            if term or trunc:
                done[i] = True
                cause[i] = info["death_cause"]
    frames += [frames[-1]] * args.fps * 2  # hold the final frame for 2 s

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"{len(frames)} frames -> {args.out}; final scores: " + ", ".join(f"{p[0]} {s}" for p, s in zip(players, score)))


if __name__ == "__main__":
    main()
