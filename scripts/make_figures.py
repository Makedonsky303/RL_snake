"""Build the report figures and results table from the saved JSON results.

    python scripts/make_figures.py            # reads runs/*.json, writes runs/figures/

Inputs (any missing file is skipped):
    runs/baselines.json     scripts/evaluate_baselines.py
    runs/q_results.json     scripts/train_q_learning.py  (final, 5 seeds)
    runs/ddqn_results.json  scripts/train_ddqn.py        (final, 5 seeds)
    runs/ddqn_avgpool.json  scripts/train_ddqn.py --network avgpool (ablation)
    runs/ppo_results.json   scripts/train_ppo.py
    runs/q_tuning.json      scripts/tune_q_learning.py
    runs/q_tuning_stage2.json  scripts/tune_q_learning.py --stage2-from ...
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, DARK_GRAY, TEXT, MUTED = "#b5b5b5", "#7a7a7a", "#191919", "#666666"
CAUSES = (("wall", BLUE), ("body", ORANGE), ("starvation", AQUA), ("win", YELLOW))

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def learned_row(name: str, data: dict) -> dict:
    runs = data["runs"]
    means = [r["eval"]["score_mean"] for r in runs]
    causes: dict[str, int] = {}
    for r in runs:
        for k, v in r["eval"]["causes"].items():
            causes[k] = causes.get(k, 0) + v
    return {
        "name": name,
        "seeds": len(runs),
        "mean": float(np.mean(means)),
        "std": float(np.std(means)),
        "steps": float(np.mean([r["eval"]["steps_mean"] for r in runs])),
        "max": float(max(max(r.get("eval_scores", [0])) for r in runs)),
        "causes": causes,
        "learned": True,
    }


def baseline_rows(data: dict) -> list[dict]:
    names = {"random": "Random", "greedy": "Greedy", "astar": "A* + tail check", "hamiltonian": "Hamiltonian"}
    rows = []
    for key, label in names.items():
        if key not in data:
            continue
        per_seed = data[key]["per_seed"]
        means = [s["score_mean"] for s in per_seed]
        causes: dict[str, int] = {}
        for s in per_seed:
            for k, v in s["causes"].items():
                causes[k] = causes.get(k, 0) + v
        rows.append(
            {
                "name": label,
                "seeds": len(per_seed),
                "mean": float(np.mean(means)),
                "std": float(np.std(means)),
                "steps": float(np.mean([s["steps_mean"] for s in per_seed])),
                "max": None,
                "causes": causes,
                "learned": False,
            }
        )
    return rows


def fig_scores(rows: list[dict], out: Path) -> None:
    rows = sorted(rows, key=lambda r: r["mean"])
    colors = {"Tabular Q-learning": BLUE, "Double DQN": ORANGE, "PPO": AQUA}
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        color = colors.get(r["name"], GRAY)
        ax.barh(i, r["mean"], height=0.6, color=color, edgecolor="white", linewidth=2)
        if r["std"] > 0:
            ax.errorbar(r["mean"], i, xerr=r["std"], color=TEXT, capsize=3, lw=1)
        ax.text(r["mean"] + r["std"] + 1.2, i, f"{r['mean']:.2f} ± {r['std']:.2f}", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, [f"{r['name']} (n={r['seeds']})" for r in rows])
    ax.set_xlabel("Mean score (food eaten) per episode, 10×10 board")
    ax.set_xlim(0, max(r["mean"] for r in rows) * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_title("Mean score by agent (error bar = std across seeds)", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_causes(rows: list[dict], out: Path) -> None:
    rows = sorted(rows, key=lambda r: r["mean"])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        total = sum(r["causes"].values()) or 1
        left = 0.0
        for cause, color in CAUSES:
            frac = r["causes"].get(cause, 0) / total
            if frac > 0:
                ax.barh(i, frac * 100, left=left, height=0.6, color=color, edgecolor="white", linewidth=2)
                if frac >= 0.08:
                    ink = TEXT if cause == "win" else "white"
                    ax.text(left + frac * 50, i, f"{frac * 100:.0f}%", ha="center", va="center", color=ink, fontsize=8)
            left += frac * 100
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of evaluation episodes (%)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in CAUSES]
    ax.legend(handles, [c for c, _ in CAUSES], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    ax.set_title("How episodes end", loc="left", color=TEXT, pad=26)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _curve_band(runs: list[dict], key: str = "eval_curve"):
    curves = [np.asarray(r[key], dtype=float) for r in runs if r.get(key)]
    if not curves:
        return None
    n = min(len(c) for c in curves)
    curves = np.stack([c[:n] for c in curves])
    x = curves[0, :, 0]
    y = curves[:, :, 1]
    return x, y.mean(axis=0), y.std(axis=0), len(curves)


def fig_learning_curves(panels: list[tuple[str, dict, str]], refs: dict, out: Path) -> None:
    panels = [p for p in panels if p[1] is not None and _curve_band(p[1]["runs"])]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.6), sharey=True, squeeze=False)
    for ax, (title, data, color) in zip(axes[0], panels):
        x, mean, std, n = _curve_band(data["runs"])
        ax.plot(x / 1e6, mean, color=color, lw=2, marker="o", ms=3)
        ax.fill_between(x / 1e6, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        for label, value in refs.items():
            ax.axhline(value, color=DARK_GRAY, lw=1, ls="--")
            ax.text(0.01, value + 0.6, f"{label} {value:.1f}", ha="left", va="bottom", color=MUTED, fontsize=8,
                    transform=ax.get_yaxis_transform())
        ax.set_title(f"{title} (mean ± std, {n} seeds)", loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("Environment transitions (millions)")
    axes[0][0].set_ylabel("Greedy evaluation score")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_ddqn_ablation(spatial: dict, avgpool: dict, refs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, data, color, dy in (
        ("egocentric head", spatial, ORANGE, 1.2),
        ("global average pool (original)", avgpool, DARK_GRAY, -9.5),
    ):
        band = _curve_band(data["runs"])
        if band is None:
            continue
        x, mean, std, n = band
        ax.plot(x / 1e6, mean, color=color, lw=2, marker="o", ms=3)
        ax.fill_between(x / 1e6, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        ax.text(x[-1] / 1e6, mean[-1] + dy, f"{label}, {n} seeds", ha="right", va="bottom", color=TEXT, fontsize=9)
    for label, value in refs.items():
        ax.axhline(value, color=GRAY, lw=1, ls="--")
        ax.text(0.01, value + 0.5, f"{label} {value:.1f}", color=MUTED, fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_xlabel("Environment transitions (millions)")
    ax.set_ylabel("Greedy evaluation score")
    ax.set_title("DDQN: network head ablation (mean ± std across seeds)", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_q_tuning(tuning: dict, out: Path, chosen: dict | None = None) -> None:
    """Heatmap over (alpha, gamma) for the step budget / decay of the chosen config."""
    table = tuning["results"]
    best = chosen or table[0]
    sub = [r for r in table if r["steps"] == best["steps"] and r["decay_fraction"] == best["decay_fraction"]]
    alphas = sorted({r["alpha"] for r in sub})
    gammas = sorted({r["gamma"] for r in sub})
    grid = np.full((len(gammas), len(alphas)), np.nan)
    for r in sub:
        grid[gammas.index(r["gamma"]), alphas.index(r["alpha"])] = r["score_mean"]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    im = ax.imshow(grid, cmap="Blues", origin="lower", aspect="auto")
    for i in range(len(gammas)):
        for j in range(len(alphas)):
            v = grid[i, j]
            dark = v > np.nanmin(grid) + 0.6 * (np.nanmax(grid) - np.nanmin(grid))
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if dark else TEXT, fontsize=9)
    if best["alpha"] in alphas and best["gamma"] in gammas:
        j, i = alphas.index(best["alpha"]), gammas.index(best["gamma"])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=ORANGE, lw=2.5))
    ax.set_xticks(range(len(alphas)), [str(a) for a in alphas])
    ax.set_yticks(range(len(gammas)), [str(g) for g in gammas])
    ax.set_xlabel("learning rate α")
    ax.set_ylabel("discount γ")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean score (3 tuning seeds)")
    ax.set_title(
        f"Q-learning stage-1 grid ({best['steps'] // 1000}k steps, ε-decay {best['decay_fraction']}); box = chosen",
        loc="left",
        color=TEXT,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def results_table(rows: list[dict]) -> str:
    lines = [
        "| Agent | Seeds | Mean score | Std across seeds | Mean episode length | Body deaths | Wall deaths | Starved | Wins |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r["mean"]):
        total = sum(r["causes"].values()) or 1
        pct = {c: 100 * r["causes"].get(c, 0) / total for c, _ in CAUSES}
        lines.append(
            f"| {r['name']} | {r['seeds']} | {r['mean']:.2f} | {r['std']:.2f} | {r['steps']:.0f} | "
            f"{pct['body']:.0f}% | {pct['wall']:.0f}% | {pct['starvation']:.0f}% | {pct['win']:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    runs = args.runs
    figs = runs / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    baselines = load(runs / "baselines.json")
    q = load(runs / "q_results.json")
    ddqn = load(runs / "ddqn_results.json")
    ddqn_avg = load(runs / "ddqn_avgpool.json")
    ppo = load(runs / "ppo_results.json")
    tuning = load(runs / "q_tuning.json")

    rows = baseline_rows(baselines) if baselines else []
    for name, data in (("Tabular Q-learning", q), ("Double DQN", ddqn), ("PPO", ppo)):
        if data:
            rows.append(learned_row(name, data))

    refs = {}
    for r in rows:
        if r["name"] in ("Greedy", "A* + tail check"):
            refs[r["name"]] = r["mean"]

    if rows:
        fig_scores(rows, figs / "scores.png")
        fig_causes(rows, figs / "death_causes.png")
        (runs / "results_table.md").write_text(results_table(rows), encoding="utf-8")
        print(results_table(rows))
    fig_learning_curves([("Tabular Q-learning", q, BLUE), ("Double DQN (egocentric)", ddqn, ORANGE)], refs, figs / "learning_curves.png")
    if ddqn and ddqn_avg:
        fig_ddqn_ablation(ddqn, ddqn_avg, refs, figs / "ddqn_ablation.png")
    stage2 = load(runs / "q_tuning_stage2.json")
    if tuning:
        fig_q_tuning(tuning, figs / "q_tuning.png", stage2["results"][0] if stage2 else None)
    print(f"figures in {figs}")


if __name__ == "__main__":
    main()
