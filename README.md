# Snake RL

RL26 endterm project: a fast, vectorized Snake environment (Gymnasium API) and
a comparison of **tabular Q-learning**, **Double DQN** and **PPO** against four
hand-written baselines. The full write-up is in **[REPORT.md](REPORT.md)**.

<p align="center">
  <a href="runs/demo/demo_video.mp4"><img src="runs/demo/demo_readme.gif" width="360" alt="Demo: greedy, Q-learning, Double DQN and A* playing Snake"></a>
  <br><sub>Greedy, Q-learning, Double DQN (main method) and A* playing on a 10×10 board. Click for the MP4.</sub>
</p>

## Results at a glance (10×10 board)

Mean food eaten per game, ± std across seeds, 300 evaluation episodes per seed.
Full table, figures and discussion in [REPORT.md](REPORT.md).

| Agent | Seeds | Mean score ± std across seeds |
|---|---|---|
| Random | 5 | 0.15 ± 0.02 |
| PPO (preliminary, 0.2 M transitions) | 3 | 2.48 ± 0.10 |
| Greedy heuristic | 5 | 17.80 ± 0.19 |
| Tabular Q-learning (tuned) | 5 | 18.93 ± 0.61 |
| **Double DQN, egocentric CNN (main method)** | 5 | **25.48 ± 1.14** |
| A* + tail check (planner) | 5 | 32.88 ± 0.36 |
| Hamiltonian cycle | 5 | 97.00 ± 0.00 |

![Scores](runs/figures/scores.png)

**Recorded demo (backup):** [`runs/demo/demo_video.mp4`](runs/demo/demo_video.mp4)
(1 min 19 s: greedy, Q-learning, DDQN ×2, A*, each with its live score),
recorded with OBS from `python scripts/demo_window.py`; the GIF at the top is the
same recording. A side-by-side GIF is
in `runs/demo/demo.gif` (`python scripts/record_demo.py`).

## Setup

Python 3.10–3.12. A virtual environment is recommended.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch is only needed for DDQN / PPO; a CPU build is enough
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

```bash
python -m pytest -q tests          # 44 tests, ~2 min
```

## Live demo

Trained models are committed in `runs/`, so the demo needs no training.

```bash
python scripts/play.py                                        # play yourself (arrow keys)
python scripts/play.py --agent ddqn --model runs/ddqn.pt      # main method: egocentric DDQN
python scripts/play.py --agent q_learning --q-table runs/q.npy
python scripts/play.py --agent greedy                         # also: random, astar, hamiltonian
python scripts/play.py --agent q_learning --train-steps 30000 # retrain Q-learning live (~25 s)
```

`--fps` sets the speed, `--episodes` the number of games.

## Reproduce the report

Every result file in `runs/` comes from these commands (seeds and all settings
are fixed, so they reproduce the same numbers). Times are for a 4-core CPU.

```bash
# Baselines, 5 seeds (~6 min)
python scripts/evaluate_baselines.py --episodes 300 --seeds 0 1 2 3 4 --out runs/baselines.json

# Q-learning tuning: stage 1 grid on seeds 100-102, stage 2 top-5 on seeds 200-204 (~15 min)
python scripts/tune_q_learning.py --out runs/q_tuning.json
python scripts/tune_q_learning.py --stage2-from runs/q_tuning.json --out runs/q_tuning_stage2.json

# Q-learning final, tuned config, 5 seeds (~2 min)
python scripts/train_q_learning.py --steps 30000 --n-envs 32 --alpha 0.05 --gamma 0.8 \
    --decay-fraction 0.6 --eps-end 0.01 --eval-episodes 300 --eval-every 1500 \
    --seeds 0 1 2 3 4 --save runs/q.npy --out runs/q_results.json

# DDQN tuning runs (seed 100, 25k steps each; one per network head / lr)
python scripts/train_ddqn.py --steps 25000 --seeds 100 --eval-every 2500 --threads 1 \
    --network egocentric --lr 1e-3 --out runs/ddqn_tuning/E_egocentric_lr1e-3.json
#   ... same with --network avgpool / spatial, --lr 3e-4, --gamma 0.95 (see runs/ddqn_tuning/)

# DDQN final: one process per seed (~45 min each, run them in parallel), then merge
python scripts/train_ddqn.py --steps 50000 --n-envs 32 --network egocentric --lr 1e-3 \
    --eval-every 5000 --threads 1 --seeds 0 --out runs/parts/ddqn_ego_s0.json --save runs/parts/ddqn_ego_s0.pt
#   ... seeds 1-4 likewise
python scripts/merge_runs.py runs/ddqn_results.json "runs/parts/ddqn_ego_s*.json"

# DDQN ablation: original average-pool head, seeds 0-2, same budget
python scripts/train_ddqn.py --steps 50000 --n-envs 32 --network avgpool --lr 1e-3 \
    --eval-every 5000 --threads 1 --seeds 0 --out runs/parts/ddqn_avgpool_s0.json --save runs/parts/ddqn_avgpool_s0.pt
#   ... seeds 1-2 likewise
python scripts/merge_runs.py runs/ddqn_avgpool.json "runs/parts/ddqn_avgpool_s*.json"

# Zero-shot generalization to 15x15 (uses the avgpool models and runs/q.npy)
python scripts/eval_generalization.py --size 15 --out runs/generalization.json

# PPO, 3 seeds in parallel (~20 min), then merge
python scripts/train_ppo.py --steps 200000 --n-envs 64 --rollout-steps 128 --lr 3e-4 \
    --entropy-coef 0.02 --shaping potential --shaping-scale 0.3 --eval-episodes 300 \
    --threads 1 --seeds 0 --out runs/parts/ppo_s0.json --save runs/parts/ppo_s0.pt
#   ... seeds 1-2 likewise
python scripts/merge_runs.py runs/ppo_results.json "runs/parts/ppo_s*.json"

# All figures + results table (runs/figures/*.png, runs/results_table.md)
python scripts/make_figures.py
```

## Usage

```python
from snake_rl import SnakeEnv, VecSnakeEnv, RewardConfig, features_to_index

# Single board, standard Gymnasium API (evaluation, live demo)
env = SnakeEnv(grid_size=10, obs_mode="grid", render_mode="human")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(0)

# Many boards at once (training)
venv = VecSnakeEnv(n_envs=64, grid_size=10, obs_mode="grid", seed=0,
                   reward=RewardConfig(shaping="potential", gamma=0.99))
obs, info = venv.reset()                       # obs: (64, 4, 12, 12)
obs, r, term, trunc, info = venv.step(actions) # actions: (64,) ints in {0,1,2}
# finished envs auto-reset; their last observation is info["final_obs"]

# Tabular agents: features -> state id in [0, 2048)
s = features_to_index(SnakeEnv(obs_mode="features").reset(seed=0)[0])
```

`gymnasium.make("Snake-v0", ...)` also works after `import snake_rl`.

## MDP definition

**State.** The full board: snake body cells with their order, the head, the heading and the food position. The agent sees one of three observations of it:

| `obs_mode` | Shape | Contents |
|---|---|---|
| `features` | (11,) int8 | danger straight/right/left, heading one-hot (4), food up/down/left/right |
| `grid` | (4, N+2, N+2) float32 | head, body (k/length, fades toward tail), food, wall border |
| `pixels` | ((N+2)·c, (N+2)·c, 3) uint8 | RGB image, `c = pixel_cell` |

The `features` view is only partially observable (it cannot see the body beyond one cell). That is the classic source of self-trapping and a good point for the limitations section. The grid has a wall border, so a network without a fixed-size dense layer (the `avgpool` DDQN head) trained on 10×10 can run unchanged on 15×15.

**Actions.** Relative: 0 straight, 1 turn right, 2 turn left. Reversing into the neck is impossible by construction.

**Transitions.** Deterministic movement. The tail cell frees up when the snake moves without eating, so moving into your own tail is legal. Eating grows the snake by one and spawns food on a uniformly random empty cell (the only stochasticity).

**Rewards** (`RewardConfig`, defaults): food +1, death −1, step 0, win bonus 0. Optional shaping:
- `distance`: ±`shaping_scale` for moving toward/away from the food (may change the optimal policy).
- `potential`: F = γ·Φ(s′) − Φ(s), Φ = −scale · dist/max_dist, Φ(terminal) = 0. This preserves the optimal policy (Ng et al., 1999). Keep `RewardConfig.gamma` equal to the agent's γ.

**Termination.**
- *Terminated:* wall hit, body hit, or board filled (win).
- *Truncated:* `max_steps_without_food` steps without eating (default 2·N²). This is a time limit, so bootstrap from `final_obs`.

`info["death_cause"]` (single env) or `info["cause"]` (vector env, codes in `CAUSE_NAMES`) records why each episode ended, for the death-cause breakdown.

## Implementation notes

All rules live in `snake_rl/core.py` (`SnakeCore`), which steps a batch of boards with NumPy. Each body cell stores how many steps until it disappears (head = length, tail = 1). So one move is "decrement all positive cells, write the length at the new head", and eating just skips the decrement. `SnakeEnv` is a batch of size 1, so the single and vector envs share exactly the same rules.

Reproducibility: `SnakeEnv.reset(seed=...)` and `VecSnakeEnv(seed=...)` fully determine food placement; tests check identical rollouts for identical seeds.

## Agents

| Agent | Observation | File | Notes |
|---|---|---|---|
| Random | features | `agents/baselines.py` | lower bound |
| Greedy | features | `agents/baselines.py` | toward food, avoids immediate death |
| A* + tail check | grid | `agents/planners.py` | path to food only if the tail stays reachable (flood fill) |
| Hamiltonian | grid | `agents/planners.py` | fixed cycle through all cells; never dies, very slow |
| Tabular Q-learning | features | `agents/q_learning.py` | 2048×3 table (256 reachable states), sequential per-board updates |
| **Double DQN** | grid | `agents/ddqn.py`, `networks.py` | CNN, replay, target net, Double-DQN target; `--network egocentric` (default) / `spatial` / `avgpool` |
| PPO | grid | `agents/ppo.py` | actor-critic CNN, GAE, clipped objective (preliminary) |

All learners bootstrap from `info["final_obs"]` after truncation (time limit)
and never after termination (death or win).

## Layout

```
snake_rl/core.py      game rules, observations, rendering (vectorized)
snake_rl/env.py       SnakeEnv (gymnasium.Env) and VecSnakeEnv
snake_rl/agents/
  common.py           seeding, EpisodeStats, evaluate(), evaluate_seeds()
  baselines.py        RandomAgent, GreedyAgent
  planners.py         AStarAgent (tail check), HamiltonianAgent (fixed cycle)
  q_learning.py       tabular Q-learning
  networks.py         QNetwork (egocentric / spatial / avgpool heads), ActorCritic
  replay_buffer.py    fixed-size replay buffer
  ddqn.py             Double DQN agent + training loop
  ppo.py              PPO agent, rollout buffer, GAE + update
scripts/
  play.py                  keyboard play / watch any agent (live demo)
  evaluate_baselines.py    baseline evaluation
  tune_q_learning.py       two-stage Q-learning grid search
  train_q_learning.py      Q-learning training + evaluation
  train_ddqn.py            DDQN training + evaluation
  train_ppo.py             PPO training + evaluation
  merge_runs.py            join per-seed result files
  eval_generalization.py   10x10-trained agents on a bigger board
  record_demo.py           side-by-side GIF of the agents (backup demo)
  demo_window.py           one window, agents one after another with captions (for recording)
  make_figures.py          all figures + results table from runs/*.json
  benchmark.py             steps per second per observation mode
tests/                     environment, agents, Q-learning, DDQN, PPO, planners (44 tests)
runs/                      saved results (JSON), figures, demo models
  q.npy, ddqn.pt           models used in the demo (Q-learning seed 4, DDQN seed 0)
  parts/                   per-seed DDQN results and models
  ddqn_tuning/             DDQN tuning runs
  figures/                 report figures; results_table.md is next to them in runs/
  demo/demo_video.mp4      recorded demo video (backup)
  demo/demo.gif            side-by-side GIF of the agents
REPORT.md                  the report
project_proposal.ipynb     the project proposal
```
