# Snake RL — environment

A fast, fully vectorized Snake environment with a Gymnasium API, built for the RL26 endterm project.

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 38 tests
python scripts/play.py             # play yourself (arrow keys)
python scripts/play.py --agent random
python scripts/benchmark.py        # throughput per observation mode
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

## MDP definition (for the report)

**State.** The full board: snake body cells with their order, the head, the heading and the food position. The agent sees one of three observations of it:

| `obs_mode` | Shape | Contents |
|---|---|---|
| `features` | (11,) int8 | danger straight/right/left, heading one-hot (4), food up/down/left/right |
| `grid` | (4, N+2, N+2) float32 | head, body (k/length, fades toward tail), food, wall border |
| `pixels` | ((N+2)·c, (N+2)·c, 3) uint8 | RGB image, `c = pixel_cell` |

The `features` view is only partially observable (it cannot see the body beyond one cell). That is the classic source of self-trapping and a good point for the limitations section. The grid has a wall border, so a fully convolutional network trained on 10×10 can run unchanged on 15×15.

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

## Baselines

```bash
python scripts/evaluate_baselines.py --episodes 300 --seeds 0 1 2
```

`snake_rl.agents` includes four hand-written baselines:

- `RandomAgent` — uniform actions (lower bound).
- `GreedyAgent` — feature-based: moves toward food, avoids immediate danger.
- `AStarAgent` — grid-based A* to the food, takes a step only if the tail stays
  reachable (flood-fill check); otherwise keeps the most space reachable.
- `HamiltonianAgent` — follows a fixed cycle through every cell (even board
  sizes). It never collides and usually fills the board, but is slow: the upper
  bound on score / lower bound on efficiency.

Preliminary (10×10, 100 episodes, seed 0): random 0.10, greedy 16.3, A* 32.7,
Hamiltonian 97.0 (100/100 wins).

## Tabular Q-learning

```bash
python scripts/train_q_learning.py --steps 10000 --n-envs 32 --seeds 0 1 2
python scripts/play.py --agent q_learning --q-table runs/q.npy
```

The Q-learning agent uses the 11-feature observation and a 2048 x 3 table. It
bootstraps from `info["final_obs"]` on truncation, but not on true termination.

## Double DQN

```bash
python scripts/train_ddqn.py --steps 50000 --n-envs 32 --seeds 0 1 2 \
    --save runs/ddqn.pt --out runs/ddqn_results.json
python scripts/play.py --agent ddqn --model runs/ddqn.pt
```

Double DQN uses the 4-channel grid observation and a small CNN (PyTorch, CPU
friendly). The replay buffer stores `info["final_obs"]` as the next state and
only blocks bootstrapping on true termination (truncation bootstraps). The
target is `r + gamma * Q_target(s', argmax_a Q_online(s', a))`.

## PPO

```bash
python scripts/train_ppo.py --steps 200000 --n-envs 32 --seeds 0 1 2 \
    --save runs/ppo.pt --out runs/ppo_results.json
python scripts/play.py --agent ppo --model runs/ppo.pt
```

PPO uses the grid observation with a shared-trunk CNN actor-critic, GAE, and a
clipped surrogate objective. Truncated episodes bootstrap the value from
`info["final_obs"]`; terminated ones do not. Rollouts are collected across all
vectorized envs and updated in shuffled minibatches for a few epochs.

## Layout

```
snake_rl/core.py      game rules, observations, rendering (vectorized)
snake_rl/env.py       SnakeEnv (gymnasium.Env) and VecSnakeEnv
snake_rl/agents/      baselines + Q-learning + DDQN + shared helpers
  common.py           seeding, EpisodeStats, evaluate(), evaluate_seeds()
  baselines.py        RandomAgent, GreedyAgent
  planners.py         AStarAgent (tail check), HamiltonianAgent (fixed cycle)
  q_learning.py       tabular Q-learning
  networks.py         QNetwork CNN + ActorCritic CNN
  replay_buffer.py    fixed-size replay buffer
  ddqn.py             Double DQN agent + training loop
  ppo.py              PPO agent, rollout buffer, GAE + update
tests/test_env.py     rules, observations, shaping, seeding, API checks
tests/test_agents.py  baseline agent checks
tests/test_q_learning.py  tabular Q-learning checks
tests/test_ddqn.py    replay buffer, DDQN act/smoke training
tests/test_ppo.py     PPO act/smoke training
scripts/play.py       keyboard play / watch an agent (Q-learning, DDQN, PPO)
scripts/benchmark.py  steps per second per observation mode
scripts/evaluate_baselines.py  baseline evaluation
scripts/train_q_learning.py  Q-learning training + evaluation
scripts/train_ddqn.py  DDQN training + evaluation
scripts/train_ppo.py  PPO training + evaluation
```
