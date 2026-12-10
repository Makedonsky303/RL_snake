# Learning to Play Snake with Reinforcement Learning

RL26 Endterm Project — report
Team: Member A, Member B

## 1. Problem, and why RL fits it

Snake is an agent moving on a grid, eating food and growing, that dies on a wall
or its own body. It fits RL because:

- **Delayed consequences.** A move that looks safe now can trap the snake many
  steps later; credit must be assigned over long horizons.
- **Sequential decisions under randomness.** Food appears at random empty
  cells, so the agent needs a policy, not a fixed plan.
- **The problem hardens as you succeed.** A longer snake leaves fewer free
  cells, so behaviour must keep adapting.
- **Reference points exist.** A greedy rule, an A* planner and a Hamiltonian
  cycle give concrete lower and upper bounds to compare learned policies with.

## 2. Environment and MDP

The environment is ours (`snake_rl/`), fully vectorized with NumPy, with a
Gymnasium API (`SnakeEnv`, `VecSnakeEnv`).

| | Definition |
|---|---|
| **State** | Full board: body cells with their order, head, heading, food. |
| **Observation** | 11 binary `features`, a 4-channel `grid` tensor, or RGB `pixels`. Learned agents use `features` (Q-learning) or `grid` (DDQN, PPO). |
| **Actions** | Relative: 0 straight, 1 turn right, 2 turn left. Reversing into the neck is impossible. |
| **Transitions** | Deterministic movement; the tail frees up unless the snake eats; eating grows the snake by one and respawns food uniformly on an empty cell (the only randomness). |
| **Rewards** | +1 food, −1 death, 0 otherwise. Optional potential-based shaping F = γΦ(s′) − Φ(s), Φ = −scale·dist(head, food)/max_dist. |
| **Termination** | Wall/body hit or board filled (terminated); `2·N²` steps without food (truncated: a time limit, so learners bootstrap). |
| **Discount** | 0.95 (Q-learning), 0.99 (DDQN/PPO). |

The `features` view is partially observable (it cannot see the body beyond one
cell), which is the main source of self-trapping. The `grid` view shows the
whole board with a wall border.

## 3. Methods

**Baselines.** Random (lower bound), Greedy (move toward food, avoid immediate
death), A* with a tail-reachability check (plan to food; take the step only if a
flood fill shows enough free space remains for the body), Hamiltonian cycle
(follow a fixed cycle through every cell: never collides, rarely efficient).

**Tabular Q-learning.** State = 11-bit feature vector (2048 states), table
2048×3, ε-greedy annealing 1.0→0.01, α = 0.1, γ = 0.95. Bootstraps from
`final_obs` on truncation only.

**Double DQN.** CNN over the 4-channel grid, replay buffer, target network,
Double-DQN target `r + γ(1−terminated)·Q_target(s′, argmax_a Q_online(s′, a))`,
SmoothL1 loss, gradient clipping.

**PPO.** Shared-trunk CNN actor-critic (a 3×3 max-pool keeps coarse spatial
information), GAE(λ = 0.95), clipped surrogate objective, entropy bonus,
4 epochs of shuffled minibatches per rollout. Truncated steps bootstrap
`V(final_obs)`; terminated steps do not.

All agents share one `act(obs, rng, epsilon=0)` interface and are evaluated with
the same batched `evaluate()` on fresh seeds.

## 4. Experiments

- Board 10×10, init length 3, default reward (no shaping for the reported
  learned runs).
- Training: 32 parallel boards; Q-learning 10k steps, DDQN 50k steps, PPO 200k
  steps (1 seed, see caveat).
- Evaluation: greedy policy (ε = 0), fresh seeds, 300 episodes for the
  hand-written baselines (5 seeds) and 200 episodes for learned agents.
- Metrics: mean food eaten (score), standard deviation across seeds, episode
  steps, and death-cause breakdown.

## 5. Results (10×10, mean score ± std across seeds)

| Agent | Seeds | Mean score | Std (across seeds) |
|---|---|---|---|
| Random | 5 | 0.15 | 0.02 |
| Greedy | 5 | 17.80 | 0.19 |
| **A\* + tail check** | 5 | **32.88** | 0.36 |
| **Hamiltonian** | 5 | **97.00** | 0.00 |
| Tabular Q-learning | 3 | 18.38 | 0.03 |
| Double DQN (50k) | 3 | 17.48 | 0.92 |
| PPO (200k, 1 seed) | 1 | 2.65 | — |

Saved results: `runs/baselines.json`, `runs/q_results.json`,
`runs/ddqn_results.json`, `runs/ppo_results.json`.

Observations:

- Q-learning matches the greedy heuristic (18.4 vs 17.8) but does not beat it,
  exactly the plateau predicted by the proposal: 11 features cannot see a loop
  closing around the head, so most deaths are body collisions.
- DDQN, given the full board, is at the same level after 50k steps (17.5) and
  does not yet convert the extra information into a higher score.
- The A* planner roughly doubles the greedy score (32.9), showing that planning
  plus a survivability check is far stronger than one-step greed.
- The Hamiltonian cycle fills the board (97, all wins) but is very slow
  (~2400 steps per game vs ~150), the expected upper bound on safety / lower
  bound on efficiency.
- PPO is preliminary: with the first architecture (global average pooling) it
  collapsed to a "circle forever" policy; fixing the trunk to keep spatial
  information made it eat again (2.65 on 200 episodes), but it remains
  sample-inefficient on CPU and needs a longer run to be competitive.

## 6. Limitations and improvements

- **Partial observability** limits Q-learning; the grid agents could use the
  information better with longer training, dueling/prioritized heads, n-step
  returns, or a small frame stack.
- **Sample efficiency** of PPO/DQN on CPU is the main bottleneck; next step is
  ≥1M PPO steps, a learning-rate schedule, and reward shaping as an ablation
  (potential-based vs non-invariant `distance`).
- **Random food** makes score high-variance; more episodes and seeds reduce it.
- **No generalization study** yet across board sizes (the fully convolutional
  grid encoder allows it).

## 7. Reproducibility (commands)

```bash
pip install -r requirements.txt
python scripts/evaluate_baselines.py --episodes 300 --seeds 0 1 2 3 4 --out runs/baselines.json
python scripts/train_q_learning.py --steps 10000 --n-envs 32 --seeds 0 1 2 --out runs/q_results.json --save runs/q.npy
python scripts/train_ddqn.py --steps 50000 --n-envs 32 --seeds 0 1 2 --save runs/ddqn.pt --out runs/ddqn_results.json
python scripts/train_ppo.py --steps 200000 --n-envs 64 --rollout-steps 128 --lr 3e-4 --entropy-coef 0.02 --shaping potential --shaping-scale 0.3 --seeds 0 --save runs/ppo.pt --out runs/ppo_results.json
python -m pytest -q tests          # 38 tests
```

Live demo: `python scripts/play.py --agent <name> ...` for human, random,
greedy, astar, hamiltonian, q_learning, ddqn, ppo.

## 8. AI-use statement

We used an AI coding assistant to help implement the environment wrappers, the
agents and the training scripts, and to draft this report. We reviewed the
code, ran the experiments ourselves, and can explain every algorithm and design
choice. No results were fabricated; all numbers come from the saved JSON files
in `runs/`.

## 9. Contributions

- Member A: environment and tests, baselines, Q-learning, experiment runs.
- Member B: DDQN and PPO, evaluation protocol, report and figures.

(Adjust to the actual division of work.)
