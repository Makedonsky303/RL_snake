# Learning to Play Snake with Reinforcement Learning

RL26 Endterm Project, report
Team: Alan, ‹teammate name›
Repository: <https://github.com/Makedonsky303/RL_snake>

**Summary.** We built a vectorized Snake environment and compared tabular
Q-learning, Double DQN (DDQN) and PPO against four hand-written baselines on a
10×10 board, with 5 independent seeds for the main methods. Tuned tabular
Q-learning reaches **18.93 ± 0.61** food per game, level with a greedy
heuristic (17.80 ± 0.19): its 11 features describe only 256 distinct
situations, so it cannot see the traps that kill it. DDQN with an
**egocentric** view of the full board reaches **25.48 ± 1.14**,
the only learned agent that clearly beats the heuristic. The same DDQN with the
original network design (global average pooling, 17.51 ± 2.02 on 3 seeds) does
not. A hand-written A\* planner with a survivability check (32.88) remains far
ahead of every learned agent. **We choose DDQN (egocentric) as our main method
and keep Q-learning as the simple, fully explainable reference.**

## 1. Problem, and why RL fits it

A snake moves on a grid, eats food to grow, and dies if it hits a wall or its
own body. The game is easy to state but hard to play well:

- **Delayed consequences.** A move that looks safe can trap the snake many
  steps later. Assigning credit for that is exactly what RL's value functions
  do (the reward for food or death propagates back through γ).
- **Sequential decisions under randomness.** Food appears on a random empty
  cell, so no fixed plan works; the agent needs a *policy*.
- **The problem gets harder as the agent succeeds.** A longer snake leaves
  less free space, so the state distribution keeps shifting.
- **Strong reference points exist.** Greedy, A\* and a Hamiltonian cycle give
  meaningful lower and upper bounds, so we can say *how good* a learned policy
  is, not only that "reward went up".

## 2. Environment and MDP

The environment is ours (`snake_rl/`, Gymnasium API, 44 unit tests). All rules
live in one NumPy class that steps a batch of boards at once, so the single
environment and the vectorized training environment share exactly the same
rules.

| | Definition |
|---|---|
| **State** | The full board: ordered body cells, head, heading, food. |
| **Observation** | Q-learning: 11 binary `features` (danger straight/right/left, heading one-hot, food up/down/left/right). DDQN and PPO: 4-channel `grid` tensor 4×12×12 (head, body fading from head to tail, food, wall border). |
| **Actions** | Relative to the heading: 0 straight, 1 turn right, 2 turn left. Reversing into the neck is impossible by construction. |
| **Transitions** | Deterministic movement; the tail cell frees up unless the snake eats (so moving into your own tail is legal); eating grows the snake by one; food respawns uniformly on an empty cell (the only randomness). |
| **Rewards** | +1 food, −1 death, 0 otherwise. Optional potential-based shaping F = γΦ(s′) − Φ(s), Φ = −scale·dist(head, food)/max_dist, which provably keeps the optimal policy (Ng et al., 1999). Q-learning and DDQN use **no shaping**; PPO uses potential shaping during training only. |
| **Termination** | *Terminated*: wall hit, body hit, or board full (win). *Truncated*: 2·N² = 200 steps without food. Truncation is a time limit, not a real end, so all learners **bootstrap** from the last observation (`info["final_obs"]`) after truncation, and do not bootstrap after termination. |
| **Discount** | Tuned: γ = 0.8 (Q-learning), 0.99 (DDQN, PPO). |

The feature view is **partially observable**: it sees only one cell around the
head. Although 11 bits index a 2048-row table, only **256 combinations can
occur** (4 headings × 8 danger patterns × 8 food directions); the trained
Q-table has exactly 256 non-zero rows. Very different boards map to the same
row, which is the root cause of the Q-learning ceiling below.

## 3. Methods

**Baselines** (`snake_rl/agents/baselines.py`, `planners.py`).
- *Random*: uniform actions, the lower bound.
- *Greedy*: move toward the food, never into an immediately deadly cell. This
  is "the obvious rule" a learned agent should beat.
- *A\* + tail check*: shortest path to the food, taken only if a flood fill
  shows the tail stays reachable afterwards; otherwise move to the cell that
  keeps the most free space.
- *Hamiltonian cycle*: follow a fixed cycle through every cell. It never
  collides and fills the board, but is very slow; an upper bound on score and a
  lower bound on efficiency.

**Tabular Q-learning** (`q_learning.py`). Table 2048×3 indexed by the 11
features; ε-greedy with linear decay 1.0 → 0.01 over the first 60% of training;
32 boards in parallel. Update
Q(s,a) ← Q(s,a) + α[r + γ·(1 − terminated)·maxₐ′ Q(s′,a′) − Q(s,a)].
The 32 updates of one step are applied **one after another**. The first
version applied them with one vectorized NumPy assignment, which silently keeps
only one update when two boards hit the same (s, a) in the same step, common
with 256 states; we found and fixed this (unit-tested).

**Double DQN** (`ddqn.py`, `networks.py`, `replay_buffer.py`). Replay buffer
(100k transitions), target network synced every 1000 steps, Huber loss,
gradient clipping at 10, Adam (lr 10⁻³), batch 64, one gradient step every 4
vector steps (32 boards), ε 1.0 → 0.05 over the first half of training. The
Double-DQN target decouples action *selection* (online network) from
*evaluation* (target network), which reduces the over-estimation of plain DQN:

  y = r + γ·(1 − terminated)·Q_target(s′, argmaxₐ′ Q_online(s′, a′)).

The network is a 3-layer CNN (32 channels, 3×3). We compared three ways of
turning its feature maps into Q-values (Section 5.2):

| Head | What it does | Trade-off |
|---|---|---|
| `avgpool` (original) | global average pool → MLP | translation-invariant and works on any board size, but discards *where* things are: beyond the 7×7 receptive field it cannot tell where the food is relative to the head |
| `spatial` | 1×1 conv → flatten → MLP | keeps absolute positions, but must learn "food above the head" separately for every head position |
| **`egocentric`** (chosen) | rotate the board so the snake faces up, run the convs, crop a 23×23 window of the feature maps centred on the head, flatten → MLP | positions are *relative to the head and its heading*, so one pattern ("food ahead, wall on the right") means the same everywhere; the three relative actions line up with the picture |

The egocentric transform is a fixed, parameter-free preprocessing inside the
network: the heading is read from the neck (the brightest body neighbour of the
head). A unit test checks, on thousands of random states, that after the
transform the neck is always right below the head and that the cells ahead,
right and left of the head match the environment's own danger flags.

**PPO** (`ppo.py`, preliminary). Shared-trunk CNN actor-critic, GAE (λ = 0.95),
clipped surrogate (ε = 0.2), entropy bonus 0.02, lr 3·10⁻⁴, 64 boards ×
128-step rollouts, 4 epochs of minibatch updates per rollout; truncated steps
bootstrap V(final_obs). Trained with potential-based shaping (scale 0.3). PPO
was not part of our tuning (see Section 8).

All agents share one `act(obs, rng)` interface and one batched `evaluate()`.

## 4. Experimental setup

- **Board** 10×10, initial length 3, default rewards.
- **Seeds.** Three disjoint sets, so evaluation never reuses training or
  tuning randomness: tuning seeds 100–102 and 200–204; training seeds
  **0–4** (main results); learned agents are evaluated on fresh episodes
  with seeds 1000 + s (final) and 10000 + s (learning curves); the baselines,
  which have no training, are evaluated with seeds 0–4. Every run is fully determined by its
  seed (tests check identical rollouts for identical seeds); re-running the
  baseline evaluation reproduced the earlier numbers exactly.
- **Budgets.** Q-learning: 30k vector steps × 32 boards = 0.96 M transitions
  (~25 s per seed). DDQN: 50k × 32 = **1.6 M transitions** for both network
  heads (~45 min per seed on one CPU core). PPO: 0.2 M transitions.
- **Evaluation.** Greedy policy (ε = 0), 300 episodes per seed. We report the
  mean score over seeds ± the **standard deviation across seeds** (the
  per-seed means), as the assignment asks; per-episode scores are saved too.
- **Metrics.** Score (food eaten), episode length, cause of the episode's end
  (wall / body / starvation / win), greedy learning curves (100 episodes every
  10% of training).
- **Hardware.** 4-core CPU, no GPU (PyTorch CPU build). Seeds were trained in
  parallel processes, one core each.

## 5. Hyperparameter tuning

### 5.1 Tabular Q-learning: two-stage grid search

Stage 1: 64 configurations (α ∈ {0.02, 0.05, 0.1, 0.2} × γ ∈ {0.8, 0.9, 0.95,
0.99} × {10k, 30k} steps × ε-decay fraction {0.3, 0.6}), 3 tuning seeds each,
300 evaluation episodes. Stage 2: the top 5 configurations again on 5 *new*
seeds.

| Config (α, γ, steps, decay) | Stage 1 (3 seeds) | Stage 2 (5 new seeds) |
|---|---|---|
| **0.05, 0.8, 30k, 0.6 (chosen)** | 19.21 | **18.60 ± 0.49** |
| 0.1, 0.8, 10k, 0.6 | 19.32 | 18.14 ± 0.77 |
| 0.1, 0.99, 30k, 0.3 | 19.09 | 18.13 ± 1.54 |
| 0.02, 0.95, 30k, 0.6 | 19.17 | 17.49 ± 0.36 |
| 0.2, 0.99, 10k, 0.6 | **20.57** | 13.96 ± 3.06 |

![Q-learning grid](runs/figures/q_tuning.png)

Findings:
- **The stage-1 winner was luck.** The best configuration on 3 seeds (20.57)
  dropped to 13.96 on fresh seeds (a "winner's curse"): with 64 noisy
  candidates, the maximum is biased upward. A second stage on new seeds is
  needed before trusting a tuned number, and the final results use yet another
  set of seeds.
- **Almost all reasonable settings land at 17–19.** Tuning moves Q-learning
  around inside the same ceiling; it does not break it.
- **A short horizon helps.** Averaged over the grid, γ = 0.8 scores 18.2 and
  γ = 0.99 scores 16.0. Our explanation: with heavily aliased states,
  long-horizon bootstrapping mostly propagates noise between situations the
  table cannot tell apart.

### 5.2 DDQN: network head and learning rate

Deep runs cost ~25–45 min each on our CPU, so DDQN tuning was one tuning seed
(100) per configuration at 25k steps (0.8 M transitions), then the best one
was confirmed on 5 training seeds.

| Config (seed 100, 0.8 M transitions) | Final score | How episodes end |
|---|---|---|
| avgpool, lr 10⁻³ (original design) | 13.1 (still rising) | 95% body |
| spatial, lr 10⁻³ | 2.1 | 67% starvation (circles forever) |
| spatial, lr 3·10⁻⁴ | 0.8 | 95% starvation |
| spatial, lr 10⁻³, γ 0.95 | 5.1 | 59% starvation |
| **egocentric, lr 10⁻³** | **21.9** | 93% body |

Our first hypothesis was that average pooling hurts because it throws away
positions, so we tried the `spatial` head. It did much *worse*: without
weight sharing across positions it learns slowly, and in the meantime it
settles on the safe "circle forever" behaviour (it starves instead of dying).
The lesson is that the network needs **both** relative position information
*and* sharing across positions, which is what the egocentric view provides: it
beats the original design already at half the budget.

## 6. Results

### 6.1 Main comparison (10×10, 300 evaluation episodes per seed)

| Agent | Type | Observation | Training (transitions) | Seeds | **Mean score ± std across seeds** | Episode length | Deaths: body / wall / starved / win |
|---|---|---|---|---|---|---|---|
| Random | baseline | – | – | 5 | 0.15 ± 0.02 | 19 | 0 / 100 / 0 / 0 % |
| PPO (preliminary) | learned | grid | 0.2 M | 3 | 2.48 ± 0.10 | 52 | 78 / 20 / 2 / 0 % |
| Greedy | baseline | features | – | 5 | 17.80 ± 0.19 | 141 | 93 / 7 / 0 / 0 % |
| Tabular Q-learning (tuned) | learned | features | 0.96 M | 5 | 18.93 ± 0.61 | 152 | 87 / 13 / 0 / 0 % |
| DDQN, average-pool head (original) | learned | grid | 1.6 M | 3 | 17.51 ± 2.02 | 166 | 92 / 8 / 0 / 0 % |
| **DDQN, egocentric head (main)** | learned | grid | 1.6 M | 5 | **25.48 ± 1.14** | 213 | 89 / 11 / 0 / 0 % |
| A\* + tail check | baseline | grid | – | 5 | 32.88 ± 0.36 | 339 | 56 / 44 / 0 / 0 % |
| Hamiltonian cycle | baseline | grid | – | 5 | 97.00 ± 0.00 | 2430 | 0 / 0 / 0 / 100 % |

Per-seed means: Q-learning 19.06, 18.36, 20.06, 18.45, 18.74; DDQN
(egocentric) 26.71, 23.49, 25.43, 25.28, 26.46. Within one seed, single games
vary a lot (per-episode std ≈ 6 food), which is why we use 300 episodes per
seed. The full table with all metrics is regenerated in `runs/results_table.md`.

- **DDQN (egocentric) is the best learned agent**: +7.7 food over the greedy
  rule and +6.6 over Q-learning, with no overlap between seeds.
- **Q-learning ≈ greedy.** Tuned Q-learning beats the greedy rule by about one
  food (18.93 vs 17.80); the learned table essentially rediscovers "go to the
  food, don't step into danger".
- **A\* is still ahead** (32.88): planning with an explicit survivability check
  is much stronger than any policy we learned in 1.6 M transitions.
- **The Hamiltonian cycle** always wins but needs ~11× more steps per game than
  DDQN: maximum safety, minimum efficiency.
- **PPO** eats only a couple of food per game at this budget (see Section 8).

![Scores](runs/figures/scores.png)

### 6.2 Learning curves

![Learning curves](runs/figures/learning_curves.png)

Greedy evaluation score during training (mean ± std over 5 seeds). Q-learning
reaches the greedy level after about 0.5 M transitions and then stays flat.
DDQN starts lower (it needs a few hundred thousand transitions before the
CNN is useful), passes the greedy level at about 0.8 M transitions and is
still improving near the end of its budget, so a longer run would very likely
score higher. The last point of the curve (24.7) is lower than the final result
(25.48) only because the curve uses 100 episodes per point and the final
evaluation 300 per seed.

### 6.3 How the agents die

![Death causes](runs/figures/death_causes.png)

All learned agents and the greedy rule die mostly by **running into their own
body** (self-trapping). For greedy and Q-learning this is unavoidable: their
features see one cell ahead, so a loop closing around the head is invisible.
DDQN sees the whole board and survives longer (213 vs 152 steps per game), but
it has only partly learned to keep an escape route open. A\* checks
explicitly that the tail stays reachable, which removes most of these traps;
its deaths happen in its fallback mode, when no path to the food keeps the
tail reachable and the "most free space" move eventually runs out of room.

### 6.4 Ablation: network head at equal budget (1.6 M transitions)

![DDQN ablation](runs/figures/ddqn_ablation.png)

| DDQN network head | Seeds | Mean score ± std across seeds |
|---|---|---|
| avgpool (original) | 3 | 17.51 ± 2.02 |
| **egocentric** | 5 | **25.48 ± 1.14** |

At the same budget and with the same trunk, optimizer and seeds, the only
difference is how the feature maps reach the Q-values. The egocentric head
scores about **8 food more** (25.48 vs 17.51), passes the greedy level after
~0.8 M transitions while the original design never does within 1.6 M, and its
seeds vary less. Every one of the 5 egocentric seeds (23.49–26.71) is above
the best Q-learning seed (20.06).

### 6.5 Generalization to a 15×15 board (zero-shot)

Agents trained on 10×10, evaluated without retraining on 15×15 (300
episodes; `runs/generalization.json`). Only agents whose input does not depend
on the board size can be tested: the 11-feature Q-table and the average-pool
DDQN.

| Agent | Score on 15×15 |
|---|---|
| Average-pool DDQN (3 models, trained 10×10) | 1.95 ± 1.42 |
| Tabular Q-learning (seed-4 table, trained 10×10) | 24.11 |
| Greedy | 22.43 |
| A\* + tail check | 56.75 |

The CNN *can* run on a bigger board, but it does not *work* there: averaging
over 225 instead of 144 cells changes the statistics of the features it
learned, and it mostly dies early. The hand-made features mean exactly the same
on any board, so the Q-table transfers and even keeps its small edge over the
greedy rule. Representations that are invariant by construction generalize;
learned ones only on the distribution they were trained on.

## 7. Which should be our main method: Q-learning or DDQN?

**DDQN with the egocentric view.**

- It is the only learned agent that beats the greedy heuristic, which is the
  bar the proposal set ("does RL learn more than the obvious rule?").
- It answers the project's question: the Q-learning ceiling comes from the
  *state representation*, not the algorithm. With the full board in a
  representation that generalizes across positions, value-based RL goes past
  it.
- It is still a simple, explainable method (one Bellman target, replay,
  target network), and the comparison to Q-learning isolates one change:
  tabular features → CNN on the full board.

Q-learning stays in the project as the **reference method**: it trains in
seconds, every number in it can be explained by hand, and its plateau is the
motivation for DDQN. For the live demo it is also the safest agent to retrain
on the spot.

## 8. Limitations and possible improvements

- **Far from the planner.** A\* (32.9) still beats every learned agent by a
  wide margin. Longer training (DDQN was still slowly improving), n-step
  returns, prioritized replay or a dueling head are the obvious next steps.
- **Compute.** Each deep run takes 25–45 min per seed on our 4-core CPU, so
  DDQN tuning used a single tuning seed per configuration, and only the
  learning rate, γ and the network head were varied. Buffer size, target
  update period and ε schedule were left at standard values.
- **PPO is under-trained and not comparable.** It saw 0.2 M transitions
  versus 1.6 M for DDQN and was not tuned; its score says nothing about PPO
  versus DDQN in general.
- **Partial observability of features** caps Q-learning; a richer tabular
  state (e.g. adding "how much free space is behind each move") would raise the
  ceiling at the cost of a bigger table.
- **Board-size generalization.** The egocentric and spatial heads have a
  fixed-size dense layer, so they only run on the board size they were trained
  on; the original average-pool network runs on any size but plays worse.
  A fixed-size egocentric window (e.g. 11×11 around the head) would keep both.
- **Not done from the proposal.** The reward-shaping ablation (none vs
  distance vs potential) and the Dueling / Prioritized-Replay variants of DQN
  were planned but not run within the deadline.
- **Variance.** Random food placement makes single-episode scores very noisy
  (per-episode std ≈ 6–7 food); we used 300 episodes per seed and 5 seeds to
  keep the across-seed std small.

## 9. Reproducing the results

Setup and every command are in the README (section "Reproduce the report").
Raw results (JSON, including per-episode scores and learning curves), figures
and the demo models are committed in `runs/`. `python scripts/make_figures.py`
regenerates all figures and the results table from those files.

## 10. AI-use statement

We used an AI coding assistant (Claude, Anthropic) throughout the project: to
help write the environment, agents, training and evaluation scripts and tests,
to review code (it found the Q-learning batched-update bug and the unused
`learning_starts` setting in DDQN), to propose the egocentric network head, and
to draft this report and the README. The tuning and final experiments were
launched by the assistant on our own computer, under our supervision, with the
committed scripts; every number in this report comes from the JSON files in
`runs/`, which those scripts regenerate. No result was edited by hand. We reviewed the code and the text and can
explain every algorithm, design choice and result.

## 11. Contributions

‹Draft based on the git history; please check and adjust to the actual
division of work, then delete this line.›

- **‹teammate name›**: environment (`core.py`, `env.py`) and its tests, the
  four baselines, first implementations of Q-learning, DDQN and PPO, demo
  script, project proposal and first report draft.
- **Alan**: code review and bug fixes (Q-learning update, DDQN
  `learning_starts`, replay insert), hyperparameter tuning (two-stage
  Q-learning grid search, DDQN network-head and learning-rate study), the
  egocentric DDQN head, final 5-seed experiments, generalization test, figures,
  results table, this report and the README.
