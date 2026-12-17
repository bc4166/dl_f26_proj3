# Project 3: Heuristic reward shaping for self-play DQN in Connect 4

**Research question.** Sheoran et al. (2022) play Connect 4 with game-tree search
(minimax with alpha-beta pruning, and MCTS) guided by a hand-made window
heuristic. Can the same heuristic speed up a deep RL agent that learns Connect 4
by self-play? Does it matter whether the heuristic enters as potential-based
shaping (Ng et al., 1999) or is simply added to the reward?

## Contents

| File | Purpose |
|---|---|
| `c4.py` | Batched Connect 4 on GPU tensors, the Sheoran et al. window heuristic, and a one-ply greedy agent on that heuristic |
| `train_dqn.py` | Self-play Double DQN with optional reward shaping (`--shaping off/potential/naive`, `--lam`) and optional fixed training opponent (`--opponent self/heuristic/mixed`) |
| `evaluate.py` | Parallel CPU matches between agents: `random`, `negamax` (kaggle-environments), `mcts:N` (OpenSpiel UCT), `heur`, `dqn:PATH`, `dqns:PATH:DEPTH` (Q-network plus evaluation-time negamax) |
| `eval_curves.py` | Evaluates every checkpoint of a run and writes `runs/<run>/curve.jsonl` |
| `failures.py` | Plays an agent against an opponent, logs every game, and counts missed immediate wins and missed blocks |
| `solver_eval.py` | Builds solved validation/test positions and scores agents by optimal-move and value-preserving rate against a perfect solver |
| `blunders.py` | For each lost game, finds the agent's first value-losing move with the solver |
| `plots.py` | Report figures in `figures/` |
| `figures/board_vignettes.py` | Failure-board vignettes with per-column raw $Q(s, a)$ bars (`figures/failure_boards.pdf`) |
| `play_agent.ipynb` | Interactive Jupyter notebook to play against any trained checkpoint (greedy or depth-2/3 negamax) and watch live per-column Q-values |
| `results/` | Saved match results (JSON lines) |
| `runs/<run>/` | `config.json`, training log `log.jsonl`, `curve.jsonl`, and the final checkpoint `ckpt_0100000.pt` (3.2 MB); intermediate checkpoints are not in Git |

## Setup

```bash
# Python 3.11; we used PyTorch 2.6 with CUDA 12.4
pip install -r requirements.txt

# Perfect solver by Pascal Pons (not in this repository); built without its opening book
git clone https://github.com/PascalPons/connect4.git external/connect4   # tested at commit d6ba50d
make -C external/connect4 c4solver
```

## Reproducing

All commands run from `proj3/`.

```bash
# Task 1: MCTS vs the paper's opponents, by simulation budget
for n in 10 30 100 300 1000 3000; do for o in random negamax; do
  python evaluate.py mcts:$n $o --games 200 --out results/repro_mcts.jsonl; done; done

# Baseline and shaping variants (100k vectorised steps x 256 games = 25.6M plies each)
python train_dqn.py --out runs/dqn_off --steps 100000 --log_every 2000 --ckpt_every 5000
python train_dqn.py --out runs/dqn_pot0.5 --shaping potential --lam 0.5 --steps 100000 --log_every 2000 --ckpt_every 5000
python train_dqn.py --out runs/dqn_naive0.5 --shaping naive --lam 0.5 --steps 100000 --log_every 2000 --ckpt_every 5000
# lambda sweep: same with --lam 0.1 / 1.0 / 2.0 (runs/dqn_pot<lam>, runs/dqn_naive<lam>)
# training opponent: --opponent heuristic / mixed (runs/dqn_opp_heuristic, runs/dqn_opp_mixed)

python eval_curves.py runs/dqn_* --every 2 --opponents negamax,mcts:300
python eval_curves.py runs/dqn_off runs/dqn_pot0.5 runs/dqn_naive0.5 --every 1 --opponents negamax,mcts:300
python evaluate.py dqn:runs/dqn_off/ckpt_0100000.pt mcts:1000 --games 200 --out results/final_vs_mcts1000.jsonl

# Solver-based evaluation: 6000 MCTS-100 games with 20% random moves -> 1048 val / 1058 test positions
python solver_eval.py positions --games 6000
python solver_eval.py eval random negamax heur mcts:300 mcts:1000 mcts:3000 dqn:runs/dqn_off/ckpt_0100000.pt  # etc.

# Failure analysis against MCTS-1000
python failures.py dqn:runs/dqn_off/ckpt_0100000.pt mcts:1000 --games 200 --tag off_vs_mcts1000
python blunders.py off_vs_mcts1000

# Shallow search at evaluation time: depth-1/2/3 negamax over the trained Q-network
bash run_shallow_search.sh            # 2 agents x 3 depths x 4 opponents x 200 games
python solver_eval.py eval dqns:runs/dqn_off/ckpt_0100000.pt:1 \
    dqns:runs/dqn_off/ckpt_0100000.pt:2 dqns:runs/dqn_off/ckpt_0100000.pt:3 \
    --split test --out results/shallow_search_solver.jsonl

python plots.py
python figures/board_vignettes.py
```

The final checkpoints are in the repository, so evaluation, the solver analysis,
and the failure analysis can run without training, e.g.
`python evaluate.py dqn:runs/dqn_off/ckpt_0100000.pt mcts:1000 --games 200`.

## Interactive Play

Run the notebook from the repository root to play against any final checkpoint
in `runs/` (with optional depth-2/3 evaluation-time negamax via `QSearch`) and
inspect the network's raw $Q(s, a)$ per legal column in real time:

```bash
jupyter notebook play_agent.ipynb
```

A static ply-5 snapshot is included at the bottom of the notebook for viewing on
GitHub.

## Protocol

- Every match is 200 games, half with each agent moving first; we report the
  win rate of the first-named agent. A 95% interval on a 200-game win rate is
  at most about ±7 points.
- DQN agents play greedily at evaluation time. MCTS uses UCT with c = 2 and one
  random rollout per leaf. Negamax is the depth-4 agent shipped with
  kaggle-environments.
- Solver positions are cut at a random ply in [8, 30] from MCTS-100 self-play
  games with 20% random moves; positions where every column scores the same
  are dropped. The split into validation and test is by a hash of the move
  string. Results in the report use the test split.
- All runs use seed 0.

## Shallow search on top of the trained DQN

The `dqns:PATH:DEPTH` agent spec adds a depth-`DEPTH` negamax **at evaluation
time only** to a checkpoint trained by `train_dqn.py`. No retraining happens:
the same checkpoint file is loaded and only the move selection changes.

- `DEPTH` counts how many Q-network evaluations the search may use along the
  path from the root to a leaf.
  - `DEPTH=1` is the position value `max_a Q(s,a)` for the side to move, i.e.
    exactly the greedy `dqn:PATH` agent. Depth 1 is verified to pick the same
    column as `dqn:PATH` on every solver test position.
  - `DEPTH=2` searches one opponent reply before reading the Q-network.
  - `DEPTH=3` searches two opponent plies before reading the Q-network.
- Leaves are scored in negamax form. The Q-network always sees a position from
  the side to move, so the sign flips at every ply; a leaf reached after an odd
  number of plies contributes `-Q`. Terminal positions are handled exactly
  (`+1` win, `-1` loss, `0` draw) instead of being read off the Q-network.
- Leaf values are squashed with `tanh` into `(-1, 1)`. The network is trained
  on targets in `[-1, 1]` but is not bounded there (we observe values up to
  about 1.11), so without the squash a non-winning move can score above a real
  win and the search gives up a won game. Clipping to `[-1, 1]` is not enough
  either: it maps "very bad" onto exactly `-1` and makes a leaf
  indistinguishable from a certain loss.
- A leaf where the side to move has an immediate winning move is scored
  exactly `+1`. An immediate win for the *opponent* is not scored as `-1`:
  the opponent is not to move there, so the side to move may still block the
  threat, and scoring it as a certain loss makes many sibling moves tie.
- Since the leaf scale is squashed, several moves can tie at the top. A move
  that wins immediately is therefore taken directly, before the tie-break, so
  a tie can never drop a won game.
- Illegal (full) columns are masked out; the board encoding is the same one the
  greedy agent uses (two planes, `plane 0` = side to move, `plane 1` = opponent,
  row 0 = bottom).
- All siblings of a node are evaluated in one batched forward pass, so the
  search is exact. Alpha-beta pruning cannot change the result of a max-only
  negamax tree, so it is not needed.
- The search budget is small compared with MCTS: at depth 3 the tree has at
  most `1 + 7 + 7 * 7` nodes and 49 leaf evaluations per move, against
  1000 simulations per move for `mcts:1000`.

```bash
python evaluate.py dqns:runs/dqn_off/ckpt_0100000.pt:3 mcts:1000 --games 200
```

The search was checked against an independent recursive reference
implementation on 400 random positions per depth: the position values agree to
within 5e-7 and the chosen columns agree whenever the values differ. On 1226
non-terminal positions with an immediate win available, depth 2 and depth 3
never miss the win, while depth 1 (the greedy policy) misses 5.0% of them.

Results are in `results/shallow_search.jsonl` (200-game matches),
`results/shallow_search_500.jsonl` (500-game matches for the two strongest
opponents) and `results/shallow_search_solver.jsonl` (optimal-move and
value-preserving rate on the 1058 solver test positions).

## Hardware

One NVIDIA RTX 4090 per training run (about 5 to 9 minutes each); matches run
on 60 CPU processes.

## Acknowledgments

Code was written with the help of coding LLMs (Anthropic Claude). We use
kaggle-environments (Apache 2.0) for the random and negamax agents,
OpenSpiel for MCTS, and Pascal Pons's Connect 4 solver for evaluation.