"""Move quality against a perfect Connect 4 solver (Pascal Pons, external/connect4).

  python solver_eval.py positions --games 3000
      Plays MCTS-100 vs MCTS-100 with 20% random moves, cuts one position per game
      at a random ply in [8, 30], scores every column with `c4solver -a`, keeps
      positions where the columns do not all score the same, and splits them
      into results/positions_val.jsonl and results/positions_test.jsonl.

  python solver_eval.py eval AGENT [AGENT ...] --split test
      For each agent: optimal-move rate (chosen column has the best solver score)
      and value-preserving rate (chosen column keeps the game-theoretic outcome:
      win stays win, draw stays draw). Appends to results/solver_eval.jsonl.

Solver scores are from the side to move: positive = win, 0 = draw, negative = loss.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SOLVER = ROOT / "external" / "connect4" / "c4solver"


def solve(moves):
    """moves: 0-indexed column string. Returns 7 scores (-1000 = full column)."""
    line = "".join(str(int(c) + 1) for c in moves) + "\n"
    out = subprocess.run([str(SOLVER), "-a"], input=line, capture_output=True, text=True,
                         cwd=SOLVER.parent, timeout=600).stdout.split()
    return [int(x) for x in out[1:8]]


def gen_game(seed):
    import pyspiel
    rng = random.Random(seed)
    game = pyspiel.load_game("connect_four")
    bot = pyspiel.MCTSBot(game, pyspiel.RandomRolloutEvaluator(1, seed), 2.0, 100, 1000, False, seed, False)
    cut = rng.randint(8, 30)
    state, moves = game.new_initial_state(), ""
    while not state.is_terminal() and len(moves) < cut:
        a = rng.choice(state.legal_actions()) if rng.random() < 0.2 else bot.step(state)
        state.apply_action(a)
        moves += str(a)
    if state.is_terminal():
        return None
    scores = solve(moves)
    legal = [s for s in scores if s != -1000]
    if len(set(legal)) < 2:
        return None
    return {"moves": moves, "scores": scores}


def agent_move(task):
    import pyspiel
    import torch

    from evaluate import make_agent
    torch.set_num_threads(1)
    spec, moves, seed = task
    random.seed(seed)
    act = make_agent(spec, seed)
    state = pyspiel.load_game("connect_four").new_initial_state()
    board = [0] * 42
    for i, c in enumerate(moves):
        c = int(c)
        mark = i % 2 + 1
        row = max(r for r in range(6) if board[c + 7 * r] == 0)
        board[c + 7 * row] = mark
        state.apply_action(c)
    return act(board, len(moves) % 2 + 1, state)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("positions")
    g.add_argument("--games", type=int, default=3000)
    e = sub.add_parser("eval")
    e.add_argument("agents", nargs="+")
    e.add_argument("--split", default="test")
    e.add_argument("--out", default=None,
                   help="JSON-lines file to append to (default results/solver_eval.jsonl)")
    args = p.parse_args()
    workers = min(60, os.cpu_count())

    if args.cmd == "positions":
        with Pool(workers) as pool:
            rows = [r for r in pool.map(gen_game, range(args.games), chunksize=1) if r]
        seen, splits = set(), {"val": [], "test": []}
        for r in rows:
            if r["moves"] in seen:
                continue
            seen.add(r["moves"])
            h = int(hashlib.md5(r["moves"].encode()).hexdigest(), 16)
            splits["val" if h % 2 == 0 else "test"].append(r)
        for k, v in splits.items():
            with open(ROOT / "results" / f"positions_{k}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in v)
            print(k, len(v))
        return

    pos = [json.loads(l) for l in open(ROOT / "results" / f"positions_{args.split}.jsonl")]
    for spec in args.agents:
        with Pool(workers) as pool:
            cols = pool.map(agent_move, [(spec, r["moves"], i) for i, r in enumerate(pos)], chunksize=4)
        best, keep = [], []
        for r, c in zip(pos, cols):
            s = np.array(r["scores"])
            top = s[s != -1000].max()
            best.append(s[c] == top)
            keep.append(np.sign(s[c]) == np.sign(top))
        rec = {"agent": spec, "split": args.split, "n": len(pos),
               "optimal": float(np.mean(best)), "value_preserving": float(np.mean(keep)),
               "per_position": [int(c) for c in cols]}
        out_path = Path(args.out) if args.out else ROOT / "results" / "solver_eval.jsonl"
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "per_position"}), flush=True)


if __name__ == "__main__":
    main()
