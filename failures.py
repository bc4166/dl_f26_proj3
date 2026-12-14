"""Failure analysis: play an agent against an opponent, keep the move lists, and
count two tactical errors of the agent that need no solver:
  missed win    the agent had a winning move and played something else
  missed block  the opponent threatened to win next move at a column the agent
                could play, and the agent neither won nor blocked there
Writes results/failures_<tag>.json with per-game records and totals.
"""

import argparse
import json
import os
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

from evaluate import make_agent

CFG = SimpleNamespace(rows=6, columns=7, inarow=4)


def winning_cols(board, mark):
    from kaggle_environments.envs.connectx.connectx import is_win
    return [c for c in range(7) if board[c] == 0 and is_win(board, c, mark, CFG, has_played=False)]


def play_logged(task):
    import random

    import pyspiel
    import torch
    torch.set_num_threads(1)
    spec_a, spec_b, seed, a_first = task
    random.seed(seed)
    a_mark = 1 if a_first else 2
    agents = {a_mark: make_agent(spec_a, seed), 3 - a_mark: make_agent(spec_b, seed + 1)}
    state = pyspiel.load_game("connect_four").new_initial_state()
    board, moves, errors = [0] * 42, [], []
    while not state.is_terminal():
        mark = state.current_player() + 1
        col = agents[mark](board, mark, state)
        if mark == a_mark:
            wins, threats = winning_cols(board, mark), winning_cols(board, 3 - mark)
            if wins and col not in wins:
                errors.append({"ply": len(moves), "type": "missed_win"})
            elif not wins and threats and col not in threats:
                errors.append({"ply": len(moves), "type": "missed_block"})
        row = max(r for r in range(6) if board[col + 7 * r] == 0)
        board[col + 7 * row] = mark
        state.apply_action(col)
        moves.append(col)
    ret = int(np.sign(state.returns()[a_mark - 1]))
    return {"seed": seed, "a_first": a_first, "result": ret, "moves": "".join(map(str, moves)), "errors": errors}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    tasks = [(args.a, args.b, 2 * i, i % 2 == 0) for i in range(args.games)]
    with Pool(min(60, os.cpu_count())) as pool:
        games = pool.map(play_logged, tasks, chunksize=1)
    lost = [g for g in games if g["result"] < 0]
    summary = {
        "a": args.a, "b": args.b, "games": len(games),
        "win": sum(g["result"] > 0 for g in games), "draw": sum(g["result"] == 0 for g in games), "loss": len(lost),
        "loss_as_first": sum(g["a_first"] for g in lost), "loss_as_second": sum(not g["a_first"] for g in lost),
        "mean_len_lost": float(np.mean([len(g["moves"]) for g in lost])) if lost else None,
        "lost_with_missed_block": sum(any(e["type"] == "missed_block" for e in g["errors"]) for g in lost),
        "lost_with_missed_win": sum(any(e["type"] == "missed_win" for e in g["errors"]) for g in lost),
        "missed_block_total": sum(e["type"] == "missed_block" for g in games for e in g["errors"]),
        "missed_win_total": sum(e["type"] == "missed_win" for g in games for e in g["errors"]),
    }
    print(json.dumps(summary))
    os.makedirs("results", exist_ok=True)
    with open(f"results/failures_{args.tag}.json", "w") as f:
        json.dump({"summary": summary, "games": games}, f)
