"""Head-to-head Connect 4 matches between agents, run in parallel on CPU.

Agent specs:
  random            uniform random legal move (kaggle-environments)
  negamax           depth-4 negamax agent shipped with kaggle-environments
  mcts:N            OpenSpiel UCT MCTS, N simulations, one random rollout per leaf
  heur              one-ply greedy on the Sheoran et al. window score (c4.heuristic_move)
  dqn:PATH          greedy Q-network checkpoint from train_dqn.py

OpenSpiel's game state is the referee. Each match is played half with the first
agent moving first and half with it moving second.
"""

import argparse
import json
import os
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

CFG = SimpleNamespace(rows=6, columns=7, inarow=4)
_CACHE = {}


def make_agent(spec, seed):
    import pyspiel
    from kaggle_environments.envs.connectx.connectx import negamax_agent, random_agent

    if spec in ("random", "negamax"):
        fn = random_agent if spec == "random" else negamax_agent
        return lambda board, mark, state: fn(SimpleNamespace(board=list(board), mark=mark), CFG)
    if spec.startswith("mcts:"):
        game = pyspiel.load_game("connect_four")
        bot = pyspiel.MCTSBot(game, pyspiel.RandomRolloutEvaluator(1, seed), 2.0,
                              int(spec.split(":")[1]), 1000, False, seed, False)
        return lambda board, mark, state: bot.step(state)
    if spec == "heur":
        import torch

        from c4 import heuristic_move
        torch.manual_seed(seed)

        def act(board, mark, state):
            b = np.array(board).reshape(6, 7)[::-1]
            x = torch.from_numpy(np.stack([(b == mark), (b == 3 - mark)]).astype(np.float32))[None]
            height = torch.from_numpy((b != 0).sum(0))[None].long()
            return int(heuristic_move(x, height, height < 6)[0])
        return act
    if spec.startswith("dqn:"):
        import torch

        from train_dqn import QNet
        path = spec[4:]
        if path not in _CACHE:
            net = QNet()
            net.load_state_dict(torch.load(path, map_location="cpu"))
            net.eval()
            _CACHE[path] = net
        net = _CACHE[path]

        def act(board, mark, state):
            b = np.array(board).reshape(6, 7)[::-1]  # row 0 = bottom
            x = np.stack([(b == mark), (b == 3 - mark)]).astype(np.float32)
            with torch.no_grad():
                q = net(torch.from_numpy(x)[None])[0].numpy()
            q[np.array(board[:7]) != 0] = -1e9
            return int(q.argmax())
        return act
    raise ValueError(spec)


def play(task):
    """Returns +1 if agent A wins, -1 if it loses, 0 for a draw."""
    import random

    import pyspiel
    import torch
    torch.set_num_threads(1)
    spec_a, spec_b, seed, a_first = task
    random.seed(seed)
    agents = {1: make_agent(spec_a, seed), 2: make_agent(spec_b, seed + 1)} if a_first else \
             {2: make_agent(spec_a, seed), 1: make_agent(spec_b, seed + 1)}
    state = pyspiel.load_game("connect_four").new_initial_state()
    board = [0] * 42  # kaggle layout: row 0 is the top
    while not state.is_terminal():
        mark = state.current_player() + 1
        col = agents[mark](board, mark, state)
        row = max(r for r in range(6) if board[col + 7 * r] == 0)
        board[col + 7 * row] = mark
        state.apply_action(col)
    ret = state.returns()[0 if a_first else 1]
    return int(np.sign(ret)), a_first


def match(spec_a, spec_b, games, seed=0, workers=None):
    tasks = [(spec_a, spec_b, seed + 2 * i, i % 2 == 0) for i in range(games)]
    with Pool(workers or min(60, os.cpu_count())) as pool:
        res = pool.map(play, tasks, chunksize=1)
    out = {}
    for name, first in (("all", None), ("first", True), ("second", False)):
        r = np.array([x for x, f in res if first is None or f == first])
        out[name] = {"win": float((r > 0).mean()), "draw": float((r == 0).mean()),
                     "loss": float((r < 0).mean()), "n": int(len(r))}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="append a JSON line here")
    args = p.parse_args()
    r = match(args.a, args.b, args.games, args.seed)
    rec = {"a": args.a, "b": args.b, "games": args.games, "seed": args.seed, **r}
    print(json.dumps(rec))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
