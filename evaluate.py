"""Head-to-head Connect 4 matches between agents, run in parallel on CPU.

Agent specs:
  random            uniform random legal move (kaggle-environments)
  negamax           depth-4 negamax agent shipped with kaggle-environments
  mcts:N            OpenSpiel UCT MCTS, N simulations, one random rollout per leaf
  heur              one-ply greedy on the Sheoran et al. window score (c4.heuristic_move)
  dqn:PATH          greedy Q-network checkpoint from train_dqn.py
  dqns:PATH:DEPTH   Q-network checkpoint plus a depth-DEPTH negamax at evaluation
                    time. Leaves are scored by the same Q-network, in negamax form
                    (the sign flips every ply, so a leaf whose side to move is the
                    opponent contributes -Q). DEPTH=1 is exactly the greedy
                    dqn:PATH agent; DEPTH=2 and 3 add one and two plies of search.
                    No retraining is involved.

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
    if spec.startswith("dqn:") or spec.startswith("dqns:"):
        import torch

        from train_dqn import QNet
        if spec.startswith("dqns:"):
            path, depth = spec[5:].rsplit(":", 1)
            depth = int(depth)
            if depth < 1:
                raise ValueError(f"depth must be >= 1, got {depth}")
        else:
            path, depth = spec[4:], 1
        if path not in _CACHE:
            net = QNet()
            net.load_state_dict(torch.load(path, map_location="cpu"))
            net.eval()
            _CACHE[path] = net
        net = _CACHE[path]

        if depth == 1:
            # Identical to the plain greedy agent: same encoding, same masking,
            # same tie-break (lowest column index).
            def act(board, mark, state):
                b = np.array(board).reshape(6, 7)[::-1]  # row 0 = bottom
                x = np.stack([(b == mark), (b == 3 - mark)]).astype(np.float32)
                with torch.no_grad():
                    q = net(torch.from_numpy(x)[None])[0].numpy()
                q[np.array(board[:7]) != 0] = -1e9
                return int(q.argmax())
            return act

        search = QSearch(net, depth)

        def act(board, mark, state):
            g = np.array(board).reshape(6, 7)[::-1].copy()  # row 0 = bottom
            return int(search.choose(g, mark))
        return act
    raise ValueError(spec)


class QSearch:
    """Negamax over the Q-network, used only at evaluation time.

    A position is a 6x7 grid of absolute marks (1 or 2) with row 0 = bottom.
    `depth` counts how many Q-network evaluations the search may use on the
    path from the root to a leaf:

      depth 1: the position value is max_a Q(s, a) for the side to move.
               This is exactly the greedy agent.
      depth 2: for every root move we look at the opponent's best reply, which
               is read off the Q-network on the resulting position.
      depth 3: two opponent plies are searched before the Q-network is read.

    Leaves are scored in negamax form: the Q-network always sees the position
    from the side to move, and the sign flips at every ply, so the value of a
    leaf for the player who just moved is the negation of the Q-network's
    maximum on the opponent's turn. Terminal positions are handled exactly
    (+1 win, -1 loss, 0 draw) instead of being read off the Q-network.

    Two corrections keep the leaves on the same scale as the terminal scores:

    - The Q-network is trained on targets in [-1, 1] but is not bounded there
      (we observe values up to about 1.11), so leaf values are squashed with
      tanh into (-1, 1). Clipping would map "very bad" onto exactly -1 and
      make a leaf indistinguishable from a certain loss; the squash keeps a
      strict order between "almost certain loss" and "certain loss".
    - If the side to move has an immediate winning move, the leaf is scored
      exactly +1, because that side wins next ply. An immediate win for the
      opponent is deliberately not scored as -1: the opponent is not to move
      there, so the side to move may still block the threat.

    Because the leaf scale is squashed, several moves can tie at the top. A
    move that wins immediately is therefore taken directly, before the
    tie-break, so that a tie can never drop a won game.

    All siblings of a node are evaluated in a single batched forward pass, so
    the search is exact (alpha-beta pruning cannot change the result of a
    max-only negamax tree, it only saves work).
    """

    def __init__(self, net, depth):
        self.net = net
        self.depth = depth

    # -- board helpers ---------------------------------------------------
    @staticmethod
    def _legal_cols(grid):
        return [c for c in range(grid.shape[1]) if grid[grid.shape[0] - 1, c] == 0]

    @staticmethod
    def _drop_row(grid, c):
        col = grid[:, c]
        return int(np.argmax(col == 0))  # first empty row from the bottom

    @staticmethod
    def _wins(grid, player):
        g = grid == player
        for r in range(g.shape[0]):
            for c in range(g.shape[1]):
                if r + 3 < g.shape[0] and g[r:r + 4, c].all():
                    return True
                if c + 3 < g.shape[1] and g[r, c:c + 4].all():
                    return True
                if r + 3 < g.shape[0] and c + 3 < g.shape[1]:
                    if g[r, c] and g[r + 1, c + 1] and g[r + 2, c + 2] and g[r + 3, c + 3]:
                        return True
                    if g[r, c + 3] and g[r + 1, c + 2] and g[r + 2, c + 1] and g[r + 3, c]:
                        return True
        return False

    # -- Q-network -------------------------------------------------------
    def _q_rows(self, grids, side):
        """Q values for a batch of grids, from `side`'s point of view."""
        import torch

        x = np.stack([np.stack([g == side, g == 3 - side]) for g in grids]).astype(np.float32)
        with torch.no_grad():
            q = self.net(torch.from_numpy(x)).numpy()
        for i, g in enumerate(grids):
            q[i][g[g.shape[0] - 1] != 0] = -1e9  # full columns are illegal
        return q

    def _leaf_values(self, grids, side):
        """Value of each position for `side`, who is the side to move.

        The value has to live on the same scale as the terminal scores, but it
        must stay strictly inside (-1, 1) so that it can never tie with, let
        alone beat, a real win or loss:

        - +1 if `side` has an immediate winning move. This is exact: `side`
          is to move, so it just takes the win.
        - otherwise the Q-network's best value for `side`, squashed with tanh.
          The network is trained on targets in [-1, 1] but is not bounded there
          (we observe values up to about 1.11), so clipping would map "very
          bad" onto exactly -1 and make a leaf indistinguishable from a
          certain loss.

        Note that an immediate win for the *opponent* is deliberately not
        scored as -1 here. The opponent is not to move in this position, so
        the side to move may still block the threat; treating it as a
        certain loss would be wrong, and it also makes many sibling moves
        tie at +1, where the tie-break then decides the move.
        """
        q = self._q_rows(grids, side).max(axis=1).astype(np.float64)
        # Squash first: tanh maps the raw Q into (-1, 1), so a leaf can never
        # tie with a real win or loss. The exact +1 override is applied
        # afterwards, so it keeps its exact meaning.
        vals = np.tanh(np.clip(q, -10.0, 10.0))
        for i, g in enumerate(grids):
            if self._has_immediate_win(g, side):
                vals[i] = 1.0
        return vals

    @staticmethod
    def _has_immediate_win(grid, player):
        for c in QSearch._legal_cols(grid):
            r = QSearch._drop_row(grid, c)
            child = grid.copy()
            child[r, c] = player
            if QSearch._wins(child, player):
                return True
        return False

    # -- negamax ---------------------------------------------------------
    def _move_values(self, grid, side, depth):
        """Value for `side` of every legal move.

        A move that wins immediately is worth exactly +1. A move that lets the
        opponent win immediately is NOT scored as a certain loss: the
        opponent might still be unable to use that threat, so the position is
        evaluated by the search like every other move.
        """
        out = {}
        pending = []
        for c in self._legal_cols(grid):
            r = self._drop_row(grid, c)
            child = grid.copy()
            child[r, c] = side
            if self._wins(child, side):
                out[c] = 1.0
                continue
            if not self._legal_cols(child):
                out[c] = 0.0
                continue
            pending.append((c, child))
        if not pending:
            return out
        other = 3 - side
        if depth - 1 == 1:
            vals = self._leaf_values([g for _, g in pending], other)
            for (c, _), v in zip(pending, vals):
                out[c] = -float(v)
        else:
            for c, child in pending:
                out[c] = -self._pos_value(child, other, depth - 1)
        return out

    def _pos_value(self, grid, side, depth):
        if depth == 1:
            return float(self._leaf_values([grid], side)[0])
        return max(self._move_values(grid, side, depth).values())

    def choose(self, grid, side):
        if self.depth == 1:
            # Raw argmax, exactly like the greedy agent: clipping or an
            # immediate-win override would change depth-1 behaviour, and
            # depth 1 must stay identical to dqn:PATH.
            return int(self._q_rows([grid], side)[0].argmax())
        # An immediate win beats every other consideration. The leaf scale is
        # squashed into (-1, 1) and several moves can tie at the top, so the
        # tie-break must not be allowed to drop the winning move.
        for c in self._legal_cols(grid):
            r = self._drop_row(grid, c)
            child = grid.copy()
            child[r, c] = side
            if self._wins(child, side):
                return c
        vals = self._move_values(grid, side, self.depth)
        best = max(vals.values())
        return min(c for c, v in vals.items() if v == best)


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
