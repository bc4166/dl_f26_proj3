"""Batched Connect 4 on torch tensors.

A state is a float tensor of shape (N, 2, 6, 7): plane 0 holds the discs of the
player to move, plane 1 the opponent's. Row 0 is the bottom row. After every
move the planes are swapped, so every state is seen from the side to move.
"""

import torch
import torch.nn.functional as F

ROWS, COLS = 6, 7


def _line_kernels():
    k = torch.zeros(4, 1, 4, 4)
    k[0, 0, 0, :] = 1  # horizontal
    k[1, 0, :, 0] = 1  # vertical
    for i in range(4):
        k[2, 0, i, i] = 1  # diagonal
        k[3, 0, i, 3 - i] = 1  # anti-diagonal
    return k


_KERNELS = {}


def _kernels(device):
    if device not in _KERNELS:
        _KERNELS[device] = _line_kernels().to(device)
    return _KERNELS[device]


def window_counts(plane):
    """Disc counts in every length-4 window. plane: (N, 6, 7). Returns (N, 69)."""
    k = _kernels(plane.device)
    x = plane.unsqueeze(1)
    h = F.conv2d(x, k[0:1, :, :1, :]).flatten(1)  # (N, 6*4)
    v = F.conv2d(x, k[1:2, :, :, :1]).flatten(1)  # (N, 3*7)
    d = F.conv2d(x, k[2:4]).flatten(1)  # (N, 2*3*4)
    return torch.cat([h, v, d], 1)


def is_win(plane):
    return (window_counts(plane) >= 3.5).any(1)


# Window weights of Sheoran et al. (2022), Sec. 3.2.1: 1, 3, 9, 81 points for
# 1, 2, 3, 4 aligned discs. We count a window for a player only when it holds
# none of the opponent's discs.
WEIGHTS = torch.tensor([0.0, 1.0, 3.0, 9.0, 81.0])


def heuristic(state):
    """Sheoran et al. window score, side to move minus opponent. (N,)"""
    me = window_counts(state[:, 0]).round().long()
    op = window_counts(state[:, 1]).round().long()
    w = WEIGHTS.to(state.device)
    mine = torch.where(op == 0, w[me], 0.0).sum(1)
    theirs = torch.where(me == 0, w[op], 0.0).sum(1)
    return mine - theirs


def heuristic_move(state, height, legal):
    """One-ply greedy agent on the Sheoran et al. score: take a winning move if
    there is one, otherwise the move with the best resulting score; ties are
    broken at random. (N,) long."""
    n = state.shape[0]
    ar = torch.arange(n, device=state.device)
    scores = []
    for c in range(COLS):
        nxt = state.clone()
        row = height[:, c].clamp(max=ROWS - 1)
        nxt[ar, 0, row, c] = 1
        s = heuristic(nxt) + 1e6 * is_win(nxt[:, 0]).float()
        scores.append(s)
    s = torch.stack(scores, 1) + 0.5 * torch.rand(n, COLS, device=state.device)
    return s.masked_fill(~legal, -1e9).argmax(1)


class Boards:
    """N independent games played in lockstep."""

    def __init__(self, n, device):
        self.n, self.device = n, device
        self.state = torch.zeros(n, 2, ROWS, COLS, device=device)
        self.height = torch.zeros(n, COLS, dtype=torch.long, device=device)
        self.ply = torch.zeros(n, dtype=torch.long, device=device)

    def legal(self):
        return self.height < ROWS

    def reset(self, idx):
        self.state[idx] = 0
        self.height[idx] = 0
        self.ply[idx] = 0

    def step(self, action):
        """Play action (N,) for the side to move. Returns (win, draw) masks.

        Afterwards the planes are swapped, so self.state is seen from the
        opponent, who is now to move.
        """
        ar = torch.arange(self.n, device=self.device)
        row = self.height[ar, action]
        self.state[ar, 0, row, action] = 1
        self.height[ar, action] += 1
        self.ply += 1
        win = is_win(self.state[:, 0])
        draw = (~win) & (self.ply == ROWS * COLS)
        self.state = self.state.flip(1)
        return win, draw


def legal_from_state(state):
    return (state[:, :, ROWS - 1, :].sum(1) == 0)
