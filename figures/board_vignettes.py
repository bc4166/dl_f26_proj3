"""Failure-board vignettes with per-column Q-value bars for Fig. 7.

Reads results/boards_selected.json and the corresponding final checkpoints
under runs/, then writes figures/failure_boards.pdf (vector) plus a PNG
preview for inspection.

Layout (figsize 7.2 x 2.6 in, for a figure* at 0.95\textwidth):
  per panel, three text lines above the plot
    L1  "A   Baseline vs MCTS-1000"                 (bold 8.5)
    L2  "agent first, ply 16 · plays red"           (7.5, grey)
    L3  "✗ played e (−3)     ✓ best f (+3)"         (8, red / green)
  followed by:
    - a compact Q-value bar strip directly above columns a–g showing the
      Q-network's raw Q(s, a) for every legal column (red = played,
      green = solver-best, grey = other legal), with exact values on the
      played and solver-best bars;
    - the 6x7 board (red = player 1, yellow = player 2) with dashed rings
      on the played and solver-best landing squares;
    - column letters a–g below the board and a two-line figure-wide legend.

Run from repo root:
    python figures/board_vignettes.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # repo/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_dqn import QNet

FIG = ROOT / "figures"
PREVIEW = (
    ROOT.parent / "report" / "failure_boards_preview.png"
    if (ROOT.parent / "report").exists()
    else FIG / "failure_boards_preview.png"
)

CKPT_BY_TAG = {
    "off_vs_mcts1000": ROOT / "runs" / "dqn_off" / "ckpt_0100000.pt",
    "naive0.5_vs_mcts1000": ROOT / "runs" / "dqn_naive0.5" / "ckpt_0100000.pt",
    "pot0.5_vs_mcts1000": ROOT / "runs" / "dqn_pot0.5" / "ckpt_0100000.pt",
}

RED = "#e63946"       # mark 1 (first player) & played column
YEL = "#f2a600"       # mark 2 (second player)
GREEN = "#00b894"     # solver-best column
BAR_GREY = "#9aa5b1"  # other legal columns
GRID = "#d4d8dc"
DISC_EDGE = "#9aa0a6"
GREY = "#4a4a4a"

LETTERS = "abcdefg"
LABEL = {"A": "Baseline", "B": "Baseline", "C": "Naive shaping"}

# Board + Q-bar geometry in shared data units so columns align 1-to-1
LETTER_Y = 0.42
BOARD_BOTTOM = 0.90
BOARD_TOP = BOARD_BOTTOM + 6.0  # 6.90
Q_BOTTOM = 7.35                 # bottom of Q-bar strip
Q_TOP = 9.05                    # top of Q-bar strip
Y_MIN, Y_MAX = 0.05, 9.60
X_MIN, X_MAX = -0.35, 7.05

# Figure-level layout (same 7.2 x 2.6 in footprint as the original Fig. 7)
AX_RECT_H = 0.725
AX_BOTTOM = 0.095
TITLE1_Y, TITLE2_Y, TITLE3_Y = 0.955, 0.900, 0.848
NOTE1_Y = 0.055
NOTE2_Y = 0.012
PANEL_PAD = 0.010
PANEL_W_FRAC = 1 / 3 - 2 * PANEL_PAD
L3_GAP = 0.006

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

_NET_CACHE = {}


def load():
    return json.loads((ROOT / "results" / "boards_selected.json").read_text())


def get_q_values(item):
    """Return raw 7-element Q-value array and boolean legal mask."""
    tag = item["tag"]
    if tag not in CKPT_BY_TAG:
        raise KeyError(f"Unknown tag {tag!r}; expected one of {list(CKPT_BY_TAG)}")
    ckpt_path = CKPT_BY_TAG[tag]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if tag not in _NET_CACHE:
        net = QNet()
        net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        net.eval()
        _NET_CACHE[tag] = net
    net = _NET_CACHE[tag]

    b = np.array(item["board_bottom_up"], dtype=np.int64)  # row 0 = bottom
    mark = int(item["mark"])
    x = np.stack([(b == mark), (b == 3 - mark)]).astype(np.float32)
    with torch.no_grad():
        q = net(torch.from_numpy(x)[None])[0].numpy()
    legal = b[5] == 0  # top row empty => legal
    return q, legal


def landing_row(board, col):
    """Bottom-most empty row of `col` in a top-down board (row 0 = top)."""
    for r in range(5, -1, -1):
        if board[r][col] == 0:
            return r
    return None


def draw_q_bars(ax, q, legal, chosen, best):
    """Draw a compact bar chart of raw Q(s, a) aligned above columns 0..6."""
    legal_q = q[legal]
    q_min = min(0.0, float(legal_q.min()))
    q_max = max(0.0, float(legal_q.max()))
    span = max(q_max - q_min, 0.25)
    lo = q_min - 0.12 * span
    hi = q_max + 0.18 * span

    def q_to_y(val):
        return Q_BOTTOM + (val - lo) / (hi - lo) * (Q_TOP - Q_BOTTOM)

    y0 = q_to_y(0.0)
    # Zero baseline & small axis labels
    ax.plot([0.05, 6.95], [y0, y0], color="#888888", lw=0.6, zorder=2)
    ax.text(-0.08, y0, "0", ha="right", va="center", fontsize=5.8, color=GREY)
    ax.text(0.02, Q_TOP + 0.14, "Q(s, a)", ha="left", va="bottom",
            fontsize=6.2, color=GREY, style="italic")

    bar_w = 0.64
    adjacent = abs(chosen - best) == 1

    for c in range(7):
        if not legal[c]:
            continue
        val = float(q[c])
        y_val = q_to_y(val)
        color = RED if c == chosen else (GREEN if c == best else BAR_GREY)
        y_lo, y_hi = min(y0, y_val), max(y0, y_val)
        ax.add_patch(Rectangle(
            (c + 0.5 - bar_w / 2, y_lo),
            bar_w,
            max(y_hi - y_lo, 0.03),
            facecolor=color,
            edgecolor="none",
            zorder=3,
        ))

        if c in (chosen, best):
            va = "bottom" if val >= 0 else "top"
            y_off = 0.08 if val >= 0 else -0.08
            sym = "\u2717" if c == chosen else "\u2713"
            # Nudge horizontally when played and best columns are adjacent
            x_off = 0.0
            if adjacent:
                x_off = -0.14 if c == min(chosen, best) else 0.14
            lbl = f"{sym}{val:+.2f}".replace("-", "\u2212")
            ax.text(
                c + 0.5 + x_off,
                y_val + y_off,
                lbl,
                ha="center",
                va=va,
                fontsize=5.6,
                color=color,
                fontweight="bold",
                zorder=5,
            )


def draw_board(ax, item, q, legal):
    board = item["board_top_down"]
    chosen, best = item["chosen"], item["best"]

    # Q-value bar strip above the board
    draw_q_bars(ax, q, legal, chosen, best)

    # Board ground: white cells, light grey grid
    ax.add_patch(Rectangle((0, BOARD_BOTTOM), 7, 6, facecolor="white",
                           edgecolor=GRID, lw=1.0, zorder=1))
    for c in range(1, 7):
        ax.plot([c, c], [BOARD_BOTTOM, BOARD_TOP], color=GRID, lw=0.8, zorder=2)
    for r in range(1, 6):
        y = BOARD_BOTTOM + r
        ax.plot([0, 7], [y, y], color=GRID, lw=0.8, zorder=2)

    # Discs
    for r in range(6):
        for c in range(7):
            v = board[r][c]
            if not v:
                continue
            y = BOARD_TOP - (r + 0.5)
            ax.add_patch(Circle((c + 0.5, y), 0.43,
                                facecolor=RED if v == 1 else YEL,
                                edgecolor=DISC_EDGE, lw=0.7, zorder=3))

    # Landing square of the played / best move
    for col, color in ((chosen, RED), (best, GREEN)):
        r = landing_row(board, col)
        if r is None:
            continue
        y = BOARD_TOP - (r + 0.5)
        ax.add_patch(Circle((col + 0.5, y), 0.45, facecolor="none",
                            edgecolor=color, lw=1.6, linestyle=(0, (3, 2)),
                            zorder=4))

    # Column letters (played column red, best column green)
    for c, letter in enumerate(LETTERS):
        color, weight = "black", "normal"
        if c == chosen:
            color, weight = RED, "bold"
        elif c == best:
            color, weight = GREEN, "bold"
        ax.text(c + 0.5, LETTER_Y, letter, ha="center", va="center",
                fontsize=8.2, color=color, fontweight=weight)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.axis("off")


def title_lines(item):
    """The three title strings of one panel, in drawing order."""
    side = "agent first" if item["a_first"] else "agent second"
    color = "red" if item["mark"] == 1 else "yellow"
    l1 = f"{item['id']}   {LABEL[item['id']]} vs MCTS-1000"
    l2 = f"{side}, ply {item['ply']} \u00b7 plays {color}"
    sc_c = f"{item['scores'][item['chosen']]:+d}".replace("-", "\u2212")
    sc_b = f"{item['scores'][item['best']]:+d}".replace("-", "\u2212")
    l3 = (f"\u2717 played {LETTERS[item['chosen']]} ({sc_c})"
          f"      \u2713 best {LETTERS[item['best']]} ({sc_b})")
    return l1, l2, l3


def build():
    """Draw the whole figure and return (fig, axes, items) without saving."""
    items = load()
    fig = plt.figure(figsize=(7.2, 2.6))

    data_aspect = (X_MAX - X_MIN) / (Y_MAX - Y_MIN)
    fig_w_in, fig_h_in = fig.get_size_inches()
    box_w = min(PANEL_W_FRAC, AX_RECT_H * fig_h_in * data_aspect / fig_w_in)

    axes_list = []
    for i, item in enumerate(items):
        q, legal = get_q_values(item)
        q_str = ", ".join(
            f"{LETTERS[c]}={q[c]:+.3f}" if legal[c] else f"{LETTERS[c]}=full"
            for c in range(7)
        )
        print(
            f"Panel {item['id']} ({item['tag']}): "
            f"Q(played={LETTERS[item['chosen']]})={q[item['chosen']]:+.3f}, "
            f"Q(best={LETTERS[item['best']]})={q[item['best']]:+.3f} | {q_str}"
        )
        x0 = i / 3 + PANEL_PAD
        ax = fig.add_axes([x0, AX_BOTTOM, box_w, AX_RECT_H])
        draw_board(ax, item, q, legal)
        axes_list.append(ax)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, item in zip(axes_list, items):
        bb = ax.get_window_extent()
        x = bb.x0 / fig.bbox.width
        l1, l2, l3 = title_lines(item)
        played, best = l3.split("      ")
        fig.text(x, TITLE1_Y, l1, ha="left", va="baseline",
                 fontsize=8.5, fontweight="bold")
        fig.text(x, TITLE2_Y, l2, ha="left", va="baseline",
                 fontsize=7.5, color=GREY)
        t = fig.text(x, TITLE3_Y, played, ha="left", va="baseline",
                     fontsize=8, color=RED)
        w = t.get_window_extent(r).width / fig.bbox.width
        fig.text(x + w + L3_GAP, TITLE3_Y, best, ha="left", va="baseline",
                 fontsize=8, color=GREEN)

    fig.text(0.5, NOTE1_Y,
             "Red = player 1 (first), yellow = player 2 (second). "
             "Top bars show raw Q(s, a) per legal column.",
             ha="center", va="baseline", fontsize=6.8, color="#444444")
    fig.text(0.5, NOTE2_Y,
             "Red \u2717 = column played by the agent, green \u2713 = solver-best "
             "column (dashed ring = landing square).",
             ha="center", va="baseline", fontsize=6.8, color="#444444")

    return fig, axes_list, items


def main():
    fig, _, _ = build()
    fig.savefig(FIG / "failure_boards.pdf")
    fig.savefig(PREVIEW, dpi=220)
    print(f"wrote {FIG / 'failure_boards.pdf'}")
    print(f"wrote {PREVIEW}")


if __name__ == "__main__":
    main()
