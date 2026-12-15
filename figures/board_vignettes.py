"""Failure-board vignettes for the report.

Reads results/boards_selected.json and draws the three selected failure
positions as vector panels: figures/failure_boards.pdf (vector) plus a
PNG preview for inspection.

Layout (figsize 7.2 x 2.6 in, for a figure* at 0.95\\textwidth):
  per panel, three text lines above the board
    L1  "A   Baseline vs MCTS-1000"                 (bold 8.5)
    L2  "agent first, ply 16 - plays red"           (7.5, grey)
    L3  "x played e (-3)     check best f (+3)"     (8, red / green)
  then a 6x7 board (red = player 1, yellow = player 2), a red dashed ring
  on the square the agent's move would reach and a green dashed ring on the
  solver-best square, x / check markers above those two columns, column
  letters a-g under the board, and a two-line figure-wide legend at the
  bottom (one line measured 7.40 in at 7 pt and was clipped by the 7.2 in
  figure, so it is split in two).

The single-line title suggested in the brief does not fit: at 7 pt the
longest title is 183 pt wide while a panel is 158 pt, so the opponent line
and the (side, ply) line are split over L1/L2.

Run:  /Users/shenqing/miniconda3/bin/python repo/figures/board_vignettes.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]  # repo/
FIG = ROOT / "figures"
PREVIEW = ROOT.parent / "report" / "failure_boards_preview.png"

RED = "#e63946"    # mark 1 (first player)
YEL = "#f2a600"    # mark 2 (second player)
GREEN = "#00b894"  # solver-best
GRID = "#d4d8dc"
DISC_EDGE = "#9aa0a6"
GREY = "#4a4a4a"

LETTERS = "abcdefg"
LABEL = {"A": "Baseline", "B": "Baseline", "C": "Naive shaping"}

# board geometry in data units (row 0 of board_top_down is the top row)
BOARD_BOTTOM = 1.00
BOARD_TOP = BOARD_BOTTOM + 6.0
MARK_Y = 7.45      # x / check above the board
LETTER_Y = 0.45    # column letters below the board
Y_MIN, Y_MAX = -0.10, 7.95
X_MAX = 7.0

# figure-level layout (fractions of the 7.2 x 2.6 in figure)
AX_RECT_H = 0.743
AX_BOTTOM = 0.075
TITLE1_Y, TITLE2_Y, TITLE3_Y = 0.950, 0.893, 0.841
NOTE1_Y = 0.063   # legend line 1 (figure fraction, from the bottom)
NOTE2_Y = 0.015   # legend line 2
PANEL_PAD = 0.010          # side padding inside each 1/3-wide panel
PANEL_W_FRAC = 1 / 3 - 2 * PANEL_PAD
L3_GAP = 0.006             # figure-frac gap between the two L3 segments

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def load():
    return json.loads((ROOT / "results" / "boards_selected.json").read_text())


def landing_row(board, col):
    """Bottom-most empty row of `col` in a top-down board (row 0 = top)."""
    for r in range(5, -1, -1):
        if board[r][col] == 0:
            return r
    return None


def draw_board(ax, item):
    board = item["board_top_down"]
    chosen, best = item["chosen"], item["best"]

    # board ground: white cells, light grey grid
    ax.add_patch(plt.Rectangle((0, BOARD_BOTTOM), 7, 6, facecolor="white",
                               edgecolor=GRID, lw=1.0, zorder=1))
    for c in range(1, 7):
        ax.plot([c, c], [BOARD_BOTTOM, BOARD_TOP], color=GRID, lw=0.8, zorder=2)
    for r in range(1, 6):
        y = BOARD_BOTTOM + r
        ax.plot([0, 7], [y, y], color=GRID, lw=0.8, zorder=2)

    # discs
    for r in range(6):
        for c in range(7):
            v = board[r][c]
            if not v:
                continue
            y = BOARD_TOP - (r + 0.5)
            ax.add_patch(Circle((c + 0.5, y), 0.43,
                                facecolor=RED if v == 1 else YEL,
                                edgecolor=DISC_EDGE, lw=0.7, zorder=3))

    # landing square of the played / best move
    for col, color in ((chosen, RED), (best, GREEN)):
        r = landing_row(board, col)
        if r is None:
            continue
        y = BOARD_TOP - (r + 0.5)
        ax.add_patch(Circle((col + 0.5, y), 0.45, facecolor="none",
                            edgecolor=color, lw=1.6, linestyle=(0, (3, 2)),
                            zorder=4))

    # x / check above the played and best columns
    ax.text(chosen + 0.5, MARK_Y, "\u2717", ha="center", va="center",
            fontsize=12, color=RED, fontweight="bold", zorder=5)
    ax.text(best + 0.5, MARK_Y, "\u2713", ha="center", va="center",
            fontsize=12, color=GREEN, fontweight="bold", zorder=5)

    # column letters (played column red, best column green)
    for c, letter in enumerate(LETTERS):
        color, weight = "black", "normal"
        if c == chosen:
            color, weight = RED, "bold"
        elif c == best:
            color, weight = GREEN, "bold"
        ax.text(c + 0.5, LETTER_Y, letter, ha="center", va="center",
                fontsize=8.5, color=color, fontweight=weight)

    ax.set_xlim(0, X_MAX)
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

    # board axes: the rect already matches the data aspect, so matplotlib
    # does not shrink it further; boards sit on the panel's left edge, which
    # is also where the title lines start
    data_aspect = X_MAX / (Y_MAX - Y_MIN)
    panel_w = PANEL_W_FRAC
    panel_h = AX_RECT_H
    # panel rect is in figure fractions; the board box must match the data
    # aspect exactly, in inches -> fractions, or matplotlib re-shrinks it
    fig_w_in, fig_h_in = fig.get_size_inches()
    box_w = min(panel_w, panel_h * fig_h_in * data_aspect / fig_w_in)
    axes_list = []
    for i, item in enumerate(items):
        x0 = i / 3 + PANEL_PAD
        ax = fig.add_axes([x0, AX_BOTTOM, box_w, panel_h])
        draw_board(ax, item)
        axes_list.append(ax)

    fig.canvas.draw()

    # titles, left-aligned with the board's left edge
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

    # two-line legend: the original single line measured 7.40 in at 7 pt,
    # wider than the 7.2 in figure, so both ends were clipped
    fig.text(0.5, NOTE1_Y,
             "Red = player 1 (first), yellow = player 2 (second).",
             ha="center", va="baseline", fontsize=7, color="#444444")
    fig.text(0.5, NOTE2_Y,
             "Red \u2717 = column played by the agent, green \u2713 = solver-best "
             "column (dashed ring = landing square).",
             ha="center", va="baseline", fontsize=7, color="#444444")

    return fig, axes_list, items


def main():
    fig, _, _ = build()
    fig.savefig(FIG / "failure_boards.pdf")
    fig.savefig(PREVIEW, dpi=220)
    print(f"wrote {FIG / 'failure_boards.pdf'}")
    print(f"wrote {PREVIEW}")


if __name__ == "__main__":
    main()
