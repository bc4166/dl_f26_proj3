"""Shallow-search figure for the report's Results subsection.

Reads results/shallow_search_solver.jsonl (optimal-move rate on the 1058
solver test positions) and results/shallow_search_server.jsonl (win rate vs
MCTS-3000, 200 games per cell) and draws a 1x2 figure:

  left  : optimal-move rate (%) vs search depth, with horizontal reference
          lines for MCTS-3000 (73.0%) and MCTS-1000 (69.8%)
  right : win rate vs MCTS-3000 (%) vs search depth, with 95% binomial
          confidence intervals (n = 200)

Outputs figures/shallow_search.pdf (vector) and ../report/
shallow_search_preview.png for inspection.

Run:  /Users/shenqing/miniconda3/bin/python repo/figures/search_curve.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]  # repo/
FIG = ROOT / "figures"
PREVIEW = ROOT.parent / "report" / "shallow_search_preview.png"

C = ["#257de0", "#f47230", "#00b894"]  # baseline, potential, naive
RUNS = ["dqn_off", "dqn_pot0.5", "dqn_naive0.5"]
NAMES = ["baseline (no shaping)", "+ potential, \u03bb=0.5", "+ naive, \u03bb=0.5"]
REF = [("MCTS-3000", 73.0, "dashed"), ("MCTS-1000", 69.8, "dotted")]
N_GAMES = 200
X_LIM_L, X_LIM_R = 0.80, 4.60   # right margin of the left panel holds ref labels
REF_LABEL_X = 4.52              # right edge of the reference-line labels
REF_LABEL_DY = 0.45             # lift so the line does not touch the text
X_TICKS = [1, 2, 3]

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def load():
    """-> (optimal[(run, depth)] in %, win_vs_mcts3000[(run, depth)] in %)"""
    opt = {}
    for r in jl(ROOT / "results" / "shallow_search_solver.jsonl"):
        run = r["agent"].split(":")[1].split("/")[1]      # runs/<run>/ckpt...
        depth = int(r["agent"].rsplit(":", 1)[1])
        opt[(run, depth)] = 100.0 * r["optimal"]
    win = {}
    for r in jl(ROOT / "results" / "shallow_search_server.jsonl"):
        if r["b"] != "mcts:3000":
            continue
        run = r["a"].split(":")[1].split("/")[1]
        depth = int(r["a"].rsplit(":", 1)[1])
        assert r["all"]["n"] == N_GAMES, f"expected {N_GAMES} games, got {r['all']['n']}"
        win[(run, depth)] = 100.0 * r["all"]["win"]
    return opt, win


def ci_half(p_pct):
    """95% normal-approximation half width, in percentage points (n = 200)."""
    p = p_pct / 100.0
    return 100.0 * 1.96 * (p * (1.0 - p) / N_GAMES) ** 0.5


def build():
    """Draw the figure; returns (fig, (axL, axR), series) without saving."""
    opt, win = load()
    series = []  # per run: (name, color, opt[3], win[3])
    for run, name, color in zip(RUNS, NAMES, C):
        o = [opt[(run, d)] for d in X_TICKS]
        w = [win[(run, d)] for d in X_TICKS]
        series.append((name, color, o, w))

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.245,
                        wspace=0.24)

    # ---- left: optimal-move rate --------------------------------------
    for name, color, o, _ in series:
        axL.plot(X_TICKS, o, "-o", color=color, label=name)
    for label, y, dashes in REF:
        axL.axhline(y, color="#8a8f94", ls=dashes, lw=1.0, zorder=1)
        axL.text(REF_LABEL_X, y + REF_LABEL_DY, f"{label} ({y:.1f}%)",
                 ha="right", va="bottom", fontsize=7, color="#6a6f74",
                 zorder=6)
    axL.set_xlim(X_LIM_L, X_LIM_R)
    axL.set_ylim(50, 85)
    axL.set_xticks(X_TICKS)
    axL.set_xlabel("search depth d")
    axL.set_ylabel("optimal-move rate (%)")
    axL.legend(loc="lower right", frameon=False, fontsize=7.5)

    # ---- right: win rate vs MCTS-3000 with 95% CI ----------------------
    for name, color, _, w in series:
        half = [ci_half(v) for v in w]
        axR.errorbar(X_TICKS, w, yerr=half, fmt="-o", color=color,
                     capsize=3, elinewidth=0.9, label=name)
    axR.set_xlim(0.80, 3.30)
    axR.set_ylim(20, 100)
    axR.set_xticks(X_TICKS)
    axR.set_xlabel("search depth d")
    axR.set_ylabel("win rate vs MCTS-3000 (%)")

    fig.text(0.5, 0.045, "d = 1 is greedy (no search)",
             ha="center", va="center", fontsize=7.5, color="#444444")

    return fig, (axL, axR), series


def main():
    fig, _, _ = build()
    FIG.mkdir(exist_ok=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "shallow_search.pdf")
    fig.savefig(PREVIEW, dpi=220)
    print(f"wrote {FIG / 'shallow_search.pdf'}")
    print(f"wrote {PREVIEW}")


if __name__ == "__main__":
    main()
