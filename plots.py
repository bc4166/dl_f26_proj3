"""Figures for the report. Reads runs/*/curve.jsonl and results/*.jsonl, writes figures/*.pdf."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "lines.markersize": 5})


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def curve(run, opp):
    rows = sorted((r for r in jl(ROOT / "runs" / run / "curve.jsonl") if r["opponent"] == opp), key=lambda r: r["step"])
    return np.array([r["env_plies"] / 1e6 for r in rows]), np.array([r["all"]["win"] for r in rows])


def win_at(run, opp, step):
    return next(r["all"]["win"] for r in jl(ROOT / "runs" / run / "curve.jsonl") if r["opponent"] == opp and r["step"] == step)


def fig_mcts():
    rows = jl(ROOT / "results" / "repro_mcts.jsonl")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for i, opp in enumerate(["random", "negamax"]):
        r = sorted((x for x in rows if x["b"] == opp), key=lambda x: int(x["a"].split(":")[1]))
        n = [int(x["a"].split(":")[1]) for x in r]
        w = [x["all"]["win"] for x in r]
        ax.plot(n, w, "-o", color=C[i], label=f"vs {opp}")
    ax.set_xscale("log")
    ax.set_xlabel("MCTS simulations per move")
    ax.set_ylabel("MCTS win rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "mcts_repro.pdf")


def fig_curves(runs, names, fname, opps=("negamax", "mcts:300")):
    fig, axes = plt.subplots(1, len(opps), figsize=(3.3 * len(opps), 2.5), sharey=True)
    for ax, opp in zip(axes, opps):
        for i, (run, name) in enumerate(zip(runs, names)):
            if not (ROOT / "runs" / run / "curve.jsonl").exists():
                continue
            x, y = curve(run, opp)
            if len(x):
                ax.plot(x, y, "-o", color=C[i], label=name)
        ax.set_title(f"vs {opp.replace('mcts:', 'MCTS-')}", fontsize=9)
        ax.set_xlabel("training plies (millions)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("DQN win rate (200 games)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / fname)


def fig_lambda(lams=(0.1, 0.5, 1.0, 2.0), opp="mcts:300"):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, step, title in ((axes[0], 10000, "early (10k updates)"), (axes[1], 100000, "final (100k updates)")):
        base = win_at("dqn_off", opp, step)
        for i, (kind, tag) in enumerate((("potential", "pot"), ("naive", "naive")), start=1):
            xs, ys = [0.0], [base]
            for lam in lams:
                run = f"dqn_{tag}{lam}"
                if (ROOT / "runs" / run / "curve.jsonl").exists():
                    xs.append(lam)
                    ys.append(win_at(run, opp, step))
            ys = np.array(ys)
            err = 1.96 * np.sqrt(ys * (1 - ys) / 200)
            ax.errorbar(xs, ys, yerr=err, fmt="-o", color=C[i], capsize=2, label=kind)
        ax.set_title(f"{title}, vs {opp.replace('mcts:', 'MCTS-')}", fontsize=9)
        ax.set_xlabel(r"shaping weight $\lambda$")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("DQN win rate")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "lambda_sweep.pdf")


def fig_solver(runs=("dqn_off", "dqn_pot0.5", "dqn_naive0.5"), names=("no shaping", "potential, λ=0.5", "naive, λ=0.5")):
    rows = jl(ROOT / "results" / "solver_eval.jsonl")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (run, name) in enumerate(zip(runs, names)):
        pts = sorted((int(r["agent"].split("ckpt_")[1][:7]), r["optimal"]) for r in rows
                     if f"/{run}/ckpt_" in r["agent"] and r["split"] == "test")
        ax.plot([p * 256 / 1e6 for p, _ in pts], [o for _, o in pts], "-o", color=C[i], label=name)
    ref = {spec: next(r["optimal"] for r in rows if r["agent"] == spec) for spec in ("mcts:1000", "heur")}
    ax.axhline(ref["mcts:1000"], color="#9c9c9c", lw=1, ls="--")
    ax.annotate("MCTS-1000 (%.3f), heuristic agent (%.3f)" % (ref["mcts:1000"], ref["heur"]), (8, ref["mcts:1000"]),
                xytext=(0, -9), textcoords="offset points", fontsize=7, color="#555555")
    ax.set_xlabel("training plies (millions)")
    ax.set_ylabel("optimal-move rate (test positions)")
    ax.legend(frameon=False, loc="center right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "solver_curves.pdf")


if __name__ == "__main__":
    fig_mcts()
    fig_curves(["dqn_off", "dqn_pot0.5", "dqn_naive0.5"], ["no shaping", "potential, λ=0.5", "naive, λ=0.5"], "curves_shaping.pdf")
    fig_curves(["dqn_off", "dqn_opp_heuristic", "dqn_opp_mixed"], ["self-play", "vs heuristic", "mixed"], "curves_opponent.pdf")
    fig_lambda()
    fig_solver()
