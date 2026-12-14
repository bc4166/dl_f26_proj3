"""Evaluate every checkpoint of one or more runs against fixed opponents.

Writes <run>/curve.jsonl with one line per (checkpoint, opponent).
"""

import argparse
import json
import re
from pathlib import Path

from evaluate import match

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--opponents", default="negamax,mcts:300,mcts:1000")
p.add_argument("--games", type=int, default=200)
p.add_argument("--every", type=int, default=1, help="use every k-th checkpoint (the last one is always used)")
args = p.parse_args()

for run in map(Path, args.runs):
    ckpts = sorted(run.glob("ckpt_*.pt"))
    ckpts = [c for i, c in enumerate(ckpts) if i % args.every == args.every - 1 or c == ckpts[-1]]
    cfg = json.loads((run / "config.json").read_text())
    done = set()
    out = run / "curve.jsonl"
    if out.exists():
        done = {(r["ckpt"], r["opponent"]) for r in map(json.loads, out.read_text().splitlines())}
    for c in ckpts:
        step = int(re.search(r"ckpt_(\d+)", c.name).group(1))
        for opp in args.opponents.split(","):
            if (c.name, opp) in done:
                continue
            r = match(f"dqn:{c}", opp, args.games)
            rec = {"run": run.name, "ckpt": c.name, "step": step, "env_plies": step * cfg["envs"],
                   "opponent": opp, "games": args.games, **r}
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(run.name, step, opp, "win %.3f draw %.3f" % (r["all"]["win"], r["all"]["draw"]), flush=True)
