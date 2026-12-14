"""Locate the first value-losing move of the agent in each lost game.

Reads results/failures_<tag>.json (from failures.py). For every move of the
agent from ply 8 on (earlier positions are slow to solve without an opening
book), the position before the move is scored with the solver. A move is
value-losing when the sign of its score is below the sign of the best score
(win -> draw/loss, or draw -> loss). Writes results/blunders_<tag>.json.
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from solver_eval import solve


def first_blunder(g):
    a_parity = 0 if g["a_first"] else 1
    for ply in range(8, len(g["moves"])):
        if ply % 2 != a_parity:
            continue
        s = np.array(solve(g["moves"][:ply]))
        c = int(g["moves"][ply])
        top = s[s != -1000].max()
        if np.sign(s[c]) < np.sign(top):
            return {"ply": ply, "chosen": c, "scores": s.tolist(),
                    "from": int(np.sign(top)), "to": int(np.sign(s[c]))}
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    args = p.parse_args()
    data = json.load(open(f"results/failures_{args.tag}.json"))
    lost = [g for g in data["games"] if g["result"] < 0]
    with Pool(min(60, os.cpu_count())) as pool:
        found = pool.map(first_blunder, lost, chunksize=1)
    rows = []
    for g, b in zip(lost, found):
        tactical = b is not None and any(e["ply"] == b["ply"] for e in g["errors"])
        rows.append({"moves": g["moves"], "a_first": g["a_first"], "length": len(g["moves"]),
                     "blunder": b, "one_ply_tactical": tactical})
    plies = [r["blunder"]["ply"] for r in rows if r["blunder"]]
    summary = {"tag": args.tag, "lost": len(rows), "blunder_found": len(plies),
               "median_blunder_ply": float(np.median(plies)) if plies else None,
               "median_game_length": float(np.median([r["length"] for r in rows])) if rows else None,
               "win_to_loss": sum(bool(r["blunder"]) and r["blunder"]["from"] > 0 and r["blunder"]["to"] < 0 for r in rows),
               "win_to_draw": sum(bool(r["blunder"]) and r["blunder"]["from"] > 0 and r["blunder"]["to"] == 0 for r in rows),
               "draw_to_loss": sum(bool(r["blunder"]) and r["blunder"]["from"] == 0 for r in rows),
               "one_ply_tactical": sum(r["one_ply_tactical"] for r in rows)}
    print(json.dumps(summary))
    json.dump({"summary": summary, "games": rows}, open(f"results/blunders_{args.tag}.json", "w"))
