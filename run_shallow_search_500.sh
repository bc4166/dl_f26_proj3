#!/bin/bash
# Higher-sample confirmation of the shallow-search effect, all measured on the
# same machine with the same protocol so the rows are directly comparable.
# 500 games per match (the 95% interval on a win rate is then about +/-4 points).
set -u
cd "$(dirname "$0")"
PY=../.venv206/bin/python
OUT=results/shallow_search_500.jsonl

for run in dqn_off dqn_pot0.5 dqn_naive0.5; do
  for depth in 1 2 3; do
    spec="dqns:runs/${run}/ckpt_0100000.pt:${depth}"
    for opp in mcts:1000 mcts:3000; do
      echo "=== $spec vs $opp ==="
      $PY evaluate.py "$spec" "$opp" --games 500 --seed 0 --out "$OUT"
    done
  done
done
echo "ALL DONE"
