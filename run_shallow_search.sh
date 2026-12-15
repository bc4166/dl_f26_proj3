#!/bin/bash
# Shallow-search evaluation: Q-network checkpoints with evaluation-time
# depth-1/2/3 negamax, against the paper's opponents and OpenSpiel MCTS.
# Writes one JSON line per match to results/shallow_search.jsonl, using the
# same record format as evaluate.py --out.
set -u
cd "$(dirname "$0")"
PY=../.venv/bin/python
OUT=results/shallow_search.jsonl

for agent in dqn_off dqn_pot0.5; do
  for depth in 1 2 3; do
    spec="dqns:runs/${agent}/ckpt_0100000.pt:${depth}"
    for opp in negamax mcts:300 mcts:1000 mcts:3000; do
      echo "=== $spec vs $opp ==="
      $PY evaluate.py "$spec" "$opp" --games 200 --seed 0 --out "$OUT"
    done
  done
done
echo "ALL DONE"
