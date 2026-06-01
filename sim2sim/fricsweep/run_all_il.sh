#!/usr/bin/env bash
# Orchestrator: 5 ckpts × IL phase = 240 videos. ~5 hours total
# (Isaac cold start ~50s × 240 = bottleneck; record_isaaclab.py is one-shot).
# Runs sequentially.
set -uo pipefail
DIR="$(dirname "$0")"
LABELS=(teacher_50k teacher_10k_baseline student_50k student_10k_baseline student_10k_a4)
for L in "${LABELS[@]}"; do
  echo
  echo "## START IL ${L} @ $(date)"
  bash "${DIR}/run_${L}_il.sh" 2>&1
  echo "## DONE  IL ${L} @ $(date)"
done
echo
echo "FRICSWEEP_ALL_IL_DONE"
