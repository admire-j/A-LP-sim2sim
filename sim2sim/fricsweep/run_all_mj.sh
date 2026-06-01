#!/usr/bin/env bash
# Orchestrator: 5 ckpts × MJ phase = 240 videos. ~1 hour total.
# Runs sequentially (env_alp_mj is single-process anyway).
set -uo pipefail
DIR="$(dirname "$0")"
LABELS=(teacher_50k teacher_10k_baseline student_50k student_10k_baseline student_10k_a4)
for L in "${LABELS[@]}"; do
  echo
  echo "## START MJ ${L} @ $(date)"
  bash "${DIR}/run_${L}_mj.sh" 2>&1
  echo "## DONE  MJ ${L} @ $(date)"
done
echo
echo "FRICSWEEP_ALL_MJ_DONE"
