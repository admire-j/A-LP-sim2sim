#!/usr/bin/env bash
# Full 480 videos: MJ phase (5 ckpts, ~1h) then IL phase (5 ckpts, ~5h).
# Runs MJ first so you can sanity-check tsv before IL commits to overnight.
set -uo pipefail
DIR="$(dirname "$0")"
echo "## START FULL ${0##*/} @ $(date)"
bash "${DIR}/run_all_mj.sh"
bash "${DIR}/run_all_il.sh"
echo "## DONE  FULL @ $(date)"
echo "FRICSWEEP_ALL_DONE"
