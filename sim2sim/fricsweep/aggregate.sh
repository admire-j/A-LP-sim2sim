#!/usr/bin/env bash
# Re-build aggregated fricsweep tsv from 10 per-config metric tsvs.
# Adds sim/ckpt/kind prefix columns. Run after any rerun_*.sh updates.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TAG_DATE=${TAG_DATE:-$(date +%Y-%m-%d)}
OUT=sim2sim/viz/videos/${TAG_DATE}_fricsweep_aggregated.tsv

CONFIGS=(
  "mujoco|teacher|teacher_10k_baseline"
  "mujoco|teacher|teacher_50k"
  "mujoco|student|student_10k_baseline"
  "mujoco|student|student_50k"
  "mujoco|student|student_10k_a4"
  "isaaclab|teacher|teacher_10k_baseline"
  "isaaclab|teacher|teacher_50k"
  "isaaclab|student|student_10k_baseline"
  "isaaclab|student|student_50k"
  "isaaclab|student|student_10k_a4"
)

echo -e "sim\tckpt\tkind\tterrain\tfric\tjreset\tmax_goal\tfall_step\tfinal_x\tfinal_z\tpeak_x\tprogress\tmin_z\tstrict\tphys\tgoal_done" > "$OUT"

for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r SIM KIND CKPT <<< "$cfg"
  TAG="${TAG_DATE}_fricsweep_${CKPT}"
  TSV="sim2sim/viz/videos/${SIM}_${KIND}_parkour/${TAG}/${TAG}.tsv"
  if [ ! -f "$TSV" ]; then
    echo "MISSING: $TSV" >&2
    continue
  fi
  awk -v s="$SIM" -v c="$CKPT" -v k="$KIND" 'NR>1 {print s"\t"c"\t"k"\t"$0}' "$TSV" >> "$OUT"
done

ROWS=$(($(wc -l < "$OUT") - 1))
echo "AGGREGATED: $OUT ($ROWS rows)"
