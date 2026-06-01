#!/usr/bin/env bash
# Re-run suspicious IL configs after metric fix in record_isaaclab.py.
# Targets: cases where old metric showed strict/phys contradiction.
#   1) student_50k × parkour_hurdle (was 12/12 strict, 0/12 phys)
#   2) student_10k_baseline × parkour_gap (was 0/12 strict, 12/12 phys)
# Output: replaces tsv rows for those (config, terrain) cells in-place
# in the existing per-config metrics tsv files.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

source $(conda info --base)/etc/profile.d/conda.sh
conda activate env_alp

DIFFICULTY=0.6
SEED=42
N_STEPS=1000
FRICTIONS=(0.4 0.7 1.0 1.3 1.6 1.9)
JRESETS=(clean noisy)

run_set() {
  local LABEL=$1 TERRAIN=$2 CKPT=$3 IL_TASK=$4
  local TAG="2026-05-03_fricsweep_${LABEL}"
  local IL_DIR="sim2sim/viz/videos/isaaclab_student_parkour/${TAG}"
  local IL_LOG="${IL_DIR}/${TAG}.tsv"
  local CMD="0.5"
  [ "$TERRAIN" = "parkour" ] && CMD="0.3"

  echo "=== ${LABEL} × ${TERRAIN} ==="

  # Backup & filter out target terrain rows; keep header + other terrains.
  cp "${IL_LOG}" "${IL_LOG}.bak"
  head -1 "${IL_LOG}.bak" > "${IL_LOG}"
  awk -v t="${TERRAIN}" 'NR>1 && $1 != t' "${IL_LOG}.bak" >> "${IL_LOG}"

  for FRIC in "${FRICTIONS[@]}"; do
    for JR in "${JRESETS[@]}"; do
      JR_FLAG=""
      [ "$JR" = "noisy" ] && JR_FLAG="--jreset_noisy"
      echo "[IL ${LABEL}] ${TERRAIN} fric=${FRIC} jr=${JR} cmd=${CMD}"
      LOG=$(python scripts/rsl_rl/record_isaaclab.py \
        --task "${IL_TASK}" --checkpoint "${CKPT}" \
        --num_envs 1 --headless \
        --terrain ${TERRAIN} --difficulty ${DIFFICULTY} --no_noise \
        --cmd_vel ${CMD} --terrain_seed ${SEED} --n_steps ${N_STEPS} \
        --friction ${FRIC} ${JR_FLAG} --pure_encoder \
        --out_dir "${IL_DIR}" --tag ${TERRAIN}_fric${FRIC}_jreset${JR} 2>&1)
      M=$(echo "${LOG}" | grep "\[metric\]")
      echo "  ${M}"

      GOAL=$(echo "$M" | sed -n 's/.*max_goal_idx=\([-0-9]*\)\(\/[0-9]*\)\? .*/\1/p')
      FALL=$(echo "$M" | sed -n 's/.*fall_step=\(-\?[0-9]*\) .*/\1/p')
      FX=$(echo "$M" | sed -n 's/.*final_x=\([+-]\?[0-9.]*\) .*/\1/p')
      FZ=$(echo "$M" | sed -n 's/.*final_z=\([+-]\?[0-9.]*\) .*/\1/p')
      PEAK=$(echo "$M" | sed -n 's/.*peak_x_alive=\([+-]\?[0-9.]*\) .*/\1/p')
      PROG=$(echo "$M" | sed -n 's/.*progress=\([-0-9.]*\) .*/\1/p')
      MINZ=$(echo "$M" | sed -n 's/.*min_z=\([+-]\?[0-9.]*\) .*/\1/p')
      STRICT=$(echo "$M" | sed -n 's/.*strict_pass=\([01]\) .*/\1/p')
      PHYS=$(echo "$M" | sed -n 's/.*phys_pass=\([01]\).*/\1/p')
      echo -e "${TERRAIN}\t${FRIC}\t${JR}\t${GOAL}\t${FALL}\t${FX}\t${FZ}\t${PEAK}\t${PROG}\t${MINZ}\t${STRICT}\t${PHYS}" >> "${IL_LOG}"
    done
  done
}

run_set student_50k parkour_hurdle \
  sim2sim/ckpts/student_play_50k/model.pt \
  Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0

run_set student_10k_baseline parkour_gap \
  sim2sim/ckpts/student_baseline_10k/model.pt \
  Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0

echo "RERUN_DONE"
