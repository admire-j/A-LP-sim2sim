#!/usr/bin/env bash
# Coverage gap: parkour h=0.10 (student) + step h=0.08 (teacher).
set -uo pipefail
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

LOG=/tmp/smoke_v2_cov.log
> "$LOG"

source "$(conda info --base)/etc/profile.d/conda.sh"

DIFF=0.6
SEED=42

run_il() {
  local LABEL=$1 TERRAIN=$2 FRIC=$3 NOTE=$4 TAG=$5
  local CKPT_INFO=$(bash -c "source sim2sim/fricsweep/_lib.sh; resolve_ckpt $LABEL")
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$CKPT_INFO"
  local CMD="0.5"; [ "$TERRAIN" = "parkour" ] && CMD="0.3"
  local IL_EXTRA=""; [ "$KIND" = "student" ] && IL_EXTRA="--pure_encoder"
  echo "=== ${LABEL} ${TERRAIN} fric=${FRIC} TAG=${TAG} (${NOTE}) ===" | tee -a "$LOG"
  conda activate env_alp
  python scripts/rsl_rl/record_isaaclab.py \
    --task "$IL_TASK" --checkpoint "$CKPT" \
    --num_envs 1 --headless \
    --terrain ${TERRAIN} --difficulty ${DIFF} --no_noise \
    --cmd_vel ${CMD} --terrain_seed ${SEED} --n_steps 1000 \
    --friction ${FRIC} ${IL_EXTRA} \
    --out_dir /tmp/smoke_il_cov --tag c_${TAG} 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

mkdir -p /tmp/smoke_il_cov

# parkour h=0.10 (student)
run_il student_50k parkour 1.0 "student parkour h=0.10 coverage" student_parkour
# step h=0.08 (teacher)
run_il teacher_50k parkour_step 1.0 "teacher step h=0.08 coverage" teacher_step

echo "COV_DONE" | tee -a "$LOG"
