#!/usr/bin/env bash
# Smoke test for v2 metric: validate FALL_Z=-0.15 + roll/pitch tilt detection
# don't false-trigger on clean traverse, but DO trigger on known-fail cases.
# Runs ~6 cases × ~30-60s each.
set -uo pipefail
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

LOG=/tmp/smoke_v2.log
> "$LOG"

source "$(conda info --base)/etc/profile.d/conda.sh"

DIFF=0.6
SEED=42

run_mj() {
  local LABEL=$1 TERRAIN=$2 FRIC=$3 EXPECT=$4
  local CKPT_INFO=$(bash -c "source sim2sim/fricsweep/_lib.sh; resolve_ckpt $LABEL")
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$CKPT_INFO"
  local HTAG="h0.08"; [ "$KIND" = "student" ] && HTAG="h0.10"
  local XML
  if [ "$TERRAIN" = "parkour" ]; then
    XML=sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_d${DIFF}_${HTAG}_perstone_v2.xml
  else
    XML=sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_${TERRAIN}_d${DIFF}_${HTAG}_perbox.xml
  fi
  local META=sim2sim/artifacts/terrain_dumps/${TERRAIN}_d${DIFF}_seed${SEED}_${HTAG}.json
  local CMD="0.5"; [ "$TERRAIN" = "parkour" ] && CMD="0.3"
  local PY=sim2sim/deploy_mujoco.py; [ "$KIND" = "student" ] && PY=sim2sim/deploy_mujoco_student.py
  echo "=== MJ ${LABEL} ${TERRAIN} fric=${FRIC} (expect ${EXPECT}) ===" | tee -a "$LOG"
  conda activate env_alp_mj
  python "$PY" --jit "$JIT" --xml "$XML" --terrain_meta "$META" \
    --parkour --cmd_vel ${CMD} --no_viewer --duration 20 \
    --friction ${FRIC} --record /tmp/smoke_mj.mp4 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

run_il() {
  local LABEL=$1 TERRAIN=$2 FRIC=$3 EXPECT=$4
  local CKPT_INFO=$(bash -c "source sim2sim/fricsweep/_lib.sh; resolve_ckpt $LABEL")
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$CKPT_INFO"
  local CMD="0.5"; [ "$TERRAIN" = "parkour" ] && CMD="0.3"
  local IL_EXTRA=""; [ "$KIND" = "student" ] && IL_EXTRA="--pure_encoder"
  echo "=== IL ${LABEL} ${TERRAIN} fric=${FRIC} (expect ${EXPECT}) ===" | tee -a "$LOG"
  conda activate env_alp
  python scripts/rsl_rl/record_isaaclab.py \
    --task "$IL_TASK" --checkpoint "$CKPT" \
    --num_envs 1 --headless \
    --terrain ${TERRAIN} --difficulty ${DIFF} --no_noise \
    --cmd_vel ${CMD} --terrain_seed ${SEED} --n_steps 1000 \
    --friction ${FRIC} ${IL_EXTRA} \
    --out_dir /tmp/smoke_il --tag smoke_${TERRAIN}_${FRIC} 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

mkdir -p /tmp/smoke_il

# MJ smoke: teacher 50k
run_mj teacher_50k parkour 1.0 "pass"
run_mj teacher_50k parkour 0.4 "fall"
run_mj teacher_50k parkour_gap 1.0 "pass"

# IL smoke: teacher 50k
run_il teacher_50k parkour 1.0 "pass"
run_il teacher_50k parkour_hurdle 1.0 "pass"

# IL smoke: student 50k (previously fixed case)
run_il student_50k parkour_hurdle 1.0 "pass"

echo "SMOKE_DONE" | tee -a "$LOG"
