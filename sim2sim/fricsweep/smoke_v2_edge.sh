#!/usr/bin/env bash
# Edge-case smoke for v2 metric: stress tilt detection + FALL_Z=-0.15 boundary.
set -uo pipefail
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

LOG=/tmp/smoke_v2_edge.log
> "$LOG"

source "$(conda info --base)/etc/profile.d/conda.sh"

DIFF=0.6
SEED=42

run_mj() {
  local LABEL=$1 TERRAIN=$2 FRIC=$3 NOTE=$4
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
  echo "=== MJ ${LABEL} ${TERRAIN} fric=${FRIC} (${NOTE}) ===" | tee -a "$LOG"
  conda activate env_alp_mj
  python "$PY" --jit "$JIT" --xml "$XML" --terrain_meta "$META" \
    --parkour --cmd_vel ${CMD} --no_viewer --duration 20 \
    --friction ${FRIC} --record /tmp/smoke_mj_e.mp4 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

run_il() {
  local LABEL=$1 TERRAIN=$2 FRIC=$3 NOTE=$4
  local CKPT_INFO=$(bash -c "source sim2sim/fricsweep/_lib.sh; resolve_ckpt $LABEL")
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$CKPT_INFO"
  local CMD="0.5"; [ "$TERRAIN" = "parkour" ] && CMD="0.3"
  local IL_EXTRA=""; [ "$KIND" = "student" ] && IL_EXTRA="--pure_encoder"
  echo "=== IL ${LABEL} ${TERRAIN} fric=${FRIC} (${NOTE}) ===" | tee -a "$LOG"
  conda activate env_alp
  python scripts/rsl_rl/record_isaaclab.py \
    --task "$IL_TASK" --checkpoint "$CKPT" \
    --num_envs 1 --headless \
    --terrain ${TERRAIN} --difficulty ${DIFF} --no_noise \
    --cmd_vel ${CMD} --terrain_seed ${SEED} --n_steps 1000 \
    --friction ${FRIC} ${IL_EXTRA} \
    --out_dir /tmp/smoke_il_e --tag e_${TERRAIN}_${FRIC} 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

mkdir -p /tmp/smoke_il_e

# 1. step 跳跃 pitch 不应误报
run_il student_50k parkour_step 1.0 "step jump pitch should NOT false-trigger fall"

# 2. 低 fric gap 测 FALL_Z=-0.15 边界 (可能站坑底)
run_mj teacher_50k parkour_gap 0.4 "low fric gap, may stand-in-pit, expect fall caught"

# 3. 旧数据矛盾 case
run_il student_10k_baseline parkour_gap 0.7 "old data: strict=0 phys=1 contradiction, expect self-consistent now"

echo "SMOKE_EDGE_DONE" | tee -a "$LOG"
