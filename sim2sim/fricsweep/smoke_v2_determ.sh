#!/usr/bin/env bash
# Determinism + tilt-positive + multi-episode test.
# 1. Same case run twice → identical metric (deterministic check)
# 2. Low-fric case → likely to tip → tilt fall trigger
# 3. Long stuck case → high n_episodes
set -uo pipefail
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

LOG=/tmp/smoke_v2_determ.log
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
    --out_dir /tmp/smoke_il_d --tag d_${TAG} 2>&1 | grep "\[metric\]" | tee -a "$LOG"
}

mkdir -p /tmp/smoke_il_d

# Determinism: same case twice, expect identical
run_il teacher_50k parkour 1.0 "deterministic check run 1" run1
run_il teacher_50k parkour 1.0 "deterministic check run 2" run2

# Tilt trigger candidate: MJ-style failures don't apply to IL but parkour fric=0.4
# might tip robot. Worth testing.
run_il teacher_50k parkour 0.4 "low fric IL teacher, expect possible tilt" lowfric

# Multi-episode case: a4 student is known weak → many auto-resets
run_il student_10k_a4 parkour_hurdle 1.0 "weak student, expect n_episodes high" weak1
run_il student_10k_a4 parkour_gap 1.0 "weak student gap" weak2

echo "DETERM_DONE" | tee -a "$LOG"
