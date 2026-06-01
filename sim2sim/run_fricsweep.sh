#!/usr/bin/env bash
# Parameterized fricsweep batch runner.
# Usage: bash run_fricsweep.sh <ckpt_label>
# ckpt_label ∈ {teacher_50k, teacher_10k_baseline, student_50k, student_10k_baseline, student_10k_a4}

set -uo pipefail
LABEL=${1:?"missing ckpt_label"}
# Resolve repo root from this script's location (portable; replaces hardcoded path).
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

# === Resolve ckpt + JIT + task per label ===
case "${LABEL}" in
  teacher_50k)
    CKPT=logs/rsl_rl/unitree_go2_parkour/teacher_50k/model_49999.pt
    JIT=sim2sim/artifacts/teacher_deploy_50k.pt
    KIND=teacher; IL_TASK=Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0
    ;;
  teacher_10k_baseline)
    CKPT=sim2sim/ckpts/teacher_baseline_10k/model.pt
    JIT=sim2sim/artifacts/teacher_deploy_10k_baseline.pt
    KIND=teacher; IL_TASK=Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0
    ;;
  student_50k)
    CKPT=sim2sim/ckpts/student_play_50k/model.pt
    JIT=sim2sim/artifacts/student_deploy_50k.pt
    KIND=student; IL_TASK=Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0
    ;;
  student_10k_baseline)
    CKPT=sim2sim/ckpts/student_baseline_10k/model.pt
    JIT=sim2sim/artifacts/student_deploy_baseline_10k.pt
    KIND=student; IL_TASK=Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0
    ;;
  student_10k_a4)
    CKPT=sim2sim/ckpts/student_a4_cosine_10k/model.pt
    JIT=sim2sim/artifacts/student_deploy_a4_cosine_10k.pt
    KIND=student; IL_TASK=Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0
    ;;
  *)
    echo "unknown label: ${LABEL}"; exit 1 ;;
esac

# === Output dirs ===
TAG=2026-04-30_fricsweep_${LABEL}
MJ_DIR=sim2sim/viz/videos/mujoco_${KIND}_parkour/${TAG}
IL_DIR=sim2sim/viz/videos/isaaclab_${KIND}_parkour/${TAG}
mkdir -p "${MJ_DIR}" "${IL_DIR}"

MJ_LOG=${MJ_DIR}/metrics.tsv
IL_LOG=${IL_DIR}/metrics.tsv
echo -e "terrain\tfric\tjreset\tmax_goal\tfall_step\tfinal_x\tfinal_z\tpeak_x\tprogress\tmin_z\tstrict\tphys" > "${MJ_LOG}"
echo -e "terrain\tfric\tjreset\tmax_goal\tfall_step\tfinal_x\tfinal_z\tpeak_x\tprogress\tmin_z\tstrict\tphys" > "${IL_LOG}"

# MJ XML and terrain_meta dump are selected per KIND (teacher vs student) because
# teacher trains at hscale=0.08 and student at hscale=0.10 (see parkour_student_cfg.py:20,24).
# Using h0.08 XML for student deployment introduced a sim2sim geometry mismatch
# where, e.g., hurdle flat-top widens from 0.10m (training) to 0.24m (deployment).
if [ "${KIND}" = "teacher" ]; then
  HTAG=h0.08
else
  HTAG=h0.10
fi

declare -A MJ_XML=(
  [parkour]="sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_d0.6_${HTAG}_perstone_v2.xml"
  [parkour_hurdle]="sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_hurdle_d0.6_${HTAG}_perbox.xml"
  [parkour_step]="sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_step_d0.6_${HTAG}_perbox.xml"
  [parkour_gap]="sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_gap_d0.6_${HTAG}_perbox.xml"
)
TERRAINS=(parkour parkour_hurdle parkour_step parkour_gap)
FRICTIONS=(0.4 0.7 1.0 1.3 1.6 1.9)
JRESETS=(clean noisy)

cmd_for_terrain() {
  case "$1" in
    parkour) echo "0.3" ;;
    *) echo "0.5" ;;
  esac
}

mj_runner() {
  if [ "${KIND}" = "teacher" ]; then echo "sim2sim/deploy_mujoco.py"
  else echo "sim2sim/deploy_mujoco_student.py"
  fi
}

# ============ MJ phase ============
echo "=== MJ phase: ${LABEL} ==="
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate env_alp_mj

MJ_PY=$(mj_runner)
for T in "${TERRAINS[@]}"; do
  XML=${MJ_XML[${T}]}
  META=sim2sim/artifacts/terrain_dumps/${T}_d0.6_seed42_${HTAG}.json
  CMD=$(cmd_for_terrain "${T}")
  for FRIC in "${FRICTIONS[@]}"; do
    for JR in "${JRESETS[@]}"; do
      OUT=${MJ_DIR}/${T}_fric${FRIC}_jreset${JR}.mp4
      JR_FLAG=$([ "${JR}" = "noisy" ] && echo "--jreset_noisy" || echo "")
      echo "[MJ ${LABEL}] ${T} fric=${FRIC} jr=${JR} cmd=${CMD}"
      LOG=$(python "${MJ_PY}" \
        --jit "${JIT}" --xml "${XML}" --terrain_meta "${META}" \
        --parkour --cmd_vel ${CMD} --no_viewer --duration 20 \
        --friction ${FRIC} ${JR_FLAG} --record "${OUT}" 2>&1 | tail -5)
      M=$(echo "${LOG}" | grep "\[metric\]")
      echo "  ${M}"
      GOAL=$(echo "${M}" | sed -n 's/.*max_goal_idx=\([0-9]*\)\/.*/\1/p')
      FALL=$(echo "${M}" | sed -n 's/.*fall_step=\(-\?[0-9]*\) .*/\1/p')
      FX=$(echo "${M}" | sed -n 's/.*final_x=\([+-]\?[0-9.]*\) .*/\1/p')
      FZ=$(echo "${M}" | sed -n 's/.*final_z=\([+-]\?[0-9.]*\) .*/\1/p')
      PEAK=$(echo "${M}" | sed -n 's/.*peak_x_alive=\([+-]\?[0-9.]*\) .*/\1/p')
      PROG=$(echo "${M}" | sed -n 's/.*progress=\([0-9.]*\) .*/\1/p')
      MINZ=$(echo "${M}" | sed -n 's/.*min_z=\([+-]\?[0-9.]*\) .*/\1/p')
      STRICT=$(echo "${M}" | sed -n 's/.*strict_pass=\([01]\) .*/\1/p')
      PHYS=$(echo "${M}" | sed -n 's/.*phys_pass=\([01]\).*/\1/p')
      echo -e "${T}\t${FRIC}\t${JR}\t${GOAL}\t${FALL}\t${FX}\t${FZ}\t${PEAK}\t${PROG}\t${MINZ}\t${STRICT}\t${PHYS}" >> "${MJ_LOG}"
    done
  done
done

# ============ IL phase ============
echo
echo "=== IL phase: ${LABEL} ==="
conda activate env_alp

IL_EXTRA=""
if [ "${KIND}" = "student" ]; then IL_EXTRA="--pure_encoder"; fi

for T in "${TERRAINS[@]}"; do
  CMD=$(cmd_for_terrain "${T}")
  for FRIC in "${FRICTIONS[@]}"; do
    for JR in "${JRESETS[@]}"; do
      JR_FLAG=$([ "${JR}" = "noisy" ] && echo "--jreset_noisy" || echo "")
      echo "[IL ${LABEL}] ${T} fric=${FRIC} jr=${JR} cmd=${CMD}"
      LOG=$(python scripts/rsl_rl/record_isaaclab.py \
        --task "${IL_TASK}" --checkpoint "${CKPT}" \
        --num_envs 1 --headless \
        --terrain ${T} --difficulty 0.6 --no_noise \
        --cmd_vel ${CMD} --terrain_seed 42 --n_steps 1000 \
        --friction ${FRIC} ${JR_FLAG} ${IL_EXTRA} \
        --out_dir "${IL_DIR}" --tag ${T}_fric${FRIC}_jreset${JR} 2>&1)
      M=$(echo "${LOG}" | grep "\[metric\]")
      echo "  ${M}"
      GOAL=$(echo "${M}" | sed -n 's/.*max_goal_idx=\([-0-9]*\) .*/\1/p')
      FX=$(echo "${M}" | sed -n 's/.*final_x=\([+-]\?[0-9.]*\) .*/\1/p')
      FZ=$(echo "${M}" | sed -n 's/.*final_z=\([+-]\?[0-9.]*\) .*/\1/p')
      PEAK=$(echo "${M}" | sed -n 's/.*peak_x_alive=\([+-]\?[0-9.]*\) .*/\1/p')
      PROG=$(echo "${M}" | sed -n 's/.*progress=\([-0-9.]*\) .*/\1/p')
      MINZ=$(echo "${M}" | sed -n 's/.*min_z=\([+-]\?[0-9.]*\) .*/\1/p')
      FALL=$(echo "${M}" | sed -n 's/.*fall_step=\(-\?[0-9]*\) .*/\1/p')
      STRICT=$(echo "${M}" | sed -n 's/.*strict_pass=\([01]\) .*/\1/p')
      PHYS=$(echo "${M}" | sed -n 's/.*phys_pass=\([01]\).*/\1/p')
      echo -e "${T}\t${FRIC}\t${JR}\t${GOAL}\t${FALL}\t${FX}\t${FZ}\t${PEAK}\t${PROG}\t${MINZ}\t${STRICT}\t${PHYS}" >> "${IL_LOG}"
    done
  done
done

echo "FRICSWEEP_${LABEL}_DONE"
