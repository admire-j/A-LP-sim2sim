#!/usr/bin/env bash
# Shared library for 10-split fricsweep batch.
# Sourced by per-(label, phase) thin scripts. Don't run directly.
#
# Usage in thin script:
#   source "$(dirname "$0")/_lib.sh"
#   run_phase teacher_50k mj
#   run_phase teacher_50k il

set -uo pipefail

# Always run from project root so relative paths work.
ALP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel)"
cd "$ALP_ROOT"

# === Constants ===
TERRAINS=(parkour parkour_hurdle parkour_step parkour_gap)
FRICTIONS=(0.4 0.7 1.0 1.3 1.6 1.9)
JRESETS=(clean noisy)
DIFFICULTY=0.6
SEED=42
DURATION=20
N_STEPS=1000
TAG_DATE=${TAG_DATE:-$(date +%Y-%m-%d)}

# === Resolvers ===

# Output: CKPT|JIT|KIND|IL_TASK on one line
resolve_ckpt() {
  case "$1" in
    teacher_50k)
      echo "logs/rsl_rl/unitree_go2_parkour/teacher_50k/model_49999.pt|sim2sim/artifacts/teacher_deploy_50k.pt|teacher|Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0" ;;
    teacher_10k_baseline)
      echo "sim2sim/ckpts/teacher_baseline_10k/model.pt|sim2sim/artifacts/teacher_deploy_10k_baseline.pt|teacher|Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0" ;;
    student_50k)
      echo "sim2sim/ckpts/student_play_50k/model.pt|sim2sim/artifacts/student_deploy_50k.pt|student|Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0" ;;
    student_10k_baseline)
      echo "sim2sim/ckpts/student_baseline_10k/model.pt|sim2sim/artifacts/student_deploy_baseline_10k.pt|student|Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0" ;;
    student_10k_a4)
      echo "sim2sim/ckpts/student_a4_cosine_10k/model.pt|sim2sim/artifacts/student_deploy_a4_cosine_10k.pt|student|Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0" ;;
    *)
      echo "UNKNOWN_LABEL"; return 1 ;;
  esac
}

cmd_for_terrain() {
  case "$1" in parkour) echo "0.3" ;; *) echo "0.5" ;; esac
}

htag_for_kind() {
  if [ "$1" = "teacher" ]; then echo "h0.08"; else echo "h0.10"; fi
}

mj_runner_for_kind() {
  if [ "$1" = "teacher" ]; then
    echo "sim2sim/deploy_mujoco.py"
  else
    echo "sim2sim/deploy_mujoco_student.py"
  fi
}

xml_for_terrain_htag() {
  local T=$1 H=$2
  if [ "$T" = "parkour" ]; then
    echo "sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_d${DIFFICULTY}_${H}_perstone_v2.xml"
  else
    echo "sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_${T}_d${DIFFICULTY}_${H}_perbox.xml"
  fi
}

# Pre-record audit gate: runs L1+L2 audit on all 4 dumps for given KIND's hscale.
# Aborts if any dump is missing or audit script crashes (exit != 0). Cosmetic
# warnings (e.g. hurdle/gap //2 odd-cell) print but don't block — they're known.
# Audit runs in env_alp_mj (only needs Python stdlib, no Isaac/torch).
_audit_dumps_for_kind() {
  local KIND=$1
  local HTAG=$(htag_for_kind "$KIND")
  local FAILED=0 T DUMP
  echo "=== audit gate: 4 dumps for ${KIND} (${HTAG}) ==="
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate env_alp_mj
  for T in "${TERRAINS[@]}"; do
    DUMP=sim2sim/artifacts/terrain_dumps/${T}_d${DIFFICULTY}_seed${SEED}_${HTAG}.json
    if [ ! -f "$DUMP" ]; then
      echo "  ❌ ${T} ${HTAG} MISSING: $DUMP"
      FAILED=$((FAILED+1))
      continue
    fi
    if ! python sim2sim/audit_terrain_alignment.py "$DUMP" > /dev/null 2>&1; then
      echo "  ❌ ${T} ${HTAG} AUDIT FAILED: $DUMP"
      FAILED=$((FAILED+1))
    else
      echo "  ✅ ${T} ${HTAG}"
    fi
  done
  if [ "$FAILED" -gt 0 ]; then
    echo "audit gate: ${FAILED} failure(s), aborting before recording"
    return 1
  fi
  echo "audit gate: 4/4 dumps OK"
}

# Parse [metric] line and append a TSV row.
_append_metric() {
  local LOG=$1 T=$2 FRIC=$3 JR=$4 M=$5
  local GOAL FALL FX FZ PEAK PROG MINZ STRICT PHYS GDONE
  GOAL=$(echo "$M" | sed -n 's/.*max_goal_idx=\([-0-9]*\)\(\/[0-9]*\)\? .*/\1/p')
  FALL=$(echo "$M" | sed -n 's/.*fall_step=\(-\?[0-9]*\) .*/\1/p')
  FX=$(echo "$M" | sed -n 's/.*final_x=\([+-]\?[0-9.]*\) .*/\1/p')
  FZ=$(echo "$M" | sed -n 's/.*final_z=\([+-]\?[0-9.]*\) .*/\1/p')
  PEAK=$(echo "$M" | sed -n 's/.*peak_x_alive=\([+-]\?[0-9.]*\) .*/\1/p')
  PROG=$(echo "$M" | sed -n 's/.*progress=\([-0-9.]*\) .*/\1/p')
  MINZ=$(echo "$M" | sed -n 's/.*min_z=\([+-]\?[0-9.]*\) .*/\1/p')
  STRICT=$(echo "$M" | sed -n 's/.*strict_pass=\([01]\) .*/\1/p')
  PHYS=$(echo "$M" | sed -n 's/.*phys_pass=\([01]\) .*/\1/p')
  GDONE=$(echo "$M" | sed -n 's/.*goal_completed=\([01]\) .*/\1/p')
  # Backward-compat: if goal_completed missing in [metric] (older runs), derive
  # from max_goal == 7 (n_goals=8 invariant for all 4 parkour terrains).
  [ -z "$GDONE" ] && GDONE=$([ "$GOAL" = "7" ] && echo "1" || echo "0")
  echo -e "${T}\t${FRIC}\t${JR}\t${GOAL}\t${FALL}\t${FX}\t${FZ}\t${PEAK}\t${PROG}\t${MINZ}\t${STRICT}\t${PHYS}\t${GDONE}" >> "${LOG}"
}

# === Phases ===

run_mj_phase() {
  local LABEL=$1
  local R=$(resolve_ckpt "$LABEL")
  if [ "$R" = "UNKNOWN_LABEL" ]; then echo "unknown label: $LABEL"; return 1; fi
  local CKPT JIT KIND IL_TASK
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$R"
  local HTAG=$(htag_for_kind "$KIND")
  local TAG=${TAG_DATE}_fricsweep_${LABEL}
  local MJ_DIR=sim2sim/viz/videos/mujoco_${KIND}_parkour/${TAG}
  mkdir -p "${MJ_DIR}"
  local MJ_LOG=${MJ_DIR}/${TAG}.tsv
  echo -e "terrain\tfric\tjreset\tmax_goal\tfall_step\tfinal_x\tfinal_z\tpeak_x\tprogress\tmin_z\tstrict\tphys\tgoal_done" > "${MJ_LOG}"

  _audit_dumps_for_kind "$KIND" || return 1

  echo "=== MJ phase: ${LABEL} (${KIND}, ${HTAG}) ==="
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate env_alp_mj

  local MJ_PY=$(mj_runner_for_kind "$KIND")
  local T XML META CMD FRIC JR OUT JR_FLAG LOG M
  for T in "${TERRAINS[@]}"; do
    XML=$(xml_for_terrain_htag "$T" "$HTAG")
    META=sim2sim/artifacts/terrain_dumps/${T}_d${DIFFICULTY}_seed${SEED}_${HTAG}.json
    CMD=$(cmd_for_terrain "$T")
    for FRIC in "${FRICTIONS[@]}"; do
      for JR in "${JRESETS[@]}"; do
        OUT=${MJ_DIR}/${T}_fric${FRIC}_jreset${JR}.mp4
        JR_FLAG=$([ "$JR" = "noisy" ] && echo "--jreset_noisy" || echo "")
        echo "[MJ ${LABEL}] ${T} fric=${FRIC} jr=${JR} cmd=${CMD}"
        LOG=$(python "${MJ_PY}" \
          --jit "${JIT}" --xml "${XML}" --terrain_meta "${META}" \
          --parkour --cmd_vel ${CMD} --no_viewer --duration ${DURATION} \
          --friction ${FRIC} ${JR_FLAG} --record "${OUT}" 2>&1 | tail -5)
        M=$(echo "${LOG}" | grep "\[metric\]")
        echo "  ${M}"
        _append_metric "${MJ_LOG}" "${T}" "${FRIC}" "${JR}" "${M}"
      done
    done
  done
  echo "FRICSWEEP_MJ_${LABEL}_DONE — output: ${MJ_DIR}"
}

run_il_phase() {
  local LABEL=$1
  local R=$(resolve_ckpt "$LABEL")
  if [ "$R" = "UNKNOWN_LABEL" ]; then echo "unknown label: $LABEL"; return 1; fi
  local CKPT JIT KIND IL_TASK
  IFS='|' read -r CKPT JIT KIND IL_TASK <<< "$R"
  local TAG=${TAG_DATE}_fricsweep_${LABEL}
  local IL_DIR=sim2sim/viz/videos/isaaclab_${KIND}_parkour/${TAG}
  mkdir -p "${IL_DIR}"
  local IL_LOG=${IL_DIR}/${TAG}.tsv
  echo -e "terrain\tfric\tjreset\tmax_goal\tfall_step\tfinal_x\tfinal_z\tpeak_x\tprogress\tmin_z\tstrict\tphys\tgoal_done" > "${IL_LOG}"

  _audit_dumps_for_kind "$KIND" || return 1

  echo "=== IL phase: ${LABEL} (${KIND}) ==="
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate env_alp

  local IL_EXTRA=""
  if [ "$KIND" = "student" ]; then IL_EXTRA="--pure_encoder"; fi

  local T CMD FRIC JR JR_FLAG LOG M
  for T in "${TERRAINS[@]}"; do
    CMD=$(cmd_for_terrain "$T")
    for FRIC in "${FRICTIONS[@]}"; do
      for JR in "${JRESETS[@]}"; do
        JR_FLAG=$([ "$JR" = "noisy" ] && echo "--jreset_noisy" || echo "")
        echo "[IL ${LABEL}] ${T} fric=${FRIC} jr=${JR} cmd=${CMD}"
        LOG=$(python scripts/rsl_rl/record_isaaclab.py \
          --task "${IL_TASK}" --checkpoint "${CKPT}" \
          --num_envs 1 --headless \
          --terrain ${T} --difficulty ${DIFFICULTY} --no_noise \
          --cmd_vel ${CMD} --terrain_seed ${SEED} --n_steps ${N_STEPS} \
          --friction ${FRIC} ${JR_FLAG} ${IL_EXTRA} \
          --out_dir "${IL_DIR}" --tag ${T}_fric${FRIC}_jreset${JR} 2>&1)
        M=$(echo "${LOG}" | grep "\[metric\]")
        echo "  ${M}"
        _append_metric "${IL_LOG}" "${T}" "${FRIC}" "${JR}" "${M}"
      done
    done
  done
  echo "FRICSWEEP_IL_${LABEL}_DONE — output: ${IL_DIR}"
}

# Dispatch entry: run_phase <LABEL> <mj|il>
run_phase() {
  local LABEL=$1 PHASE=$2
  case "$PHASE" in
    mj) run_mj_phase "$LABEL" ;;
    il) run_il_phase "$LABEL" ;;
    *) echo "phase must be mj or il"; return 1 ;;
  esac
}
