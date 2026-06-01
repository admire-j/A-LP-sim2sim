#!/usr/bin/env bash
# Auto-generated thin wrapper. Runs MJ phase for ckpt label 'student_50k' (48 videos).
set -uo pipefail
source "$(dirname "$0")/_lib.sh"
run_phase student_50k mj
