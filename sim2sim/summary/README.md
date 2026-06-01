---
title: A-LP sim2sim — quick reference index
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim)
---

# A-LP sim2sim — quick reference

Task-oriented cheat sheets for running and debugging the IsaacLab → MuJoCo
sim2sim pipeline. Self-contained — read top-down, or jump by task.

> ⚠️ The pass-rate numbers below are a **snapshot** from a 2026-05-04 480-case
> friction sweep (metric v3). Re-run the fricsweep harness to refresh them after
> any code/config change.

## Read order

1. **[CHEAT_SHEET.md](CHEAT_SHEET.md)** ⭐ — one page: baseline pass rates, the 5
   constants you must not get wrong, the metric formula, 8 deploy red-lines,
   per-terrain pass rates, common bug signatures, and the batch command chain.
2. **[01_alignment_dimensions_and_metric.md](01_alignment_dimensions_and_metric.md)**
   — the alignment dimensions + the v3 pass metric (formula + landing-x derivation).
3. **[02_debug_decision_tree.md](02_debug_decision_tree.md)** — "MJ fails / IL≠MJ"
   root-cause decision tree + the 5 silent-bug classes.
4. **[03_pre_deploy_checklist.md](03_pre_deploy_checklist.md)** — hard gates to run
   before any batch, the red-line table, and JIT re-export triggers.
5. **[04_cross_terrain_quirks.md](04_cross_terrain_quirks.md)** — per-terrain geometry
   quirks (step / hurdle / gap / stones) and why pass rates differ.
6. **[05_student_depth_pipeline.md](05_student_depth_pipeline.md)** — the student
   depth render → encoder pipeline (8 steps), the camera-quat truth, 5 red-lines.

## Current baseline (2026-05-04, 480-case sweep, metric v3)

| sim | pass / 240 | rate | note |
|---|---:|---:|---|
| 🟢 IsaacLab | 236/240 | 98% | training side — the sim2sim ground truth |
| 🔴 MuJoCo | 84/240 | 35% | the sim2sim target — main battleground |

Strongest checkpoint (MuJoCo): `teacher_50k = 42/48 (88%)`.

## Related in this repo

- Architecture + train/deploy asymmetries → [`../../docs/PIPELINE.md`](../../docs/PIPELINE.md)
- Metric field contract + TSV schema → [`../../docs/fricsweep_metric_spec.md`](../../docs/fricsweep_metric_spec.md)
- Deploy entry points → [`../deploy_mujoco.py`](../deploy_mujoco.py), [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py)
- Batch eval harness → [`../fricsweep/`](../fricsweep/)

## Metric in one line (v3)

`pass = goal_done OR progress >= 0.86`, where `progress = peak_x_alive_local / course_len`,
spawn is the origin, `ALIVE_Z = -0.15`, falls are not counted. `0.86` ≈ "cleared the
last obstacle". See [`01 §1 + §3.5`](01_alignment_dimensions_and_metric.md) for the full formula.
