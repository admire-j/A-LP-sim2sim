# Attribution & Third-Party Licenses

This repository is a fork that builds on several open-source components. Each
component retains its original license. This file documents where each part
came from.

## Added work in this fork

- The **sim2sim pipeline** (IsaacLab → MuJoCo deployment, terrain alignment,
  per-box scene building, evaluation harness) under `sim2sim/`, and the export
  scripts `scripts/rsl_rl/export_for_sim2sim.py` /
  `scripts/rsl_rl/export_student_for_sim2sim.py`, are authored by the fork
  maintainer (2025–2026).

## Upstream base

- **Isaaclab_Parkour** — Sangbaek Park (GitHub: `CAI23sbP/Isaaclab_Parkour`).
  This repository is a fork of that project. See the root `LICENSE` and the
  citation block in `README.md`.

## Frameworks & methods

- **Isaac Lab / Orbit** — The Isaac Lab Project Developers. BSD-3-Clause
  (see `SPDX-License-Identifier` headers in `parkour_tasks/` and
  `parkour_isaaclab/`). Cite: Mittal et al., "Orbit: A Unified Simulation
  Framework for Interactive Robot Learning Environments", IEEE RA-L, 2023.
- **Extreme Parkour** — Cheng, Shi, Agarwal, Pathak, arXiv:2309.14341 (2023).
  The teacher/student parkour method reproduced here.
- **rsl_rl** — ETH Robotic Systems Lab (PPO / distillation training library),
  BSD-3-Clause.

## Robot model / assets

- **Unitree Go2 MJCF** under
  `sim2sim/assets/mujoco_menagerie/unitree_go2/` — derived from MuJoCo
  Menagerie. Copyright Unitree Robotics (HangZhou YuShu Technology Co., Ltd.),
  BSD-3-Clause. See that folder's own `LICENSE`.

## Model weights

- The committed `sim2sim/artifacts/*.pt` bundles are TorchScript exports of
  policies trained with this repository's code. They inherit this repository's
  license.

## License of this repository

- See the root `LICENSE` file. BSD-3-Clause upstream components are compatible
  as inputs to this distribution; downstream users must honor the root
  `LICENSE` terms for the combined work.
