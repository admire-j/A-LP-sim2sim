# Isaaclab_Parkour

Isaaclab based Parkour locomotion 

Base model: [Extreme-Parkour](https://extreme-parkour.github.io/)

https://github.com/user-attachments/assets/aa9f7ece-83c1-404f-be50-6ae6a3ba3530


## 🧭 What's in this repo (orientation)

This is a fork of [Isaaclab_Parkour](https://github.com/CAI23sbP/Isaaclab_Parkour)
that adds a complete **IsaacLab → MuJoCo sim2sim** pipeline (teacher + student
deployment, terrain alignment, and an evaluation harness).

**Map**

| Path | What it is |
|---|---|
| `parkour_isaaclab/`, `parkour_tasks/` | Training side — env, observations, rewards, task configs (Isaac Lab extension) |
| `scripts/rsl_rl/` | Train / play / export policies |
| `sim2sim/` | **The sim2sim work** — MuJoCo deploy, terrain build/audit, eval harness, pre-exported policy bundles |
| `docs/PIPELINE.md` | Architecture: train→deploy data flow + the 14 train/deploy asymmetries |
| `ATTRIBUTION.md` | Components, sources, and licenses |

**Two environments**: training/export needs the full Isaac Lab stack; MuJoCo
deployment is lightweight (`pip install -r sim2sim/requirements_deploy.txt`) and
runs the committed `.pt` bundles standalone — no Isaac Lab needed.

**Where to start**

1. Run a policy in MuJoCo → [Sim2Sim section](#sim2sim-isaaclab--mujoco-unitree-go2-parkour) below
2. Understand the pipeline → [`docs/PIPELINE.md`](docs/PIPELINE.md)
3. Quick-reference / debugging cheat sheets → [`sim2sim/summary/`](sim2sim/summary/)


## How to install 

```
cd IsaacLab ## going to IsaacLab
```

```
https://github.com/admire-j/A-LP-sim2sim.git ## cloning this repo
```

```
cd Isaaclab_Parkour && pip3 install -e .
```

```
cd parkour_tasks && pip3 install -e .
```

## How to train policies

### 1.1. Training Teacher Policy

```
python scripts/rsl_rl/train.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-v0 --seed 1 --headless
```

### 1.2. Training Student Policy

```
python scripts/rsl_rl/train.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-v0 --seed 1 --headless
```

## How to play your policy 

### 2.1. Pretrained Teacher Policy 

Download Teacher Policy by this [link](https://drive.google.com/file/d/1JtGzwkBixDHUWD_npz2Codc82tsaec_w/view?usp=sharing)


### 2.2. Playing Teacher Policy 

```
python scripts/rsl_rl/play.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 --num_envs 16
```

[Screencast from 2025년 08월 16일 12시 43분 38초.webm](https://github.com/user-attachments/assets/ff1f58db-2439-449c-b596-5a047c526f1f)


### 2.3. Evaluation Teacher Policy

```
python scripts/rsl_rl/evaluation.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0 
```

### 3.1 Pretrained Student Policy 

Download Student Policy by this [link](https://drive.google.com/file/d/1qter_3JZgbBcpUnTmTrexKnle7sUpDVe/view?usp=sharing)

### 3.2. Playing Student Policy 

```
python scripts/rsl_rl/play.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Play-v0 --num_envs 16
```

https://github.com/user-attachments/assets/82a5cecb-ffbf-4a46-8504-79188a147c40


### 3.3. Evaluation Student Policy

```
python scripts/rsl_rl/evaluation.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0 
```

## How to deploy in IsaacLab

[Screencast from 2025년 08월 20일 18시 55분 01초.webm](https://github.com/user-attachments/assets/4fb1ba4b-1780-49b0-a739-bff0b95d9b66)

### 4.1. Deployment Teacher Policy 

```
python scripts/rsl_rl/demo.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 
```


### 4.2. Deployment Student Policy 

```
python scripts/rsl_rl/demo.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Play-v0 
```

## Testing your modules

```
cd parkour_test/ ## You can test your modules in here
```

## Visualize Control (ParkourViewportCameraController)

```
press 1 or 2: Going to environment

press 8: camera forward    

press 4: camera leftward   

press 6: camera rightward   

press 5: camera backward

press 0: Use free camera (can use mouse)

press 1: Not use free camera (default)
```


## Sim2Sim: IsaacLab → MuJoCo (Unitree Go2 parkour)

This fork adds a full **IsaacLab → MuJoCo** sim2sim pipeline for both the teacher and
student policies, with terrain-aligned parkour scenes and an evaluation harness.

**Deployment is fully standalone** — the MuJoCo deploy scripts import only
`torch / mujoco / numpy / yaml`, no repo or IsaacLab code. Once a policy is exported to a
TorchScript bundle you do **not** need the training environment to run it.

### Environment (deploy only — lightweight, no IsaacLab)

```bash
conda create -n alp_mj python=3.10 -y && conda activate alp_mj
pip install -r sim2sim/requirements_deploy.txt
```

### Pre-exported policy bundles (committed under `sim2sim/artifacts/`)

| file | what |
|---|---|
| `teacher_deploy.pt` | teacher JIT bundle (normalizer + estimator + actor) |
| `student_deploy.pt` | student JIT bundle (+ depth-encoder GRU) |
| `deploy_cfg.yaml`   | robot params, control limits, obs / heightmap config |

The `*_50k` / `*_10k_baseline` / `*_a4_cosine_10k` files are alternate training
checkpoints kept for comparison.

### Run the teacher in MuJoCo

```bash
# flat ground at 0.5 m/s (headless; prints steady-state metrics)
python sim2sim/deploy_mujoco.py --cmd_vel 0.5 --no_viewer --duration 10

# parkour terrain (gap) + record a video
python sim2sim/deploy_mujoco.py --parkour \
  --xml sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_gap_d0.6_h0.08_perbox.xml \
  --terrain_meta sim2sim/artifacts/terrain_dumps/parkour_gap_d0.6_seed42_h0.08.json \
  --cmd_vel 0.5 --no_viewer --duration 20 --record /tmp/teacher_gap.mp4
```

### Run the student (depth-encoder) in MuJoCo

```bash
python sim2sim/deploy_mujoco_student.py --cmd_vel 0.5 --no_viewer --duration 10
```

The student renders a depth image, encodes it every 5 control steps, and resets its GRU
state on episode boundaries automatically. For obstacle terrains use the same
`--parkour --xml --terrain_meta` flags as the teacher, but pick the `h0.10` scene/dump
variants — the student trains at heightfield scale 0.10 vs the teacher's 0.08.

### Re-export a bundle from a trained checkpoint (needs IsaacLab / training env)

```bash
python scripts/rsl_rl/export_for_sim2sim.py \
  --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 \
  --num_envs 1 --headless --checkpoint <path/to/model.pt>
# -> sim2sim/artifacts/{teacher_deploy.pt, deploy_cfg.yaml}
# student equivalent: scripts/rsl_rl/export_student_for_sim2sim.py
```

### Batch evaluation & metric spec

- Friction × terrain sweep harness: `sim2sim/fricsweep/` (see `sim2sim/fricsweep/README.md`).
  The MuJoCo phase runs in the deploy env; the IsaacLab phase needs the training env.
- Pass/fail metric definitions (`strict_pass` / `phys_pass`, `[metric]` line format, TSV
  schema): `docs/fricsweep_metric_spec.md`.
- Terrain alignment (IsaacLab heightfield ↔ MuJoCo per-box) audit & playbook:
  `sim2sim/audit_terrain_alignment.py` and
  `sim2sim/viz/videos/alignment_verify_2026-05-02/ALIGNMENT_PLAYBOOK.md`.

### sim2real

* [ ] sim2real: isaaclab to real world (future work) — see this [repo](https://github.com/CAI23sbP/go2_parkour_deploy)


### TODO list

* [x] Opening code for training Teacher model  

* [x] Opening code for training Distillation 

* [x] Opening code for deploying policy in IsaacLab by demo: code refer [site](https://isaac-sim.github.io/IsaacLab/main/source/overview/showroom.html)  

* [x] Opening code for deploying policy by sim2sim (mujoco)

* [ ] Opening code for deploying policy in real world 

## Citation

If you use this code for your research, you **must** cite the following paper:

```
@article{cheng2023parkour,
title={Extreme Parkour with Legged Robots},
author={Cheng, Xuxin and Shi, Kexin and Agarwal, Ananye and Pathak, Deepak},
journal={arXiv preprint arXiv:2309.14341},
year={2023}
}
```

```
@article{mittal2023orbit,
   author={Mittal, Mayank and Yu, Calvin and Yu, Qinxi and Liu, Jingzhou and Rudin, Nikita and Hoeller, David and Yuan, Jia Lin and Singh, Ritvik and Guo, Yunrong and Mazhar, Hammad and Mandlekar, Ajay and Babich, Buck and State, Gavriel and Hutter, Marco and Garg, Animesh},
   journal={IEEE Robotics and Automation Letters},
   title={Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments},
   year={2023},
   volume={8},
   number={6},
   pages={3740-3747},
   doi={10.1109/LRA.2023.3270034}
}
```

```
Copyright (c) 2025, Sangbaek Park

This project is licensed under the GNU General Public License v3.0 (GPL-3.0).
See the root LICENSE file for the full terms.

The use of this software in academic or scientific publications requires
explicit citation of the following repository:

https://github.com/CAI23sbP/Isaaclab_Parkour
```

## contact us 

```
sbp0783@hanyang.ac.kr
```
