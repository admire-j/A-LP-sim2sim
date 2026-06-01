---
title: A-LP sim2sim 高频操作速查 (1-pager)
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数, cliff 验证)
---

# 🚀 A-LP sim2sim 速查 (5 分钟)

> 高频操作 1 页. 详细背景 → [`README.md`](README.md) 的 6 主题导航.

## 0. baseline 数 (2026-05-04)

- 🟢 IL: **236/240 (98%)** | 🔴 MJ: **84/240 (35%)**
- 🥇 最强 ckpt (MJ): `teacher_50k = 42/48 (88%)`
- 💀 最弱 ckpt (MJ): `student_10k_a4 = 0/48` (a4 变体不收敛)

## 1. 不能记错的 5 个常量

| 常量 | 值 | 用途 | 锚 |
|---|---:|---|---|
| `ALIVE_Z = FALL_Z` | -0.15 m | peak_x gate + fall 触发 | [`../deploy_mujoco.py`](../deploy_mujoco.py):446 |
| `next_goal_threshold` | 0.2 m | goal disk 半径 | :87 |
| `hm_resolution` | 0.15 m | scan grid 间距 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):141 |
| `hm_origin_z` | 20.0 m | raycast 起点高度 | yaml:138 |
| `spawn_world_x` | -7.0 m | 世界系 spawn x. v3 mental model: spawn=0, local_x = world_x + 7.0 | py:492 |

## 2. metric 一句话

```python
# v3, spawn 原点
peak_x_alive_local = max{x_t - spawn_x : z_t >= -0.15}
progress = peak_x_alive_local / course_len           # course_len = last_goal_x - spawn_x
pass = (max_goal == n_goals-1) OR (progress >= 0.86)  # 0.86 = "上岸" (跨过最后障碍)
# fall 不计. v2/v3 480 baseline 同数 (cliff: 0 case 落 [0.86,1.0)).
```

详 → [`01 §1, §3.5`](01_alignment_dimensions_and_metric.md).

## 3. 🚨 8 红线 (部署前必查)

| F | 触发后果 | 一行验收 |
|---|---|---|
| F1 | Camera 光轴误读 70° (实际 20° 下倾) | render 1 帧 depth 看地面前 3-5m |
| F2 | Estimator ×2 标度 actor 不能 /2 | grep `/ 2` 仅 log 行允许 |
| F3 | `--pure_encoder` 无 yaw fallback (训练侧 `delta_yaw_ok` gate 部署移除) | sim 100 ep yaw MAE > 0.3 rad 禁部署 |
| F4 | `hist_encoding=True` 部署硬编码 | grep `hist_encoding` in [`export_for_sim2sim.py`](../../scripts/rsl_rl/export_for_sim2sim.py) 必 True |
| F5 | `ALIVE_Z=-0.15` 三处一致 | grep 三文件全 -0.15 |
| F6 | scandots `geomgroup=[1,0,0,0,0,0]` | [`deploy_mujoco.py`](../deploy_mujoco.py):71 必这值 |
| F7 | hscale teacher 0.08 vs student 0.10 (顶宽 24cm vs 10cm) | audit + scope 确认 |
| F8 | DR per-startup-not-per-reset | record 必显式 `friction_range=(F,F)` 锁值 |

完整 14 项: [`PIPELINE.md §F`](../../docs/PIPELINE.md). 详 → [`03 §2`](03_pre_deploy_checklist.md).

## 4. Debug 闪诊 (从 metric.tsv)

```
pass=0 + fell_short  (max_goal<7 AND fall_step!=-1) → 物理崩 [02 §3 4 步诊断]
pass=0 + stuck_alive (max_goal<7 AND fall_step==-1) → nav 失败 [02 §4]
goal_done=0 + progress>=0.86                         → 上岸但漏 disk (横向漂移补偿) [04 §7]
pass=1 但 IL≠MJ                                      → cosmetic [02 §5]
```

## 5. 跑批命令链 (cwd = `A-LP/`)

```bash
# 0 预检 (防 garbage)
for T in parkour parkour_hurdle parkour_step parkour_gap; do
  for H in 0.08 0.10; do
    python sim2sim/audit_terrain_alignment.py \
      sim2sim/artifacts/aligned_templates_d0.6_seed42/${T}_h${H}.json || exit 1
  done
done

# 1 单 case debug (~25s)
python sim2sim/deploy_mujoco.py \
  --terrain_meta sim2sim/artifacts/terrain_dumps/parkour_hurdle_d0.6_seed42_h0.08.json \
  --friction 0.4 --no_viewer --duration 20 --record /tmp/d.mp4

# 2 单 ckpt × 单 sim (48 case, ~30 min)
bash sim2sim/fricsweep/run_teacher_50k_mj.sh

# 3 全 5 ckpt × MJ+IL (480 case, ~4.5h)
bash sim2sim/fricsweep/run_all.sh

# 4 聚合 + manual pass col
bash sim2sim/fricsweep/aggregate.sh
awk -F'\t' 'NR==1 {print $0"\tpass"} NR>1 {print $0"\t"(($16=="1"||$12+0>=0.86)?1:0)}' \
  sim2sim/viz/videos/<TAG>_fricsweep_aggregated.tsv > /tmp/with_pass.tsv
```

## 6. 4 地形 × MJ 通过率

| 地形 | pass / 60 | 怪癖 |
|---|---:|---|
| 🪜 `parkour_step` | **27 (45%)** 最易 | step y 漂 0.5m (设计) / solref 0.04 1 mitigates |
| 🚧 `parkour_hurdle` | 22 (37%) | hscale 不对称 (顶宽 student=42% × teacher) |
| 🕳️ `parkour_gap` | 18 (30%) | //2 切片 + pit 1-cell 不对称 |
| 🪨 `parkour` (stones) | **17 (28%)** 最难 | pos_neg 严格交替 BIG-YSHIFT (设计) |

详 → [`04`](04_cross_terrain_quirks.md).

## 7. 5 类 silent bug 签名

| 类 | 典型 | 入口 |
|---|---|---|
| 几何/接触 | mesh wedge 浮空 / pit 1-cell 不对称 | internal notes pitfalls #27 #37 |
| Obs pipeline | heightmap whitelist / camera quat / raycast miss / depth bicubic | #19 #22 #23 #28 |
| Runtime cache | friction obs 实际 zero (cosmetic) | #30 |
| Metric pipeline | auto-reset 污染 / regex 漏正号 / cliff undercount | #31-34 |
| 测量窗口 | post-goal fall 拖死 / body vx 误读 plateau | #49 #51 |

完整 → `internal notes pitfalls`.

## 8. 文档路由

| 我想 ... | → 文件 |
|---|---|
| 对齐 7 维度 + metric v3 (公式 + landing_x 表) | [`01`](01_alignment_dimensions_and_metric.md) |
| 找 root cause | [`02`](02_debug_decision_tree.md) §2 mermaid |
| 部署前必跑 | [`03`](03_pre_deploy_checklist.md) §1-2 |
| 地形怪癖 + 通过率 | [`04`](04_cross_terrain_quirks.md) |
| Student depth 管道 + camera quat 真相 | [`05`](05_student_depth_pipeline.md) |
| 入口脚本 + 三层主权 + baseline | [`README.md`](README.md) |
| 完整 pitfalls / internal docs 17 文件视图 | `internal notes pitfalls` / `internal docs/INDEX` |
