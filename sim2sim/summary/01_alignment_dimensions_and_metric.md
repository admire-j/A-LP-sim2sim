---
title: 对齐维度 + Metric 标准
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数, cliff 验证 §1)
---

# 对齐维度 + Metric 标准

> 双层模型: ① **Metric 层** (一次 run 怎么判 pass) ② **Pipeline 对齐层** (跑 sim 之前哪些维度需对齐). Metric 准确依赖 Pipeline 已对齐, 故合并一份.

## 1. Metric 公式

```python
# 当前主指标 (v3, 2026-05-04). code: deploy_mujoco.py:446 / record_isaaclab.py:242 / deploy_mujoco_student.py:493
ALIVE_Z_THRESH = -0.15
peak_x_alive_local = max{x_t - spawn_x : z_t >= ALIVE_Z_THRESH for t in rollout}  # spawn 原点
progress = peak_x_alive_local / course_len                                        # course_len = last_goal_x - spawn_x
pass = (max_goal == n_goals - 1)  OR  (progress >= 0.86)                          # 0.86 = "上岸" 阈值
```

**字段语义**:
- `goal_done` = `max_goal == n_goals - 1` (踩到最后 goal disk). pass 左 leg.
- `progress` = 走过 course 比例, spawn 原点. ≥ 0.86 = 已"上岸" (跨过最后障碍, landing 区第一脚). 详 §3.5.
- **不计 fall**. post-goal 摔倒 = zero cost (EP 只奖"走远", 不奖"走完停下").
- `ALIVE_Z = FALL_Z = -0.15` 一致 (无死区).
- **x 原点 = spawn** (= world x=-7.0). 概念清晰: progress 直接读"走了多远比例". 公式比例不变, 跟 v2 (terrain center 原点) 数值同.

**v2 → v3 实测影响 (480 case)**: 0 case 落 progress ∈ [0.86, 1.0)。cliff: goal_done=0 时 progress 要么 ≥1.0 (28 case 横向漂移补偿) 要么 <0.5 (160 case 真崩). 故 v3 阈值收紧概念 + 物理意义对, 但 480 baseline 数值不变。

## 2. 字段名映射 + pass col 来源

⚠️ **字段名 (goal_completed ↔ goal_done)**: code log 输出 `goal_completed=`, [`../fricsweep/_lib.sh`](../fricsweep/_lib.sh):115 sed 解析后写 TSV col `goal_done`. 两个名字指同一物. doc 一律用 `goal_done` 跟 TSV 一致.

⚠️ **`pass` col 来源**: `_lib.sh` + `aggregate.sh` 生成 16 col TSV (止于 `goal_done`). `pass` (col 17) 是 manual `awk` 后处理加的: `pass = (goal_done==1) || (progress >= 0.86)`. metric v3 阈值 0.86 (= 上岸, 见 §3.5). 下版本 `_lib.sh` 应自动生成 pass col.

⚠️ **代码权威**: 公式以 [`../deploy_mujoco.py`](../deploy_mujoco.py):446 为最终真相. progress col (TSV col 12) 仍以 spawn 原点计算, 故公式比例同 v2.

## 3. 阈值常量速查 (代码源头)

| 常量 | 值 | 文件:行 | 含义 |
|---|---:|---|---|
| `ALIVE_Z_THRESH` | -0.15 m | [`../deploy_mujoco.py`](../deploy_mujoco.py):446 | peak_x 仅在 z≥此阈值时更新 |
| `FALL_Z_THRESH` | -0.15 m | [`../deploy_mujoco.py`](../deploy_mujoco.py):446 | base z 低于此触发 fall |
| `FALL_TILT_THRESH` | 1.0 rad | [`../deploy_mujoco.py`](../deploy_mujoco.py):446 | roll/pitch >57° 触发 fall (bridge rollover) |
| `n_goals` | 8 | terrain dump JSON | 最后一 goal idx = 7 |
| `next_goal_threshold` | 0.2 m | [`../deploy_mujoco.py`](../deploy_mujoco.py):87 | goal disk 半径 |
| `reach_delay` | 0.1 s | [`../deploy_mujoco.py`](../deploy_mujoco.py):87 | dwell 时间 |
| `spawn_world_x` | -7.0 m | [`../deploy_mujoco.py`](../deploy_mujoco.py):492 (fallback), :96 (default `spawn_xyz`) | 世界系 spawn x (= -(size_y + offset)). v3 mental model 取 spawn=0 原点, 故 local_x = world_x + 7.0 |
| `hm_origin_z_offset` | 20.0 m | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):135-138 (`offset_xyz` block, z 在 :138) | raycast 起点 z 偏移 (向下打) |
| `hm_resolution` | 0.15 m | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):141 | scan grid 间距 |
| `hm_clip` | [-1.0, 1.0] m | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):144-146 | scan 高度 clip |
| `ang_vel_scale` | 0.25 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):148 | obs 角速度乘数 |
| `joint_vel_scale` | 0.05 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):149 | obs 关节速度乘数 |
| `action_scale` | 0.25 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):90 | action → 关节目标偏移 |
| `decimation` | 4 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):89 | sim_dt=0.005 → ctrl_dt=0.02 |

⚠️ ALIVE_Z=-0.15 + `goal_completed` metric 字段是 **dirty changes 未 commit** (2026-05-04). [`../deploy_mujoco.py`](../deploy_mujoco.py) / [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py) / [`../../scripts/rsl_rl/record_isaaclab.py`](../../scripts/rsl_rl/record_isaaclab.py) 三文件 + [`../fricsweep/_lib.sh`](../fricsweep/_lib.sh) + aggregate.sh 配套. 重跑前先 commit.

## 3.5 landing_x 物理定义 + 0.86 阈值由来

> v3 phys 阈值 0.86 = "robot 跨过最后障碍, 第一脚落地"的 progress 下限. 不要求走到 goal disk 中心 (那是 1.0).

**`landing_x` 定义**:
- 优先 `end_landing.x_lo` (terrain dump 里的 landing 平台起点)
- 没字段 → fallback 最后障碍 `x_hi` (hurdle walls / step steps)

**4 terrain landing 物理**:
- 🪨 parkour (stones): 最后石头远端 = end_landing 起点 (gap=0 连续) ✓
- 🚧 hurdle: 最后墙远端 (跨过去那一瞬, fallback) ✗ end_landing
- 🪜 step: 最后台阶顶 (爬上去那一瞬, fallback) ✗ end_landing
- 🕳️ gap: 落地平台起点 (跳过最后 gap 落到对岸第一脚, gap=0.4-0.5m) ✓

**8 配置 prog@landing 实测** (spawn=0):

| terrain | h | landing_x_local | last_goal_x_local | course_len | prog@landing |
|---|---|---:|---:|---:|---:|
| parkour | 0.08 | +7.88 | +9.00 | 9.00 | 0.876 |
| parkour | 0.10 | +7.60 | +8.80 | 8.80 | **0.864** ← 最低 |
| step | 0.08 | +7.08 | +7.96 | 7.96 | 0.889 |
| step | 0.10 | +7.60 | +8.60 | 8.60 | 0.884 |
| hurdle | 0.08 | +11.24 | +12.68 | 12.68 | 0.886 |
| hurdle | 0.10 | +12.60 | +14.40 | 14.40 | 0.875 |
| gap | 0.08 | +11.96 | +13.40 | 13.40 | 0.893 |
| gap | 0.10 | +11.50 | +12.80 | 12.80 | **0.898** ← 最高 |

阈值 **0.86** 覆盖全 8 (最低 parkour h=0.10 = 0.864). Δ 范围 0.034 紧凑, 单一阈值合理.

⚠️ **0.86 是 geometry-anchored**: 数值绑死 d=0.6 / seed=42 / hscale ∈ {0.08, 0.10} 的 8-config landing 边界. 改 difficulty / 改 seed / 加新 terrain → 必须重算本表 + 重定阈值. v2/v3 数值同 (cliff 验证) 也是 batch-specific 现象, 新 grid 不一定. 标志位: 见 [`README §6`](README.md) "metric 阈值改" trigger.

详 + 计算代码: `../../../internal notes/raw/insights/2026-05-04_fricsweep_phys_threshold_landing_edge.md`.

## 4. Pipeline 对齐 7 维度 (A-LP 现状)

| # | 维度 | A-LP 状态 | 修在哪 | 详 |
|---|---|---|---|---|
| 1 | DoF / joint 顺序 | ✅ 同 URDF | go2.xml | -- |
| 2 | PD / 控制频率 / decimation | ✅ 50Hz, dec=4 | [`../deploy_mujoco.py`](../deploy_mujoco.py):360 | DCMotor 4-quadrant 非对称 |
| 3 | Obs 753 五段布局 | ✅ 字段+scale 全对齐 | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml) | `reference_alp_deployment_contract` |
| 4 | Action scale + filter | ✅ raw, 无 EMA | [`../../scripts/rsl_rl/export_for_sim2sim.py`](../../scripts/rsl_rl/export_for_sim2sim.py) | -- |
| 5 | Contact / mesh-vs-primitive | ⚠️ MJ Coulomb ≠ PhysX TGS, per-box mitigates parkour | scene_aligned_*.xml | `internal docs/sim2sim/ALIGNMENT_V10_REPORT.md` (⚠️ scope: go2/parkour/d=0.6) |
| 6 | Heightmap (raycast / 几何) | ✅ 6 fix 全修 (4-27/4-28) | [`../deploy_mujoco.py`](../deploy_mujoco.py) | hm_origin_z=20 / geomgroup=[1,0,0,0,0,0] / miss=+inf / spawn x=-7.0 / no padding |
| 7 | Latency / 时序 | ✅ action_delay=1, depth buf len=2 (1 cycle 延), history fill step≤1 | [`../deploy_mujoco.py`](../deploy_mujoco.py) / [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py) | -- |

**额外 N=1 维度** (6 axes 之外, A-LP 专属):
- Hscale 不对称: teacher h=0.08 / student h=0.10 → hurdle 顶宽差 2.4× (24cm vs 10cm) ⚠️ 未根治. 详 `internal docs/sim2sim/alignment_check/PHASE0_REPORT.md`.
- Per-stone box: parkour d=0.6 ✅ done, hurdle/step/gap 仍待补.

实测覆盖速查 (来源 `internal docs/sim2sim/SIM2SIM_CAUSES.md`): ✅ 26 项实测排除 / 🟡 4 项推理 / ❌ 4 项已知不匹配 / ❓ 6 项未验证.

## 5. 🚨 Footgun 红线 (sim2real 头号风险, 必读)

这 3 个写代码 / 写 doc 时最易复述错, 真机出事概率最高:

| # | Footgun | 真相 | 文件:行 |
|---|---|---|---|
| F1 | **Camera "70° pitch"** 文字常误读为光轴 70° 下倾 | 实际光轴 ≈ **(0.94, 0, -0.34) = 20° 下倾** (因 IsaacLab `quat_from_euler_xyz_tuple` 末尾 negate qz, 非标准) | [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py) camera setup |
| F2 | **Estimator 输出 lin_vel × 2.0** 标度训练, 部署 actor **永不除回**. 中间加 /2 害 actor | priv_explicit[0:3] 全 pipeline 都在 ×2 空间. 仅 log 时除 2 还原. | [`../../scripts/rsl_rl/export_for_sim2sim.py`](../../scripts/rsl_rl/export_for_sim2sim.py):65-66 docstring |
| F3 | **`--pure_encoder` student** 用 depth encoder 直出 yaw, **无 GT fallback / 无 sanity check**. encoder 飘则 actor 直入错的 yaw | export 永远 overwrite `obs[6:8]` = `1.5 * latent_yaw[:, -2:]` | [`../../scripts/rsl_rl/export_student_for_sim2sim.py`](../../scripts/rsl_rl/export_student_for_sim2sim.py):79,89 |

**附加 footgun**: `hist_encoding=True` 部署侧硬编码 (训练时随 dagger_freq 动态), 改 export 默默改语义 — 它是部署策略不是超参. 详 [`PIPELINE.md`](../../docs/PIPELINE.md) §F.

> **F1-F3 + hist_encoding = 概念层 enduring footguns** (写 doc / 写复现代码 时必引正确). **部署前 stage-specific 验收清单 F4-F8** 在 [`03_pre_deploy_checklist.md §2`](03_pre_deploy_checklist.md). 完整 14 项训练-部署不对称: [`PIPELINE.md §F`](../../docs/PIPELINE.md).

## 6. 跨 sim 数据对照口径

`internal docs/sim2sim/PROGRESS.md` §0 录像条件对齐标准: MJ 1 run + IL 5 run, 两边方向一致才算结论. **不要单 metric 判 sim2sim alignment** (V14 翻案教训: body vx 高但 ground Δx 冻结).
