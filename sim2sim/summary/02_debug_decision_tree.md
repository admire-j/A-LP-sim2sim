---
title: 调试决策树 + Pitfall 库入口
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数)
---

# 调试决策树 + Pitfall 库入口

> "MJ 通不过 / IL≠MJ" 进这里. 替代 `internal docs/NEXT_STEPS.md` Step 1-3 (estimator OOD 链, 4-27 翻案后已 closed).

## 1. 起点症状分类

| 🔍 症状 (从 metric.tsv) | 判 | 入口 |
|---|---|---|
| `pass=0` 且 `fell_short` (=`max_goal<7 AND fall_step!=-1`) | 💥 没走到 + 摔倒 (主 fail mode, MJ 55% 命中) | §2 物理崩诊断 |
| `pass=0` 且 `stuck_alive` (=`max_goal<7 AND fall_step==-1`) | 🪨 没走到 + 没摔 (卡住, MJ 10%) | §3 nav 失败诊断 |
| `pass=1` 但 IL≠MJ `goal_done` | 🎨 走到但 sim2sim alignment cosmetic 偏差 | §4 cosmetic 速查 |
| `goal_done=0` 但 `progress >= 0.86` | 🚀 上岸但漏 disk (横向漂移补偿, student 常见) | [`04 §7 peak_x 不对称`](04_cross_terrain_quirks.md) |

## 2. 主决策树 (mermaid)

```mermaid
flowchart TD
    A[拿到 metric.tsv] --> B{max_goal == 7?}
    B -->|YES| Z1[✅ goal_done pass]
    B -->|NO| C{progress >= 0.86?<br/>= 上岸阈值}
    C -->|YES| Z2[✅ pass via 上岸 横向漂移补偿]
    C -->|NO| D{fall_step 在前 1/3?}
    D -->|YES| E[物理崩 → §2 4 步诊断]
    D -->|NO| F{fall 在 goal 附近?}
    F -->|YES| G[cosmetic post-goal fall<br/>v2 已不算 fail]
    F -->|NO| H{走得动吗?<br/>检 fell_short vs stuck_alive}
    H -->|fell_short| I[terrain-specific 看 §6 + 04_cross_terrain_quirks]
    H -->|stuck_alive| J[nav 失败 → §3]
```

## 3. 物理崩 4 步诊断顺序

按 ROI 排序, 一项不对停下来修了再下一项:

| 步 | 检查 | 命令 / 锚 | 期望 |
|---|---|---|---|
| 1 | L1+L2 几何 audit | `python ../audit_terrain_alignment.py <terrain_dump.json>` | exit 0, no warning |
| 2 | priv_latent[0:5] 填了真物理值 (mass/COM/friction) | grep `priv_latent` in [`../deploy_mujoco.py`](../deploy_mujoco.py) | 不是 0, 不是归一化值 |
| 3 | solref 软化试 (⚠️ scope: 仅 go2/parkour/d=0.6 验证) | `<geom solref="0.04 1" .../>` in scene_aligned_*.xml | 详 `ALIGNMENT_V10_REPORT.md` |
| 4 | dump 第 0 步 obs 53 维 + heightmap 132 维, byte-level 比 IL play | 写 dump hook + `diff` | 全 0 偏差 |

## 4. nav 失败 (`stuck_alive`) 诊断

| 检查 | 锚 | 期望 |
|---|---|---|
| heightmap miss token 是 +inf 不是 -5 | [`../deploy_mujoco.py`](../deploy_mujoco.py):54 | `np.inf` |
| heightmap geomgroup 排掉机器人 | [`../deploy_mujoco.py`](../deploy_mujoco.py):71 | `[1,0,0,0,0,0]` |
| spawn_x = -7.0 (与 events.py 对齐) | [`../deploy_mujoco.py`](../deploy_mujoco.py):492 | `-7.0` 不是 `-6.75` |
| yaw 信号源 (student): 是否 `--pure_encoder` 模式 | [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py) | 若是, **F3 footgun**, encoder 飘则全错, 详 [`01 §5`](01_alignment_dimensions_and_metric.md) |

## 5. Cosmetic 现象短表 (alignment-verify 时常见, 通常不影响 pass)

| 现象 | 原因 | 处理 |
|---|---|---|
| step 相邻 y_center 0.5m 漂移 | IL 训练分布如此 (设计) | 接受, 不修 |
| IL-MJ 1-cell wall offset | trimesh vs box 离散化差异 | 容忍 ≤1 cell |
| hurdle //2 切片 + 顶点 off-by-one | 双 bug 叠加导致 teacher/student 顶宽 2.4× | 已识别未根治, 详 `PHASE0_REPORT.md` |
| parkour BIG-YSHIFT 5/5 | pos_neg 严格交替 (设计) | 接受 |
| goal_heights 单位 | 米 (m), 不是 cm | -- |

详 `alignment_verify_2026-05-02/ALIGNMENT_PLAYBOOK.md` §4.

## 6. 5 类 silent bug 速查 (从 internal notes pitfalls 提炼)

| 类 | 典型例 | 入口 |
|---|---|---|
| 几何 / 接触 | mesh wedge 浮空 0.06-0.60m / pit 1-cell 不对称 | `pitfalls` #27 #37 |
| Obs pipeline | heightmap whitelist 漏过 / camera quat qz 反 / raycast miss 符号反 / depth bicubic 错 | `pitfalls` #19 #22 #23 #28 |
| Runtime cache | friction obs cache 实际 zero 消费 (cosmetic 因 hist_encoding=True) | `pitfalls` #30 |
| Metric pipeline | auto-reset 跨 episode 污染 / regex 漏正号 / cliff undercount | `pitfalls` #31-#34 |
| 测量窗口 | post-completion fall 拖死 / body vx_mean 误读 plateau-stuck | `pitfalls` #49 #51 |

完整坑库 (A-LP 实测): `concept_sim2sim_alp_pitfalls`. bug 排除清单 + commit 状态分层: `SIM2SIM_CAUSES.md`.

## 7. 归因陷阱 (8 次翻案精华)

| 陷阱 | 破 | 翻案日期 |
|---|---|---|
| "Estimator OOD" ≠ "estimator 本身坏" | 99% 是上游 obs 脏 (heightmap/camera/spawn) | 2026-04-27 |
| 单看 body `vx_mean` | 必跟 `ground Δx` 双指标 (V14 plateau-stuck 教训) | 2026-05-02 |
| "录像 5-run 当随机性测试" | alignment fix 前是摩擦抽样, 不是噪声 | 2026-04-30 |
| "cmd_vel 提高就能验 sim2sim alignment" | 必看 `final_x vs last_goal_x` 不看稳态速度 | 2026-04-29 |

完整 8 次翻案轨迹: `synthesis_alp_sim2sim_progress`.

## 8. 已 closed 诊断链 (历史保留)

| 链 | 状态 | 文件 |
|---|---|---|
| Estimator OOD Step 1-3 | ✅ closed (4-27 heightmap whitelist 修后症状消失, estimator 本身没问题) | `internal docs/NEXT_STEPS.md` Step 1-3 |
| MJ mesh wedge per-stone fix (parkour d=0.6) | ✅ done | `NEXT_STEPS.md` §修复方案 |
| MJ mesh wedge (hurdle/step/gap) | ❌ todo | `NEXT_STEPS.md`:51-52 |
