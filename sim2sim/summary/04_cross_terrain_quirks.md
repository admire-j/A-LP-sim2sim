---
title: Cross-terrain Quirks (4 地形)
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim, d=0.6, seed=42)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数)
---

# Cross-terrain Quirks

> 4 terrain 各自怪癖, 切换地形先看本表. 详细几何分析在 `alignment_verify_2026-05-02/` 各 _research.md.

## 0. 4 terrain × MJ 通过率 (2026-05-04)

| terrain | MJ pass / 60 | rank | 备注 |
|---|---:|---|---|
| `parkour_step` | 27/60 (45%) | 🟢 最易 | step y 漂 0.5m (设计) / solref 0.04 1 mitigates |
| `parkour_hurdle` | 22/60 (37%) | 🟡 | 跨栏 |
| `parkour_gap` | 18/60 (30%) | 🟠 | 平台跨缝 |
| `parkour` (stones) | 17/60 (28%) | 🔴 最难 | per-stone 踩石, 横向漂移空间小 |

完整 ckpt × terrain 热力图 / fric × terrain 切片见内部 fricsweep summary §5 (未随包发布)。

## 1. parkour_step 卡片 🪜

| 项 | 值 |
|---|---|
| **当前 best** | teacher_50k 12/12 (MJ) |
| **主 quirk** | 相邻 step y_center 0.5m 漂移 (IL 训练分布如此, 设计) |
| **主风险** | 默认 solref 太硬 → vx_min -3.04 反向喷射 (V14 plateau-stuck) |
| **mitigation** | solref `0.04 1` 软化 (⚠️ scope: 仅 go2/parkour d=0.6 验) |
| **deep dive** | `ALIGNMENT_V10_REPORT.md` (V10 solref 落地 + V14 撤回) |

## 2. parkour_hurdle 卡片 🚧

| 项 | 值 |
|---|---|
| **当前 best** | teacher_50k 12/12 (MJ) |
| **主 quirk** | hscale 不对称: teacher h=0.08 顶宽 24cm, student h=0.10 顶宽 10cm — **student 顶宽 = teacher 的 42%** (双 bug: //2 切片 + 顶点 off-by-one). 不是 pass 率 42%. |
| **真机风险** | 训练在窄目标, 部署到宽顶面 → 落足 OOD → 高失败率 |
| **观察到** | off-track drift y=+3.23, z=-3.36 after 20s (V10) |
| **状态** | ⚠️ 未根治 (rebuild todo) |
| **deep dive** | `hurdle_research.md` + `PHASE0_REPORT.md` |

## 3. parkour_gap 卡片 🕳️

| 项 | 值 |
|---|---|
| **当前 best** | teacher_50k 8/12 (MJ) |
| **主 quirk** | gap_size//2 切片 (跟 hurdle 同病, MJ 镜像 //2 故几何一致), pit 1-cell 不对称 (bridge0 接 pit 侧收缩, bridge1 不动) |
| **历史坑** | 旧 mesh 凸包封住洞口 → 假 pass, 已 perstone 修 (parkour d=0.6 only) |
| **deploy gap** | hurdle/step/gap 仍待 perstone 重做 |
| **vx 表现** | cmd 0.5, vx 0.708, est err -10.7% (4 terrain 中最差, controlled landing 训练分布稀) |
| **deep dive** | `gap_research.md` |

## 4. parkour (stones) 卡片 🪨

| 项 | 值 |
|---|---|
| **当前 best** | teacher_50k 10/12 (MJ) |
| **主 quirk** | pos_neg 严格交替 → 相邻 stone y 中心差 0.32-0.64m, 必命中 BIG-YSHIFT (设计) |
| **难点** | 横向漂移空间小, 落足精度要求高 |
| **当前最难** | 17/60 整体, student_50k 6/12 (反超 teacher_10k 的 0/12 stones) |
| **per-stone box** | ✅ done (parkour d=0.6 only) |
| **deep dive** | `parkour_research.md` |

## 5. cmd_vel 跨 terrain 默认值

| terrain | cmd_vel | 理由 |
|---|---:|---|
| `parkour` (stones) | 0.3 m/s | 太难, student MJ 0.5 跑不起来 |
| `parkour_hurdle` | 0.5 | 标准 |
| `parkour_step` | 0.5 | 标准 |
| `parkour_gap` | 0.5 | 标准 |

代码: [`../fricsweep/_lib.sh`](../fricsweep/_lib.sh) `cmd_for_terrain()`.

## 6. fric × terrain 交互 (链回数据)

- fric 单调上升 0.4→1.9 = 5→18 通过 (3.6× gap), 横切 4 terrain.
- terrain 排序对 fric 不敏感 (step 始终最易, stones 始终最难).
- 完整切片见内部 fricsweep summary §3 (未随包发布)。

## 7. 上岸补偿 (progress≥0.86) 在 student vs teacher 上的不对称

| ckpt | goal_done | pass (上岸补) | 加成 |
|---|---:|---:|---:|
| teacher_50k | 42 | 42 | 0 (走得正) |
| student_50k | 5 | 20 | **+15** 🚀 (横向漂移大, 漏 disk 但已上岸) |

`pass - goal_done` 是 student vs teacher 横向估计差异的可观测代理. v3 阈值 0.86 (= 上岸); v2/v3 480 数同 (cliff: 0 case 落 [0.86,1.0)). 详 [`01 §3.5`](01_alignment_dimensions_and_metric.md)。
