---
title: Pre-deploy Checklist
scope: A-LP-only (Unitree Go2, IsaacLab parkour, MuJoCo sim2sim)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数)
---

# Pre-deploy Checklist

> 新 ckpt / 新 cfg / 新 terrain 部署前必跑. 任一 hard gate 失败 → 停 batch.
>
> 理由: 防 garbage 数据被当 ground truth.

## 1. Hard Gates (任一失败 → 中止)

```
□ Step 0  cfg 同步        → grep 3 处 hscale 一致
□ Step 1  RNG 同序检查    → seed=42, dump 二次跑 byte-level 一致
□ Step 2  重跑 dump       → terrain JSON regenerated
□ Step 3  重跑 build      → scene_aligned_*.xml regenerated
□ Step 4  ⭐ L1+L2 audit  → audit_terrain_alignment.py exit 0
□ Step 5  4 视频实测     → teacher MJ + teacher IL + student MJ + student IL
□ Step 6  红线警报检查   → 见 §2
```

最高频 hard gate 命令样例 (cwd=`A-LP/`):

```bash
# Step 4: L1+L2 audit (4 terrain × hscale 全跑)
for T in parkour parkour_hurdle parkour_step parkour_gap; do
  for H in 0.08 0.10; do
    python sim2sim/audit_terrain_alignment.py \
      sim2sim/artifacts/aligned_templates_d0.6_seed42/${T}_h${H}.json || exit 1
  done
done

# Step 0: hscale 在 _lib.sh htag_for_kind() 决定 (teacher h0.08 / student h0.10).
#   build_parkour_*.py 不硬编码 hscale, 走 CLI --tag 注入, 故只 grep 两处.
grep -nE "h0\\.08|h0\\.10|hscale" sim2sim/fricsweep/_lib.sh \
                                  scripts/rsl_rl/record_isaaclab.py

# Step 5: 单 ckpt × 单 sim 快验 (48 case, ~30 min, 出 metrics.tsv)
bash sim2sim/fricsweep/run_teacher_50k_mj.sh   # MJ phase
bash sim2sim/fricsweep/run_teacher_50k_il.sh   # IL phase
# 输出: sim2sim/viz/videos/{mujoco,isaaclab}_teacher_parkour/<TAG>/metrics.tsv

# Step 6 红线 F5: ALIVE_Z 三处一致 (-0.15)
grep -nE "ALIVE_Z_THRESH|alive_z_thresh" \
  sim2sim/deploy_mujoco.py \
  sim2sim/deploy_mujoco_student.py \
  scripts/rsl_rl/record_isaaclab.py
```

详细命令 + 验收准则: `alignment_verify_2026-05-02/ALIGNMENT_PLAYBOOK.md` §3.

## 2. 🚨 红线警报表 (Step 6)

最高频 sim2real 触雷点. 本表 8 条 = PIPELINE §F 14 项中**部署前必查**的子集. 完整 14 项训练-部署不对称: [`PIPELINE.md §F`](../../docs/PIPELINE.md).

| 红线 | 触发后果 | 验收 |
|---|---|---|
| F1 Camera 光轴 | 文档说 "70° pitch" 但实际 20° 下倾, 写 doc / 写复现代码必引正确光轴 | 跑一帧 student depth render, 视野中应见地面前方 ~3-5m |
| F2 Estimator ×2 | 部署 actor 接 priv_explicit[0:3] 时不能 /2, log 时才 /2 | grep `/ 2` in deploy 路径, 仅 print/log 行允许 |
| F3 `--pure_encoder` yaw | encoder 飘则 actor 直接吃错 yaw. **训练侧 `delta_yaw_ok` gate 部署侧被移除** (不是 encoder 准就行, 是结构性少了 fallback) | sim 端跑 100 episode, encoder yaw MAE > 0.3 rad 不允许部署 |
| F4 `hist_encoding=True` | 部署侧硬编码, 改 export 默默改语义 | grep `hist_encoding` in [`../../scripts/rsl_rl/export_for_sim2sim.py`](../../scripts/rsl_rl/export_for_sim2sim.py), 必为 True |
| F5 `ALIVE_Z=-0.15` 三处一致 | record / deploy / deploy_student 三 z 阈值不同则 metric 不可比 | grep `ALIVE_Z\|alive_z_thresh` 三文件应全 -0.15 |
| F6 Scandots geomgroup whitelist | 漏 geomgroup → mj_ray 撞机器人自身, heightmap 全 0 ≈ "无地形" 假象 | [`../deploy_mujoco.py`](../deploy_mujoco.py):71 必为 `[1,0,0,0,0,0]` |
| F7 Hscale asymmetry teacher h=0.08 vs student h=0.10 | hurdle 顶宽差 2.4× (24cm vs 10cm) → student 落足 OOD | 跑 audit_terrain_alignment.py 含 hscale check |
| F8 DR per-startup-not-per-reset | IsaacLab DR 在 `startup` event 一次性抽样, 不 per-episode reset → 录像时 friction 锁 startup 抽样值 (训练时是 episode 间变, 录像时是 startup 锁定值) | record_isaaclab.py 必显式 `friction_range=(F,F)` 锁固定值 |

详诠释 (footgun 概念层): [`01_alignment_dimensions_and_metric.md §5`](01_alignment_dimensions_and_metric.md).

## 3. Soft Warnings (允许通过, 但记 notes.md)

| 警告 | 来源 |
|---|---|
| audit L2 1-cell wall offset | trimesh vs box 离散化, 通常 cosmetic |
| hurdle/gap //2 切片 odd 警告 | hscale 不对称 + slice off-by-one, 已识别未根治 |
| parkour BIG-YSHIFT 5/5 | pos_neg 严格交替 (设计) |
| step 接触爆炸风险 | V10 solref 0.04 1 mitigates (scope warn: 仅 d=0.6) |
| student MJ 通过率 < teacher | depth encoder + 接触动力学残余 gap |

详 `SIM2SIM_CAUSES.md`.

## 4. JIT bundle 重导触发条件

满足任一就得重跑 [`../../scripts/rsl_rl/export_for_sim2sim.py`](../../scripts/rsl_rl/export_for_sim2sim.py):

- [ ] bundle 内 normalizer / estimator / actor 任一类改动
- [ ] [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml) obs 维度改动 (753 → 任何变化)
- [ ] estimator 或 encoder 训练侧 ckpt 改动
- [ ] training observations.py priv_explicit / priv_latent layout 改动

```bash
conda activate env_alp
python scripts/rsl_rl/export_for_sim2sim.py \
    --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 \
    --num_envs 1 --headless \
    --checkpoint <绝对路径>
# 产出: sim2sim/artifacts/{teacher_deploy.pt, deploy_cfg.yaml}
```

## 5. fricsweep 跑批速查

| 范围 | 命令 | 时长 |
|---|---|---|
| 单 case (1 terrain × 1 fric × 1 jreset, debug 用) | `python sim2sim/deploy_mujoco.py --terrain_meta sim2sim/artifacts/terrain_dumps/<T>_d0.6_seed42_h0.08.json --friction <F> [--jreset_noisy] --no_viewer --duration 20 --record /tmp/d.mp4` | ~25s |
| 单 ckpt × 单 sim (48 case) | `bash sim2sim/fricsweep/run_<label>_<sim>.sh` | ~30 min |
| 单 ckpt × MJ+IL (96 case) | `bash sim2sim/fricsweep/run_<label>.sh` | ~1h |
| 全 5 ckpt × MJ+IL (480 case) | `bash sim2sim/fricsweep/run_all.sh` | ~4.5h |
| Aggregate | `bash sim2sim/fricsweep/aggregate.sh` | <1 min |
| `pass` col 后处理 (aggregate 后) | `awk` 加 `pass = goal_done OR progress>=0.86` (v3 上岸阈值), 详 [`01 §2 + §3.5`](01_alignment_dimensions_and_metric.md) | -- |

详 [`fricsweep/README.md`](../fricsweep/README.md). TSV schema (col 顺序 / regex / aggregate 字段) 在 [`../fricsweep/_lib.sh`](../fricsweep/_lib.sh) `_append_metric()` 函数定义.

固定 grid (v2): `4 terrain × 6 fric × 2 jreset = 48 / sim / ckpt`. cmd_vel: `parkour=0.3, hurdle/step/gap=0.5`. seed=42, difficulty=0.6, duration=20s.

## 6. 视频命名规范 (一句话)

`sim2sim/viz/videos/<sim>_<policy>_<terrain-group>/<YYYY-MM-DD>_<run-tag>/<variable>.mp4` + 必含 `notes.md`。

## 7. Post-deploy 必跑

- [ ] `aggregate.sh` → 480 行 aggregated.tsv (TAG_DATE 用录像批次日期)
- [ ] per-ckpt notes.md 模板 (3 表: 12 cond × 4 terrain pass / fric jreset 敏感度 / sim2sim baseline diff)
- [ ] BATCH_SUMMARY_<date>.md 顶层结论 (5 行 + 链回 aggregated TSV)
- [ ] (可选) capture 关键 insight 到 `internal notes/raw/insights/<date>_<topic>.md` — **先写 raw, 不直接动 tech/**
