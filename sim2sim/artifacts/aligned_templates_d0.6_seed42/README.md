# Aligned Terrain Templates (d=0.6, seed=42)

8 dumps + 8 XMLs = **16 verified-aligned 模板**, 用于 fricsweep / sim2sim verify / 任何复用。

`d=0.6` + `seed=42` 是当前 sim2sim 默认基准, 跟 `run_alignment_verify.sh` + `run_fricsweep.sh` 用同一参数。

最近 audit: 2026-05-03 (commit `87cb7ef`)

---

## 1. 16 资产清单

### 1.1 Dump JSON (本地文件, 复制版)

`dumps/` 下 8 份 JSON, 直接读, 无外部依赖。

| terrain | h0.08 (teacher) | h0.10 (student) |
|---|---|---|
| parkour (stones) | `dumps/parkour_d0.6_seed42_h0.08.json` | `dumps/parkour_d0.6_seed42_h0.10.json` |
| parkour_hurdle | `dumps/parkour_hurdle_d0.6_seed42_h0.08.json` | `dumps/parkour_hurdle_d0.6_seed42_h0.10.json` |
| parkour_step | `dumps/parkour_step_d0.6_seed42_h0.08.json` | `dumps/parkour_step_d0.6_seed42_h0.10.json` |
| parkour_gap | `dumps/parkour_gap_d0.6_seed42_h0.08.json` | `dumps/parkour_gap_d0.6_seed42_h0.10.json` |

权威源 (re-dump 用): `sim2sim/artifacts/terrain_dumps/`

### 1.2 MJ XML (符号链接到原位置)

`xml_links/` 下 8 个 symlink。XML `<include file="go2.xml"/>` 是 link target 同目录, 所以 link 直接 readable。**不要把 XML 复制走** — `go2.xml` + 模型文件依赖原目录。

| terrain | h0.08 (teacher) | h0.10 (student) |
|---|---|---|
| parkour (stones) | `xml_links/scene_aligned_parkour_d0.6_h0.08_perstone_v2.xml` | `xml_links/scene_aligned_parkour_d0.6_h0.10_perstone_v2.xml` |
| parkour_hurdle | `xml_links/scene_aligned_parkour_hurdle_d0.6_h0.08_perbox.xml` | `xml_links/scene_aligned_parkour_hurdle_d0.6_h0.10_perbox.xml` |
| parkour_step | `xml_links/scene_aligned_parkour_step_d0.6_h0.08_perbox.xml` | `xml_links/scene_aligned_parkour_step_d0.6_h0.10_perbox.xml` |
| parkour_gap | `xml_links/scene_aligned_parkour_gap_d0.6_h0.08_perbox.xml` | `xml_links/scene_aligned_parkour_gap_d0.6_h0.10_perbox.xml` |

权威源: `sim2sim/assets/mujoco_menagerie/unitree_go2/`

---

## 2. Audit 状态 (2026-05-03)

| terrain | h0.08 | h0.10 | 备注 |
|---|---|---|---|
| parkour (stones) | ✅ exit 0, 0 warn | ✅ exit 0, 0 warn | BIG-YSHIFT 5/5 设计 cosmetic (playbook §4.5) |
| parkour_hurdle | ✅ exit 0, 0 warn | ⚠️ exit 0, 1 warn | h0.10: `stone_len_cells=3` ODD → IL `//2` 砍 1 cell, MJ build 镜像 (§4.3) |
| parkour_step | ✅ exit 0, 0 warn | ✅ exit 0, 0 warn | 相邻 y_center 0.5m 漂移 + 1-cell wall offset cosmetic (§4.1, §4.2) |
| parkour_gap | ✅ exit 0, 0 warn | ⚠️ exit 0, 1 warn | h0.10: `gap_size_cells=5` ODD → 同 hurdle `//2` 病 (§4.4) |

2 warning 都是 cosmetic (IL/MJ 同步切, 几何对齐), 不阻塞使用。详: `sim2sim/viz/videos/alignment_verify_2026-05-02/ALIGNMENT_PLAYBOOK.md` §4。

---

## 3. 用法

### 3.1 audit (验对齐)

```bash
conda activate env_alp_mj
python sim2sim/audit_terrain_alignment.py \
  sim2sim/artifacts/aligned_templates_d0.6_seed42/dumps/parkour_step_d0.6_seed42_h0.08.json
```

### 3.2 MJ deploy

```bash
DUMP=sim2sim/artifacts/aligned_templates_d0.6_seed42/dumps/parkour_step_d0.6_seed42_h0.08.json
XML=sim2sim/artifacts/aligned_templates_d0.6_seed42/xml_links/scene_aligned_parkour_step_d0.6_h0.08_perbox.xml

python sim2sim/deploy_mujoco.py \
  --xml "$XML" --terrain_meta "$DUMP" \
  --parkour --cmd_vel 0.5 --duration 20 --no_viewer \
  --record /tmp/test.mp4
```

### 3.3 IL record (用同 seed 复现训练时地形)

```bash
conda activate env_alp
python scripts/rsl_rl/record_isaaclab.py \
  --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0 \
  --checkpoint <path> \
  --terrain parkour_step --difficulty 0.6 --terrain_seed 42 \
  --no_noise --cmd_vel 0.5 --n_steps 1000 --headless
```

---

## 4. 重新生成 (re-dump / re-build)

如果 IL terrain function / cfg 改了, 重生 dump + XML:

```bash
# Dump (4 terrain × 2 hscale = 8)
conda activate env_alp_mj
for T in parkour parkour_hurdle parkour_step parkour_gap; do
  for H in 0.08 0.10; do
    python sim2sim/dump_il_terrain_primitives.py \
      --terrain $T --difficulty 0.6 --seed 42 --tag h${H}
  done
done

# Build XML (4 terrain × 2 hscale = 8)
for T in parkour parkour_hurdle parkour_step parkour_gap; do
  for H in 0.08 0.10; do
    if [ "$T" = "parkour" ]; then
      python sim2sim/build_parkour_per_stone_box.py --difficulty 0.6 --seed 42 --tag h${H}
    else
      python sim2sim/build_${T}_per_box.py --difficulty 0.6 --seed 42 --tag h${H}
    fi
  done
done

# Re-audit + 同步本目录
for T in parkour parkour_hurdle parkour_step parkour_gap; do
  for H in 0.08 0.10; do
    DUMP=sim2sim/artifacts/terrain_dumps/${T}_d0.6_seed42_h${H}.json
    python sim2sim/audit_terrain_alignment.py "$DUMP" || echo "FAIL: $DUMP"
    cp "$DUMP" sim2sim/artifacts/aligned_templates_d0.6_seed42/dumps/
  done
done
```

XML symlinks 自动跟着 target 走, 不需重链。

---

## 5. 命名约定

```
<terrain>_d<difficulty>_seed<seed>_h<hscale>.json     # dump
scene_aligned_<terrain>_d<difficulty>_h<hscale>_<suffix>.xml   # XML
suffix: parkour stones = perstone_v2, others = perbox
```

`teacher` 训练 hscale=0.08 → 用 h0.08 模板。`student` 训练 hscale=0.10 → 用 h0.10 模板。**不要混用** (mismatch 会让物理墙宽改变, sim2sim 跨不过去, 详 hurdle_research.md)。

---

## 6. 相关文档

- [ALIGNMENT_PLAYBOOK.md](../../viz/videos/alignment_verify_2026-05-02/ALIGNMENT_PLAYBOOK.md) — pipeline + L1/L2 audit 框架 + 已知 cosmetic 4.x
- [hurdle_research.md](../../viz/videos/alignment_verify_2026-05-02/hurdle_research.md) — hurdle `//2` + 顶点 off-by-one 双 bug 研究
- [parkour_research.md](../../viz/videos/alignment_verify_2026-05-02/parkour_research.md) — parkour stones 倾斜板研究 (IL/MJ byte-aligned by construction)
- `sim2sim/audit_terrain_alignment.py` — L1+L2 audit 脚本
- `sim2sim/run_fricsweep.sh` + `run_fricsweep_all5.sh` — 批量录制脚本 (5 ckpt × 96 视频 = 480)
