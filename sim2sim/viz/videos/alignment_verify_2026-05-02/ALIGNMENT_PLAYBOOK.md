# Sim2sim Alignment Playbook

A-LP `parkour_isaaclab` (IL) → MuJoCo (MJ) per-box terrain alignment workflow + audit guide.

Last updated: 2026-05-03 after step terrain L1/L2 audit.

---

## 1. Pipeline 架构

```
IL terrain function (parkour_isaaclab/terrains/extreme_parkour/extreme_parkour_terrians.py)
                          │
                          ▼
              手抄 RNG 顺序 ← ⚠️ 失配风险点
                          │
                          ▼
dump_il_terrain_primitives.py (镜像 IL 写 hf 的逻辑, 输出 per-step JSON)
                          │
                          ▼
       artifacts/terrain_dumps/<terrain>_d<D>_seed<S>_h<H>.json
                          │
                          ▼
build_parkour_<terrain>_per_box.py (读 JSON, 出 MJ XML, 每 step 1 个 box)
                          │
                          ▼
       assets/.../scene_aligned_<terrain>_d<D>_h<H>_perbox.xml
                          │
                          ▼
deploy_mujoco{,_student}.py 加载 XML + JSON → robot 跑
```

3 个独立 codepath 必须保持一致:
- IL terrain function (训练源真相)
- dump script (复制 IL 逻辑到 JSON)
- build script (从 JSON 出 XML)

任何一个 desync = 静默失配。

---

## 2. L1 + L2 audit 框架 ⭐

**关键经验** (2026-05-03 step audit 漏过的教训):

多 primitive 几何 audit 必须双层验:

| Layer | 查啥 | 漏掉后果 |
|---|---|---|
| **L1 单 primitive** | 每 box 自己 (x_lo, x_hi, y_lo, y_hi, z), 量化精度, corridor 宽度 | 单 box 几何错 |
| **L2 相邻关系** | (i, i+1) 的 y 中心差 / x 边界共享 / z 跳变 / IL-vs-MJ 墙位 | 拼装错位, 用户视频 1 眼看出 |

**只查 L1 不查 L2 = 必漏视觉错位** (e.g. step 3→4 y_center +0.5m 漂移)。

工具: `sim2sim/audit_terrain_alignment.py` — 4 个 terrain dispatcher **全覆盖**: step / hurdle / gap / parkour (stones)。

---

## 3. 新 cfg / 新地形对齐 checklist

### Step 0: cfg 同步

打开新 IL cfg, 列**所有字段**改动, 同步到:
- `dump_il_terrain_primitives.py` 顶部常量 (`STEP_CFG`, `HURDLE_CFG`, ...)
- 漏一个 = 静默失配

### Step 1: RNG 同序检查

dump 必须**完全镜像** IL terrain function 的 `np.random` 调用顺序。Diff 前 5 个 random call:

```python
# IL parkour_step_terrain (line 204-217):
rand_x = np.random.randint(...)   # 1
rand_y = np.random.randint(...)   # 2
# ... (loop 内每 iter 同顺序)
```

dump 必须 1:1 同序。IL 加新 random call → dump 同步加。

### Step 2: 重跑 dump

```bash
conda activate env_alp_mj
python sim2sim/dump_il_terrain_primitives.py \
  --terrain <NAME> --difficulty <D> --seed 42 --tag h<HSCALE>
```

### Step 3: 重跑 build

```bash
python sim2sim/build_parkour_<NAME>_per_box.py \
  --difficulty <D> --seed 42 --tag h<HSCALE>
```

### Step 4: ⭐ Audit (必须)

```bash
python sim2sim/audit_terrain_alignment.py \
  sim2sim/artifacts/terrain_dumps/<NAME>_d<D>_seed42_h<HSCALE>.json
```

通过标准:
- L1 警告 = 0
- L2 x_share = ✓ 全部
- L2 IL-vs-MJ wall offset 在 ±1 cell 内 (不要 5+ cell)

### Step 5: 4 视频实测对照

teacher MJ + IL, student MJ + IL 各录一次:
- 几何整体形状一致 (step 数 + 高度梯度)
- IL 跟 MJ teacher 通过率近似 (gap 大 = collision 不一致)
- 录到 `viz/videos/alignment_verify_<DATE>/<policy>/<terrain>/{mj,il}.mp4`

### Step 6: 红线警报

立刻停下查 bug:

| 信号 | 病灶 |
|---|---|
| 🔴 audit L2 1-cell offset 突变 5+ cells | build script slope correction 跟不上新 cfg |
| 🔴 IL 7/7 但 MJ 0/7 (phys_pass=1) | 几何对但 obs 不一致 |
| 🔴 audit L1 警告 > 0 | 量化或 corridor 宽度 cfg 漏同步 |
| 🔴 视频 step 数对不上 | dump 漏抄 RNG / loop 边界 |

---

## 4. 已知 cosmetic 现象 (不 fix, 标记)

### 4.1 相邻 step y_center 0.5m 漂移

**原因**: IL 每 step 独立采样 `rand_y` (line 206), MJ box 离散渲染暴露错位。
**结论**: IL 设计自带, IL 训练时学的就是这, MJ collision 一致, **不是 bug**。
**触发**: 任何 parkour_* terrain 都有, 跟 step_height/half_valid_width 无关。

### 4.2 IL-vs-MJ 1-cell wall offset (~0.08-0.10m)

**原因**: IL `slope_threshold` 逐顶点算墙位置, MJ build script 一个 step pair 用一个 x 边界。在相邻 step y corridor 不对称 + z 跳变的 y 区段, MJ box 多/少伸 1 cell。
**结论**: cosmetic, collision 不变, 视觉略锯齿。
**修复成本**: 改 build script 按 y 区段切多 box, 工程量大, 不值。

### 4.3 hurdle: `//2` 切片 + 顶点 off-by-one 双 bug (terrain-specific)

`extreme_parkour_terrians.py:156` 用 `[mid - n//2 : mid + n//2]` 切片:
- `stone_len_cells` 奇数 → 实际写入 `2*(n//2)` 顶点, 砍 1 cell
- 物理墙顶宽 = `(slice - 1) × h` (顶点 N 个跨 N-1 段)

→ 物理墙宽 cfg → 实际, 经 round + //2 + 顶点视角 3 层取整, **课程 difficulty d=0.2~0.8 物理墙宽塌成单档** (见 `viz/videos/alignment_verify_2026-05-02/hurdle_research.md` §3 表)。

audit script `audit_l1_hurdle()` 自动 flag stone_len 奇偶 + 计算 expected phys 顶宽。

### 4.4 gap: `gap_size//2` 切片 (跟 hurdle 同病)

`extreme_parkour_terrians.py:100` 用 `hf[dis_x - gap_size//2 : dis_x + gap_size//2]` 切片写 pit slab:
- `gap_size_cells` 奇数 → 实际 pit 宽 = `2*(gap_size//2)` cells, 砍 1 cell
- 例: cfg `gap_size=0.5m` + hscale=0.1 → `gap_size_cells=5` (奇) → 实际 pit 4 cells = 0.4m

**结论**: cosmetic, IL 训练时学的就是这, MJ build script 镜像同样 //2 → 几何一致。**audit `audit_l1_gap()` 自动 flag**, L2 验 bridge 间 x_gap 跟 expected pit width (= `2*(gap_size//2)`) 一致。

### 4.5 parkour stones: 相邻 stone y_center 全部 BIG-YSHIFT (terrain-specific)

`parkour_terrain` (line 230-294) 每个 stone 独立采样:
- `pos_neg = round(2 * (left_right_flag - 0.5))` 每 iter 翻转 (±1 严格交替)
- `dis_y = mid_y + pos_neg * np.random.randint(dis_y_min, dis_y_max)` 在 mid_y **左右两侧**

→ 相邻 stone 的 `dis_y` 在 y 轴上对称分布, 中心差 ≈ 2 × randint(2-4 cells × hscale=0.08m) = **0.32-0.64m**, **必然超过 0.3m BIG-YSHIFT 阈值**。

**结论**: 所有相邻对都会 flag BIG-YSHIFT (parkour stones d=0.6 实测 5/5 命中), **设计如此, 不是 bug**。MJ 视频里 stone 之间 y 横移看着夸张, 但 IL collision 一致, **cosmetic**。

audit script `audit_l2_parkour()` 自动 flag pos_neg 交替 + BIG-YSHIFT count, **后者预期非 0** (跟 step 4.1 同根源, 但 step 是 rand_y on top of mid_y, parkour 是 ±randint, 振幅更大)。

### 4.6 goal_heights 单位 IL 内部不一致

`extreme_parkour_terrians.py`:
- `parkour_step_terrain` line 227: 返回 cells (无 ×vscale)
- 其他 terrain (line 115, 168, 294, 388): 返回米 (×vscale)

**结论**: 但 IL 端 `parkour_event.py` 的 `total_heights` **只在 `if self.debug_vis:` 内消费**, 仅 viz callback 用, **不进 reward / obs / policy**。MJ deploy 也不读。完全 cosmetic。
### 4.7 priv_latent[4] friction obs 部署侧 dead slot

**原因**: 部署 bundle `hist_encoding=True`, actor 走 history encoder 不读 priv_latent 槽。
**结论**: E7 修是 sanity, 不解锁通过率数据。

---

## 5. 推荐根治路线 (future refactor)

现状: 3 codepath (IL / dump / build) 手抄同步, 失配风险持久。

根治: **IL 跑训练时直接 dump hf + goals + per-step metadata 到 JSON** → MJ build 读 JSON → 一份代码不分叉。

落地步骤:
1. `parkour_isaaclab/terrains/parkour_terrain_generator.py` 加 `dump_to_json` 钩子, 在 `_get_terrain_mesh` 之后跑
2. 训练第一次跑就出全 4 terrain 的 dump
3. 删 `dump_il_terrain_primitives.py` (废弃)
4. build script 不变 (本来就读 JSON)

工作量 ~1 天, 解决所有未来 IL terrain 改动同步问题。

---

## 6. 文件索引

| 文件 | 作用 |
|---|---|
| `parkour_isaaclab/terrains/extreme_parkour/extreme_parkour_terrians.py` | IL terrain functions (训练真相) |
| `parkour_isaaclab/terrains/utils.py` | `parkour_field_to_mesh` + `convert_height_field_to_mesh` (slope_threshold 在此) |
| `sim2sim/dump_il_terrain_primitives.py` | 镜像 IL 出 JSON dump |
| `sim2sim/build_parkour_<NAME>_per_box.py` | JSON → MJ XML, 4 个 (gap/hurdle/step/parkour stones) |
| `sim2sim/audit_terrain_alignment.py` | L1+L2 audit (step + hurdle + gap + parkour stones, 4 个全覆盖) |
| `sim2sim/artifacts/terrain_dumps/` | dump JSON 存放 |
| `sim2sim/assets/mujoco_menagerie/unitree_go2/` | MJ XML 存放 |
| `sim2sim/viz/videos/alignment_verify_*/` | 验证视频 (teacher/student × terrain × {mj,il}.mp4) |

---

## 7. Git history 关键节点

- 2026-04-29: per-stone box 替 trimesh, 绕 MJ 凸包 wedge bug
- 2026-05-02: metric pipeline fixes (priv_latent dead-slot 定性 cosmetic)
- 2026-05-03: step terrain L1+L2 audit, audit script + playbook 落地
- 2026-05-03: parkour stones (terrain="parkour") L1+L2 audit dispatcher 接入, 4 个 terrain 全覆盖

---

## 8. 经验教训

multi-primitive 几何 audit 必拆 L1 + L2 双层: L1 查单件几何 (x_lo/x_hi/z 等), L2 查相邻件关系 (cross-piece deltas)。只审 L1 会漏装配级错位 (例: step 间 y 横移), audit 报告必须包含相邻件 deltas, 不能只列 per-piece 数据。
