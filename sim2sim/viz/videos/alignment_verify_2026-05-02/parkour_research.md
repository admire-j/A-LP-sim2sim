# Parkour 踩石地形几何研究 (2026-05-03)

研究 IsaacLab 端 `parkour_terrain` (踩石/tilted stones) 的实际几何 vs cfg 想要的, 与 sim2sim MJ box 部署的对齐情况。

**关键差异 vs hurdle**: 踩石是**倾斜斜坡** (tilted ramp), IL 用 `np.linspace` 原生表达, **不依赖 slope_threshold 补丁** → IL trimesh 与 MJ box 1:1 byte-aligned by construction, 没有 hurdle 那种 `//2` + 顶点 off-by-one 的双 bug。

---

## 1. cfg 链路

```
config/parkour.py                    ExtremeParkourTerrainCfg (无 student override, 教师生用同 hscale=0.08)
extreme_parkour_terrains_cfg.py:37   function = parkour_terrain
extreme_parkour_terrains_cfg.py:38   pit_depth = (0.2, 1)                            ← 米, 每地形随机
extreme_parkour_terrains_cfg.py:39   stone_width = 1.0                                ← 米, 固定
extreme_parkour_terrains_cfg.py:40   last_stone_len = 1.6                             ← 米, 固定
extreme_parkour_terrains_cfg.py:41   x_range = '-0.1, 0.1+0.3*difficulty'             ← 米, x 间距 randint 范围
extreme_parkour_terrains_cfg.py:42   y_range = '0.2, 0.3+0.1*difficulty'              ← 米, y 横偏 randint 范围
extreme_parkour_terrains_cfg.py:43   stone_len = '0.9 - 0.3*difficulty, 1 - 0.2*difficulty' ← 米, 每地形 uniform + 量化
extreme_parkour_terrains_cfg.py:44   incline_height = '0.25*difficulty'               ← 米, 斜坡高度 (从中心到边缘)
extreme_parkour_terrians_cfg.py:45   last_incline_height = 'incline_height + 0.1 - 0.1*difficulty'
```

**hscale 一致**: teacher/student 都用 0.08m, 无 hurdle 那种 `parkour_student_cfg.py` 覆盖。

---

## 2. parkour 各维度

| 维度 | 决定因素 | 与 difficulty 关系 |
|---|---|---|
| **stone_len (x 方向)** | uniform(0.9-0.3d, 1-0.2d) → `2×round(/2, 1)` → `/hscale` | 连续, 但量化粒度粗 |
| **stone_width (y 方向)** | 固定 1.0m | 不变 |
| **last_stone_len** | 固定 1.6m | 不变 |
| **incline_height** | `0.25 × d` 米 | 完全连续, 0~0.25m |
| **last_incline_height** | `ih + 0.1 - 0.1 × d` | d↑ 时差距收窄 |
| **stone 间 x_gap** | randint(stone_len + round(-0.1/h), stone_len + round((0.1+0.3d)/h)) - stone_len | 随 d ↑, 间距上限增 |
| **stone y 横偏** | `pos_neg × randint(round(0.2/h), round((0.3+0.1d)/h))` | 严格左右交替 |
| **pit_depth** | uniform(0.2, 1)m, **每地形随机一次** | 不随 d 变 |
| **stone 数** | `num_goals - 2 = 6` (NUM_GOALS=8 hardcoded) | 不变 |

---

## 3. stone_len 量化 (奇葩但无 bug)

`extreme_parkour_terrians.py:240-243`:
```python
stone_len = eval(cfg.stone_len, {"difficulty": difficulty})  # tuple
stone_len = np.random.uniform(*stone_len)                     # 米 float
stone_len = 2 * round(stone_len / 2.0, 1)                     # 量化到 0.2m 倍数
stone_len = round(stone_len / cfg.horizontal_scale)           # 转 cells
```

`2 × round(x/2, 1)` = 把 x 量化到 0.2m 网格 (奇怪写法但等价于 `round(x*5)/5`)。

### d=0.6 实测

- uniform(0.9-0.18, 1-0.12) = uniform(0.72, 0.88)
- 量化后落在 {0.6, 0.8, 1.0}m 中之一
- /0.08 → cells ∈ {7~8, 10, 12~13} (banker's rounding)
- 实测 seed=42: `stone_len_cells = 10` (0.80m)

stones 0-4 全用同一 stone_len (一次采样), stone 5 用 `last_stone_len = 1.6m → 20 cells`。

**无 hurdle `//2` 砍 1 格 bug**: 这里 `stone_len // 2` 在切片 `[mid - n//2 : mid + n//2]` 用 (line 277, 280), n 偶数时无损 (10, 20 都是偶数)。**奇数 stone_len 会触发同 bug** (这里幸运没踩到)。

---

## 4. incline_height + slope 公式

```python
incline_height = round(0.25 * d / vscale)   # cells, e.g. d=0.6 → 30 cells = 0.150m
last_incline_height = round((ih + 0.1 - 0.1*d) / vscale)
# d=0.6: 0.15 + 0.04 = 0.19m → 38 cells

# 切片写入:
heights = np.tile(np.linspace(-ih, +ih, stone_width), (stone_len, 1)) * pos_neg
# 形状 (stone_len, stone_width), 沿 y 轴线性渐变 -ih → +ih
```

**slope 计算** (vertex 视角, 跟 MJ build 对齐):
```
sw_world = (stone_width_cells - 1) × hscale = 11 × 0.08 = 0.88m
slope    = (2 × ih_world) / sw_world
roll_rad = pos_neg × atan(slope)
```

| stone | ih_world | slope | roll |
|---|---|---|---|
| 0-4 | 0.150m | (2×0.15)/0.88 = 0.341 | atan = ±18.82° |
| 5 (LAST) | 0.190m | (2×0.19)/0.88 = 0.432 | atan = ±23.36° |

---

## 5. IL 怎么造踩石 (linspace 渐变 height field, 无 slope_threshold)

**关键不同 vs hurdle**: 踩石是连续斜坡, height field **天生能表达** (高度图就是干这个的)。每个 stone 写入:

```python
# extreme_parkour_terrians.py:279-280
heights = np.tile(np.linspace(-ih, +ih, stone_width), (stone_len, 1)) * pos_neg
height_field_raw[dis_x - sl//2 : dis_x + sl//2, dis_y - sw//2 : dis_y + sw//2] = heights + dis_z
```

每 stone 占 `stone_len × stone_width` 顶点矩形, **沿 y 轴线性升降**。`pos_neg` 决定哪边高 (+1 = 右高, -1 = 左高), 每 iter `left_right_flag = 1 - left_right_flag` toggle, 严格交替。

stones **彼此孤立** (在 pit 里, 周围是 -100 cells = -0.5m 的坑), `slope_threshold` 不参与 stone 之间的几何 (不像 hurdle/step 需要切垂直墙)。

→ **IL trimesh 顶点位置 = MJ box 几何 by construction**, 无中间补丁, 无 1-cell 漂移。

---

## 6. 实测对比 (d=0.6, seed=42)

| 维度 | 数值 |
|---|---|
| hscale / vscale | 0.08m / 0.005m |
| n_stones | 6 (num_goals=8 - 2) |
| stone_len_cells | 10 (0.800m) |
| stone_width_cells | 12 (0.960m, vertex span 0.88m) |
| last_stone_len_cells | 20 (1.600m) |
| incline_height_cells | 30 (0.150m) |
| last_incline_height_cells | 38 (0.190m) |
| 中间 stones slope | ±18.82° |
| 末 stone slope | ±23.36° |
| pit_depth_cells | -100 (-0.500m) |
| pos_neg 序列 | +1, -1, +1, -1, +1, -1 (严格交替 ✓) |

---

## 7. MJ 怎么造踩石 (per-stone 倾斜薄板)

`build_parkour_per_stone_box.py:127-148`:
```python
sl = (stone_len_cells - 1) * HSCALE       # vertex span x
sw = (stone_width_cells - 1) * HSCALE     # vertex span y
ih_world = incline_height_cells * VSCALE
slope = (2 * ih_world) / sw
roll_rad = pos_neg * math.atan(slope)
box_sw = sw / cos(roll_rad)               # 倾斜后投影补偿

<geom type="box" pos="cx cy cz" size="sl/2 box_sw/2 0.025"
      euler="roll_rad 0 0"/>
```

- 厚 0.05m 薄板 (cosmetic, collision 顶面才参与)
- `(stone_len-1) × h` 顶点视角跨度, 跟 IL linspace 顶点跨度精确匹配
- `box_sw = sw / cos(roll)` 抵消倾斜投影使顶面 ground projection = `sw`

---

## 8. IL vs MJ byte-alignment (audit 过)

`audit_terrain_alignment.py audit_l1_parkour + audit_l2_parkour + audit_l2_parkour_il_vs_mj` 实测:

| 检查项 | 结果 |
|---|---|
| L1 单 stone 尺寸全 6 个对齐 cfg | ✅ |
| L1 pos_neg ∈ {±1} | ✅ |
| L1 incline match (last 用 last_incline_height) | ✅ |
| L1 z_offset == 0 | ✅ |
| L2 stone overlap | 0 ❌ |
| L2 pos_neg 交替 break | 0 ✗ |
| L2 pit_floor 完全覆盖 | ✅ |
| L2 end_landing 衔接 (gap=0) | ✅ |
| L2 IL/MJ slope 一致 (公式同) | ✅ |
| L2 BIG-YSHIFT (>0.3m dy) | **5/5** (cosmetic, 见 §9) |

audit exit code = 0 (clean)。

---

## 9. 已知 cosmetic 现象

### 9.1 5/5 stone 间 BIG-YSHIFT (相邻 dy_center 0.32~0.48m)

**原因**: IL 每 stone `dis_y = mid_y + pos_neg × randint(dis_y_min, dis_y_max)`, `pos_neg` 严格交替。两相邻 stone 在 mid_y **左右两侧**, dy 振幅 ≈ 2 × randint。

d=0.6 时 `y_range=(0.2, 0.36)m`, `dis_y_min/max ≈ 2.5/4.5 cells → randint(2, 4)` 给 cells ∈ {2, 3}, 单 stone 横偏 0.16~0.24m, 两相邻和 = **0.32~0.48m** (实测命中)。

**结论**: IL 设计如此, 不是 bug。MJ 视频里 stone 之间 y 横移看着夸张, 但 collision 与 IL 一致 (teacher MJ 7/7 满分通过 = 几何 OK)。

跟 step 4.1 同根源 (rand_y per primitive), 振幅更大。

### 9.2 stone 0↔1 touching (x_gap=0)

**原因**: x 间距 = `randint(stone_len + round(-0.1/h), stone_len + round((0.1+0.3d)/h))`, d=0.6 + h=0.08 → randint(9, 14) - stone_len(10) = `x_gap ∈ [-1, 3] cells`。

`-1` 意味相邻 stones x 上**重叠 1 cell**, IL 后写覆盖前写 (height field 覆盖语义)。**实测 seed=42 0→1 落在 x_gap=0 (touching)**, 没踩到 -1 overlap。

audit `audit_l2_parkour()` 标 `❌STONES-OVERLAP` (-1 触发) / `➕TOUCHING` (0 触发, info)。本 dump 仅 1 个 touching, 0 overlap。

### 9.3 stone_len 量化粒度粗 (0.2m 网格)

`2 × round(stone_len_m / 2, 1)` 量化到 0.2m → cell 化后 d=0.0~1.0 全 range 落在 {6, 8, 10, 12} cells 中, **课程粒度 4 档**。比 hurdle 3 档稍好但仍粗。

---

## 10. IL vs MJ 总览

| | IL | MJ |
|---|---|---|
| 怎么造 stone | linspace 渐变 height field → trimesh | 倾斜薄板 + euler roll |
| 是否需 slope_threshold | **不需要** (天然斜坡) | N/A |
| 顶点 off-by-one bug | 无 (stone 内部连续) | 无 (build script `(n-1) × h` 抵消) |
| sim2sim 几何对齐 | ✅ byte-aligned by construction | |

跟 hurdle 对比:

| | hurdle (垂直墙) | parkour (倾斜板) |
|---|---|---|
| height field 表达天然性 | ❌ 需 slope_threshold 补丁 | ✅ linspace 原生 |
| `//2` 切片 bug | ✅ 触发 (奇数 stone_len 砍 1 格) | 🟡 可触发但 cfg 量化到 0.2m → 通常落偶数 |
| 顶点 off-by-one | ✅ 触发 (墙宽 = (slice-1)×h) | 🟡 不影响 (stone 连续无 vertex 拉伸) |
| teacher/student hscale 不同 | ✅ 触发 (0.08 vs 0.10) | ❌ 同 0.08 |
| sim2sim byte-aligned 难度 | 高 (需分流 dump h0.08/h0.10) | 低 (一份 dump 通吃) |

---

## 11. 根因总结

| 类别 | 现象 | 影响 |
|---|---|---|
| 🟢 几何对齐 | IL/MJ 1:1 byte-aligned, 无 1-cell 漂移 | 无 |
| 🟢 课程难度 | incline_height 连续 (vscale=0.005), stone_len 0.2m 网格 4 档 | 难度变化主要靠 incline_height, OK |
| 🟡 视觉 BIG-YSHIFT | 相邻 stone y 中心差 0.32-0.48m, MJ box 暴露 | cosmetic, IL 设计 |
| 🟡 stone overlap 潜在 | x_range 下限允许 -1 cell (但 seed=42 没触发) | 边界条件, 极个别 seed 可能触发 IL height field 覆盖 |
| 🟡 pit_depth 每地形随机 | uniform(0.2, 1)m, 不可控 | sim2sim XML 复现需读 dump 取实际 pit_depth |

---

## 12. 修复建议 (优先级低)

| 优先级 | 修复 |
|---|---|
| P3 | 切片改 `[start : start + n]` 写法消除 `//2` 砍 1 格 (跟 hurdle 同) — 不急, 当前 cfg 量化到偶数 cell |
| P3 | x_range 下限改非负, 消除潜在 stone x-overlap (实际跑没踩到) |
| P4 | stone_len 量化粒度细化 (0.2m → 0.1m), 让难度课程多 1 倍 |

---

## 13. 验证视频

```
teacher/parkour/il.mp4   IsaacLab teacher d=0.6 seed=42 — 6 stones, slope 18.82° (mid) / 23.36° (last)
teacher/parkour/mj.mp4   MuJoCo  teacher 同 dump — 1:1 几何对齐
student/parkour/il.mp4   IsaacLab student d=0.6 seed=42 — 同 cfg
student/parkour/mj.mp4   MuJoCo  student 同 dump — 1:1 几何对齐
```

肉眼对照 il vs mj: stone 倾斜方向 (pos_neg 左/右高) + slope 大小 + stone 间 y 横移 + x 间距 应一致。teacher 和 student 几何相同 (无 hscale 分流)。

---

## 14. 遗留 (暂不改)

- **stone_len 量化粒度细化** (P4): 改了要重训, 当前 4 档 cell 数已够 demo。
- **x_range 下限非负**: 同上, 改了 cfg 改训练分布, ckpt 失配。
- **pit_depth 固定**: cfg 写 `(0.2, 1)` uniform, dump 已记录实际值, MJ build 读 dump → sim2sim 一致, 不必改 IL。
