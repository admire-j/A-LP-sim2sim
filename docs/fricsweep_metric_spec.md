# Sim2Sim 基线规范 (v2.1 / 2026-05-03)

> 复用基线: **per-experiment 评价 metric** + **地形对齐前置条件** + **视频录制规范**.
> 改任一环节先读这份. 文件名保留 `fricsweep_metric_spec.md` 兼容旧链接.

---

## 0. 文档导航

| 节 | 内容 |
|---|---|
| 0.5 | 适用范围与层次 (per-scenario vs invariant; metric layer vs alignment layer) |
| 1 | 设计目标 |
| 2 | Pass 准则 (strict + phys) |
| 3 | `[metric]` 输出行字段表 (含 IL/MJ asymmetry) |
| 4 | 阈值常量与默认值 (含 file:line 锚) |
| 5 | IL vs MJ 不对称声明 + `metric_def` tag |
| 6 | Episode 边界检测 (IL only) |
| 7 | Fall 检测 (z + tilt 双路) |
| 8 | `last_goal_world_x` 来源优先级 |
| 9 | TSV / Aggregated TSV schema |
| 10 | Regex parser |
| 11 | 已知 caveats |
| 12 | 版本与变更历史 |
| 13 | 复用 checklist |
| 14 | **Sim2Sim 地形对齐前置 (audit 必跑)** |
| 15 | **视频录制规范 (canonical: A-LP/CLAUDE.md)** |
| A/B | 实测覆盖 / 关键文件位置 |

---

## 0.5 适用范围与层次

### 两层对齐, 边界明确

本文档**只覆盖第 ① 层**. 第 ② 层是前置条件, 由 §14 转链至外部脚本/wiki.

| 层 | 内容 | 本文 § | canonical 来源 |
|---|---|---|---|
| ① **Metric 层 (评价公式 + 输出格式)** | strict_pass / phys_pass 公式, `[metric]` 字段, fall 检测, episode 边界, regex 契约, TSV schema | §1–§13 | 本文 |
| ② **Pipeline 层 (obs/action/几何对齐)** | 地形几何 (L1+L2), 四元数顺序, frame (world/body), action scale, contact smoothing, depth pipeline, JIT bundle | §14 link out | `sim2sim/audit_terrain_alignment.py` |

> ⚠️ `metric_def` tag 标的是 ① 层公式版本, **不**含 ② 层 obs 版本. 跨 ckpt 比较前应同步对齐 ckpt commit + JIT bundle 日期.

### 适用 (复用) 时哪些是常量, 哪些要重导

| 维度 | 类型 | 跨场景策略 |
|---|---|---|
| 4 地形 × 2 hscale × 6 fric × 2 jreset 网格 | per-scenario | 新场景重定义 |
| `n_goals=8`, `spawn_world_x=-7.0` | per-scenario (硬编码 caveat 5/8) | 改 cfg 同时改三脚本 |
| `last_goal_x` (4 terrain × 2 hscale 表) | per-scenario | 重导 dump JSON |
| Pass 公式 + `metric_def` tag | per-scenario | 新 sim 端铸新 tag |
| Fall 检测 (z + tilt 双路) | invariant | 复用, 阈值随机器人尺寸调 |
| Episode 边界 3 路 OR 启发式 | invariant (限 auto-reset RL env) | 复用 |
| Regex parser 契约 | invariant | 复用 (字段顺序 + `.*<key>=` 前缀) |
| TSV schema | invariant | 复用 |

---

## 1. 设计目标

判定一次 fricsweep run 中机器狗在一个 (terrain, hscale, fric, jreset) 配置下:

1. 通过几个 checkpoint (`max_goal`)
2. 走多远 (`peak_x_alive` / `progress`)
3. 摔没摔 (`fall_step`)
4. 派生两个 pass 标签: `strict_pass` (alignment-locked) 与 `phys_pass` (physical 进度)

**当前覆盖**: 4 地形 (parkour / parkour_hurdle / parkour_step / parkour_gap) × 2 hscale (h=0.08 teacher / h=0.10 student) × 6 fric × 2 jreset, 共 4×2×6×2×N_ckpts 个单元.

---

## 2. Pass 准则

| 准则 | IL 公式 | MJ 公式 | 解释 |
|---|---|---|---|
| `strict_pass` | `max_goal == n_goals - 1 AND fall_step == -1` | 同 IL | 严格通过: 达到最末 checkpoint 且全程没摔 |
| `phys_pass` | `progress >= 0.90 AND fall_step == -1 AND max_goal >= n_goals - 2` | `progress >= 0.95 AND fall_step == -1` | 物理通过: 地形末端附近且没摔 |

**项目惯例**: `strict_pass` 是 primary 指标 (alignment-locked, 同训练 reward 方向), `phys_pass` 是 secondary informational. **不直接跨 sim 对比 phys 列** (见 §5).

`n_goals = 8` (cfg 常量, 由 `pe.num_goals` 在 IL 端读取, MJ 端用 `len(self.waypoints)`).

---

## 3. `[metric]` 输出行字段表

### IL stdout (12 字段, `record_isaaclab.py:465`)

```
[metric] max_goal_idx={int} completions={int} final_x={f} final_z={f}
         peak_x_alive={f} progress={f} min_z={f} fall_step={int}
         n_episodes={int} strict_pass={0,1} phys_pass={0,1} metric_def=il_loose_v2_2026-05-03
```

### MJ stdout (10 字段, `deploy_mujoco.py:502` / `deploy_mujoco_student.py:562`)

```
[metric] max_goal_idx={int}/{n_goals-1} fall_step={int}
         final_x={f} final_z={f} peak_x_alive={f} progress={f} min_z={f}
         strict_pass={0,1} phys_pass={0,1} metric_def=mj_strict_v2_2026-05-03
```

**MJ 比 IL 少**: `completions`, `n_episodes` (MJ 单 episode, 无 auto-reset).
**字段顺序** IL/MJ 不同; regex `.*<key>=` 前缀宽容 (§10).

### 字段含义

| 字段 | 类型 | 含义 | IL 来源 | MJ 来源 |
|---|---|---|---|---|
| `max_goal_idx` | int [0..n_goals-1] | run 中达到的最大 goal index (0-indexed, 7 = 末 checkpoint) | best episode `ep_max_goal` | 末帧 `cur_goal_idx` |
| `completions` | int ≥ 0 | 完整通关次数 (cur_idx 从 n_goals-1 → 0 转换次数) | 计 episodes | — (无此字段) |
| `final_x` | float (m, world) | 终点 x | best episode 末帧 `cur_x` | 末帧 `qpos[0]` |
| `final_z` | float (m, world) | 终点 z | 全 run 末帧 `root_pos_w[2]` | 末帧 `qpos[2]` |
| `peak_x_alive` | float (m) | 存活 (z ≥ -0.1m) 时达到的最大 x | best episode `ep_peak_x` | 全 run `max(qpos[0] where z ≥ -0.1)` |
| `progress` | float, 通常 ∈ [0, 1+]; `-1.0` = dump 缺失 | `(peak_x - spawn_x) / (last_goal_x - spawn_x)` | 同公式 | 同公式 |
| `min_z` | float (m) | 全 run 最低 z | 所有 episodes 最小 `ep_min_z` | 全 run `min(qpos[2])` |
| `fall_step` | int (-1 = 无 fall) | 首次触发 fall 的步号 | best episode `ep_fall` | 全 run 首次 fall step |
| `n_episodes` | int ≥ 1 | 检测到的 episode 数 | 1 + `is_reset` 触发次数 | — (无此字段) |
| `strict_pass` | int {0,1} | 严判通过 | 见 §2 | 见 §2 |
| `phys_pass` | int {0,1} | 物理判通过 | 见 §2 | 见 §2 |
| `metric_def` | str | 公式版本 tag | `il_loose_v2_2026-05-03` | `mj_strict_v2_2026-05-03` |

---

## 4. 阈值常量与默认值 (含 file:line 锚)

| 名称 | 值 | 作用 | 真源 (修改这里, 不是文档) |
|---|---|---|---|
| `ALIVE_Z_THRESH` | -0.1 m | `peak_x` 仅在 `z ≥ ALIVE_Z` 更新, 防坑底走累加 progress | `record_isaaclab.py:242`, `deploy_mujoco.py:446`, `deploy_mujoco_student.py:493` |
| `FALL_Z_THRESH` | -0.15 m | `z < FALL_Z` 触发 fall_step (旧 -0.3 在 d=0.6 坑底站姿边界, R3 改稳) | `record_isaaclab.py:246`, `deploy_mujoco.py:446`, `deploy_mujoco_student.py:493` |
| `FALL_TILT_THRESH` | 1.0 rad (~57°) | `\|roll\|>TILT OR \|pitch\|>TILT` 触发 fall_step | 同 FALL_Z 三处 |
| `next_goal_threshold` | 0.2 m | IL goal 半径 | `parkour_isaaclab/envs/mdp/parkours/parkour_events_cfg.py:60` |
| `reach_goal_delay` | 0.1 s | IL dwell 时间 | `parkour_isaaclab/envs/mdp/parkours/parkour_events_cfg.py:59` |
| `goal_thresh` (MJ) | 0.2 m | MJ goal 半径 (无 dwell) | `deploy_mujoco_student.py:519` |
| `spawn_world_x` | -7.0 m | 出生点 x (硬编码! caveat 5) | `record_isaaclab.py:303`, `deploy_mujoco.py:492`, `deploy_mujoco_student.py:552` |
| `n_goals` | 8 | terrain cfg goals 数 (硬编码 fallback! caveat 8) | `record_isaaclab.py:231,380`, `deploy_mujoco.py:490`, `deploy_mujoco_student.py:549` |
| IL `phys_pass` 阈值 | 0.90 + max_goal gate | 见 §5 不对称 | `record_isaaclab.py:464` |
| MJ `phys_pass` 阈值 | 0.95 (无 max_goal gate) | 见 §5 + caveat 9 | `deploy_mujoco.py:496`, `deploy_mujoco_student.py:556` |

---

## 5. IL vs MJ 不对称声明 + `metric_def` tag

**根因**: IL goal advancement = 2D radius (0.2m) + 0.1s dwell. 触发 `cur_goal_idx++` 时机器狗物理上离 `last_goal_world_x` 还差 ~0.5–1.0m. IL 自动 reset 后 peak_x 不再增长. **0.95 阈值会系统性把成功通关判 phys=0**, 故 IL 改 0.90 + max_goal>=n_goals-2 复合 gate.

MJ 不存在 auto-reset, 单 episode peak_x 持续增长直到 run 结束. 0.95 阈值 + on-axis waypoint 不会假阴 (理论 edge case 见 caveat 9).

### `sim` ↔ `metric_def` 1:1 映射

| `sim` 列 (aggregator 添加) | 脚本 | `metric_def` |
|---|---|---|
| `isaaclab` | `record_isaaclab.py` | `il_loose_v2_2026-05-03` |
| `mujoco` (kind=teacher) | `deploy_mujoco.py` | `mj_strict_v2_2026-05-03` |
| `mujoco` (kind=student) | `deploy_mujoco_student.py` | `mj_strict_v2_2026-05-03` |

### 聚合规则

`metric_def` **只在 stdout 不入 TSV** (避免 schema bump). Aggregator 添加 `sim`/`ckpt`/`kind`, **`sim` 与 `metric_def` 1:1**, 按 `sim` 分区 = 按 `metric_def` 分区. 跨 sim 直接对比 `phys` 列**无意义**.

> 第 4 个 sim 端 (Gazebo / metric_def 变种) 引入时, `sim` ↔ tag 等价失效, 必须升 schema (caveat 7).

---

## 6. Episode 边界检测 (IL only)

IL env 在以下条件 auto-reset, `cur_goal_idx[env_ids] = 0` (`parkour_event.py:176`):

1. 通关: `cur_goal_idx >= num_goals` (`terminations.py:36`)
2. 摔倒: `root_z < -0.25` (`terminations.py:37`)
3. 翻车: `\|roll\|>1.5 OR \|pitch\|>1.5 rad` (`terminations.py:32-33`)
4. 超时: `episode_length_buf >= max_episode_length`

`record_isaaclab.py` 跨 reset 累加 metric 会污染 → **per-episode tracking + best-episode 选择**.

### 检测启发式 (3 路 OR)

```python
is_reset = (
    i > 0 AND (
        # A 路: goal 计数器从高位掉到 0 (最常见, 含通关 + 摔倒 + 超时)
        (cur_idx < prev_goal_idx AND prev_goal_idx > 0)
        OR
        # B 路: 背靠背 reset (前帧已 0, 但 ep_max_goal > 0 说明本 ep 真在动)
        (cur_idx == 0 AND ep_max_goal > 0 AND prev_goal_idx == 0)
        OR
        # C 路: fall + reset 同步, 没经过 goal 直接被 reset, 检测 x 瞬移回 spawn
        (ep_peak_x > spawn_x + 1.0 AND abs(cur_x - spawn_x) < 0.5)
    )
)
```

> ⚠️ C 路 `1.0`/`0.5` 容差按 `spawn_world_x=-7.0` 校准. 改 env_origins 同步重调 (caveat 5).

### Best-episode 选择

每帧维护 `ep_max_goal / ep_peak_x / ep_fall / ep_min_z / ep_last_x`. 检测到 reset 即 commit 到 `episodes`, 重置进入下一 episode.

run 结束:
```python
best = max(episodes, key=lambda e: (e['max_goal'], e['peak_x']))
max_goal = best['max_goal']; peak_x_alive = best['peak_x']
fall_step_log = best['fall']; final_x = best['last_x']
min_z_seen = min(e['min_z'] for e in episodes)
```

### 初始 `prev_goal_idx`

```python
prev_goal_idx = int(pe_track.cur_goal_idx[0].item()) if pe_track else 0
ep_max_goal = prev_goal_idx
```

---

## 7. Fall 检测 (z + tilt 双路)

```python
if ep_fall < 0:
    if cur_z < FALL_Z_THRESH:           # -0.15m
        ep_fall = i
    else:
        roll  = atan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
        pitch = asin(clamp(2*(qw*qy - qz*qx), -1, 1))
        if abs(roll) > FALL_TILT_THRESH or abs(pitch) > FALL_TILT_THRESH:  # 1.0 rad
            ep_fall = i
```

### 四元数顺序

| sim | 来源 | 顺序 |
|---|---|---|
| IL | `robot.data.root_quat_w[0]` | (w, x, y, z) |
| MJ | `data.qpos[3:7]` | (w, x, y, z) MuJoCo freejoint 标准 |

### 各 fall case 覆盖

| 场景 | 旧 metric (z<-0.3) | 新 metric (z<-0.15 OR tilt>1.0) |
|---|---|---|
| 🕳️ gap 掉坑 (z=-0.5) | ✅ | ✅ |
| 🕳️ 站坑底 (z≈-0.3 边界) | ⚠️ 可能不抓 | ✅ |
| 🌉 桥上 roll 翻车 (z=+0.3, roll>1.0) | ❌ 漏 | ✅ tilt 抓 |
| 🪜 step 上 pitch 前翻 (z=+0.3, pitch>1.0) | ❌ 漏 | ✅ tilt 抓 |
| 🐌 卡死塌姿势 (z=+0.1, tilt 大) | ❌ 漏 | ✅ tilt 抓 |
| 🐢 站立卡死 (z=+0.4 但不动) | ❌ | ❌ (不算 fall, 靠 max_goal 兜) |
| 🏃 hurdle 跳跃瞬态 pitch ~30-45° | ✅ | ✅ (不会误报, < 57° 阈值) |

### 实证 case

`IL student_10k_a4 hurdle fric=1.0`: `min_z=+0.095` (z 全程 > -0.15 不可能 z-fall) + `fall_step=942` → 必然 tilt 触发. 老 metric 必判 pass, 新 metric 抓到真翻车.

### Termination vs metric 严苛度

| 阈值 | termination (IL env) | metric (本文) | 关系 |
|---|---|---|---|
| Fall z | -0.25m | -0.15m | metric 比 term 早抓 ~0.1m |
| Fall tilt | 1.5 rad | 1.0 rad | metric 比 term 早抓 ~0.5 rad |

故 metric `fall_step` ≤ env termination step (若都触发).

---

## 8. `last_goal_world_x` 来源优先级

```
1. (主) terrain dump JSON
   sim2sim/artifacts/terrain_dumps/{terrain}_d{D}_seed{S}_h{H}.json
   读 goals_xy[-1][0]

2. (兜底) hardcoded fallback table — 仅 d=0.6/seed=42/h∈{0.08,0.10}
   {('parkour', 0.08): 2.00, ('parkour', 0.10): 1.80,
    ('parkour_hurdle', 0.08): 5.68, ('parkour_hurdle', 0.10): 7.40,
    ('parkour_step', 0.08): 0.96, ('parkour_step', 0.10): 1.60,
    ('parkour_gap', 0.08): 6.40, ('parkour_gap', 0.10): 5.80}

3. (失败) -1.0 → progress = -1.0 → phys_pass = 0
```

**单元验证**: 8/8 dump JSON 与 fallback 表完全一致 (Δ=0).

**MJ 端**: 不用此优先级表, 直接 `last_goal_x = float(self.waypoints[-1][0])` 从加载的 `terrain_meta` 读.

---

## 9. TSV schema

### Per-config TSV (`sim2sim/viz/videos/<sim>_<kind>_parkour/<TAG>/<TAG>.tsv`)

| col | 名 | 类型 | 注 |
|---|---|---|---|
| 1 | terrain | str | parkour / parkour_hurdle / parkour_step / parkour_gap |
| 2 | fric | float | 0.4 / 0.7 / 1.0 / 1.3 / 1.6 / 1.9 |
| 3 | jreset | str | clean / noisy |
| 4 | max_goal | int | 0..7 |
| 5 | fall_step | int | -1 = no fall |
| 6 | final_x | float | m |
| 7 | final_z | float | m |
| 8 | peak_x | float | m |
| 9 | progress | float | -1.0 = dump+表都失败, 否则 [0, 1+] |
| 10 | min_z | float | m |
| 11 | strict | int {0,1} | strict_pass |
| 12 | phys | int {0,1} | phys_pass |

### Aggregated TSV (`sim2sim/viz/videos/2026-05-03_fricsweep_aggregated.tsv`)

| col | 名 | 来源 |
|---|---|---|
| 1 | sim | mujoco / isaaclab (aggregator 注入) |
| 2 | ckpt | teacher_50k / teacher_10k_baseline / student_50k / student_10k_baseline / student_10k_a4 |
| 3 | kind | teacher / student |
| 4-15 | 12 列 | per-config tsv 直拷 |

由 `sim2sim/fricsweep/aggregate.sh` 拼接. 480 行 = 10 配置 × 48 单元.

> ⚠️ `metric_def` 不入 TSV; 当前 `sim` 列 1:1 代理 (详 §5 + caveat 7).

---

## 10. Regex parser

`sim2sim/fricsweep/_lib.sh::_append_metric` 用 sed 解析 stdout `[metric]` 行:

| 字段 | regex pattern | 备注 |
|---|---|---|
| GOAL | `.*max_goal_idx=\([-0-9]*\)\(\/[0-9]*\)\? .*` | 兼容 `7` 与 `7/7` |
| FALL | `.*fall_step=\(-\?[0-9]*\) .*` | 含负号 |
| FX/FZ/PEAK/MINZ | `.*<key>=\([+-]\?[0-9.]*\) .*` | 可选 ± |
| PROG | `.*progress=\([-0-9.]*\) .*` | 可负 (`-1.0` = dump miss) |
| STRICT | `.*strict_pass=\([01]\) .*` | 后须有空格 |
| PHYS | `.*phys_pass=\([01]\).*` | 末尾 / 后跟 metric_def 都 OK |

**契约**: `[metric]` 行字段**末尾可追加新字段** (e.g. `metric_def=...`) 不破 regex. 所有字段用 `.*<key>=` 前缀, 字段重排序也兼容. **不解析 `completions` / `n_episodes`** (IL only, 当前不入 TSV).

> ⚠️ 浮点 regex `[-0-9.]*` 宽容 (会接受 `-1.0.5` / `..3`). 上游脏值 silently 落 TSV; 校验责任在 emit 端 (`record_isaaclab.py` / `deploy_mujoco*.py`), 解析端不再防.

---

## 11. 已知 caveats

| # | caveat | 处理 |
|---|---|---|
| 1 | IL `strict_pass=1` 现意 "best episode 通关", 非 single-shot. 与旧 single-shot 数据对比有偏差 | 文档化, 不修 |
| 2 | IL phys 阈值 0.90 ≠ MJ 0.95 | metric_def tag 区分, 聚合分区 (§5) |
| 3 | `peak_x_alive` 在 z<-0.1 不更新, 入坑+爬出会跳变 | z<-0.15 已先触发 fall 锁 strict/phys=0, 不影响 pass |
| 4 | `n_episodes > 1` 表示 retry 通关, 隐藏 crash 率 | 后续 candidate: 加 `failed_ep_count` 字段 |
| 5 | `spawn_world_x = -7.0` 硬编码, 改 env_origins 静默失效 | TODO: 从 `pe.env_origins[0]` 动态读 |
| 6 | tilt 阈值 1.0 rad 在 16 case smoke 无误报, 全 480 跑可能暴露边界 | 全跑后再校准 |
| 7 | `metric_def` 不入 TSV, 当前靠 `sim` 列代理. 引入第 4 sim 端时崩 | schema v3 升级时加列 |
| 8 | `n_goals=8` 硬编码 fallback 在三脚本. terrain cfg 改 (e.g. 9 goals) → 三处必须同步改 | grep `n_goals = 8` 同步 |
| 9 | MJ `phys_pass` 无 max_goal gate. 理论上 robot 走过 last_goal_x 但绕开半径 → progress ≥ 0.95 但 max_goal < 6, 仍 phys_pass=1 | by-design (waypoints on-axis 0.2m radius 极难绕). 若新地形 waypoints off-axis 须加 gate |
| 10 | `cur_goal_idx == n_goals` (8) 通关瞬态, `terminations.py:36` 即触发 reset, metric 步进里**不可观测**. 故 `max_goal == 7` 即代表 "刚通关". 若 termination 改异步, 该不变量失效 | 文档化, 当前观察 atomic |

---

## 12. 版本与变更历史

| 版本 | 日期 | 主要改动 |
|---|---|---|
| v0 (老) | < 2026-05-01 | 单 z<-0.3 fall, hardcoded last_goal table, IL 跨 episode 累加, phys=0.95 |
| v0 修补 (b0f01ee) | 2026-05-02 | 修 E2 (completions counter) + E7 (friction obs cache, 后翻案 cosmetic) + E8 (regex 缺正号) |
| v1 (R1) | 2026-05-03 早 | per-episode tracking + 0.95→0.90 + max_goal>=n_goals-2 gate (IL only), best-episode final_x/peak_x/fall_step |
| v1 (R2) | 2026-05-03 中 | dump JSON 读 last_goal_x + prev_goal_idx 初始化 + 背靠背 reset 第 2 路 + metric_def tag |
| v2 (R3) | 2026-05-03 晚 | FALL_Z -0.3 → -0.15 + roll/pitch tilt fall (>1.0 rad) 双路 |
| v2.1 | 2026-05-03 夜 | doc scope 扩 (§0.5 层次 + §14 alignment + §15 video) + IL/MJ 字段表分离 + caveat 7-10 + file:line 锚 |
| **v2.1.1** | **2026-05-03 夜** | **冗余 trim: §3/§5/§9 反复声明 metric_def 不入 TSV 收敛 + §13 checklist 合并 termination 比较行 + §6 C 路容差 spawn_x 校准注 + §10 regex 宽容警告 (S5 lens)** |

---

## 13. 复用 checklist

迁移到新 ckpt / 新地形 / 新 sim 端时:

### 必查
- [ ] cfg 中 `gap_depth` / `pit_depth` 在 [0.2, 1.0] 区间, 否则调 FALL_Z_THRESH (站姿坑底 base_z ≈ -depth + 0.3)
- [ ] terrain dump JSON 在 `sim2sim/artifacts/terrain_dumps/` 存在, 含 `goals_xy` 列表
- [ ] `pe.num_goals` 反映 cfg goals 数 (默认 8); 改了同步三脚本 fallback (caveat 8)
- [ ] `spawn_world_x = -7.0` 与 env_origins 一致 (caveat 5; 影响 §6 C 路容差)
- [ ] `next_goal_threshold` (IL) 与 `goal_thresh` (MJ) 对齐 (默认 0.2m)
- [ ] IL termination 阈值 (z=-0.25, tilt=1.5) ≥ metric (z=-0.15, tilt=1.0) → metric 严 (§7)

### 新 sim 端
- [ ] `metric_def` tag 唯一标识 (e.g. `gz_strict_v2_<date>` for Gazebo)
- [ ] schema v3 升级把 `metric_def` 入 TSV (`sim` 列不再 1:1 代理)
- [ ] `[metric]` 行字段顺序无所谓, 但**末尾追加, 不要中间插入** (regex 前缀宽容)

### 不要做
- [ ] 不要把 metric 公式抽到 `sim2sim/eval_metric.py` 共享模块 — `scripts/rsl_rl/` (训练 harness) 不应 import `sim2sim/` (部署模块), 跨 stack 反向耦合
- [ ] 不要修 `_lib.sh` regex 顺序假设 (前缀 `.*<key>=` 是 output contract)

---

## 14. Sim2Sim 地形对齐前置 (audit 必跑)

> ⚠️ **§1–§13 metric 公式只在地形几何对齐通过时有意义**. Misalignment 下 metric 报 phys/strict 都不可信.

### L1 + L2 双层审计 (canonical: `sim2sim/audit_terrain_alignment.py`)

| 层 | 检查 | 适用 terrain |
|---|---|---|
| **L1 (per-piece)** | xyz bounds, quantization (cells), corridor width, slope_threshold vertex pull | 全部 4 terrain |
| **L2 (i, i+1 邻接)** | y center Δ, x boundary 共享, z 跳变, IL trimesh vs MJ per-box wall offset | step / hurdle / gap / parkour stones |

详细 invariant + 触发条件见脚本 docstring.

### 跑法

```bash
python sim2sim/audit_terrain_alignment.py \
    sim2sim/artifacts/terrain_dumps/parkour_step_d0.6_seed42_h0.10.json
# exit 0 = clean, 1 = warnings, 2 = unsupported
```

### 预录批跑 gate

**录视频 / 跑 fricsweep 批跑前必须**: 8/8 (terrain, hscale) dump 全跑 audit, 任何 exit≠0 阻止后续录制. 成本 < 30s, 漏录代价是几 hr 重跑.

### 与本文 metric 的关系

- 几何对齐失败 → `last_goal_world_x` 不可信 → progress 偏差 → phys_pass 失真.
- 几何对齐通过 → metric 公式生效, IL/MJ phys 差异归因到 policy 行为, 非地形.

### 完整 pipeline 对齐 (obs/action/depth) 不在本文范围

完整 obs/action/depth pipeline 对齐细节见 deploy 脚本内注释 (quat 顺序, frame 转换, raycast miss-token, depth 4 bug, JIT bundle 等 pitfall).

---

## 15. 视频录制规范

> 本节是 sim2sim 视频命名规范的 5 行摘要 + 与 metric 的衔接.

### 摘要 (5 行)

1. **目录**: `sim2sim/viz/videos/<sim>_<policy>_<terrain-group>/<YYYY-MM-DD>_<run-tag>/`
2. **文件名只含一个变量维度**: 共享维度入路径, 唯一变化入文件名 (e.g. flat 变 cmd → `0.5.mp4`; parkour 变 terrain → `bumps.mp4`).
3. **`notes.md` 必有**: ckpt 绝对路径 / JIT 路径+日期 / commit hash / 场景 xml / 修复项 / 对照基线.
4. **录完手动 rename 到规范文件名** (脚本默认前缀不规范).
5. **跨批次视频不混同一文件夹**.

### 与 metric 的衔接

- 录视频前: 跑 §14 audit (8/8 (terrain, hscale) 全 clean).
- 录视频时: 同时 stdout 输出 `[metric]` 行, 不要丢失. 录像 + metric tsv 同 `<TAG>` 子目录.
- 比较视频: 不同 `metric_def` tag (IL vs MJ) 录的 video 物理意义不同 (IL auto-reset 切换镜头), 不直接 frame-by-frame 对比.

### 反例 (来自 CLAUDE.md)

- ❌ `cmd05_2026-04-21_postfix.mp4` (所有维度挤一行)
- ❌ `mujoco_teacher_parkour/bumps.mp4` (缺 run-tag 子目录)
- ❌ 跨批次视频混同一文件夹

---

## 附录 A. 实测覆盖 (16 case smoke, 2026-05-03)

| (terrain, hscale) | IL test count | 验证内容 |
|---|---|---|
| parkour h=0.08 | 5 | determinism, low fric, baseline pass |
| parkour h=0.10 | 1 | coverage gap, last_goal=1.80 dump |
| parkour_hurdle h=0.08 | 1 | jump pitch no false-trigger |
| parkour_hurdle h=0.10 | 2 | tilt 实证抓到 (a4 hurdle) |
| parkour_step h=0.08 | 1 | coverage gap, last_goal=0.96 dump |
| parkour_step h=0.10 | 1 | step jump pitch no false-trigger |
| parkour_gap h=0.08 | 2 | gap baseline + low fric fall=741 |
| parkour_gap h=0.10 | 2 | 矛盾 case 自洽, gap 通关 |

**8/8 (terrain, hscale) 全覆盖, 0 误报, 1 实证 tilt 触发.**

## 附录 B. 关键文件位置

| 文件 | 作用 |
|---|---|
| `scripts/rsl_rl/record_isaaclab.py` | IL 端 metric 实现 (216-470 行) |
| `sim2sim/deploy_mujoco.py` | MJ teacher 端 metric (444-510 行) |
| `sim2sim/deploy_mujoco_student.py` | MJ student 端 metric (492-565 行) |
| `sim2sim/fricsweep/_lib.sh` | 批跑 driver + regex parser |
| `sim2sim/fricsweep/aggregate.sh` | 10 个 per-config tsv → aggregated.tsv |
| `sim2sim/fricsweep/rerun_suspicious_il.sh` | 选中 IL 配置重跑 (R1 验证用) |
| `sim2sim/fricsweep/smoke_v2*.sh` | 4 个 v2 验证脚本 (16 case 总) |
| `sim2sim/audit_terrain_alignment.py` | **L1+L2 地形对齐审计 (§14 canonical)** |
| `sim2sim/artifacts/terrain_dumps/` | 8 dump JSON (主 last_goal_x 来源) |
| `sim2sim/viz/videos/_v1_backup_2026-05-03/` | v1 数据备份 |