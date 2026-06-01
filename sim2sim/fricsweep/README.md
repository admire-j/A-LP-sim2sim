# Fricsweep 10-split batch

替代旧 [`run_fricsweep.sh`](../run_fricsweep.sh) (单 ckpt 96 视频, 5 ckpt 串行 480)。

新结构: **10 拆 = 5 ckpt × 2 sim**, 共享一个 lib + 1 全 orchestrator + 2 phase orchestrator。

## 1. 文件

| 文件 | 干啥 |
|---|---|
| `_lib.sh` | sourced 库, 定义 `run_phase <label> <mj\|il>` + 路径 resolver + metric 解析 |
| `run_<label>_<phase>.sh` × 10 | 一行 wrapper, source lib + 调 `run_phase` |
| `run_all_mj.sh` | 5 ckpt × MJ, ~1h, 240 视频 |
| `run_all_il.sh` | 5 ckpt × IL, ~5h, 240 视频 (Isaac 冷启 50s × 240 是瓶颈) |
| `run_all.sh` | MJ 全部 → IL 全部, 共 480 |

## 2. 5 个 ckpt label

```
teacher_50k             teacher_10k_baseline
student_50k             student_10k_baseline             student_10k_a4
```

详见 `_lib.sh` 的 `resolve_ckpt()` (CKPT / JIT / KIND / IL_TASK 路径)。

## 3. 每脚本跑啥

每脚本: 4 terrain × 6 friction × 2 jreset = **48 视频** + 1 metrics.tsv。

- 地形: parkour stones / hurdle / step / gap
- friction: 0.4 0.7 1.0 1.3 1.6 1.9
- jreset: clean / noisy
- difficulty: 0.6 (固定)
- seed: 42 (固定)
- duration: MJ 20s / IL 1000 steps (=20s)
- cmd_vel: parkour=0.3, 其它=0.5
- terrain noise: `--no_noise` 关掉
- teacher → h0.08 dump+XML; student → h0.10 (训练 hscale 一致, 不混)

## 4. 输出位置

```
sim2sim/viz/videos/mujoco_<KIND>_parkour/<DATE>_fricsweep_<label>/
  metrics.tsv
  <terrain>_fric<F>_jreset<JR>.mp4 × 48

sim2sim/viz/videos/isaaclab_<KIND>_parkour/<DATE>_fricsweep_<label>/
  metrics.tsv
  isaaclab_<kind>_<terrain>_*.mp4 × 48
```

`<DATE>` = 脚本启动当天 (动态), `<KIND>` = teacher / student。

## 5. 用法

### 5.1 单 ckpt 单 phase

```bash
bash sim2sim/fricsweep/run_teacher_50k_mj.sh    # 48 视频, ~12 min
bash sim2sim/fricsweep/run_teacher_50k_il.sh    # 48 视频, ~60 min
```

### 5.2 全部 MJ (快批 sanity)

```bash
bash sim2sim/fricsweep/run_all_mj.sh    # 240 视频, ~1h, 跑完先看 tsv
```

### 5.3 全部 IL (慢批过夜)

```bash
nohup bash sim2sim/fricsweep/run_all_il.sh > /tmp/fricsweep_il.log 2>&1 &
```

### 5.4 真全 480 (推荐顺序)

```bash
bash sim2sim/fricsweep/run_all.sh        # MJ 先, IL 后, ~6h
```

## 6. 设计选择

**为啥按 sim 拆而不是按 terrain 拆?**
- env 切换贵 (`env_alp_mj` / `env_alp` 各 ~5s + Isaac 冷启 50s)
- 同 sim 内 terrain 共享 env, 拆 terrain = 多浪费
- 拆 sim 让你能"先看 MJ 全跑过没大问题, 再 commit IL 过夜"
- 5 ckpt 维度独立 (不同模型, 不同 ckpt 路径) → 每 ckpt 1 脚本是最小不可分

**为啥不再细拆?**
- 40 拆 (ckpt × sim × terrain) = 复制粘贴地狱
- 改 1 个 bug 改 40 处, 测试不可行

**Pre-record audit gate**: 每 phase 入口先跑 `_audit_dumps_for_kind` 验 4 dump (对应 KIND 的 hscale)。任何 dump 缺失 / audit 崩溃 → 中止, 不浪费 48 视频。Cosmetic warnings (hurdle/gap //2 odd) 不阻塞 (audit 自身 exit 0)。

**为啥不 record_isaaclab batch?**
- 可以, ROI 最高 (省 200 分钟 IL 冷启) 但需改 `record_isaaclab.py` 内 loop env reset, 工作量半天
- 不在本批改造范围, 留作 P0 follow-up

## 7. 旧脚本

`sim2sim/run_fricsweep.sh` 留着不删 (兼容旧数据), 但不再推荐用。新跑用本目录。
