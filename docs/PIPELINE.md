# A-LP Pipeline Reference
<!-- Generated from docs/pipeline/pipeline.yaml @ 1c932cc on 2026-05-12 -->

A-LP (Isaac Extreme Parkour 复现) 完整数据流地图: teacher 训练 → teacher MuJoCo 部署 → student DAgger 训练 → student MuJoCo 部署. 对每条线画清楚 obs 怎么组装、网络怎么接、loss 哪些 / 谁吃谁的梯度、部署侧哪些位是 dead.

**生成日期**: 2026-05-03 / **commit**: `ddf9fdd` (`autoresearch/apr3-v2`)
**怎么用**: 6 个月后回来的自己 / 新加入项目的人, 想搞清"训练时 X 走哪", "部署时 X 死没死" — 直接查这文档. 数字层(通过率 / 卡点) 不在这, 看 `sim2sim/summary/CHEAT_SHEET.md`.

> ⚠️ **行号漂移**: `Lxxx` 是 commit `ddf9fdd` 时刻的引用. 源码改后行号会变, **§E 表是行号唯一来源**, 跟代码同步更新, 图内行号仅示意.

---

## §0 顶层总览

### 阅读约定

四张图的画法、用色、符号都统一; 这张表是图例字典, 看不懂图回查.

| 标记 | 含义 | 在哪用 |
|---|---|---|
| `flowchart TB` (上下走) | **训练**侧, 多入多出 DAG (loss 多, 反向多源) | §A, §C |
| `flowchart LR` (左右走) | **部署**侧, 单向线性 pipeline (一根管子) | §B, §D |
| `==>` 粗箭头 + `✅` | 这条边**有梯度**流过去 | §A loss 入边 |
| `-.->` 虚线 + `❌` | 这条边**梯度被截断** (`.detach()`) — target 当常数, 不反传 | §A loss 入边 |
| `-.->` 虚线 (无 ✅/❌) | **条件分支**, 不是必经路径 (e.g. 仅某 iter 走) | §A 编码器 → cat |
| 红 fill `#ffcdd2` | **dead slot** — 部署时这个网络/位永不读, 但仍占空间 (输入填零或填残值) | §B, §D |
| 灰蓝 fill `#cfd8dc` | **frozen** — 来自 teacher ckpt 不再训, 不收梯度 | §C teacher 部分 |
| 蓝 fill `#bbdefb` | 顶层 phase 块 | §0 全局图 |
| 黄 fill `#ffe082` | **sim2real footgun** — 训练-部署不一致, 改时容易踩 | §B, §D |
| 绿 fill `#c8e6c9` | loss 节点 (有 live 梯度) | §A, §C |
| 🔒 | "在这里被冻死" — export 时 `hist_encoding=True` 硬编码, 部署侧不可改 | 多处 |
| 💀 | dead 标 — 位段被废 (与红 fill 同义) 或 §F 风险列"设计上就死的, 不算 bug" | §B §D obs 段, §F |
| ⚠️ §F#N | 部署 footgun cross-ref, 跳到 §F 第 N 行看细节 | 图内 |
| ⚠️ (无 §F#N) | standalone 警告 — 一般注意事项 / §F 风险列 footgun badge | prose, §G, §F |
| 📝 | 数值标度提醒 (e.g. `×2.0`) 或 §F/§G 一般文档说明 (无需修改) | priv_exp 链路, §F, §G |
| 🧱 | "三道墙隔离" — estimator backward / optim / inference_mode 三道独立, 防梯度污染 PPO | §A estimator 路 |
| 🧠 / 📦 / 🎯 / ⚙️ / 🔄 | inventory section anchor — 网络 / 数据流 / loss / optim / 阶段五大零件目录 | §0 inventory |
| 💡 | 概念 callout — 设计/理论说明 (非 footgun, 非告警) | §0 RMA 说明 |
| 🔍 | prose anchor — 详细行为/调试清单的段首标 | §B 部署调试 |
| ✓ / 🔧 | §F 风险列专用 — ✓ 验证一致 / 🔧 已修复 (status badge, 详见 §F 头部 5 类符号) | §F |
| 🦴🗺🏎🔬🕰🧭📷🎮💰🔌🎲📐⏱📈📤🤖📊🎯🎓📚📦🔗🚦🎞📏🔄📋🔎 | **domain anchor** — 位段/模块/类别的视觉记忆锚, 仅辅助快扫, 无状态语义. 配对见下方 inventory + §E + §F 表 | inventory, §E, §F, §H |

```mermaid
flowchart LR
  TT["A. Teacher Train<br/>IsaacLab + rsl_rl<br/>RMA Phase 1 + Phase 2"]
  TD["B. Teacher Deploy<br/>MuJoCo<br/>JIT bundle"]
  ST["C. Student Train<br/>Phase 2 DAgger<br/>(teacher frozen)"]
  SD["D. Student Deploy<br/>MuJoCo<br/>JIT bundle"]

  TT -- "ckpt: actor + SE + PE + HE + EST" --> TD
  TT -- "frozen teacher policy" --> ST
  ST -- "ckpt: depth_actor + depth_enc + EST" --> SD

  classDef phase fill:#bbdefb,stroke:#1565c0,color:#0d1117,stroke-width:2px
  class TT,TD,ST,SD phase
```

**obs_753 布局** — 训练和部署用同一份索引, 但每段**来源不同** (训练侧是 env 真值, 部署侧靠 sensor / estimator 填):

```
🦴 [ 0 :  53 ] prop53        本体感受    ang_vel_b·0.25 | roll,pitch | 0,δyaw,δyaw_next | 0,0,cmd_x | env_idx,inv | qpos_err·1 | qvel·0.05 | last_action | contact[4]
🗺 [53 : 185 ] scan132       高度图       body-frame 网格 0.15m, 5 步刷一次 (raycast)
🏎 [185: 194 ] priv_exp9     "显式特权"   root_lin_vel_b × 2.0 + 6 个 0  (部署侧由 estimator 实时预测填)
🔬 [194: 223 ] priv_latent29 "隐式特权"   mass | COM[3] | friction | stiff[12] | damp[12]  (部署侧 dead, 见 §F#4)
🕰 [223: 753 ] hist530       历史 10 步   10 × 53 维 prop, 写入前置零 obs[6:8]=0 → 强迫网络从历史中学 yaw, 不能直接复制
```

> "特权 priv" = 真机拿不到的内部状态 (质量、摩擦、真速度). 训练时给 teacher 看, 部署时只能猜 (estimator) 或丢掉 (dead).

### 全部子结构 inventory

零件清单 — 整个 pipeline 一共这些网络 / loss / optim / 阶段, §A–§D 讲它们怎么接线.

**🧠 网络模块** (8 个):

| 模块 | 输入 → 输出 | 出现章节 | 说明 |
|---|---|---|---|
| 🎮 **Actor MLP** | 114 → 512 → 256 → 128 → 12 | §A §B §C teacher §D | teacher 策略网, 输入 = prop53 + scan_lat32 + priv_exp9 + (PE_lat 或 HE_lat)20, 输出 12 个关节目标; hidden `[512,256,128]` 由 `rsl_teacher_ppo_cfg.py:20` 配置 |
| 💰 **Critic MLP** | obs_753 → 512 → 256 → 128 → 1 | §A §C | **独立 plain MLP, 不走 SE/PE/HE** — 直接吞 normalized obs_753 (因 `parkour_mdp_cfg.py` 无 `critic` ObsGroup → runner L47-60 fallback `privileged_obs=obs`, 该 obs 已过 `obs_normalizer` 见 runner L220+L226). hidden dims `[512,256,128]` 由 `rsl_teacher_ppo_cfg.py:21` 配置; 仅 `value_loss` 反传到这, 部署不导出 💀 |
| 🗺 **ScanEncoder (SE)** | 132 → 32 | §A §B §C teacher | heightmap → 32 维 latent, JIT export 时随 actor 一起冻 🔒 |
| 🔬 **PrivEncoder (PE)** | 29 → 20 | §A §C | 训练时读 priv_latent29 (真物理), 部署侧因 hist_encoding=True 而**死** 💀 |
| 🕰 **HistEncoder (HE)** | 530 → 20 | §A §B §C §D | Conv1d, 训练时学 PE 的输出 (DAgger), 部署时**替**掉 PE |
| 🏎📊 **Estimator (EST)** | 53 → 9 | §A §B §C §D | prop53 → priv_exp9 (估根速度), 单独 optimizer 训, 🧱 三道隔离防干扰 PPO |
| 📷 **DepthEncoder (DE)** | depth(58×87)+prop53 → 32 + yaw 2 | §C §D student | 仅 student 用, CNN+GRU, 替掉 SE |
| 🎮 **DepthActor** | 114 → 512 → 256 → 128 → 12 | §C §D student | 仅 student, 结构同 teacher actor (复制初始化, 同 hidden `[512,256,128]`), scandots 槽位被 depth_latent 替 |

**📦 数据流环节**:

| 环节 | 出现 | 说明 |
|---|---|---|
| 📈 **Env / curriculum** | §A §C | parkour 10 行 (难度) × 40 列 (变体) mesh, DR 仅在 env 创建时随机一次 |
| 📦 **obs_753 组装** | 全章 | layout 同, 来源不同 (训练真值 vs 部署传感+estimator+残值) |
| 🔗 **cat 拼接 → 114** | §A §B §C §D | `114 = prop53(53) + scan_lat(32) + priv_exp(9) + priv_lat_or_hist_lat(20)`. priv_exp 在 obs 里写的是 `root_lin_vel_b × 2`, 进 actor 时**仍是 ×2 标度**, 不还原 |
| 🎮 **Action transform** | 全章 | actor 输出 `× 0.25 + q_default`, 再 clip 到 `±4.8` |
| 🎲 **Domain Randomization** | §A §C | IsaacLab `EventTerm mode="startup"` — env 创建时随一次, 之后 reset 不重抽 (⚠️ §F#11) |
| 📤 **JIT export bundle** | §B §D | `teacher_deploy.pt` / `student_deploy.pt` + `deploy_cfg.yaml` (七段维度 / Kp,Kd / 缩放) |

**🎯 Loss 函数** (5 个, 名字以代码里函数名为准):

| 代码里的名字 | 阶段 | 公式 | 谁吃梯度 |
|---|---|---|---|
| 🎯 **PPO surrogate** | P1+P2 每 iter | clipped log_prob ratio · advantage | actor backbone + SE + PE + std/log_std (走 actor mean 路径) |
| 🎯 **PPO value** | P1+P2 每 iter | clipped MSE(value_batch, returns) | **仅 critic** (独立 MLP, 不碰 encoder) |
| 🎯 **PPO entropy** | P1+P2 每 iter | -coef · H(Normal) | **仅 std/log_std** 参数 (H = log(σ)+const, 不依赖 mean → 不到 actor/encoder) |
| 📚 **`priv_reg_loss` (P1)** | P1+P2 每 iter | ‖PE(priv_lat) − HE(hist).detach()‖ | 仅 PE ✅ (HE 是 detach target) |
| 🎓 **`hist_latent_loss` (P2 dagger)** | P2 仅周期 iter | ‖PE.detach() − HE‖ | 仅 HE ✅ (PE 是 detach target) |
| 📊 **`estimator_loss`** | 全程 | MSE(EST(prop53), priv_exp[:9]) | 仅 EST (🧱 三道隔离) |
| 🎓 **distill (student)** | DAgger | actor 输出 L2 + yaw L2 + (1−cos) on scan_lat | depth_actor + depth_enc |

> 💡 P1 与 P2 方向相反**不冲突**: P1 是"PE 别漂", P2 是"HE 学 PE". 这是 RMA (Rapid Motor Adaptation, [Kumar 2021]) 的标准两阶段套路 — 先 PE 看真特权学好, HE 再用纯 prop 历史拟合 PE 的输出, 部署时换成 HE.

**⚙️ Optimizers** (3 路完全独立):

| Optimizer | 管哪些参数 | 触发 |
|---|---|---|
| 🎯 **PPO opt** | actor + critic + SE + PE (单 Adam, 全量管) | 每 iter; 4 个 loss 项 (surr/val/ent/priv_reg) 各自走**不相交梯度子图**, 单 `loss.backward()` (`ppo_with_extractor.py:254-305`) 分流, 共享 `max_grad_norm=1.0` clip |
| 🕰 **hist_enc opt** | HE only | 仅 `it % dagger_update_freq == 0` 那 iter, 跑 `hist_latent_loss` |
| 📊 **estimator opt** | EST only | 每 iter, 跑 `estimator_loss`. 🧱 三道隔离 = 独立 backward + 独立 optim + rollout `inference_mode` (防止 estimator 梯度污染 PPO 主图) |

**🔄 训练阶段** (RMA 两段 + student):

| 阶段 | 何时跑 | 在干嘛 | HE 收梯度? |
|---|---|---|---|
| 1️⃣ **Phase 1 (纯 PPO)** | iter 0 → `dagger_anneal` 之前 | 标准 PPO + priv_reg | ❌ HE 此时随机初始化, 不更新 |
| 2️⃣ **Phase 2 (DAgger)** | `dagger_anneal` 之后 | PPO + priv_reg + dagger | ✅ 每 `dagger_update_freq` iter 更新一次 (默认 20) |
| 🎓 **Student DAgger** | teacher 训完后另起 | depth_actor 模仿冻结 teacher, scan → depth 替换 | teacher 全 frozen, student (depth_actor + depth_enc) 训 |

---

## §A Teacher Training (RMA Phase 1 + Phase 2)

```mermaid
flowchart TB
  ENV["Env<br/>parkour curriculum 10×40<br/>DR @ startup ⚠️ §F#11"]
  ENV -->|step| OBS["obs_753"]

  subgraph ENC["Encoders → 114 维"]
    SE["🗺 ScanEnc<br/>132→32"]
    PE["🔬 PrivEnc<br/>29→20"]
    HE["🕰 HistEnc<br/>530→20"]
    EST["🏎 Estimator<br/>53→9"]
  end

  OBS -- "[53:185]" --> SE
  OBS -- "[194:223]" --> PE
  OBS -- "[223:753]" --> HE
  OBS -- "[0:53]" --> EST

  SE --> CAT(("cat<br/>114"))
  OBS -- "prop+priv_exp×2 📝" --> CAT
  PE -.->|"hist_enc=F"| CAT
  HE -.->|"hist_enc=T"| CAT
  CAT --> ACTOR["Actor MLP<br/>114→512→256→128→12"]
  ACTOR --> ACT["·0.25 + q_default<br/>clip ±4.8"]
  ACT -. step .-> ENV

  OBS == "normalized 753<br/>(privileged_obs=obs)" ==> CRITIC["💰 Critic MLP<br/>753→512→256→128→1<br/>独立路径, 不走 ENC"]
  CRITIC ==>|"✅"| LVAL["L_val<br/>clipped MSE"]

  STD["σ (std / log_std)<br/>nn.Parameter"]
  ACTOR --> LSURR["L_surr"]
  STD --> LSURR
  STD ==>|"✅ 仅此一路"| LENT["L_ent<br/>H = log σ + const"]
  PE ==>|"✅"| LREG1["P1 priv_reg<br/>‖PE − HE_det‖<br/>每 iter"]
  HE -.->|"❌"| LREG1
  HE ==>|"✅"| LREG2["P2 dagger<br/>‖PE_det − HE‖<br/>仅 dagger"]
  PE -.->|"❌"| LREG2
  EST --> LEST["MSE(est, GT×2)<br/>🧱 3-barrier"]
  OBS -- "GT ×2" --> LEST

  LSURR --> OPT1["PPO opt<br/>单 Adam, 共享 clip"]
  LVAL --> OPT1
  LENT --> OPT1
  LREG1 --> OPT1
  LREG2 --> OPT_HE["hist_enc opt"]
  LEST --> OPT_E["estimator opt"]

  classDef live fill:#c8e6c9,stroke:#2e7d32,color:#0d1117,stroke-width:2px
  class LREG1,LREG2,LEST,LVAL live
```

🪞 **actor / critic 不对称** (RMA 签名设计): 同一份 normalized obs_753, 两条**完全平行**的网络. **Actor** 走 ENC 子图把 obs 压到 114-dim latent (SE+PE+priv_exp+prop); **Critic** 直接吞整段 753 (`actor_critic_with_encoder.py:157-167`, plain `nn.Sequential`, hidden `[512,256,128]`). 训练时 critic 看真 priv_latent29 (obs_753 里这段是真值, **storage 存的是原始 obs 不被 estimator overwrite**, 见 `ppo_with_extractor.py:78-95` — estimator overwrite 只发生在 `obs_est = obs.clone()` 副本上喂 actor, storage 走原 obs), 不需要可部署化的压缩表征 → 不共享 encoder. value_loss 梯度**只**到 critic 自身 ~550K 参数 (比 actor backbone ~225K 大 ~2.4x; 算法: 753×512+512×256+256×128+128×1+bias = 550,401), 不污染任何 encoder. ⚠️ 假设: `parkour_mdp_cfg.py` 目前**无 `critic` ObsGroup**, 若 future 加了, 此图 + §0 inventory L78 + §F#15 都要同步更新. 部署时 critic 完全不进 JIT bundle (`export_for_sim2sim.py:40-71`), 见 §F#15.

🧱 **estimator 为啥要 "三道隔离"**: estimator 自己有 loss, 自己有 optim. 如果让它的反向梯度流进 PPO 主图, actor 训练就会被 estimator 拽着走 (因为 actor 也读 estimator 输出). 所以源码 `ppo_with_extractor.py` 里强制三道墙隔开:

1. **独立 backward** (L194): estimator 的 MSE loss 单独 `.backward()`, 不和 PPO 主 loss (L254) 拼在一起
2. **独立 optimizer** (L71): `estimator_optimizer` 只管 EST 的参数, 不动 actor/critic
3. **rollout `inference_mode`** (`runner L211`): 收数据时 estimator 跑 inference, 不建图; 这样 estimator 输出进 actor → actor 输出进 storage 这条链不会反传到 estimator

**iter 类型对照** — 训练循环里有两种 iter, 两种 iter 网络走的路 / 收梯度的来源完全不同, 这张表是 §A 图的"运行时实况":

| iter 类型 | `hist_encoding` flag | actor 走哪路 | PE 收梯度从哪来 | HE 收梯度从哪来 | critic 收梯度从哪来 |
|---|---|---|---|---|---|
| **普通 iter** (`it % dagger_update_freq != 0`) | False | PE 路 (priv_lat→PE→cat) | PPO surrogate + `priv_reg_loss` ✅ (value/entropy 不到 PE) | **零** (HE 是 detach target, 且 actor 不读 HE) | PPO value (每 iter 都吃) |
| **dagger iter** (`it % dagger_update_freq == 0`) | True | HE 路 (hist→HE→cat) | `priv_reg_loss` (但意义薄弱: actor 此 iter 不走 PE) | PPO surrogate + `hist_latent_loss` ✅ | PPO value (同上, 与 actor 走哪路无关) |

要点:
- 训练侧 `actor.act()` 默认 `hist_encoding=False` (`actor_critic_with_encoder.py:217`), 只有 dagger iter 在 `update_dagger()` 里显式传 True (`ppo_with_extractor.py:387`)
- **HE 梯度极其稀疏**: PE 每 iter 都收, HE 平均每 `dagger_update_freq` iter 才收一次. 这是 RMA 的特性不是 bug — 因为 HE 只需要"足够好地拟合 PE", 不需要每步更新
- ⚠️ **训练时 `hist_encoding` 动态切换, 部署时硬编码 True** (`export_for_sim2sim.py:61`). 这是有意的: 部署没真 priv_latent29 (机器人内部物理参数测不到), 必须走 HE 路. 等于让部署永远跑训练时的"dagger iter"分支.

---

## §B Teacher Deploy (MuJoCo)

```mermaid
flowchart LR
  MJD["mj_data"] --> BO["build_obs<br/>geomgroup=[1,0,0,0,0,0]<br/>⚠️ §F#2"]
  BO --> O753["obs_753<br/>[194:223] dead 💀 §F#4"]
  O753 --> NRM["Normalizer"]
  NRM -- "[0:53]" --> ESTd["Estimator"]
  ESTd -- "9d ×2 📝" --> OWR(("overwrite<br/>[185:194]"))
  NRM --> OWR
  OWR --> ACTd["Actor 🔒<br/>HE-path baked"]
  ACTd --> A12["action"]
  A12 --> PD["PD + DCMotor<br/>decimation=4"]
  PD -- mj_step --> MJD

  classDef dead fill:#ffcdd2,stroke:#c62828,color:#0d1117,stroke-width:2px
  classDef warn fill:#ffe082,stroke:#f57f17,color:#0d1117,stroke-width:2px
  class ACTd dead
  class OWR warn
```

🔍 **部署侧 actor 关键行为** (实机出问题时先查这几条):
- **HE 路活, PE 路死**: `hist_encoding=True` 在 `export_for_sim2sim.py:61` 硬编码. 跟训练 dagger iter 走同一路 — 部署没真 priv_latent29, 只能让 HE 接管
- **dead slot 仍填值**: obs 里 `[194:223]` 这段照样写残值, 但 actor 因 `hist_encoding=True` 永不读它. 填值只为 normalizer 不爆 / obs shape 不变 (§F#4)
- **estimator 输出 ×2 标度直接喂 actor, 不还原**: 训练时 priv_exp 就定义为 `root_lin_vel × 2.0` (`observations.py:116`), actor 学到的是 ×2 表示. 部署时 estimator 也输出 ×2, **保持一致** — 千万别在中间加 `/2.0` (📝 §F#14)
- `deploy_mujoco.py:378` 那个 `/2.0` 是日志诊断用 (打印人类可读 m/s), **不在 actor 输入路径上**

JIT bundle forward 顺序 (`export_for_sim2sim.py:52-61`):

```python
forward(x):
  x = normalizer(x)                                  # ① normalize
  x[:, 185:194] = estimator(x[:, :53])               # ② estimate + overwrite (×2 scale)
  return actor(x, hist_encoding=True)                # ③ actor (HE 路径 baked)
```

---

## §C Student Training (Phase 2 DAgger, teacher frozen)

```mermaid
flowchart TB
  ENV["Env HSCALE=0.10<br/>depth @ 5-step"] --> DI["depth 1×58×87<br/>BICUBIC + 1-cycle delay"]
  ENV --> O753["obs_753"]

  DI --> CNN["CNN<br/>Conv5(1→32)→Pool→Conv3(→64)→FC→32"]
  O753 -- "[0:53]" --> CMB["MLP cat<br/>(32+53)→32"]
  CNN --> CMB
  CMB -- "every 5 step" --> GRU["GRU h=512<br/>hidden persists"]
  GRU --> OMLP["MLP → 34"]
  OMLP --> DL["depth_latent 32"]
  OMLP --> YAW["yaw 2"]

  YAW -- "obs[6:8]=1.5·yaw<br/>gated ⚠️ §F#6" --> O2["obs'"]
  O753 --> O2
  O753 --> TACT

  O2 --> SACT["Student depth_actor<br/>scandots←depth_latent"]
  DL --> SACT
  SACT --> AS["a_student"]

  TACT["Teacher 🔒<br/>scan_enc + hist_enc=T"] --> AT["a_teacher"]
  TACT -. "scan_lat.detach" .-> LCOS

  AS --> L1["‖a_t − a_s‖₂"]
  AT --> L1
  YAW --> L2["‖yaw_tgt − yaw‖₂"]
  DL --> LCOS["1 − cos(scan_lat, dl)<br/>w=0.2, grad→depth_enc"]

  L1 --> SOPT["Student opt<br/>depth_actor + depth_enc"]
  L2 --> SOPT
  LCOS --> SOPT

  classDef frozen fill:#cfd8dc,stroke:#455a64,color:#0d1117,stroke-width:2px
  classDef live fill:#c8e6c9,stroke:#2e7d32,color:#0d1117,stroke-width:2px
  class TACT frozen
  class L1,L2,LCOS live
```

**谁在训, 谁冻着**: teacher ckpt 里的 `scan_encoder` / `priv_encoder` / `hist_encoder` / `estimator` 全 frozen (载入即冻). 只有 `depth_actor` (拿 teacher actor 的权重做初始化, 但解冻继续训) 和 `depth_encoder` 收梯度.

**为啥 student 还要训 actor**: scandots 槽位的输入从"raycast 32 维 latent" 换成了"depth CNN+GRU 32 维 latent". 输入分布变了, actor 对那个槽位的解读得跟着变, 所以 actor 解冻继续训.

---

## §D Student Deploy (MuJoCo)

```mermaid
flowchart LR
  MJ["mj_data"] --> R["mj renderer<br/>+ depth_cam"]
  R --> ZE["× zperp_to_euclidean<br/>(fx≠fy 各向异性)"]
  ZE --> CL["clip [0, max]"]
  CL --> CR["crop [:-2, 4:-4]"]
  CR --> RS["F.interpolate<br/>bicubic + antialias=True<br/>→ 58×87"]
  RS --> NM["÷ max − 0.5"]
  NM --> BUF["frame buf len=2<br/>return older<br/>(1-cycle delay)"]

  MJ --> BO["build_obs"]
  BO -- "[0:53] prop" --> ENC

  BUF -- "every 5 step" --> ENC["depth_encoder<br/>step 0: zeros 冷启动"]
  ENC --> DL["depth_latent 32"]
  ENC --> YS["yaw 2"]

  YS -- "obs[6:8]=1.5·yaw<br/>NO gate ⚠️ §F#6" --> O2["obs'<br/>[53:185]+[194:223] dead 💀<br/>§F#4"]
  BO --> O2
  O2 --> SACT["Student actor 🔒<br/>scandots←depth_latent<br/>hist_enc=T baked"]
  DL --> SACT
  SACT --> A["action"]
  A --> PD["PD + DCMotor"]
  PD -- "mj_step" --> MJ

  classDef dead fill:#ffcdd2,stroke:#c62828,color:#0d1117,stroke-width:2px
  classDef warn fill:#ffe082,stroke:#f57f17,color:#0d1117,stroke-width:2px
  class SACT dead
  class YS warn
```

💀 **student 部署侧 actor 死了哪些路** (调试出问题时的优先排查清单):
- **`scan_encoder` 完全 bypass**: scandots 槽位被 `depth_latent` 直接 override (`actor_critic_with_encoder.py:97-100`). teacher 部署时 SE 还活着, student 部署时 SE 是死的
- **`priv_latent[194:223]` 永不读**: 同 teacher 部署 (hist_encoding=True 已 baked)
- **yaw override 没护栏**: 训练侧 yaw 注入 (`obs[6:8] = 1.5 × yaw`) 由 `delta_yaw_ok` flag 控制 — 只有 yaw GT 可信时才覆盖. 部署侧 `pure_encoder` 路径**没这个 flag**, 永远覆盖. 实机如果 depth_encoder 输出的 yaw 飘了, 就直接喂给 actor — 这是 sim2real 最头号 footgun

---

## §E 模块 → file:line 速查

行号同步自 commit `ddf9fdd`. 这张表是行号**唯一权威来源** (前面图里的行号是示意, 看代码以这表为准).

| 模块 | 文件 | 关键行 |
|---|---|---|
| 📦 obs 组装 (训练) | `parkour_isaaclab/envs/mdp/observations.py` | `ExtremeParkourObservations` cls L28-100; obs_buf 拼接 L68-90 |
| 🎮 ActorCriticRMA | `scripts/rsl_rl/modules/actor_critic_with_encoder.py` | cls L125; ScanEnc L55-70; PrivEnc L33-44; forward L89-111 (hist_encoding 分支 L105-108) |
| 💰 Critic MLP | `scripts/rsl_rl/modules/actor_critic_with_encoder.py` | build L157-167 (`nn.Sequential` 753→512→256→128→1); `evaluate()` L228-230; `num_critic_obs` fallback `on_policy_runner_with_extractor.py` L47-60 + L226 (`privileged_obs = obs`); critic_hidden_dims 见 `rsl_teacher_ppo_cfg.py:21` |
| 💰 value_loss path | `scripts/rsl_rl/modules/ppo_with_extractor.py` | `evaluate(critic_obs)` L178; clipped value_loss L243-252; `loss = surr + value_coef·val + ...` L254-257; 单 `backward()` L304-305 |
| 🕰 HistEncoder Conv1d | `scripts/rsl_rl/modules/feature_extractors/state_encoder.py` | `StateHistoryEncoder` L5-50 (Conv1d setup L22-30, forward L44-50) |
| 🎯 PPO loss | `scripts/rsl_rl/modules/ppo_with_extractor.py` | priv_reg P1 L183-186; estimator MSE L191-196; surrogate L236-241; total L254-257 |
| 🎓 update_dagger (P2) | `scripts/rsl_rl/modules/ppo_with_extractor.py` | hist_encoder opt L364-404 |
| 🔄 Runner schedule | `scripts/rsl_rl/modules/on_policy_runner_with_extractor.py` | hist_encoding 标志 L208; learn_rl L145-301; learn_vision L303-441 |
| 🎓 Distillation loss | `scripts/rsl_rl/modules/distillation_with_extractor.py` | `update_depth_actor` L58-79 |
| 📷 DepthBackbone | `scripts/rsl_rl/modules/feature_extractors/depth_backbone.py` | CNN L4-30; RecurrentDepthBackbone L33-74 (GRU L54) |
| 📷 训练侧 depth obs | `parkour_isaaclab/envs/mdp/observations.py` | `image_features` L141-209 (resize L150-152, frame buf L153-156, 5-step gate L174-179) |
| 📤 Teacher JIT export | `scripts/rsl_rl/export_for_sim2sim.py` | `TeacherSim2SimBundle` L40-71 (forward L52-61) |
| 📤 Student JIT export | `scripts/rsl_rl/export_student_for_sim2sim.py` | `StudentSim2SimBundle` L46-106 |
| 🤖 Teacher MJ deploy | `sim2sim/deploy_mujoco.py` | step L370-387; build_obs L261-342; raycast geomgroup L57-82; PD+DCMotor L344-368 |
| 🤖 Student MJ deploy | `sim2sim/deploy_mujoco_student.py` | step L427-449; _render_depth L324-346; zperp_to_euclidean L185-188 |
| ⏱ Action delay | `parkour_isaaclab/envs/mdp/parkour_actions/joint_actions.py` | `DelayedJointPositionAction` L15-54 |
| 📈 Curriculum (terrain) | `parkour_isaaclab/terrains/parkour_terrain_generator.py` | difficulty 行映射 L52-85 |
| 📋 Deploy cfg | `sim2sim/artifacts/deploy_cfg.yaml` | 七段 dim + Kp/Kd + 缩放 |

---

## §F 关键训练-部署不对称 (sim2real 警告区)

每一行都是一个"训练时这样做, 部署时不一样"的点. 改任何一边的代码前, **先在这表里查另一边**.

风险列符号约定:
- ✓ = 验证一致, 不用动
- 💀 = 设计上就死的, 不算 bug
- ⚠️ = 已知 footgun, 改时容易踩
- 🔧 = 已修复, 留作历史记录
- 📝 = 提醒类, 仅文档说明

| # | 项 | 训练 | 部署 | 风险 |
|---|---|---|---|---|
| 1 | 🚦 **`hist_encoding` flag** | 动态 (P1 普通 iter False, P2 dagger iter True) | 🔒 硬编码 True (`export_for_sim2sim.py:61`) | 💀 设计如此, 但改 export 会默默改语义 — 千万别动 |
| 2 | 🗺 **scandots [53:185]** | IsaacLab RayCaster, prim whitelist | MJ raycast `geomgroup=[1,0,0,0,0,0]` (4-27 fix), **student 部署侧整段 dead** (depth_latent override) | 🔧 已修复. ⚠️ 改 geomgroup 不当 → 射线撞机器人自身 |
| 3 | 🏎 **priv_exp [185:194]** | obs term 直读 `root_lin_vel_b × 2.0` | estimator 预测 (×2 标度) 实时 overwrite | 📝 actor 看的是 ×2 表示, 部署任何中间 `/2` 都会害 actor; `deploy_mujoco.py:378` 的 `/2.0` 仅 log |
| 4 | 🔬 **priv_latent [194:223]** | DR 真物理填值, `priv_encoder` 读 | 💀 dead — `hist_encoding=True` 永不读, 仍填真值 (避免 normalizer 边界 + obs shape 兼容) | 💀 设计死路. ⚠️ 改 `hist_encoding=False` → 这段瞬间复活, 但部署没真物理 → 喂垃圾 |
| 5 | 🕰 **history [223:753]** | obs[6:8] 写入前置零 | 同 | ✓ 一致 |
| 6 | 🧭 **yaw obs[6:8] override** | 由 `delta_yaw_ok` 控制 — 仅 yaw GT 可信时才覆盖 | `pure_encoder` 路径: **没 flag**, 永远覆盖 | ⚠️ 这是 sim2real 头号 footgun. 部署默认走 pure_encoder, 实机 yaw 漂就直入 actor |
| 7 | 📷 **depth resize** | `torchvision.Resize(BICUBIC, antialias=True)` | `F.interpolate(bicubic, antialias=True)` | 🔧 加 antialias 后两边 diff=0.0 ✓ |
| 8 | 📷 **depth zperp→euclid** | IL hfov=87°, fx≠fy | MJ intrinsic 用 `sensorsize+focal` 重写后 fx≠fy 对齐 | 🔧 已修. ⚠️ 用默认 `fovy` → diff 2.7° |
| 9 | 🎞 **frame buf** | `depth_buffer[:, -2]` 取老帧 | `buf[0]` 取老帧 (1-cycle = 5 step = 0.1s 延迟) | ✓ 一致 |
| 10 | 🔌 **DCMotor** | `parkour_actuator_pd.py:66-74` 4-quadrant 同公式 | `deploy_mujoco.py:360-365` 4-quadrant 同公式 | ✓ V6 验证 |
| 11 | 🎲 **Domain Randomization** | `EventTerm mode="startup"` — 每 env **创建时**随一次, 之后跨 reset 物理参数**固定** (不是 per-reset) | 部署无 DR (单一物理) | 📝 容易误以为是 per-reset 随机, 实际是 per-env 一次 |
| 12 | 📐 **HSCALE** (terrain 高度缩放) | teacher 课程 0.08, student 课程 0.10 (不对称) | 部署单一值, 跟 ckpt 走 | ⚠️ student 课程难度被白调过, 训练侧值得回查 |
| 13 | ⏱ **action_delay** | curriculum `action_delay_steps=[1,1,...]`, 每 `delay_update_global_steps` 推进 (`joint_actions.py:39-41`) | 固定 1-step delay (`deploy_mujoco_student.py:257-258`, 缓冲 `max(1, action_delay_steps)`) | 📝 训练课程信息在部署时丢失, 部署只取最终值 |
| 14 | 🏎📊 **estimator 标度** | GT `priv_exp = root_lin_vel_b × 2.0` (`observations.py:116`) | estimator 输出 ×2 标度直入 actor (**无除法**) | 📝 见 #3, 别在 actor 路径加 `/2` |
| 15 | 💰 **Critic MLP** | 独立 plain MLP 753→512→256→128→1, hidden 由 `rsl_teacher_ppo_cfg.py:21` 配置; 训练时 value head, 仅 `value_loss` 反传, 与 SE/PE/HE/EST 不共享参数; ~550K 参 (`actor_critic_with_encoder.py:157-167`) | 💀 **完全不导出** — `TeacherSim2SimBundle` (`export_for_sim2sim.py:40-71`) 和 `StudentSim2SimBundle` (`export_student_for_sim2sim.py:46-106`) 都不含 critic; deploy 无 value 需求 | 💀 设计死路, 见 §A 🪞 actor/critic 不对称. ⚠️ ckpt 含 critic 权重, student 训练不调用; 但若改 critic hidden dims, `load_state_dict(strict=True)` (`actor_critic_with_encoder.py:232`) 会因 shape mismatch **爆错** — 改维需配套重训或 `strict=False` 加载 |

---

## §G 注意事项 (caveats, §F 之外的隐藏行为)

§F 表覆盖了 14 项训练-部署不对称. 这节记 §F **之外**的隐藏路径 / 容易踩坑的细节, 排查 sim2real 失败时来这查.

- ⚠️ **`dagger_update_freq=∞` → 训练静默失败**: HE 永远收不到梯度 (P2 永不触发), 但 export 时部署走 HE 路 → 训练完直接坏. 这就是为啥 §A 关键表必须背. 相关: 下文 "HE 梯度稀疏"
- 📝 **GRU 真退化期是 steps 1-4, 不是 0-4**: 看 `deploy_mujoco_student.py:249-250` — `depth_latent` 和 `last_yaw` 在 `__init__` 初始化为零, 然后 `step()` 第一次被调用时 `step_counter=0`, `0 % 5 == 0` 为 True, encoder 在 step 0 就跑了一次, 用首帧 depth 把零向量覆盖掉. 所以真正"复用 step 0 latent"的退化期是 steps 1-4 (4 步), 不是直觉以为的"首 5 step 全零"
- ⚠️ **scan slot teacher vs student 死法不同**: 看 `actor_critic_with_encoder.py:97-100`. teacher 部署侧 [53:185] 还活着 (scan_encoder 读, 在 hist_encoding 分支外, L98); student 部署侧 [53:185] 整段 dead (scandots 槽位被 depth_latent override, L97-100 if 分支)
- ⚠️ **Student JIT 没 fallback**: `export_student_for_sim2sim.py:167-174` 写了 try `torch.jit.script` + except, 但 except 里**直接 raise** (L174), 注释提到的 trace fallback 没实现 → script 失败即 export 失败
- 📝 **estimator rollout vs storage 隔离**: 关键在 `ppo_with_extractor.py:78-95`. `act()` 里 `obs_est = obs.clone(); obs_est[185:194] = estimator(...)` 只给 actor 输入用; `transition.observations = obs` 进 storage 的是**原始 obs** (真 priv_exp 来自 env, 不是 estimator 预测). 训练 estimator 时拿的是真 GT, 不会自反馈成自我蒸馏
- 📝 **HE 梯度极度稀疏**: PE 每 iter 收, HE 仅在 `it % dagger_update_freq == 0` 那 iter 收 (P2). 详见 §A 关键表
- 📝 **A2 detach 是当前主线**: estimator 输出在 `act()` 中 detach (commit `a26d142`), 反 cosine A4 (`297b8c1`) 是早期已废弃分支

---

## §H 未捕获 (尚未追完的小风险)

之前 audit 留下的疑点, 优先级中等. 列在这避免遗忘, 但不阻塞工作.

- 🔎🔄 **last_action 反馈环** — actor 输出回喂下一帧 obs[26:38]. 训练时 distribution 里有, 设计如此; 部署时若 actor 输出突然超界会自激, 暂未观测到
- 🔎📏 **contact threshold = 2N** — `< 2N` 视为不接触. 边界值附近会翻转, 但概率低
- 🔎📷 **IsaacLab `RayCasterCamera` intrinsic 与 MJ 对齐** — depth zperp→euclid 已对齐 (§F#8), 但 IL 那边的内参没直接源码 trace, 是从行为反推的

---

> 这文档覆盖**结构层** (网络怎么连 / loss 流向 / 部署 dead slot). **数值层**(通过率, 卡点, 调试历史) 看 `sim2sim/summary/CHEAT_SHEET.md`.
