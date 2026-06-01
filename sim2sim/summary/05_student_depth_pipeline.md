---
title: Student Depth Pipeline (MJ render → encoder)
scope: A-LP-only (Unitree Go2, MuJoCo student deploy, pure_encoder mode)
created: 2026-05-04
updated: 2026-05-04
verified-on: 2026-05-04 (480-case fricsweep grid v2 + metric v3)
metric_def: v3_pass_2026-05-04
data_pin: fricsweep_v2_2026-05-04_aggregated.tsv (v2/v3 同数)
---

# Student Depth Pipeline

> MJ student 部署里 depth 图怎么生成 + 怎么喂给 encoder. 任一步偏 → encoder OOD → student 第一 stone 栽.
>
> 源头权威: [`../deploy_mujoco_student.py`](../deploy_mujoco_student.py) `patch_scene_with_depth_cam()` :73-134 + `_render_depth()` :324-346.

## 1. 八步管道 (一图)

```
[1] mount cam     → patch_scene_with_depth_cam (xyaxes ROS→MJ, intrinsic OpenCV-style)
[2] render        → Renderer.enable_depth_rendering() → z-perpendicular (H_raw, W_raw)
[3] z-perp→eucl   → × sqrt(1 + x_norm² + y_norm²)  (anisotropic per-pixel)
[4] clip          → np.clip(0, max_dist=2.0)
[5] crop          → row[0:-2], col[4:-4]  → (58, 98)
[6] resize        → F.interpolate bicubic, antialias=True → (58, 87)
[7] normalize     → / max_dist − 0.5  →  [−0.5, +0.5]
[8] buffer len=2  → return buffer[0]  (older frame, 1-cycle = 5 sim steps = 0.1s 延)
                  ↓
              encoder (every 5 ctrl steps) → 32-d scandots_latent + 2-d yaw
                  ↓
              obs[6:8] ← 1.5 × latent_yaw[:, -2:]   (yaw_scale baked in bundle)
```

## 2. 关键参数 (cfg 落点)

| 参数 | 值 | 作用 | 锚 |
|---|---|---|---|
| `pos_in_base` | (0.33, 0.0, 0.08) m | cam mount on `base` body | [`../artifacts/deploy_cfg.yaml`](../artifacts/deploy_cfg.yaml):158 |
| `euler_deg_xyz` | (180, 70, -90) | ⚠️ **字面 ≠ 真光轴**, 见 §4 F1 | yaml:162 |
| `raw_width × raw_height` | 106 × 60 | render 输出原始尺寸 | yaml:167 |
| `focal_length_mm` | 11.041 | 焦距 (光圈 + 焦距 → fx/fy) | yaml:169 |
| `horizontal_aperture_mm` | 20.955 | h-aperture | yaml:170 |
| `vertical_aperture_mm` | 12.240 | v-aperture (anisotropic) | yaml:171 |
| `max_distance_m` | 2.0 | clip + 归一分母 | yaml:172 |
| `crop_slice` | row [0:-2], col [4:-4] | crop 后 (58, 98) | yaml:174 |
| `resize_hw` | (58, 87) | encoder 输入尺寸 | yaml:179 |
| `encoder_update_every` | 5 | encoder 每 5 ctrl 步 fire 一次 (= 0.1s @ 50Hz) | yaml:185 |
| `yaw_scale` | 1.5 | 已 bake 进 bundle, 部署不再乘 | yaml:186 |
| `action_delay_steps` | 1 | mirror IL `use_delay=True` | yaml:187 |

## 3. 三个易错点 (含坐标系约定)

### 3.1 Camera xyaxes (ROS optical → MJ body)

IsaacLab raycaster 用 ROS optical: `+X 右, +Y 下, +Z 前` (光轴).
MJ camera default: `+X 右, +Y 上, looks -Z`.

→ `mj_x = ros_x`, `mj_y = -ros_y` (Y 翻转), 然后 MJ-Z = -ROS-Z 自动 (右手系).

代码 (:90-92):
```python
mj_x = ros_x
mj_y = -ros_y      # ⚠️ Y flip 必有
xyaxes = (*mj_x, *mj_y)
```

### 3.2 Intrinsic 用 OpenCV 语法 (各向异性 fx/fy)

MJ camera 默认 `fovy` 单值 → fx=fy. IsaacLab pinhole 是 (focal, h_ap, v_ap), fx≠fy. 用 `sensorsize` + `focal` 双值语法保各向异性:

```xml
<camera name="depth_cam"
        sensorsize="0.020955 0.012240"
        focal="0.011041 0.011041"
        resolution="106 60" .../>
```

### 3.3 z-perp → Euclidean

MJ `Renderer.render()` (depth mode) 输出 **z-perpendicular** (光轴方向投影距离), 不是欧氏射线长.
IL `RayCasterCamera` 输出欧氏. 必须按像素换算:

```python
f_pixel_x = focal * W / h_aperture
f_pixel_y = focal * H / v_aperture
x_norm = (j - (W-1)/2) / f_pixel_x
y_norm = (i - (H-1)/2) / f_pixel_y
zperp_to_euclidean = sqrt(1 + x_norm² + y_norm²)
depth_eucl = depth_zperp * zperp_to_euclidean    # per-pixel
```

漏这一步 → 边缘像素低估 ~10% (60° FOV), 中心无影响, encoder 输入分布漂移.

## 4. 5 红线 (部署前必查)

| F | 触发后果 | 一行验收 |
|---|---|---|
| **F1 Camera quat 字面误读** | euler 写 `pitch=70°` 字面理解 = 直射地面, 实际经 `_isaaclab_quat_from_euler_xyz` `* [1,1,1,-1]` qz 取反 → **真光轴 = (cos20°, 0, -sin20°)** 朝远处 20° 下倾. doc/复现代码必引正确光轴. | 跑一帧 render, 视野中心见地面前方 ~3-5m (不是脚下 0.5m) |
| **F2 Bicubic + antialias=True** | torchvision `Resize(BICUBIC)` 默认 antialias=True. `F.interpolate(mode="bicubic")` 默认 antialias=False → 训练 vs 部署像素 diff 显著, encoder OOD. | grep `_render_depth` 必含 `antialias=True` |
| **F3 Buffer len=2 返回 [0]** | IL `image_features.depth_buffer[:, -2]` = 2 帧中 **older** 一帧, 给 encoder 1 cycle 延 (= 5 sim 步 = 0.1s). 误返回 `[-1]` 或 `[1]` (newer) → 训练侧时序约定破坏. ⚠️ 首调 (:342-343) 用 cur_frame 双 seed (而非 0), 故 step 1-2 实际无 1-cycle 延; step 3+ 才生效. 训练侧同病 (启动期同样 seed) 故 mirror. | `_depth_frame_buffer = [buffer[1], cur]; return buffer[0]` (deploy_mujoco_student.py:345-346) |
| **F4 Geomgroup 排除机器人自身** | depth render 默认含所有 geom → cam 看到自己腿/底盘 → "前方有墙"假象. 训练侧 IL `RayCasterCamera` 仅射 `/World/ground`. | `_depth_opt.geomgroup[1]=[2]=[3]=0` (deploy_mujoco_student.py:194-196). [1]=辅助, [2]=visual, [3]=collision. floor=group 0 保留. |
| **F5 z-perp 漏换** | `depth_renderer.render()` 是 z-perpendicular 不是 Euclidean. 漏 `× zperp_to_euclidean` → 边缘像素系统性偏小, 训练用欧氏. | `_render_depth` 必有 `depth_raw * self._zperp_to_euclidean` (:328) |

## 5. 与训练侧 IL 的 mirror 点

| 维度 | IL 训练侧 | MJ 部署侧 | 一致性策略 |
|---|---|---|---|
| Camera intrinsic | `default_cfg.py:88-106` pinhole (focal+aperture) | `sensorsize`+`focal` OpenCV-style | 反推 fx/fy 一致 |
| Resize | `torchvision.Resize(BICUBIC)` antialias=True 默认 | `F.interpolate(bicubic, antialias=True)` | diff = 0.0 实测 |
| Buffer | `image_features.depth_buffer[:, -2]` (older) | `_depth_frame_buffer[0]` (older) | 1 cycle 延一致 |
| Ray cast 域 | `mesh_prim_paths=["/World/ground"]` | `_depth_opt.geomgroup` 排除 [1][2][3] | 等价: 仅地面 |
| Normalize | `depth / 2.0 - 0.5` | `depth / cam_max_dist - 0.5` | max_dist=2.0 一致 |
| Encoder freq | 训练 `update_interval=5` | `encoder_update_every=5` | yaml 显式 |
| Yaw scale | actor 输入前 ×1.5 | bundle.encode() 内 baked, 部署不再乘 | export 时 baked |

## 6. 真实失败签名 (encoder OOD 表现)

| 现象 | 根因 | 入口 |
|---|---|---|
| 第一 stone 即栽, body x 不动 / smoke test 全 cmd vx=0.0 | F1 (光轴误读) 或 F4 (geomgroup 漏排自身) → encoder 看不到地面 | internal notes pitfalls #22 #28 |
| 走得动但 yaw 漂 → 出 corridor | encoder 训练分布偏, yaw 预测 OOD (无 fallback) | [`01 §5 F3`](01_alignment_dimensions_and_metric.md) |
| pass 率 student < teacher 但走得正 | 残余 bicubic/buffer/z-perp 小偏差累积 | [`03 §3 soft warning`](03_pre_deploy_checklist.md) |

## 7. 验证命令

```bash
# 单帧 render + 保存查看 (sanity)
python sim2sim/deploy_mujoco_student.py --cmd_vel 0.5 --duration 0.1 --no_viewer --record /tmp/d.mp4
# 看第一帧: 视野中心应见地面前 3-5m, 不是脚下/天空/机器人自身

# encoder OOD 实测 (100 ep yaw MAE)
# (无现成脚本, 跑 fricsweep 看 student vs teacher pass diff 间接代理)
bash sim2sim/fricsweep/run_student_50k_mj.sh
```

## 8. 跨项目泛化 (1 行)

A-LP MJ→真机 D435 桥: intrinsic 一致 (87°×58° native), 但噪声/miss-token/时序未对齐. miss-token 反转 + 噪声 augmentation 见 internal notes pitfalls #37 / `synthesis_wr_realsense_deployment_gap`.
