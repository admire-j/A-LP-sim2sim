"""A-LP student policy sim2sim deployment in MuJoCo (pure_encoder mode).

Pure deployment paradigm:
  - No waypoints, no GT delta_yaw
  - Depth camera → encoder → 32-dim scandots_latent + 2-dim yaw prediction
  - Yaw prediction overwrites obs[6:8] every step
  - Encoder runs every 5 control steps (mirror training schedule)
  - Action delay 1 step (student trained with use_delay=True)

Run in env_alp_mj:
    python sim2sim/deploy_mujoco_student.py --cmd_vel 0.5
"""
import argparse
import os
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn.functional as F
import yaml


def euler_from_quat_wxyz(q):
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def wrap_to_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def quat_rotate_inverse(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * (2.0 * w)
    c = qv * (2.0 * np.dot(qv, v))
    return a - b + c


def _isaaclab_quat_from_euler_xyz(roll, pitch, yaw):
    """Reproduce IsaacLab default_cfg.py:quat_from_euler_xyz_tuple (note the qz negation)."""
    cy = np.cos(yaw * 0.5); sy = np.sin(yaw * 0.5)
    cr = np.cos(roll * 0.5); sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5); sp = np.sin(pitch * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return np.array([qw, qx, qy, qz]) * np.array([1., 1., 1., -1.])


def _quat_to_rotmat(q):
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx ** 2 + qy ** 2)],
    ])


def patch_scene_with_depth_cam(scene_xml_path, cam_pos, euler_deg_xyz,
                                focal_mm, h_aperture_mm, v_aperture_mm,
                                raw_w, raw_h, out_dir="/tmp"):
    """Add a depth camera attached to body 'base' in the scene.

    Uses MuJoCo OpenCV-intrinsic camera syntax (sensorsize + focal) to set fx/fy
    independently. Matches IsaacLab pinhole (focal_length, horizontal_aperture,
    vertical_aperture) — anisotropic FOV preserved.

    Convention: IsaacLab raycaster uses ROS optical (+X right, +Y down, +Z fwd).
    MuJoCo camera default: +X right, +Y up, looks -Z. xyaxes maps ROS X/Y axes
    into MuJoCo body frame so that MJ-Z = -ROS-Z (i.e. MJ camera looks at +ROS-Z).
    """
    roll, pitch, yaw = (np.radians(a) for a in euler_deg_xyz)
    q = _isaaclab_quat_from_euler_xyz(roll, pitch, yaw)
    R = _quat_to_rotmat(q)
    ros_x, ros_y = R[:, 0], R[:, 1]
    mj_x = ros_x
    mj_y = -ros_y
    xyaxes = (*mj_x.tolist(), *mj_y.tolist())

    # mm -> m (mujoco default length unit). Ratios drive FOV so units mostly cancel,
    # but consistent units required.
    focal_m = focal_mm / 1000.0
    h_ap_m = h_aperture_mm / 1000.0
    v_ap_m = v_aperture_mm / 1000.0

    src_dir = os.path.dirname(os.path.abspath(scene_xml_path))
    go2_src = os.path.join(src_dir, "go2.xml")
    go2_patched = os.path.join(out_dir, "go2_with_depth_cam.xml")

    tree = ET.parse(go2_src)
    root = tree.getroot()
    for comp in root.iter("compiler"):
        meshdir = comp.get("meshdir")
        if meshdir and not os.path.isabs(meshdir):
            comp.set("meshdir", os.path.abspath(os.path.join(src_dir, meshdir)))
    base_body = next((b for b in root.iter("body") if b.get("name") == "base"), None)
    if base_body is None:
        raise RuntimeError(f"No 'base' body in {go2_src}")
    cam = ET.SubElement(base_body, "camera")
    cam.set("name", "depth_cam")
    cam.set("pos", f"{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}")
    cam.set("xyaxes", " ".join(f"{v}" for v in xyaxes))
    cam.set("sensorsize", f"{h_ap_m:.6f} {v_ap_m:.6f}")
    cam.set("focal", f"{focal_m:.6f} {focal_m:.6f}")
    cam.set("resolution", f"{raw_w} {raw_h}")
    tree.write(go2_patched)

    # Patch scene to point at the patched go2
    scene_patched = os.path.join(out_dir, "scene_student.xml")
    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    for inc in root.iter("include"):
        if inc.get("file") == "go2.xml":
            inc.set("file", go2_patched)
    for comp in root.iter("compiler"):
        meshdir = comp.get("meshdir")
        if meshdir and not os.path.isabs(meshdir):
            comp.set("meshdir", os.path.abspath(os.path.join(src_dir, meshdir)))
    tree.write(scene_patched)
    return scene_patched


class StudentSim2SimDeployer:
    def __init__(self, cfg_path, jit_path, xml_path, cmd_vel_x, on_parkour, seed=None,
                 spawn_xyz=None, waypoints=None):
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.policy = torch.jit.load(jit_path, map_location="cpu").eval()

        # Student-specific cfg
        student_cfg = self.cfg.get("student", {})
        cam_cfg = student_cfg.get("depth_camera", {})
        proc_cfg = student_cfg.get("depth_processing", {})
        deploy_cfg = student_cfg.get("deployment", {})

        self.cam_pos = cam_cfg.get("pos_in_base", [0.33, 0.0, 0.08])
        self.cam_raw_w = cam_cfg.get("raw_width", 106)
        self.cam_raw_h = cam_cfg.get("raw_height", 60)
        self.cam_max_dist = cam_cfg.get("max_distance_m", 2.0)
        focal = cam_cfg.get("focal_length_mm", 11.041)
        h_ap = cam_cfg.get("horizontal_aperture_mm", 20.955)
        v_ap = cam_cfg.get("vertical_aperture_mm", 12.240)

        crop = proc_cfg.get("crop_slice", {"row_start": 0, "row_end": -2, "col_start": 4, "col_end": -4})
        self.crop_slice = crop
        self.resize_hw = proc_cfg.get("resize_hw", [58, 87])

        self.encoder_update_every = deploy_cfg.get("encoder_update_every", 5)
        self.yaw_scale = deploy_cfg.get("yaw_scale", 1.5)  # already baked into bundle.encode()
        self.action_delay_steps = deploy_cfg.get("action_delay_steps", 1)

        # Patch scene with depth camera (use IsaacLab-style euler from cfg)
        cam_euler_deg = cam_cfg.get("euler_deg_xyz", [180.0, 70.0, -90.0])
        patched_scene = patch_scene_with_depth_cam(
            xml_path, self.cam_pos, cam_euler_deg,
            focal_mm=focal, h_aperture_mm=h_ap, v_aperture_mm=v_ap,
            raw_w=self.cam_raw_w, raw_h=self.cam_raw_h,
        )
        self.model = mujoco.MjModel.from_xml_path(patched_scene)
        self.data = mujoco.MjData(self.model)

        self.depth_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "depth_cam")
        assert self.depth_cam_id >= 0, "depth_cam not found in patched scene"

        self.depth_renderer = mujoco.Renderer(self.model, height=self.cam_raw_h, width=self.cam_raw_w)
        self.depth_renderer.enable_depth_rendering()
        # Anisotropic z-perp -> Euclidean ratio. f_pixel_x/y are derived from
        # (focal, aperture, resolution) directly, mirroring IsaacLab pinhole.
        f_pixel_x = focal * self.cam_raw_w / h_ap
        f_pixel_y = focal * self.cam_raw_h / v_ap
        ii, jj = np.indices((self.cam_raw_h, self.cam_raw_w))
        x_norm = (jj - (self.cam_raw_w - 1) / 2) / f_pixel_x
        y_norm = (ii - (self.cam_raw_h - 1) / 2) / f_pixel_y
        self._zperp_to_euclidean = np.sqrt(1.0 + x_norm ** 2 + y_norm ** 2).astype(np.float32)
        # Match IsaacLab RayCasterCamera which only ray-casts against ["/World/ground"]:
        # exclude robot meshes (group 2 visual, group 3 collision in go2.xml) from depth scene.
        # Floor in scene.xml has no group attr → group 0 (visible).
        self._depth_opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self._depth_opt)
        self._depth_opt.geomgroup[1] = 0
        self._depth_opt.geomgroup[2] = 0  # robot visual meshes
        self._depth_opt.geomgroup[3] = 0  # robot collision meshes

        # Standard cfg fields (mirror teacher deployer)
        self.n_joints = 12
        self.num_prop = self.cfg["obs"]["num_prop"]
        self.num_scan = self.cfg["obs"]["num_scan"]
        self.num_priv_explicit = self.cfg["obs"]["num_priv_explicit"]
        self.num_priv_latent = self.cfg["obs"]["num_priv_latent"]
        self.num_hist = self.cfg["obs"]["num_hist"]
        self.obs_total = self.cfg["obs"]["total"]

        self.sim_dt = float(self.cfg["control"]["sim_dt"])
        self.decimation = int(self.cfg["control"]["decimation"])
        self.action_scale = float(self.cfg["control"]["action_scale"])
        self.action_clip = tuple(self.cfg["control"]["action_clip"])
        self.model.opt.timestep = self.sim_dt
        self.step_dt = self.sim_dt * self.decimation

        isl_names = self.cfg["robot"]["joint_names"]
        self.default_pos_isl = np.array(self.cfg["robot"]["default_joint_pos"], dtype=np.float64)
        self.kp = np.array(self.cfg["robot"]["kp"], dtype=np.float64)
        self.kd = np.array(self.cfg["robot"]["kd"], dtype=np.float64)
        self.effort_limit = np.array(self.cfg["control"]["effort_limit"], dtype=np.float64)
        self.saturation_effort = np.array(self.cfg["control"]["saturation_effort"], dtype=np.float64)
        self.velocity_limit = np.array(self.cfg["control"]["velocity_limit"], dtype=np.float64)

        mj_joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in isl_names]
        assert all(j >= 0 for j in mj_joint_ids), f"missing joints: {isl_names}"
        self.mj_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in mj_joint_ids], dtype=np.int32)
        self.mj_qvel_adr = np.array([self.model.jnt_dofadr[j] for j in mj_joint_ids], dtype=np.int32)
        act_joint_ids = [self.model.actuator_trnid[a, 0] for a in range(self.model.nu)]
        self.mj_act_adr = np.array(
            [act_joint_ids.index(jid) for jid in mj_joint_ids], dtype=np.int32
        )

        self.foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["FL", "FR", "RL", "RR"]
        ]

        base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_mass = float(self.model.body_mass[base_body_id])
        self.base_com_b = self.model.body_ipos[base_body_id].astype(np.float64).copy()
        self.friction_coeff = float(self.model.geom_friction[self.foot_geom_ids[0], 0])

        # State
        self.last_action = np.zeros(self.n_joints, dtype=np.float64)
        self.history = np.zeros((self.num_hist, self.num_prop), dtype=np.float64)
        self.prev_contact = np.zeros(4, dtype=np.float64)
        self.step_counter = 0
        self.ang_vel_scale = self.cfg["obs_layout"]["ang_vel_scale"]
        self.joint_vel_scale = self.cfg["obs_layout"]["joint_vel_scale"]

        # Encoder cache (refreshed every encoder_update_every steps)
        self.depth_latent = torch.zeros(1, 32)
        self.last_yaw = torch.zeros(1, 2)

        # Depth frame buffer (len=2, mirror IL `image_features.depth_buffer`).
        # IL returns `[:, -2]` = older of the two frames, giving the encoder a
        # 1-update-cycle (= 5 sim steps = 0.1s) delayed view. We replicate that.
        self._depth_frame_buffer = []  # filled lazily in _render_depth

        # Action delay buffer (length = action_delay_steps)
        self.action_buffer = [np.zeros(self.n_joints, dtype=np.float64) for _ in range(max(1, self.action_delay_steps))]

        self.cmd_vel_x = float(cmd_vel_x)
        self.on_parkour = bool(on_parkour)
        self.seed = seed

        # Spawn override (e.g. on a parkour starting platform). Default (0,0,0.42).
        self.spawn_xyz = list(spawn_xyz) if spawn_xyz is not None else [0.0, 0.0, 0.42]
        # Waypoints override. Default: straight line +x, 8 goals 5m apart.
        if waypoints is None:
            waypoints = np.array([[5.0 * (i + 1), 0.0] for i in range(8)], dtype=np.float64)
        self.waypoints = np.array(waypoints, dtype=np.float64)
        self.cur_goal_idx = 0

        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Optional seed-driven init perturbation: yaw ±5° + xy ±2cm + joint ±0.05 rad noise
        if self.seed is not None:
            rng = np.random.default_rng(int(self.seed))
            yaw_off = float(rng.uniform(-np.deg2rad(5), np.deg2rad(5)))
            xy_off = rng.uniform(-0.02, 0.02, size=2)
            joint_noise = rng.uniform(-0.05, 0.05, size=self.n_joints)
        else:
            yaw_off = 0.0
            xy_off = np.zeros(2)
            joint_noise = np.zeros(self.n_joints)
        self.data.qpos[0:3] = [self.spawn_xyz[0] + xy_off[0],
                               self.spawn_xyz[1] + xy_off[1],
                               self.spawn_xyz[2]]
        # quat (w,x,y,z) for yaw rotation around z
        self.data.qpos[3:7] = [np.cos(yaw_off / 2), 0.0, 0.0, np.sin(yaw_off / 2)]
        for i in range(self.n_joints):
            self.data.qpos[self.mj_qpos_adr[i]] = self.default_pos_isl[i] + joint_noise[i]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_action[:] = 0.0
        self.history[:] = 0.0
        self.prev_contact[:] = 0.0
        self.step_counter = 0
        self.depth_latent.zero_()
        self._depth_frame_buffer = []
        self.last_yaw.zero_()
        for buf in self.action_buffer:
            buf[:] = 0.0
        # Reset encoder GRU state
        if hasattr(self.policy, "reset_encoder_state"):
            self.policy.reset_encoder_state()

    def _read_joint_state_isl(self):
        qpos = np.array([self.data.qpos[a] for a in self.mj_qpos_adr], dtype=np.float64)
        qvel = np.array([self.data.qvel[a] for a in self.mj_qvel_adr], dtype=np.float64)
        return qpos, qvel

    def _get_contact_fill(self):
        contact = np.zeros(4, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            for k, gid in enumerate(self.foot_geom_ids):
                if con.geom1 == gid or con.geom2 == gid:
                    contact[k] = 1.0
        contact_filt = np.maximum(contact, self.prev_contact)
        self.prev_contact = contact.copy()
        return contact_filt - 0.5

    def _render_depth(self):
        """Render depth, crop, resize (BICUBIC), normalize. Buffer len=2 with 1-frame delay (mirrors IL `image_features`)."""
        self.depth_renderer.update_scene(self.data, camera=self.depth_cam_id, scene_option=self._depth_opt)
        depth_raw = self.depth_renderer.render().copy()  # (H_raw, W_raw) z-perpendicular
        depth_raw = depth_raw * self._zperp_to_euclidean
        depth_raw = np.clip(depth_raw, 0, self.cam_max_dist)
        cs = self.crop_slice
        depth_crop = depth_raw[cs["row_start"]:cs["row_end"], cs["col_start"]:cs["col_end"]]
        depth_t = torch.from_numpy(depth_crop).float()[None, None, :, :]
        # IL uses torchvision Resize with BICUBIC (parkour_isaaclab/.../observations.py:152).
        # antialias=True matches torchvision's Resize default behavior.
        depth_resized = F.interpolate(depth_t, size=tuple(self.resize_hw), mode="bicubic",
                                       align_corners=False, antialias=True)
        depth_norm = depth_resized / self.cam_max_dist - 0.5
        cur_frame = depth_norm[0]  # (1, H, W)

        # Buffer mirroring IL: maintain last 2 frames, return the OLDER one (= 1-cycle delay).
        # On first call (buffer empty), seed with current frame so we don't return zeros.
        if len(self._depth_frame_buffer) == 0:
            self._depth_frame_buffer = [cur_frame.clone(), cur_frame.clone()]
        else:
            self._depth_frame_buffer = [self._depth_frame_buffer[1], cur_frame]
        return self._depth_frame_buffer[0]

    def _build_obs(self):
        """Build full obs (753 dim) for student. obs[6:8] is left as 0 — encoder yaw overwrites inside JIT."""
        base_q = self.data.qpos[3:7].copy()
        ang_vel_w = self.data.qvel[3:6].copy()
        ang_vel_b = quat_rotate_inverse(base_q, ang_vel_w)
        roll, pitch, _ = euler_from_quat_wxyz(base_q)
        roll, pitch = wrap_to_pi(roll), wrap_to_pi(pitch)

        qpos, qvel = self._read_joint_state_isl()
        j_pos_err = qpos - self.default_pos_isl
        j_vel_sc = qvel * self.joint_vel_scale

        env_idx = 1.0 if self.on_parkour else 0.0
        invert_env_idx = 0.0 if self.on_parkour else 1.0

        contact = self._get_contact_fill()

        obs_buf = np.concatenate([
            ang_vel_b * self.ang_vel_scale,           # 3
            np.array([roll, pitch]),                   # 2
            np.array([0.0, 0.0, 0.0]),                 # 3 — delta_yaw placeholder; bundle overwrites [6:8]
            np.array([0.0, 0.0, self.cmd_vel_x]),      # 3
            np.array([env_idx, invert_env_idx]),       # 2
            j_pos_err,                                 # 12
            j_vel_sc,                                  # 12
            self.last_action.copy(),                   # 12
            contact,                                   # 4
        ]).astype(np.float64)
        assert obs_buf.shape[0] == self.num_prop, f"proprio {obs_buf.shape[0]} != {self.num_prop}"

        # Scandots slot: zero (actor uses scandots_latent override, not raw scan)
        scan_zeros = np.zeros(self.num_scan, dtype=np.float64)
        # Priv_explicit: zero (estimator overwrites inside JIT)
        priv_explicit = np.zeros(self.num_priv_explicit, dtype=np.float64)
        # Priv_latent: fill mass/COM/friction (mirror teacher)
        priv_latent = np.zeros(self.num_priv_latent, dtype=np.float64)
        priv_latent[0] = self.base_mass
        priv_latent[1:4] = self.base_com_b
        # Re-read each frame so --friction propagates (cache at __init__ would
        # freeze priv_latent[4] at 1.0 regardless of CLI override).
        priv_latent[4] = float(self.model.geom_friction[self.foot_geom_ids[0], 0])

        full = np.concatenate([
            obs_buf, scan_zeros, priv_explicit, priv_latent, self.history.reshape(-1)
        ]).astype(np.float32)
        assert full.shape[0] == self.obs_total

        # Update history (with delta_yaw zeroed — mirror IsaacLab)
        obs_for_history = obs_buf.copy()
        s0, s1 = self.cfg["obs_layout"]["history_zero_delta_yaw_slice"]
        obs_for_history[s0:s1] = 0.0
        if self.step_counter <= 1:
            self.history[:] = obs_for_history[None, :]
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs_for_history

        return full

    def _apply_action(self, action):
        """Apply action with action_delay_steps = 1 step delay.
        Stores new action, applies the buffered (older) one to motors."""
        action = np.clip(action, self.action_clip[0], self.action_clip[1])
        # Pop oldest (apply this), push new at end
        action_to_apply = self.action_buffer[0]
        self.action_buffer = self.action_buffer[1:] + [action.copy()]
        self.last_action = action.copy()  # last_action obs uses *commanded* action, not delayed
        target_pos_isl = self.default_pos_isl + self.action_scale * action_to_apply
        for _ in range(self.decimation):
            qpos_now = np.array([self.data.qpos[a] for a in self.mj_qpos_adr])
            qvel_now = np.array([self.data.qvel[a] for a in self.mj_qvel_adr])
            tau = self.kp * (target_pos_isl - qpos_now) - self.kd * qvel_now
            tau_upper = np.clip(self.saturation_effort * (1.0 - qvel_now / self.velocity_limit), 0.0, self.effort_limit)
            tau_lower = np.clip(self.saturation_effort * (-1.0 - qvel_now / self.velocity_limit), -self.effort_limit, 0.0)
            tau = np.clip(tau, tau_lower, tau_upper)
            for i in range(self.n_joints):
                self.data.ctrl[self.mj_act_adr[i]] = tau[i]
            mujoco.mj_step(self.model, self.data)

    def step(self, log=False):
        # Encoder runs every N steps (mirror training schedule)
        if self.step_counter % self.encoder_update_every == 0:
            depth = self._render_depth()  # (1, H, W) on CPU
            obs = self._build_obs()
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                self.depth_latent, self.last_yaw = self.policy.encode(depth, obs_t)
        else:
            obs = self._build_obs()
            obs_t = torch.from_numpy(obs).unsqueeze(0)

        with torch.no_grad():
            action = self.policy(obs_t, self.depth_latent, self.last_yaw).squeeze(0).numpy().astype(np.float64)

        self._apply_action(action)
        self.step_counter += 1
        if log:
            base_q = self.data.qpos[3:7].copy()
            qvel_w = self.data.qvel[0:3].copy()
            true_lin_vel_b = quat_rotate_inverse(base_q, qvel_w)
            return action, true_lin_vel_b, self.last_yaw[0].numpy()
        return action

    def run(self, viewer_on=True, duration=10.0, record_path=None):
        n_steps = int(duration / self.step_dt)
        if record_path:
            self._run_record(n_steps, record_path)
        elif viewer_on:
            with mujoco.viewer.launch_passive(self.model, self.data) as v:
                t0 = time.time()
                for i in range(n_steps):
                    self.step()
                    v.sync()
                    sleep_t = (i + 1) * self.step_dt - (time.time() - t0)
                    if sleep_t > 0:
                        time.sleep(sleep_t)
                    if not v.is_running():
                        break
        else:
            self._run_headless(n_steps)

    def _run_headless(self, n_steps):
        vx_log = []
        yaw_log = []
        z_log = []
        for i in range(n_steps):
            _, true_b, yaw = self.step(log=True)
            vx_log.append(true_b[0])
            yaw_log.append(yaw)
            z_log.append(float(self.data.qpos[2]))
            if i % 50 == 0:
                rx, ry = self.data.qpos[0], self.data.qpos[1]
                print(f"  step {i}: pos=({rx:+.2f},{ry:+.2f}) vx={true_b[0]:+.3f} z={z_log[-1]:.3f} enc_yaw=({yaw[0]:+.3f},{yaw[1]:+.3f})")
        vx_arr = np.array(vx_log)
        yaw_arr = np.array(yaw_log)
        warmup = int(2.0 / self.step_dt)
        steady = vx_arr[warmup:] if n_steps > warmup else vx_arr
        print(f"\n[rollout-student] cmd_vel_x={self.cmd_vel_x:.3f}  "
              f"vx_mean_steady={steady.mean():+.3f} ± {steady.std():.3f}  "
              f"vx range=[{vx_arr.min():+.3f}, {vx_arr.max():+.3f}]  "
              f"final_z={z_log[-1]:.3f}  n_steps={n_steps}")
        print(f"[rollout-student] enc_yaw mean=({yaw_arr[:, 0].mean():+.3f}, {yaw_arr[:, 1].mean():+.3f})  "
              f"std=({yaw_arr[:, 0].std():.3f}, {yaw_arr[:, 1].std():.3f})")

    def _run_record(self, n_steps, out_path, fps=50, width=640, height=480,
                    fall_z_thresh=-0.15, alive_z_thresh=-0.15, fall_tilt_thresh=1.0):
        """Record video and compute multi-metric pass criteria.

        Metrics:
          - max_goal: env-side waypoint counter (alignment-locked, can be undercount
            for student due to lateral drift past 0.2m disk + 5-step dwell)
          - fall_step: first step where root_z < fall_z_thresh (=-0.15m, was -0.3 but
            standing-in-pit base_z ≈ -0.3 was at boundary) OR |roll|/|pitch|>1.0 rad.
          - peak_x_alive: max x ever reached while root_z >= alive_z_thresh (=-0.1m).
            Prevents "cheating": if robot falls into pit then walks forward inside pit,
            those steps don't count (z < -0.1m, on pit floor not surface).
          - progress: (peak_x_alive - spawn_x) / (last_goal_x - spawn_x), >=0.95 = traversed
        """
        import mediapy as media
        import math as _math
        renderer = mujoco.Renderer(self.model, width=width, height=height)
        frames = []
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        cam.distance = 2.5
        cam.elevation = -20
        cam.azimuth = 135
        fall_step = -1
        peak_x_alive = -1e9
        min_z = 1e9
        goal_thresh = 0.2  # mirrors teacher's reach radius
        for i in range(n_steps):
            self.step()
            if i % 2 == 0:
                renderer.update_scene(self.data, camera=cam)
                frames.append(renderer.render())
            base_xy = self.data.qpos[0:2]
            base_z = float(self.data.qpos[2])
            if self.cur_goal_idx < len(self.waypoints) - 1:
                if np.linalg.norm(self.waypoints[self.cur_goal_idx] - base_xy) < goal_thresh:
                    self.cur_goal_idx += 1
            if fall_step < 0:
                if base_z < fall_z_thresh:
                    fall_step = i
                else:
                    _qw, _qx, _qy, _qz = (float(self.data.qpos[3]), float(self.data.qpos[4]),
                                          float(self.data.qpos[5]), float(self.data.qpos[6]))
                    _roll = _math.atan2(2*(_qw*_qx + _qy*_qz), 1 - 2*(_qx*_qx + _qy*_qy))
                    _pitch = _math.asin(max(-1.0, min(1.0, 2*(_qw*_qy - _qz*_qx))))
                    if abs(_roll) > fall_tilt_thresh or abs(_pitch) > fall_tilt_thresh:
                        fall_step = i
            # Peak x tracking: only count when robot is on walkable surface (not in pit).
            if base_z >= alive_z_thresh:
                peak_x_alive = max(peak_x_alive, float(self.data.qpos[0]))
            min_z = min(min_z, base_z)
        media.write_video(out_path, frames, fps=fps // 2)
        renderer.close()
        final_x = float(self.data.qpos[0])
        final_z = float(self.data.qpos[2])
        max_goal = int(self.cur_goal_idx)
        n_goals = int(len(self.waypoints))
        # Compute progress using last waypoint x as terrain endpoint.
        last_goal_x = float(self.waypoints[-1][0])
        spawn_x = float(self.spawn_xyz[0]) if hasattr(self, 'spawn_xyz') else -7.0
        denom = last_goal_x - spawn_x
        progress = (peak_x_alive - spawn_x) / denom if abs(denom) > 1e-6 else 0.0
        strict_pass = int(max_goal == n_goals - 1 and fall_step == -1)
        phys_pass = int(progress >= 0.95 and fall_step == -1)
        goal_completed = int(max_goal == n_goals - 1)
        # metric_def tag: MJ student uses phys=0.95 (no max_goal gate). IL eval
        # uses phys=0.90 + max_goal>=n_goals-2 gate (record_isaaclab.py). The
        # IL/MJ phys columns in the aggregated TSV are NOT directly comparable
        # — partition by metric_def before computing pass rates.
        # goal_completed: 1 if course traversed (max_goal hit final waypoint),
        # ignoring post-goal fall. See deploy_mujoco.py same-name comment.
        print(f"[record] saved {len(frames)} frames to {out_path}")
        print(f"[metric] max_goal_idx={max_goal}/{n_goals - 1} "
              f"fall_step={fall_step} final_x={final_x:+.3f} final_z={final_z:+.3f} "
              f"peak_x_alive={peak_x_alive:+.3f} progress={progress:.3f} min_z={min_z:+.3f} "
              f"strict_pass={strict_pass} phys_pass={phys_pass} goal_completed={goal_completed} metric_def=mj_strict_v2_2026-05-03")


def main():
    p = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--cfg", default=os.path.join(here, "artifacts/deploy_cfg.yaml"))
    p.add_argument("--jit", default=os.path.join(here, "artifacts/student_deploy.pt"))
    p.add_argument("--xml", default=os.path.join(here, "assets/mujoco_menagerie/unitree_go2/scene.xml"))
    p.add_argument("--cmd_vel", type=float, default=0.5)
    p.add_argument("--parkour", action="store_true")
    p.add_argument("--no_viewer", action="store_true")
    p.add_argument("--record", type=str, default=None, help="Path to save mp4 video")
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=None, help="Init perturbation seed (yaw ±5° + xy ±2cm + joint ±0.05 rad)")
    p.add_argument("--terrain_meta", type=str, default=None,
                   help="Path to terrain_hfields/<name>_d<diff>.json. "
                        "Auto-overrides spawn_xyz and waypoints from the JSON.")
    p.add_argument("--friction", type=float, default=None,
                   help="Override sliding friction coefficient on all geoms (default: keep XML value).")
    p.add_argument("--jreset_noisy", action="store_true",
                   help="Scale default joint positions by uniform(0.95, 1.05) on init (mirrors IL position_range).")
    args = p.parse_args()

    spawn_xyz = None
    waypoints = None
    if args.terrain_meta:
        import json as _json
        with open(args.terrain_meta) as f:
            _meta = _json.load(f)
        spawn_xyz = _meta["spawn_xyz"]
        waypoints = np.array(_meta["goals_xy"], dtype=np.float64)

    d = StudentSim2SimDeployer(args.cfg, args.jit, args.xml, args.cmd_vel, args.parkour,
                               seed=args.seed, spawn_xyz=spawn_xyz, waypoints=waypoints)
    if args.friction is not None:
        d.model.geom_friction[:, 0] = args.friction
        print(f"[friction override] all geoms sliding friction set to {args.friction:.3f}")
    if args.jreset_noisy:
        rng = np.random.default_rng(42)
        scale = rng.uniform(0.95, 1.05, size=d.n_joints)
        for i in range(d.n_joints):
            d.data.qpos[d.mj_qpos_adr[i]] = d.default_pos_isl[i] * scale[i]
        mujoco.mj_forward(d.model, d.data)
        print(f"[jreset noisy] applied uniform(0.95, 1.05) scaling to default joint pos (seed=42)")
    d.run(viewer_on=not args.no_viewer, duration=args.duration, record_path=args.record)


if __name__ == "__main__":
    main()
