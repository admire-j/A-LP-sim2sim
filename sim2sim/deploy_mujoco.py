"""A-LP teacher policy sim2sim deployment in MuJoCo.

Run in env_alp_mj:
    python sim2sim/deploy_mujoco.py --cmd_vel 1.0
"""
import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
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
    # body-frame v from world-frame v (IsaacLab convention)
    qv = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * (2.0 * w)
    c = qv * (2.0 * np.dot(qv, v))
    return a - b + c


def build_heightmap_grid_local(size, resolution):
    sx, sy = size
    nx = int(round(sx / resolution)) + 1
    ny = int(round(sy / resolution)) + 1
    xs = np.linspace(-sx / 2, sx / 2, nx)
    ys = np.linspace(-sy / 2, sy / 2, ny)
    pts = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    return pts, nx, ny  # (N,2)


_RAY_MISS_SENTINEL = np.inf  # match IsaacLab warp raycast: miss returns +inf for ray hit z


def raycast_downward(mj_model, mj_data, origins):
    """Cast -Z rays from origins[i] (world). Returns hit z per ray.
    Excludes robot self-collision: only group 0 (floor/ground) is hit-tested.
    Robot visual = group 2, collision = group 3 (see go2.xml). Without this filter,
    rays starting above the robot hit its own torso first instead of the floor.

    Miss semantics match IsaacLab: warp raycast_mesh returns +inf on miss, then
    `pos_z - inf - clearance` clips to the lower bound (-1.0 m, "deep pit").
    Earlier sentinel of -5.0 inverted the sign (got clipped to +1.0, "wall").
    """
    n = origins.shape[0]
    hit_z = np.zeros(n, dtype=np.float64)
    direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.zeros(1, dtype=np.int32)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    for i in range(n):
        start = origins[i].astype(np.float64)
        dist = mujoco.mj_ray(
            mj_model, mj_data, start, direction,
            geomgroup, 1, -1, geomid,
        )
        if dist >= 0:
            hit_z[i] = start[2] + direction[2] * dist
        else:
            hit_z[i] = _RAY_MISS_SENTINEL
    return hit_z


class Sim2SimDeployer:
    def __init__(self, cfg_path, jit_path, xml_path, cmd_vel_x, on_parkour,
                 waypoints=None, goal_threshold=0.2, reach_delay=0.1, spawn_xyz=None):
        """
        Args:
            waypoints: Nx2 array of (x,y) goal positions, or None for straight line.
                       If None, auto-generates a straight line of goals spaced 2m apart.
            goal_threshold: distance (m) to trigger goal switch (matches IsaacLab: 0.2)
            reach_delay: seconds to wait after reaching threshold (matches IsaacLab: 0.1)
            spawn_xyz: list/tuple of [x, y, z]; if None spawns at (0, 0, 0.42).
        """
        self.spawn_xyz = list(spawn_xyz) if spawn_xyz is not None else [0.0, 0.0, 0.42]
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.policy = torch.jit.load(jit_path, map_location="cpu").eval()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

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

        # Build remap: isaaclab index -> mujoco qpos/qvel/ctrl index.
        mj_joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in isl_names]
        assert all(j >= 0 for j in mj_joint_ids), f"missing joints in MuJoCo XML: {isl_names} vs {mj_joint_ids}"
        self.mj_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in mj_joint_ids], dtype=np.int32)
        self.mj_qvel_adr = np.array([self.model.jnt_dofadr[j] for j in mj_joint_ids], dtype=np.int32)
        act_joint_ids = [self.model.actuator_trnid[a, 0] for a in range(self.model.nu)]
        self.mj_act_adr = np.zeros(self.n_joints, dtype=np.int32)
        for i, jid in enumerate(mj_joint_ids):
            self.mj_act_adr[i] = act_joint_ids.index(jid)

        # feet geom ids for contact (FL, FR, RL, RR)
        self.foot_geom_ids = []
        for name in ["FL", "FR", "RL", "RR"]:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.foot_geom_ids.append(gid)

        # priv_latent physical params: read from MuJoCo so the policy sees the
        # same privileged info it saw during training (absolute mass/COM/friction,
        # not ratios). Filling zeros at deploy pushed mass/friction far outside
        # the training distribution.
        base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.base_mass = float(self.model.body_mass[base_body_id])
        self.base_com_b = self.model.body_ipos[base_body_id].astype(np.float64).copy()
        self.friction_coeff = float(self.model.geom_friction[self.foot_geom_ids[0], 0])

        # Heightmap grid in LOCAL scanner frame (xy)
        hm = self.cfg["heightmap"]
        self.hm_offset_xy = np.array(hm["offset_xyz"][:2], dtype=np.float64)
        self.hm_origin_z_offset = float(hm["offset_xyz"][2])
        self.hm_body_clearance = float(hm["body_clearance"])
        self.hm_clip = tuple(hm["clip"])
        grid_pts, self.hm_nx, self.hm_ny = build_heightmap_grid_local(hm["size"], hm["resolution"])
        self.hm_grid_local = grid_pts
        assert grid_pts.shape[0] == self.num_scan

        # Waypoint system (matches ParkourEvent)
        if waypoints is None:
            # Default: straight line, 8 goals spaced 5m apart along +x
            # (matches IsaacLab terrain scale: ~8-10m per terrain block, 8 goals)
            waypoints = np.array([[5.0 * (i + 1), 0.0] for i in range(8)])
        self.waypoints = np.array(waypoints, dtype=np.float64)  # (N, 2)
        self.goal_threshold = goal_threshold
        self.reach_delay = reach_delay

        # State buffers
        self.last_action = np.zeros(self.n_joints, dtype=np.float64)
        # action_delay_steps lives at student.deployment.action_delay_steps in deploy_cfg.yaml
        # (also under control.* if user supplied; check both)
        _ad = self.cfg.get("control", {}).get("action_delay_steps")
        if _ad is None:
            _ad = self.cfg.get("student", {}).get("deployment", {}).get("action_delay_steps", 0)
        self.action_delay_steps = int(_ad)
        # default OFF — empirical finding: delay hurts gap on this policy. Enable via flag.
        self.use_action_delay = False
        print(f"[init] action_delay_steps={self.action_delay_steps} use_delay={self.use_action_delay}")
        self.action_buf = np.zeros((self.action_delay_steps + 1, self.n_joints), dtype=np.float64)
        self.history = np.zeros((self.num_hist, self.num_prop), dtype=np.float64)
        self.prev_contact = np.zeros(4, dtype=np.float64)
        self.delta_yaw = 0.0
        self.delta_next_yaw = 0.0
        self.heights_cached = np.zeros(self.num_scan, dtype=np.float64)
        self.step_counter = 0
        self.ang_vel_scale = self.cfg["obs_layout"]["ang_vel_scale"]
        self.joint_vel_scale = self.cfg["obs_layout"]["joint_vel_scale"]

        # Waypoint state
        self.cur_goal_idx = 0
        self.reach_timer = 0.0

        # Command / task knobs
        self.cmd_vel_x = float(cmd_vel_x)
        self.on_parkour = bool(on_parkour)

        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = self.spawn_xyz
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for i in range(self.n_joints):
            self.data.qpos[self.mj_qpos_adr[i]] = self.default_pos_isl[i]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_action[:] = 0.0
        self.action_buf[:] = 0.0
        self.history[:] = 0.0
        self.prev_contact[:] = 0.0
        self.step_counter = 0
        self.cur_goal_idx = 0
        self.reach_timer = 0.0

    def _read_joint_state_isl(self):
        qpos = np.array([self.data.qpos[a] for a in self.mj_qpos_adr], dtype=np.float64)
        qvel = np.array([self.data.qvel[a] for a in self.mj_qvel_adr], dtype=np.float64)
        return qpos, qvel

    def _get_heightmap(self):
        base_xyz = self.data.qpos[0:3].copy()
        base_q = self.data.qpos[3:7].copy()
        _, _, yaw = euler_from_quat_wxyz(base_q)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        local_xy = self.hm_grid_local + self.hm_offset_xy[None, :]  # (N,2)
        world_xy = (R @ local_xy.T).T + base_xyz[None, :2]  # (N,2)
        origins = np.concatenate([world_xy, np.full((world_xy.shape[0], 1), base_xyz[2] + self.hm_origin_z_offset)], axis=1)
        hit_z = raycast_downward(self.model, self.data, origins)
        h = base_xyz[2] - hit_z - self.hm_body_clearance
        return np.clip(h, self.hm_clip[0], self.hm_clip[1])

    def _get_contact_fill(self):
        contact = np.zeros(4, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            for k, gid in enumerate(self.foot_geom_ids):
                if con.geom1 == gid or con.geom2 == gid:
                    contact[k] = 1.0
        # Match IsaacLab: OR current and previous frame (history_length=2)
        contact_filt = np.maximum(contact, self.prev_contact)
        self.prev_contact = contact.copy()
        return contact_filt - 0.5

    def _update_waypoints(self):
        """Switch to next waypoint when close enough, with delay (matches ParkourEvent)."""
        base_xy = self.data.qpos[0:2]
        cur_goal = self.waypoints[self.cur_goal_idx]
        dist = np.linalg.norm(cur_goal - base_xy)
        if dist < self.goal_threshold:
            self.reach_timer += self.step_dt
            if self.reach_timer >= self.reach_delay:
                self.cur_goal_idx = min(self.cur_goal_idx + 1, len(self.waypoints) - 1)
                self.reach_timer = 0.0
        else:
            self.reach_timer = 0.0

    def _build_obs(self):
        base_q = self.data.qpos[3:7].copy()
        ang_vel_w = self.data.qvel[3:6].copy()
        ang_vel_b = quat_rotate_inverse(base_q, ang_vel_w)
        roll, pitch, yaw = euler_from_quat_wxyz(base_q)
        roll, pitch = wrap_to_pi(roll), wrap_to_pi(pitch)
        if self.step_counter % self.cfg["obs_layout"]["heightmap_update_every"] == 0:
            self._update_waypoints()
            base_xy = self.data.qpos[0:2]
            cur_goal = self.waypoints[self.cur_goal_idx]
            next_idx = min(self.cur_goal_idx + 1, len(self.waypoints) - 1)
            next_goal = self.waypoints[next_idx]
            # target_yaw = atan2 of relative position (matches ParkourEvent)
            rel_cur = cur_goal - base_xy
            rel_next = next_goal - base_xy
            target_yaw_cur = np.arctan2(rel_cur[1], rel_cur[0])
            target_yaw_next = np.arctan2(rel_next[1], rel_next[0])
            self.delta_yaw = wrap_to_pi(target_yaw_cur - wrap_to_pi(yaw))
            self.delta_next_yaw = wrap_to_pi(target_yaw_next - wrap_to_pi(yaw))
            self.heights_cached = self._get_heightmap()

        qpos, qvel = self._read_joint_state_isl()
        j_pos_err = qpos - self.default_pos_isl
        j_vel_sc = qvel * self.joint_vel_scale

        env_idx = 1.0 if self.on_parkour else 0.0
        invert_env_idx = 0.0 if self.on_parkour else 1.0

        contact = self._get_contact_fill()

        obs_buf = np.concatenate([
            ang_vel_b * self.ang_vel_scale,           # 3
            np.array([roll, pitch]),                   # 2
            np.array([0.0, self.delta_yaw, self.delta_next_yaw]),  # 3
            np.array([0.0, 0.0, self.cmd_vel_x]),      # 3
            np.array([env_idx, invert_env_idx]),       # 2
            j_pos_err,                                 # 12
            j_vel_sc,                                  # 12
            self.last_action.copy(),                   # 12
            contact,                                   # 4
        ]).astype(np.float64)
        assert obs_buf.shape[0] == self.num_prop, f"proprio {obs_buf.shape[0]} != {self.num_prop}"

        # priv_explicit: overwritten by estimator inside JIT, just zeros
        priv_explicit = np.zeros(self.num_priv_explicit, dtype=np.float64)
        # priv_latent layout (see parkour_isaaclab observations._get_priv_latent):
        #   [0]      absolute base mass (kg)
        #   [1:4]    base COM in body frame (m)
        #   [4]      absolute friction coefficient
        #   [5:17]   joint_stiffness / default - 1  (training: 0, DR disabled)
        #   [17:29]  joint_damping   / default - 1  (training: 0, DR disabled)
        priv_latent = np.zeros(self.num_priv_latent, dtype=np.float64)
        priv_latent[0] = self.base_mass
        priv_latent[1:4] = self.base_com_b
        # Re-read from model each frame so --friction (mutates model.geom_friction
        # at runtime) propagates into priv_latent. Caching at __init__ defeats
        # fricsweep's purpose of testing obs alignment under varied friction.
        priv_latent[4] = float(self.model.geom_friction[self.foot_geom_ids[0], 0])

        # Assemble obs using OLD history (matches IsaacLab: history is updated AFTER obs is returned)
        full = np.concatenate([
            obs_buf,
            self.heights_cached,
            priv_explicit,
            priv_latent,
            self.history.reshape(-1),
        ]).astype(np.float32)
        assert full.shape[0] == self.obs_total

        # Now update history buffer for next step
        obs_for_history = obs_buf.copy()
        s0, s1 = self.cfg["obs_layout"]["history_zero_delta_yaw_slice"]
        obs_for_history[s0:s1] = 0.0
        # Match IsaacLab: episode_length_buf <= 1 triggers fill (t=0 AND t=1).
        # This avoids history/proprio misalignment in the first 10 steps.
        if self.step_counter <= 1:
            self.history[:] = obs_for_history[None, :]
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs_for_history

        return full

    def _apply_action(self, action):
        action = np.clip(action, self.action_clip[0], self.action_clip[1])
        # IsaacLab obs uses newest sampled action (a_t), even though applied is delayed
        self.last_action = action.copy()
        # Push new sampled action; if delay enabled, applied = oldest (a_{t-delay})
        self.action_buf = np.roll(self.action_buf, -1, axis=0)
        self.action_buf[-1] = action
        if self.use_action_delay:
            applied_action = self.action_buf[0]
        else:
            applied_action = action
        target_pos_isl = self.default_pos_isl + self.action_scale * applied_action
        for _ in range(self.decimation):
            qpos_now = np.array([self.data.qpos[a] for a in self.mj_qpos_adr])
            qvel_now = np.array([self.data.qvel[a] for a in self.mj_qvel_adr])
            tau = self.kp * (target_pos_isl - qpos_now) - self.kd * qvel_now
            # DCMotor saturation: asymmetric four-quadrant model (matches ParkourDCMotor)
            tau_upper = self.saturation_effort * (1.0 - qvel_now / self.velocity_limit)
            tau_upper = np.clip(tau_upper, 0.0, self.effort_limit)
            tau_lower = self.saturation_effort * (-1.0 - qvel_now / self.velocity_limit)
            tau_lower = np.clip(tau_lower, -self.effort_limit, 0.0)
            tau = np.clip(tau, tau_lower, tau_upper)
            for i in range(self.n_joints):
                self.data.ctrl[self.mj_act_adr[i]] = tau[i]
            mujoco.mj_step(self.model, self.data)

    def step(self, log_estimator=False):
        obs = self._build_obs()
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        est_lin_vel_b = None
        true_lin_vel_b = None
        with torch.no_grad():
            if log_estimator:
                est_priv = self.policy.estimate(obs_t)
                est_lin_vel_b = est_priv[0, :3].numpy() / 2.0
                base_q = self.data.qpos[3:7].copy()
                qvel_w = self.data.qvel[0:3].copy()
                true_lin_vel_b = quat_rotate_inverse(base_q, qvel_w)
            action = self.policy(obs_t).squeeze(0).numpy().astype(np.float64)
        self._apply_action(action)
        self.step_counter += 1
        if log_estimator:
            return action, est_lin_vel_b, true_lin_vel_b
        return action

    def run(self, viewer_on=True, duration=30.0, record_path=None,
            cam_distance=2.5, cam_elevation=-20.0, cam_azimuth=135.0):
        step_dt = self.sim_dt * self.decimation
        n_steps = int(duration / step_dt)
        if record_path:
            self._run_record(n_steps, record_path,
                             cam_distance=cam_distance,
                             cam_elevation=cam_elevation,
                             cam_azimuth=cam_azimuth)
        elif viewer_on:
            with mujoco.viewer.launch_passive(self.model, self.data) as v:
                t0 = time.time()
                for i in range(n_steps):
                    self.step()
                    v.sync()
                    sleep_t = (i + 1) * step_dt - (time.time() - t0)
                    if sleep_t > 0:
                        time.sleep(sleep_t)
                    if not v.is_running():
                        break
        else:
            vx_log = []
            est_log = []
            true_log = []
            for i in range(n_steps):
                _, est_b, true_b = self.step(log_estimator=True)
                vx_log.append(true_b[0])
                est_log.append(est_b)
                true_log.append(true_b)
            vx_arr = np.array(vx_log)
            est_arr = np.array(est_log)     # (N, 3)
            true_arr = np.array(true_log)   # (N, 3)
            warmup = int(2.0 / step_dt)
            steady_slice = slice(warmup, None) if n_steps > warmup else slice(None)
            est_steady = est_arr[steady_slice]
            true_steady = true_arr[steady_slice]
            vx_steady = vx_arr[steady_slice]
            print(f"[rollout] cmd_vel_x={self.cmd_vel_x:.3f}  "
                  f"vx_mean_steady={vx_steady.mean():+.3f}  "
                  f"vx_max={vx_arr.max():+.3f}  vx_min={vx_arr.min():+.3f}  "
                  f"n_steps={n_steps}")
            print(f"[estimator] steady-mean (body frame, m/s):")
            print(f"           est  vx={est_steady[:, 0].mean():+.3f} "
                  f"vy={est_steady[:, 1].mean():+.3f} "
                  f"vz={est_steady[:, 2].mean():+.3f}")
            print(f"           true vx={true_steady[:, 0].mean():+.3f} "
                  f"vy={true_steady[:, 1].mean():+.3f} "
                  f"vz={true_steady[:, 2].mean():+.3f}")
            err = est_steady - true_steady
            print(f"           err  vx={err[:, 0].mean():+.3f} "
                  f"vy={err[:, 1].mean():+.3f} "
                  f"vz={err[:, 2].mean():+.3f}")
            rel_err = (est_steady[:, 0].mean() - true_steady[:, 0].mean()) / (abs(true_steady[:, 0].mean()) + 1e-6) * 100
            print(f"           est_vx relative error = {rel_err:+.1f}% (negative = estimator underestimates)")

    def _run_record(self, n_steps, out_path, fps=50, width=640, height=480,
                    cam_distance=2.5, cam_elevation=-20.0, cam_azimuth=135.0,
                    fall_z_thresh=-0.15, alive_z_thresh=-0.15, fall_tilt_thresh=1.0):
        """Record video with multi-metric pass criteria. See deploy_mujoco_student.py
        _run_record docstring for metric semantics.

        fall_z_thresh -0.15 (was -0.3): standing-in-pit base_z ≈ -0.3 was at boundary.
        fall_tilt_thresh 1.0 rad (~57°): catches bridge-top rollover where z stays high.
        """
        import mediapy as media
        import math as _math
        renderer = mujoco.Renderer(self.model, width=width, height=height)
        frames = []
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        cam.distance = cam_distance
        cam.elevation = cam_elevation
        cam.azimuth = cam_azimuth
        fall_step = -1
        peak_x_alive = -1e9
        min_z = 1e9
        for i in range(n_steps):
            self.step()
            if i % 2 == 0:
                renderer.update_scene(self.data, camera=cam)
                frames.append(renderer.render())
            base_z = float(self.data.qpos[2])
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
            if base_z >= alive_z_thresh:
                peak_x_alive = max(peak_x_alive, float(self.data.qpos[0]))
            min_z = min(min_z, base_z)
        media.write_video(out_path, frames, fps=fps // 2)
        renderer.close()
        final_x = float(self.data.qpos[0])
        final_z = float(self.data.qpos[2])
        max_goal = int(self.cur_goal_idx)
        n_goals = int(len(self.waypoints))
        last_goal_x = float(self.waypoints[-1][0])
        spawn_x = float(self.spawn_xyz[0]) if hasattr(self, 'spawn_xyz') else -7.0
        denom = last_goal_x - spawn_x
        progress = (peak_x_alive - spawn_x) / denom if abs(denom) > 1e-6 else 0.0
        strict_pass = int(max_goal == n_goals - 1 and fall_step == -1)
        phys_pass = int(progress >= 0.95 and fall_step == -1)
        goal_completed = int(max_goal == n_goals - 1)
        # metric_def tag: MJ teacher uses phys=0.95 (no max_goal gate). IL eval
        # uses phys=0.90 + max_goal>=n_goals-2 gate (record_isaaclab.py). The
        # IL/MJ phys columns in the aggregated TSV are NOT directly comparable
        # — partition by metric_def before computing pass rates.
        # goal_completed: 1 if course traversed (max_goal hit final waypoint),
        # ignoring post-goal fall. Decouples "策略会做" from "全程稳" — strict
        # under-counts MJ when robot completes course then runs off last stone.
        print(f"[record] saved {len(frames)} frames to {out_path}")
        print(f"[metric] max_goal_idx={max_goal}/{n_goals - 1} "
              f"fall_step={fall_step} final_x={final_x:+.3f} final_z={final_z:+.3f} "
              f"peak_x_alive={peak_x_alive:+.3f} progress={progress:.3f} min_z={min_z:+.3f} "
              f"strict_pass={strict_pass} phys_pass={phys_pass} goal_completed={goal_completed} metric_def=mj_strict_v2_2026-05-03")


def main():
    p = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--cfg", default=os.path.join(here, "artifacts/deploy_cfg.yaml"))
    p.add_argument("--jit", default=os.path.join(here, "artifacts/teacher_deploy.pt"))
    p.add_argument("--xml", default=os.path.join(here, "assets/mujoco_menagerie/unitree_go2/scene.xml"))
    p.add_argument("--cmd_vel", type=float, default=0.5)
    p.add_argument("--parkour", action="store_true")
    p.add_argument("--waypoints", type=str, default=None,
                   help="Path to waypoints .npy file (Nx2 array), or None for straight line")
    p.add_argument("--terrain_meta", type=str, default=None,
                   help="Path to terrain_hfields/<name>_d<diff>.json. If set, "
                        "auto-overrides waypoints (from goals_xy) and spawn (from spawn_xyz).")
    p.add_argument("--no_viewer", action="store_true")
    p.add_argument("--record", type=str, default=None, help="Path to save mp4 video")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--use_action_delay", action="store_true",
                   help="Apply action_delay_steps from cfg (default OFF; empirical: hurts gap)")
    p.add_argument("--cam_distance", type=float, default=2.5)
    p.add_argument("--cam_elevation", type=float, default=-20.0,
                   help="More negative = more top-down. -60 ≈ 60deg above horizon.")
    p.add_argument("--cam_azimuth", type=float, default=135.0)
    p.add_argument("--friction", type=float, default=None,
                   help="Override sliding friction coefficient on all geoms.")
    p.add_argument("--jreset_noisy", action="store_true",
                   help="Apply ±5% uniform noise to default joint positions on reset.")
    args = p.parse_args()

    waypoints = None
    spawn_xyz = None
    if args.terrain_meta:
        import json as _json
        with open(args.terrain_meta) as f:
            _meta = _json.load(f)
        waypoints = np.array(_meta["goals_xy"], dtype=np.float64)
        spawn_xyz = _meta["spawn_xyz"]
    if args.waypoints:  # explicit --waypoints overrides terrain_meta goals
        waypoints = np.load(args.waypoints)

    d = Sim2SimDeployer(args.cfg, args.jit, args.xml, args.cmd_vel, args.parkour,
                        waypoints=waypoints, spawn_xyz=spawn_xyz)
    d.use_action_delay = bool(args.use_action_delay)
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
    d.run(viewer_on=not args.no_viewer, duration=args.duration, record_path=args.record,
          cam_distance=args.cam_distance, cam_elevation=args.cam_elevation,
          cam_azimuth=args.cam_azimuth)


if __name__ == "__main__":
    main()
