"""Record IsaacLab teacher/student videos with fixed command velocity.

Usage (in env_alp):
    # Teacher, cmd=0.5
    python scripts/rsl_rl/record_isaaclab.py \
        --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0 \
        --checkpoint .../model_49999.pt \
        --cmd_vel 0.5 --headless

    # Student
    python scripts/rsl_rl/record_isaaclab.py \
        --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0 \
        --checkpoint .../model_99998.pt \
        --cmd_vel 0.5 --headless
"""
import argparse
from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--cmd_vel", type=float, required=True)
parser.add_argument("--n_steps", type=int, default=500)
parser.add_argument("--out_dir", type=str, default="sim2sim/viz/videos")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--flat", action="store_true", help="Shortcut for --terrain parkour_flat")
parser.add_argument("--terrain", type=str, default=None,
                    choices=["parkour_flat", "parkour_gap", "parkour_hurdle", "parkour_step", "parkour"],
                    help="Isolate one sub-terrain (zero all other proportions). If unset and --flat unset: use cfg default mix.")
parser.add_argument("--difficulty", type=float, default=None,
                    help="Fix terrain difficulty in [0, 1]. If unset: use cfg default difficulty_range.")
parser.add_argument("--no_noise", action="store_true", help="Disable terrain roughness (sets noise_range=0 + apply_roughness=False)")
parser.add_argument("--push", action="store_true", help="Keep push_by_setting_velocity (default: disabled)")
parser.add_argument("--straight", action="store_true", help="Waypoints along centerline with wide spacing (only valid with parkour_flat)")
parser.add_argument("--pure_encoder", action="store_true", help="Student pure-deployment: always use depth encoder yaw, skip delta_yaw_ok gating")
parser.add_argument("--terrain_seed", type=int, default=42,
                    help="Seed for terrain generation (legacy np.random global). Default 42 matches MJ export_terrain_hfield SEED.")
parser.add_argument("--friction", type=float, default=None,
                    help="Override sliding friction (sets friction_range to (X, X)).")
parser.add_argument("--jreset_noisy", action="store_true",
                    help="Enable joint reset position noise: position_range=(0.95, 1.05). Default off (1.0, 1.0).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import torch

from scripts.rsl_rl.modules.on_policy_runner_with_extractor import OnPolicyRunnerWithExtractor
from scripts.rsl_rl.vecenv_wrapper import ParkourRslRlVecEnvWrapper
from parkour_tasks.extreme_parkour_task.config.go2.agents.parkour_rl_cfg import ParkourRslRlOnPolicyRunnerCfg

import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg: ParkourRslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    resume_path = args_cli.checkpoint

    # Resolve terrain target: --flat is shorthand for --terrain parkour_flat
    target_terrain = args_cli.terrain or ("parkour_flat" if args_cli.flat else None)

    if target_terrain is not None and env_cfg.scene.terrain.terrain_generator is not None:
        tg = env_cfg.scene.terrain.terrain_generator
        for key in tg.sub_terrains:
            tg.sub_terrains[key].proportion = 0.0
        tg.sub_terrains[target_terrain].proportion = 1.0
        tg.num_rows = 1
        tg.num_cols = 1
        if args_cli.no_noise:
            # Keep random_difficulty=True to avoid ZeroDivisionError with num_rows=1.
            # noise_range=(0,0) and apply_roughness=False are what actually kill noise.
            for key, st in tg.sub_terrains.items():
                st.noise_range = (0.0, 0.0)
                st.apply_roughness = False
        if args_cli.difficulty is not None:
            d = float(args_cli.difficulty)
            assert 0.0 <= d <= 1.0, f"--difficulty must be in [0,1], got {d}"
            # Set range to a constant; keep random_difficulty=True (with num_rows=1
            # the curriculum-mode formula `row/(num_rows-1)` divides by zero).
            tg.difficulty_range = (d, d)
        if args_cli.straight:
            assert target_terrain == "parkour_flat", "--straight only valid with parkour_flat"
            # Only reduce num_goals here; actual positions are force-overwritten
            # after env creation below (see "straight waypoint override").
            tg.num_goals = 4

    if hasattr(env_cfg, "parkours") and hasattr(env_cfg.parkours, "base_parkour"):
        # Pure deployment mode mirrors a real robot: no waypoint markers in view.
        env_cfg.parkours.base_parkour.debug_vis = not args_cli.pure_encoder

    if not args_cli.push and hasattr(env_cfg.events, "push_by_setting_velocity"):
        env_cfg.events.push_by_setting_velocity = None

    # Recording-specific determinism: disable per-run randomization that breaks
    # IsaacLab↔MuJoCo alignment and inflates run-to-run variance.
    #   1) friction range (0.6, 2.0) → fixed (1.0, 1.0); matches MuJoCo's ~1.0
    #   2) camera pitch noise (0, 1)° on top of 70° → fixed 70°; matches MuJoCo
    #   3) joint reset position_range (0.95, 1.05) → fixed (1.0, 1.0); matches MuJoCo --seed=None
    if hasattr(env_cfg.events, "physics_material") and env_cfg.events.physics_material is not None:
        f_val = args_cli.friction if args_cli.friction is not None else 1.0
        env_cfg.events.physics_material.params["friction_range"] = (f_val, f_val)
    if hasattr(env_cfg.events, "random_camera_position"):
        env_cfg.events.random_camera_position = None
    if hasattr(env_cfg.events, "reset_robot_joints") and env_cfg.events.reset_robot_joints is not None:
        jr = (0.95, 1.05) if args_cli.jreset_noisy else (1.0, 1.0)
        env_cfg.events.reset_robot_joints.params["position_range"] = jr

    # Lock IL parkour terrain RNG: extreme_parkour_terrians.py uses global np.random.*
    # rather than the cfg.np_rng path, so cfg.seed is ineffective alone. Seed all relevant
    # RNG sources so 5-round recordings reproduce the same terrain layout each run.
    import numpy as _np, random as _rd
    _np.random.seed(args_cli.terrain_seed)
    _rd.seed(args_cli.terrain_seed)
    torch.manual_seed(args_cli.terrain_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.terrain_seed)
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.seed = args_cli.terrain_seed

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")

    # Determine output filename
    is_student = agent_cfg.algorithm.class_name == "DistillationWithExtractor"
    mode = "student" if is_student else "teacher"
    if target_terrain == "parkour_flat":
        terrain = "_flat"
    elif target_terrain is not None:
        terrain = f"_{target_terrain}"
    else:
        terrain = "_parkour"
    tag = f"_{args_cli.tag}" if args_cli.tag else ""
    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    video_kwargs = {
        "video_folder": out_dir,
        "step_trigger": lambda step: step == 0,
        "video_length": args_cli.n_steps,
        "disable_logger": True,
        "name_prefix": f"isaaclab_{mode}{terrain}_cmd{args_cli.cmd_vel:.1f}{tag}",
    }
    env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = ParkourRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunnerWithExtractor(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    estimator_paras = agent_cfg.to_dict()["estimator"]
    num_prop = estimator_paras["num_prop"]
    num_scan = estimator_paras["num_scan"]
    num_priv_explicit = estimator_paras["num_priv_explicit"]

    if is_student:
        policy = runner.get_inference_depth_policy(device=env.unwrapped.device)
        depth_encoder = runner.get_depth_encoder_inference_policy(device=env.device)
        estimator = runner.get_estimator_inference_policy(device=env.device)
    else:
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        estimator = runner.get_estimator_inference_policy(device=env.device)

    obs, extras = env.get_observations()

    import numpy as np
    import sys

    # Straight waypoint override: force 4 goals at uniform 3m spacing along the
    # tile centerline, bypassing the terrain generator's midpoint/endpoint quirk.
    # Writes to pe.terrain_goals, pe.env_goals, and tg.goals (for debug_vis).
    if args_cli.straight:
        pe = env.unwrapped.parkour_manager.get_term('base_parkour')
        tg_cls = env.unwrapped.scene.terrain.terrain_generator_class
        num_g = tg_cls.goals.shape[2]
        g0_x = float(pe.terrain_goals[0, 0, 0, 0].item())
        g0_y = float(pe.terrain_goals[0, 0, 0, 1].item())
        new_goals = torch.zeros_like(pe.terrain_goals[0, 0])
        for gi in range(num_g):
            new_goals[gi, 0] = g0_x + gi * 3.0
            new_goals[gi, 1] = g0_y
            new_goals[gi, 2] = 0.0
        pe.terrain_goals[:] = new_goals
        tg_cls.goals[:] = new_goals.cpu().numpy()[None, None, :, :]

        temp = pe.terrain_goals[pe.terrain.terrain_levels, pe.terrain.terrain_types]
        last_col = temp[:, -1].unsqueeze(1)
        pe.env_goals[:] = torch.cat(
            (temp, last_col.repeat(1, pe.cfg.num_future_goal_obs, 1)), dim=1
        )
        pe.cur_goal_idx.zero_()
        pe.cur_goals = pe._gather_cur_goals()
        pe.next_goals = pe._gather_cur_goals(future=1)
        if pe.debug_vis:
            pe.future_goal_idx.fill_(True)
            pe.future_goal_idx[:, 0] = False

        print(f"[record] straight waypoints (tile-center frame):", file=sys.stderr)
        for gi in range(num_g):
            print(
                f"[record]   goal[{gi}] x={new_goals[gi,0]:+.3f}  y={new_goals[gi,1]:+.3f}",
                file=sys.stderr,
            )

    vel_x_log = np.zeros(args_cli.n_steps, dtype=np.float64)
    # Per-episode tracking: env auto-resets on full traverse / fall / timeout,
    # dropping cur_goal_idx back to 0. Old code had peak_x_alive, fall_step,
    # running_max_goal accumulating ACROSS resets, polluting metrics:
    #   - fall in episode 1 sets fall_step_log even if episode 2 succeeds
    #   - peak_x_alive carries forward, hiding poor progress in later episodes
    #   - running_max_goal only goes up, so any single transient hit at goal=7
    #     marks the run as strict_pass even if robot was teleported there
    # Fix: track per-episode dicts; pick best-episode for pass criteria.
    pe_track = None
    try:
        pe_track = env.unwrapped.parkour_manager.get_term('base_parkour')
    except Exception:
        pe_track = None
    try:
        _n_goals_for_count = int(pe_track.num_goals) if pe_track is not None else 8
    except Exception:
        _n_goals_for_count = 8
    completions = 0
    # Initialize prev_goal_idx from actual cur_goal_idx — guards against
    # phantom episode-0 boundary if env state carries a non-zero cur_goal_idx
    # at start (e.g. stale from prior play session, replay buffer leak).
    try:
        prev_goal_idx = int(pe_track.cur_goal_idx[0].item()) if pe_track is not None else 0
    except Exception:
        prev_goal_idx = 0
    ALIVE_Z_THRESH = -0.15
    # FALL_Z_THRESH lowered from -0.3 to -0.15: with d=0.6 (gap_depth=0.6),
    # robot standing on pit floor has base_z ≈ -0.6+0.3 = -0.3, exactly at the
    # old threshold. -0.15 catches the standing-in-pit case reliably.
    FALL_Z_THRESH = -0.15
    # Posture-based fall detection: catches桥上侧翻/前后翻 cases where z stays
    # above pit floor but body orientation is collapsed. IL terminations use 1.5 rad
    # so we use 1.0 rad (~57°) here for earlier detection at metric layer.
    FALL_TILT_THRESH = 1.0
    episodes = []  # list of {'max_goal', 'peak_x', 'fall', 'min_z', 'last_x'}
    ep_max_goal = prev_goal_idx
    ep_peak_x = -1e9
    ep_fall = -1
    ep_min_z = 1e9
    ep_last_x = -1e9

    for i in range(args_cli.n_steps):
        # Override command velocity to fixed value
        cmd = env.unwrapped.command_manager.get_command('base_velocity')
        cmd[:, 0] = args_cli.cmd_vel
        cmd[:, 1] = 0.0
        cmd[:, 2] = 0.0

        with torch.inference_mode():
            if is_student:
                depth_camera = extras["observations"]['depth_camera'].to(env.device)
                if env.unwrapped.common_step_counter % 5 == 0:
                    obs_student = obs[:, :num_prop].clone()
                    obs_student[:, 6:8] = 0
                    depth_latent_and_yaw = depth_encoder(depth_camera, obs_student)
                    depth_latent = depth_latent_and_yaw[:, :-2]
                    yaw = depth_latent_and_yaw[:, -2:]
                if args_cli.pure_encoder:
                    # True deployment mode: always use encoder yaw, no GT fallback.
                    obs[:, 6:8] = 1.5 * yaw
                else:
                    # Training-mirror eval: gate by env's GT-derived delta_yaw_ok.
                    delta_yaw_ok = extras["observations"]["delta_yaw_ok"].squeeze(-1).bool().to(env.device)
                    obs[delta_yaw_ok, 6:8] = 1.5 * yaw[delta_yaw_ok]
                actions = policy(obs, hist_encoding=True, scandots_latent=depth_latent)
            else:
                obs[:, num_prop+num_scan:num_prop+num_scan+num_priv_explicit] = estimator.inference(obs[:, :num_prop])
                actions = policy(obs, hist_encoding=True)

        obs, _, _, extras = env.step(actions)

        robot = env.unwrapped.scene["robot"]
        vel_x_log[i] = robot.data.root_lin_vel_b[0, 0].item()

        cur_z = float(robot.data.root_pos_w[0, 2].item())
        cur_x = float(robot.data.root_pos_w[0, 0].item())

        # Episode boundary detection: cur_goal_idx drop OR x teleport-back to spawn.
        cur_idx = 0
        if pe_track is not None:
            cur_idx = int(pe_track.cur_goal_idx[0].item())
            if cur_idx < prev_goal_idx and prev_goal_idx >= _n_goals_for_count - 1:
                completions += 1
        # Detect reset: (a) goal_idx dropped from non-zero, (b) goal_idx 0 while
        # ep_max_goal > 0 (back-to-back resets where prev was already 0), or
        # (c) x snapped back near spawn while ep_peak_x was high.
        spawn_x = -7.0
        is_reset = (
            i > 0
            and (
                (pe_track is not None and cur_idx < prev_goal_idx and prev_goal_idx > 0)
                or (pe_track is not None and cur_idx == 0 and ep_max_goal > 0 and prev_goal_idx == 0)
                or (ep_peak_x > spawn_x + 1.0 and abs(cur_x - spawn_x) < 0.5)
            )
        )
        if is_reset:
            episodes.append({
                'max_goal': ep_max_goal, 'peak_x': ep_peak_x, 'fall': ep_fall,
                'min_z': ep_min_z, 'last_x': ep_last_x,
            })
            ep_max_goal = cur_idx
            ep_peak_x = -1e9
            ep_fall = -1
            ep_min_z = 1e9
            ep_last_x = -1e9
        prev_goal_idx = cur_idx

        # Per-episode trackers
        if cur_idx > ep_max_goal:
            ep_max_goal = cur_idx
        if cur_z >= ALIVE_Z_THRESH:
            ep_peak_x = max(ep_peak_x, cur_x)
        if cur_z < ep_min_z:
            ep_min_z = cur_z
        ep_last_x = cur_x
        if ep_fall < 0:
            # Fall = z below pit floor OR body tilted past FALL_TILT_THRESH.
            if cur_z < FALL_Z_THRESH:
                ep_fall = i
            else:
                import math as _math
                _q = robot.data.root_quat_w[0]
                _qw, _qx, _qy, _qz = _q[0].item(), _q[1].item(), _q[2].item(), _q[3].item()
                _roll = _math.atan2(2*(_qw*_qx + _qy*_qz), 1 - 2*(_qx*_qx + _qy*_qy))
                _pitch = _math.asin(max(-1.0, min(1.0, 2*(_qw*_qy - _qz*_qx))))
                if abs(_roll) > FALL_TILT_THRESH or abs(_pitch) > FALL_TILT_THRESH:
                    ep_fall = i

        if i % 25 == 0:
            z = robot.data.root_pos_w[0, 2].item()
            rx = robot.data.root_pos_w[0, 0].item()
            ry = robot.data.root_pos_w[0, 1].item()
            q = robot.data.root_quat_w[0]  # (w, x, y, z)
            qw, qx, qy, qz = q[0].item(), q[1].item(), q[2].item(), q[3].item()
            import math
            roll = math.atan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
            pitch_arg = max(-1.0, min(1.0, 2*(qw*qy - qz*qx)))
            pitch = math.asin(pitch_arg)
            yaw_e = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
            yaw_str = ""
            if is_student:
                yaw_str = f" enc_yaw=({yaw[0,0].item():+.3f},{yaw[0,1].item():+.3f})"
            print(
                f"  step {i}: pos=({rx:+.2f},{ry:+.2f}) vx={vel_x_log[i]:+.2f} z={z:.2f} "
                f"roll={math.degrees(roll):+.1f} pitch={math.degrees(pitch):+.1f} yaw={math.degrees(yaw_e):+.1f}"
                f"{yaw_str}",
                file=sys.stderr,
            )

    # Method 2: mean body-frame forward velocity over steady-state window (after warmup)
    WARMUP = 100
    steady = vel_x_log[WARMUP:]
    mean_vx = float(steady.mean())
    std_vx = float(steady.std())
    final_z = env.unwrapped.scene["robot"].data.root_pos_w[0, 2].item()
    # Close trailing episode
    episodes.append({
        'max_goal': ep_max_goal, 'peak_x': ep_peak_x, 'fall': ep_fall,
        'min_z': ep_min_z, 'last_x': ep_last_x,
    })
    n_episodes = len(episodes)
    try:
        pe = env.unwrapped.parkour_manager.get_term('base_parkour')
        n_goals = int(pe.num_goals) if hasattr(pe, "num_goals") else 8
    except Exception:
        n_goals = 8
    # Best episode = highest max_goal; tie-break by peak_x.
    best = max(episodes, key=lambda e: (e['max_goal'], e['peak_x']))
    max_goal = best['max_goal']
    peak_x_alive = best['peak_x'] if best['peak_x'] > -1e8 else -7.0
    fall_step_log = best['fall']
    min_z_seen = min(e['min_z'] for e in episodes if e['min_z'] < 1e8)
    final_x = best['last_x'] if best['last_x'] > -1e8 else -7.0
    import sys
    print(
        f"\n[record] {mode} cmd={args_cli.cmd_vel:.1f}: "
        f"body_vel_x mean={mean_vx:+.3f} ± {std_vx:.3f} "
        f"(steps {WARMUP}-{args_cli.n_steps}), final_z={final_z:.3f}, "
        f"n_episodes={n_episodes}",
        file=sys.stderr,
    )
    # Compute progress vs terrain endpoint. Read last_goal_x from the terrain
    # dump JSON at sim2sim/artifacts/terrain_dumps/{terrain}_d{D}_seed{S}_h{H}.json
    # (single source of truth shared with MJ build pipeline). Falls back to a
    # hardcoded table only if dump missing — covers legacy d=0.6/seed=42/h∈{0.08,0.10}.
    spawn_world_x = -7.0
    last_goal_world_x = -1.0
    try:
        hscale = float(env.unwrapped.scene.terrain.cfg.terrain_generator.horizontal_scale)
    except Exception:
        hscale = -1.0
    if target_terrain is not None and target_terrain != "parkour_flat" and hscale > 0:
        h_tag = f"h{hscale:.2f}"  # e.g. "h0.08"
        diff_tag = f"d{args_cli.difficulty:.1f}" if args_cli.difficulty is not None else "d0.6"
        dump_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..",
            "sim2sim", "artifacts", "terrain_dumps",
            f"{target_terrain}_{diff_tag}_seed{args_cli.terrain_seed}_{h_tag}.json",
        )
        try:
            import json
            with open(dump_path) as _fp:
                _d = json.load(_fp)
            _gx = _d.get("goals_xy", [])
            if _gx:
                last_goal_world_x = float(_gx[-1][0])
        except Exception:
            last_goal_world_x = -1.0
    if last_goal_world_x <= 0:
        # Fallback table for legacy configs (d=0.6, seed=42, h∈{0.08,0.10}).
        FALLBACK_TABLE = {
            ('parkour', 0.08): 2.00, ('parkour', 0.10): 1.80,
            ('parkour_hurdle', 0.08): 5.68, ('parkour_hurdle', 0.10): 7.40,
            ('parkour_step', 0.08): 0.96, ('parkour_step', 0.10): 1.60,
            ('parkour_gap', 0.08): 6.40, ('parkour_gap', 0.10): 5.80,
        }
        try:
            h_key = 0.08 if abs(hscale - 0.08) < abs(hscale - 0.10) else 0.10
            last_goal_world_x = FALLBACK_TABLE.get((target_terrain, h_key), -1.0)
        except Exception:
            last_goal_world_x = -1.0
    if last_goal_world_x > 0:
        denom = last_goal_world_x - spawn_world_x
        progress = (peak_x_alive - spawn_world_x) / denom if abs(denom) > 1e-6 else 0.0
    else:
        progress = -1.0
    # Pass criteria (IL convention).
    #   strict_pass: max_goal hit n_goals-1 AND no fall — same direction as
    #     training reward, alignment-locked. THIS IS THE PRIMARY METRIC for
    #     IL eval per project convention. phys_pass below is informational.
    #   phys_pass: progress >= 0.90 AND no fall AND max_goal >= n_goals-2.
    #     Threshold 0.90 (not 0.95): goals fire on 2D radius proximity, so
    #     peak_x_alive can plateau ~0.5–1.0m before last_goal_world_x even on
    #     a clean run. The max_goal gate prevents "teleport progress without
    #     traversal" false positives. NOTE: MJ uses phys=0.95 (no gate) per
    #     deploy_mujoco.py:483; the IL/MJ phys columns are NOT directly
    #     comparable in the aggregated TSV — `metric_def` field below tags
    #     the source so downstream readers can partition.
    # Multi-episode caveat: if env auto-resets mid-run (timeout/fall/goal),
    # episodes list >1 entry, best-episode is selected. strict_pass=1 thus
    # means "any episode within the rollout traversed", not single-shot.
    # MJ has no auto-reset (deploy_mujoco runs fixed-duration single-shot).
    # peak_x discontinuity caveat: peak_x_alive only updates when z>=-0.1m,
    # so dipping into a pit then climbing out can let peak resume from a
    # different x. Not currently bit by observed terrains; flagged for
    # future debug.
    strict_pass = int(max_goal == n_goals - 1 and fall_step_log == -1)
    phys_pass = int(progress >= 0.90 and fall_step_log == -1 and max_goal >= n_goals - 2)
    goal_completed = int(max_goal == n_goals - 1)
    print(f"[metric] max_goal_idx={max_goal} completions={completions} final_x={final_x:+.3f} final_z={final_z:.3f} "
          f"peak_x_alive={peak_x_alive:+.3f} progress={progress:.3f} min_z={min_z_seen:+.3f} fall_step={fall_step_log} "
          f"n_episodes={n_episodes} strict_pass={strict_pass} phys_pass={phys_pass} goal_completed={goal_completed} metric_def=il_loose_v2_2026-05-03",
          file=sys.stderr)
    print(f"[record] video saved to {out_dir}/", file=sys.stderr)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
