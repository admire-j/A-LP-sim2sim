"""Export a student policy bundle for MuJoCo sim2sim deployment.

Run in env_alp. Produces:
  sim2sim/artifacts/student_deploy.pt   — JIT(normalizer + estimator + depth_actor + depth_encoder)
  sim2sim/artifacts/deploy_cfg.yaml     — appended depth + student-specific fields if not already present

Bundle exposes (pure_encoder mode, no GT waypoint fallback):
  encode(depth_image, obs)            -> (depth_latent[32], yaw[2])    call every 5 control steps
  forward(obs, depth_latent, yaw)     -> action                         call every control step
  estimate(obs)                        -> priv_explicit                  debug
  reset_encoder_state()                -> None                           on episode reset
"""

import argparse
from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Export student policy for sim2sim.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--out_dir", type=str, default="sim2sim/artifacts")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import copy
import os
import gymnasium as gym
import torch
import torch.nn as nn
import yaml

from scripts.rsl_rl.modules.on_policy_runner_with_extractor import OnPolicyRunnerWithExtractor
from scripts.rsl_rl.vecenv_wrapper import ParkourRslRlVecEnvWrapper
from parkour_tasks.extreme_parkour_task.config.go2.agents.parkour_rl_cfg import ParkourRslRlOnPolicyRunnerCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg


class StudentSim2SimBundle(nn.Module):
    """Bundles normalizer + estimator + depth_encoder + depth_actor for pure_encoder deployment.

    Two-call protocol mirrors training:
      every 5 control steps: encode(depth, obs) -> (depth_latent, yaw)
      every control step:    forward(obs, depth_latent, yaw) -> action

    forward() runs the full pipeline:
      normalize -> estimate priv_explicit -> overwrite obs[6:8]=yaw -> depth_actor(scandots_latent=depth_latent)
    """

    def __init__(self, depth_actor, depth_encoder, estimator, normalizer,
                 num_prop, num_scan, num_priv_explicit):
        super().__init__()
        self.depth_actor = copy.deepcopy(depth_actor)
        self.depth_encoder = copy.deepcopy(depth_encoder)
        self.estimator = copy.deepcopy(estimator)
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self._num_prop = num_prop
        self._start = num_prop + num_scan
        self._end = self._start + num_priv_explicit

    @torch.jit.export
    def encode(self, depth_image: torch.Tensor, obs: torch.Tensor):
        """Run depth encoder. depth_image: (B, H, W). obs: (B, total_obs).
        Returns (depth_latent[B, 32], yaw[B, 2])."""
        x = self.normalizer(obs)
        obs_prop = x[:, :self._num_prop].clone()
        # Mirror training: zero out delta_yaw / delta_next_yaw before encoding
        # (encoder shouldn't see its own previous prediction as input).
        obs_prop[:, 6:8] = 0.0
        latent_yaw = self.depth_encoder(depth_image, obs_prop)
        depth_latent = latent_yaw[:, :-2]
        yaw = 1.5 * latent_yaw[:, -2:]
        return depth_latent, yaw

    def forward(self, obs: torch.Tensor, depth_latent: torch.Tensor, yaw: torch.Tensor):
        """Run actor. obs: (B, total_obs). depth_latent: (B, 32). yaw: (B, 2)."""
        x = self.normalizer(obs)
        x = x.clone()
        # Estimator overwrites priv_explicit slot (mirror teacher path)
        x[:, self._start:self._end] = self.estimator(x[:, :self._num_prop])
        # Pure encoder mode: always use NN-predicted yaw, no GT fallback
        x[:, 6:8] = yaw
        return self.depth_actor(x, hist_encoding=True, scandots_latent=depth_latent)

    @torch.jit.export
    def estimate(self, obs: torch.Tensor):
        """Debug: return raw estimator output (normalized priv_explicit space)."""
        x = self.normalizer(obs)
        return self.estimator(x[:, :self._num_prop])

    @torch.jit.export
    def reset_encoder_state(self) -> None:
        """Reset GRU hidden state on episode boundary.
        Sets shape (1, 0, hidden_size) so encoder.forward re-inits on next call."""
        self.depth_encoder.hidden_states = torch.zeros(
            1, 0, self.depth_encoder.recurrent_size,
            device=self.depth_encoder.hidden_states.device,
        )


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg: ParkourRslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint and os.path.isfile(args_cli.checkpoint):
        resume_path = args_cli.checkpoint
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[export-student] checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = ParkourRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunnerWithExtractor(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    estimator_paras = agent_cfg.to_dict()["estimator"]
    num_prop = estimator_paras["num_prop"]
    num_scan = estimator_paras["num_scan"]
    num_priv_explicit = estimator_paras["num_priv_explicit"]
    num_priv_latent = estimator_paras.get("num_priv_latent", 29)
    num_hist = estimator_paras.get("num_hist", 10)

    # Verify required student components exist
    assert hasattr(runner.alg, "depth_actor"), "Runner missing depth_actor — was this a student checkpoint?"
    assert hasattr(runner.alg, "depth_encoder"), "Runner missing depth_encoder — was this a student checkpoint?"
    assert hasattr(runner.alg, "estimator"), "Runner missing estimator"

    bundle = StudentSim2SimBundle(
        depth_actor=runner.alg.depth_actor,
        depth_encoder=runner.alg.depth_encoder,
        estimator=runner.alg.estimator,
        normalizer=runner.obs_normalizer,
        num_prop=num_prop,
        num_scan=num_scan,
        num_priv_explicit=num_priv_explicit,
    ).to("cpu").eval()

    # Initialize encoder hidden state to non-empty so JIT trace doesn't get confused later.
    # Run one forward to trigger lazy init.
    total_obs = num_prop + num_scan + num_priv_explicit + num_priv_latent + num_hist * num_prop
    dummy_obs = torch.zeros(1, total_obs)
    # depth_image shape: 60×106 raw → cropped to 58×98 → resized to 58×87.
    # Bundle expects post-processed shape (58, 87); IsaacLab's obs.depth_camera passes that.
    dummy_depth = torch.zeros(1, 58, 87)

    with torch.no_grad():
        latent, yaw = bundle.encode(dummy_depth, dummy_obs)
        action = bundle(dummy_obs, latent, yaw)
    print(f"[export-student] obs_dim={total_obs}  latent={latent.shape}  yaw={yaw.shape}  action={action.shape}")

    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jit_path = os.path.join(out_dir, "student_deploy.pt")

    try:
        scripted = torch.jit.script(bundle)
    except Exception as e:
        print(f"[export-student] torch.jit.script failed: {e}")
        print("[export-student] falling back to torch.jit.trace (encoder reset / dynamic shape may be limited)")
        # Trace requires example inputs for forward only; encode/estimate exposed as @torch.jit.export
        # are typically not preserved by trace. So we explicitly script the encoder + actor separately.
        raise

    scripted.save(jit_path)
    print(f"[export-student] saved bundle: {jit_path}")

    # Update deploy_cfg.yaml — append student-specific fields if not already there.
    cfg_path = os.path.join(out_dir, "deploy_cfg.yaml")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            deploy_cfg = yaml.safe_load(f)
    else:
        # Bootstrap from teacher exporter's structure if cfg doesn't exist yet
        robot = env.unwrapped.scene["robot"]
        joint_names = list(robot.data.joint_names)
        deploy_cfg = {
            "obs": {
                "num_prop": num_prop, "num_scan": num_scan,
                "num_priv_explicit": num_priv_explicit, "num_priv_latent": num_priv_latent,
                "num_hist": num_hist, "total": total_obs,
            },
            "robot": {
                "joint_names": joint_names,
                "default_joint_pos": robot.data.default_joint_pos[0].cpu().numpy().tolist(),
            },
        }

    # Student-specific additions
    deploy_cfg.setdefault("student", {})
    deploy_cfg["student"].update({
        "depth_camera": {
            # Camera external (matches parkour_tasks/default_cfg.py CAMERA_CFG)
            "pos_in_base": [0.33, 0.0, 0.08],          # offset from robot base (m)
            "euler_deg_xyz": [180.0, 70.0, -90.0],     # ROS convention
            "convention": "ros",
            # Camera intrinsics (matches PinholeCameraPatternCfg)
            "raw_width": 106,
            "raw_height": 60,
            "focal_length_mm": 11.041,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 12.240,
            "max_distance_m": 2.0,
        },
        "depth_processing": {
            # Mirror parkour_isaaclab.envs.mdp.observations._process_depth_image
            "crop_slice": {"row_start": 0, "row_end": -2, "col_start": 4, "col_end": -4},
            "resize_hw": [58, 87],
            "normalize": "depth / max_distance - 0.5",
        },
        "deployment": {
            "mode": "pure_encoder",                     # always use encoder yaw, no GT fallback
            "encoder_update_every": 5,                  # control steps per encoder forward
            "yaw_scale": 1.5,                           # 1.5 * encoder yaw -> obs[6:8]
            "action_delay_steps": 1,                    # student trained with use_delay=True, [1, 1]
        },
    })

    with open(cfg_path, "w") as f:
        yaml.safe_dump(deploy_cfg, f, sort_keys=False)
    print(f"[export-student] saved cfg: {cfg_path}")
    print(f"[export-student] joint order: {deploy_cfg.get('robot', {}).get('joint_names', [])}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
