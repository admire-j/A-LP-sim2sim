"""Export a teacher policy bundle for MuJoCo sim2sim deployment.

Run in env_alp. Produces:
  sim2sim/artifacts/teacher_deploy.pt   — JIT(normalizer + estimator + actor)
  sim2sim/artifacts/deploy_cfg.yaml     — joint names, default pose, limits, control params
"""

import argparse
from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Export teacher policy for sim2sim.")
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


class TeacherSim2SimBundle(nn.Module):
    """Bundles normalizer + priv_explicit estimator + actor into one module."""

    def __init__(self, actor, estimator, normalizer, num_prop, num_scan, num_priv_explicit):
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.estimator = copy.deepcopy(estimator)
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self._num_prop = num_prop
        self._start = num_prop + num_scan
        self._end = self._start + num_priv_explicit

    def forward(self, x):
        # Mirror training: estimator is trained on NORMALIZED proprio
        # (ppo_with_extractor.py: obs is already normalized by the time alg.act
        # calls estimator(obs[:, :num_prop])). Normalize first, then estimate,
        # then overwrite the priv_explicit slot with the estimator output (which
        # during training was regressed against the normalized true priv_explicit).
        x = self.normalizer(x)
        x = x.clone()
        x[:, self._start:self._end] = self.estimator(x[:, :self._num_prop])
        return self.actor(x, hist_encoding=True)

    @torch.jit.export
    def estimate(self, x):
        """Debug: return raw estimator output (normalized priv_explicit space).
        Caller recovers true lin_vel by dividing first 3 dims by 2.0
        (see observations.py _get_priv_explicit: base_lin_vel * 2.0).
        """
        x = self.normalizer(x)
        return self.estimator(x[:, :self._num_prop])


def _resolve_per_joint(joint_names, suffix_to_value):
    """Map joint suffix (e.g. 'hip_joint') to per-joint list in joint_names order."""
    result = []
    for jn in joint_names:
        for suffix, val in suffix_to_value.items():
            if jn.endswith(suffix):
                result.append(val)
                break
        else:
            raise ValueError(f"No match for joint {jn}")
    return result


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg: ParkourRslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    # Support direct absolute path via --checkpoint
    if args_cli.checkpoint and os.path.isfile(args_cli.checkpoint):
        resume_path = args_cli.checkpoint
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[export] checkpoint: {resume_path}")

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

    bundle = TeacherSim2SimBundle(
        actor=runner.alg.policy.actor,
        estimator=runner.alg.estimator,
        normalizer=runner.obs_normalizer,
        num_prop=num_prop,
        num_scan=num_scan,
        num_priv_explicit=num_priv_explicit,
    ).to("cpu").eval()

    total_obs = num_prop + num_scan + num_priv_explicit + num_priv_latent + num_hist * num_prop
    dummy = torch.zeros(1, total_obs)
    with torch.no_grad():
        out = bundle(dummy)
    print(f"[export] obs_dim={total_obs} action_dim={out.shape[-1]}")

    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jit_path = os.path.join(out_dir, "teacher_deploy.pt")
    scripted = torch.jit.script(bundle)
    scripted.save(jit_path)
    print(f"[export] saved bundle: {jit_path}")

    # Pull robot data
    robot = env.unwrapped.scene["robot"]
    joint_names = list(robot.data.joint_names)
    default_joint_pos = robot.data.default_joint_pos[0].cpu().numpy().tolist()
    joint_pos_lim = robot.data.joint_pos_limits[0].cpu().numpy().tolist()
    joint_stiffness = robot.data.default_joint_stiffness[0].cpu().numpy().tolist()
    joint_damping = robot.data.default_joint_damping[0].cpu().numpy().tolist()

    sim_cfg = env.unwrapped.cfg
    deploy_cfg = {
        "obs": {
            "num_prop": num_prop,
            "num_scan": num_scan,
            "num_priv_explicit": num_priv_explicit,
            "num_priv_latent": num_priv_latent,
            "num_hist": num_hist,
            "total": total_obs,
        },
        "robot": {
            "joint_names": joint_names,
            "default_joint_pos": default_joint_pos,
            "joint_pos_lim_lo": [p[0] for p in joint_pos_lim],
            "joint_pos_lim_hi": [p[1] for p in joint_pos_lim],
            "kp": joint_stiffness,
            "kd": joint_damping,
        },
        "control": {
            "sim_dt": float(sim_cfg.sim.dt),
            "decimation": int(sim_cfg.decimation),
            "action_scale": 0.25,
            "action_clip": [-4.8, 4.8],
            # Per-joint actuator limits (isaaclab order), from ParkourDCMotorCfg in default_cfg.py
            "effort_limit": _resolve_per_joint(joint_names, {
                "hip_joint": 35.0, "thigh_joint": 40.0, "calf_joint": 40.0,
            }),
            "saturation_effort": _resolve_per_joint(joint_names, {
                "hip_joint": 35.0, "thigh_joint": 45.0, "calf_joint": 45.0,
            }),
            "velocity_limit": _resolve_per_joint(joint_names, {
                "hip_joint": 52.4, "thigh_joint": 30.1, "calf_joint": 30.1,
            }),
        },
        "heightmap": {
            "offset_xyz": [0.375, 0.0, 20.0],
            "size": [1.65, 1.5],
            "resolution": 0.15,
            "attach_yaw_only": True,
            "body_clearance": 0.3,
            "clip": [-1.0, 1.0],
        },
        "obs_layout": {
            "ang_vel_scale": 0.25,
            "joint_vel_scale": 0.05,
            "contact_offset": -0.5,
            "contact_threshold": 2.0,
            "heightmap_update_every": 5,
            "history_zero_delta_yaw_slice": [6, 8],
        },
    }

    cfg_path = os.path.join(out_dir, "deploy_cfg.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(deploy_cfg, f, sort_keys=False)
    print(f"[export] saved cfg: {cfg_path}")
    print(f"[export] joint order: {joint_names}")
    print(f"[export] default_joint_pos: {default_joint_pos}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
