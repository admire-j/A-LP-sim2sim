"""Evaluate teacher policy in IsaacLab and log cmd vs actual velocity.

Run in env_alp:
    python scripts/rsl_rl/eval_baseline.py \
        --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 \
        --num_envs 1 --headless \
        --checkpoint /path/to/model_49999.pt
"""
import argparse
from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--n_steps", type=int, default=500)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import torch
import numpy as np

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
    print(f"[eval] checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = ParkourRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunnerWithExtractor(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    estimator = runner.get_estimator_inference_policy(device=env.device)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    estimator_paras = agent_cfg.to_dict()["estimator"]
    num_prop = estimator_paras["num_prop"]
    num_scan = estimator_paras["num_scan"]
    num_priv_explicit = estimator_paras["num_priv_explicit"]

    obs, extras = env.get_observations()

    print(f"{'step':>5} {'cmd_vx':>8} {'actual_vx':>10} {'actual_vy':>10} {'base_z':>8}")
    print("-" * 50)

    for i in range(args_cli.n_steps):
        with torch.inference_mode():
            obs[:, num_prop+num_scan:num_prop+num_scan+num_priv_explicit] = estimator.inference(obs[:, :num_prop])
            actions = policy(obs, hist_encoding=True)

        obs, _, _, extras = env.step(actions)

        if i % 50 == 0:
            robot = env.unwrapped.scene["robot"]
            cmd = env.unwrapped.command_manager.get_command('base_velocity')
            base_vel = robot.data.root_lin_vel_b[0].cpu().numpy()
            base_z = robot.data.root_pos_w[0, 2].item()
            cmd_vx = cmd[0, 0].item()
            print(f"{i:5d} {cmd_vx:8.3f} {base_vel[0]:10.3f} {base_vel[1]:10.3f} {base_z:8.3f}")

    # Final summary
    robot = env.unwrapped.scene["robot"]
    pos = robot.data.root_pos_w[0].cpu().numpy()
    print(f"\n[eval] final position: x={pos[0]:.2f} y={pos[1]:.2f} z={pos[2]:.3f}")
    print(f"[eval] avg speed estimate: {pos[0] / (args_cli.n_steps * env.unwrapped.step_dt):.2f} m/s")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
