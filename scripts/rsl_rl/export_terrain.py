"""Export IsaacLab parkour terrain as OBJ mesh + goals for MuJoCo.

Run in env_alp:
    python scripts/rsl_rl/export_terrain.py \
        --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0 \
        --headless --out_dir sim2sim/assets/terrain
"""
import argparse
from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--out_dir", type=str, default="sim2sim/assets/terrain")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import sys
import numpy as np
import gymnasium as gym
import trimesh

import isaaclab_tasks
import parkour_tasks  # register parkour envs
from isaaclab_tasks.utils import parse_env_cfg


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    # Create env to trigger terrain generation
    env = gym.make(args_cli.task, cfg=env_cfg)

    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Access terrain generator from the running env
    terrain_importer = env.unwrapped.scene.terrain
    gen = terrain_importer._terrain_generator_class
    print(f"[export_terrain] Got terrain generator from env", file=sys.stderr)

    # Export combined mesh
    if hasattr(gen, 'terrain_meshes') and gen.terrain_meshes:
        combined = trimesh.util.concatenate(gen.terrain_meshes)
        mesh_path = os.path.join(out_dir, "parkour_terrain.obj")
        combined.export(mesh_path)
        verts = np.array(combined.vertices)
        print(f"[export_terrain] mesh: {mesh_path} ({len(verts)} verts, {len(combined.faces)} faces)", file=sys.stderr)
        print(f"[export_terrain] mesh z range: [{verts[:,2].min():.3f}, {verts[:,2].max():.3f}]", file=sys.stderr)
        print(f"[export_terrain] mesh x range: [{verts[:,0].min():.1f}, {verts[:,0].max():.1f}]", file=sys.stderr)
        print(f"[export_terrain] mesh y range: [{verts[:,1].min():.1f}, {verts[:,1].max():.1f}]", file=sys.stderr)
    else:
        print("[export_terrain] WARNING: no terrain_meshes found", file=sys.stderr)

    # Export goals
    goals = gen.goals  # (num_rows, num_cols, num_goals, 3)
    origins = gen.terrain_origins  # (num_rows, num_cols, 3)
    names = gen.terrain_names  # (num_rows, num_cols, 1)

    goals_path = os.path.join(out_dir, "terrain_goals.npy")
    origins_path = os.path.join(out_dir, "terrain_origins.npy")
    names_path = os.path.join(out_dir, "terrain_names.npy")

    np.save(goals_path, goals)
    np.save(origins_path, origins)
    np.save(names_path, names)

    print(f"[export_terrain] goals: {goals_path} shape={goals.shape}", file=sys.stderr)
    print(f"[export_terrain] origins: {origins_path} shape={origins.shape}", file=sys.stderr)
    print(f"[export_terrain] names: {names_path}", file=sys.stderr)

    # Print summary
    print(f"\n[export_terrain] Terrain grid: {terrain_gen.num_rows}x{terrain_gen.num_cols}", file=sys.stderr)
    for row in range(min(terrain_gen.num_rows, 5)):
        for col in range(min(terrain_gen.num_cols, 5)):
            name = names[row, col, 0] if names.ndim == 3 else names[row, col]
            print(f"  [{row},{col}] {name}: origin={origins[row,col]}, goals[0]={goals[row,col,0]}", file=sys.stderr)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
