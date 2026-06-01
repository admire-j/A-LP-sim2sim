"""Build MuJoCo scene XML for each aligned parkour sub-terrain hfield.

Reads sim2sim/assets/terrain_hfields/<name>_d<diff>.json (produced by export_terrain_hfield.py)
and emits sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_<name>_d<diff>.xml.

The XML:
  - includes go2.xml for the robot
  - declares an <hfield> asset pointing at the PNG
  - places a <geom type="hfield"> centered at (0, 0, base_z)
  - keeps friction/lighting consistent with scene.xml
"""
from __future__ import annotations
import os
import json
import glob
import argparse


XML_TEMPLATE = """<mujoco model="go2 aligned parkour {name} d{diff}">
  <include file="go2.xml"/>

  <statistic center="0 0 0.1" extent="0.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <mesh name="terrain" file="{stl_rel}"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <!-- Visual filler under the open trimesh sheet. group=1 is excluded from teacher
         heightmap raycast (which whitelists group 0) AND from student depth camera
         (deploy_mujoco_student.py disables groups 1/2/3). contype/conaffinity=0 →
         no collision (mesh handles physics). -->
    <geom name="terrain_filler" type="box"
          pos="0 0 {filler_pos_z}" size="{rx} {ry} {filler_half_z}"
          rgba="0.35 0.32 0.30 1" group="1" contype="0" conaffinity="0"/>
    <geom name="terrain" type="mesh" mesh="terrain"
          friction="1.0 0.005 0.0001" condim="3" conaffinity="1" contype="1" material="groundplane"/>
  </worldbody>
</mujoco>
"""


def build_scene(json_path: str, out_dir: str):
    with open(json_path) as f:
        meta = json.load(f)
    name = meta['terrain_name']
    diff = meta['difficulty']
    rx = meta['radius_x']
    ry = meta['radius_y']
    z_min = meta['z_min']

    # STL path resolved relative to compiler's meshdir (unitree_go2/assets/).
    stl_filename = f"{name}_d{diff:.1f}.stl"
    stl_rel = f"../../../terrain_hfields/{stl_filename}"

    # Filler box: top at z_min, depth 0.5m. Half-z = 0.25, center at z_min - 0.25.
    filler_depth = 0.5
    filler_half_z = filler_depth / 2.0
    filler_pos_z = z_min - filler_half_z

    xml = XML_TEMPLATE.format(
        name=name, diff=f"{diff:.1f}", stl_rel=stl_rel,
        rx=rx, ry=ry,
        filler_pos_z=f"{filler_pos_z:.4f}",
        filler_half_z=f"{filler_half_z:.4f}",
    )
    out_name = f"scene_aligned_{name}_d{diff:.1f}.xml"
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, 'w') as f:
        f.write(xml)
    print(f"[build] {out_path}  (mesh={stl_filename}, filler top={z_min:.3f})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hfield_dir', default='sim2sim/assets/terrain_hfields')
    p.add_argument('--scene_dir', default='sim2sim/assets/mujoco_menagerie/unitree_go2')
    args = p.parse_args()
    json_paths = sorted(glob.glob(os.path.join(args.hfield_dir, '*.json')))
    if not json_paths:
        raise SystemExit(f"No JSON files found in {args.hfield_dir} — run export_terrain_hfield.py first")
    for jp in json_paths:
        build_scene(jp, args.scene_dir)
