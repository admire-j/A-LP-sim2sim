"""Per-primitive box scene for parkour_hurdle from JSON dump.

Reads `sim2sim/artifacts/terrain_dumps/parkour_hurdle_d<DIFF>_seed<SEED>.json`
(produced by `dump_il_terrain_primitives.py`) and emits a MuJoCo scene with
one box per hurdle wall. Geometry is byte-equivalent to IL's primitives.

Usage:
    python sim2sim/build_parkour_hurdle_per_box.py --difficulty 0.6 --seed 42
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--difficulty', type=float, default=0.6)
p.add_argument('--seed', type=int, default=42)
p.add_argument(
    '--dump_dir',
    default='sim2sim/artifacts/terrain_dumps',
)
p.add_argument('--tag', type=str, default=None,
               help='Optional dump tag (e.g. h0.08, h0.10). Default reads untagged dump.')
args = p.parse_args()

if args.tag:
    dump_path = Path(args.dump_dir) / f'parkour_hurdle_d{args.difficulty}_seed{args.seed}_{args.tag}.json'
else:
    dump_path = Path(args.dump_dir) / f'parkour_hurdle_d{args.difficulty}_seed{args.seed}.json'
with open(dump_path) as f:
    data = json.load(f)

meta = data['meta']
HSCALE = meta['horizontal_scale']
VSCALE = meta['vertical_scale']
TILE_SIZE = meta['tile_size']


def cells_to_world_x(c):
    return c * HSCALE - TILE_SIZE[0] / 2


def cells_to_world_y(c):
    return c * HSCALE - TILE_SIZE[1] / 2


xml_geoms = []
ground_thick = 0.10
xml_geoms.append(
    f'    <geom name="ground" type="box" pos="0 0 {-ground_thick/2:.4f}" '
    f'size="{TILE_SIZE[0]/2:.3f} {TILE_SIZE[1]/2:.3f} {ground_thick/2:.4f}" '
    f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
)

for i, w in enumerate(data['walls']):
    h_w = w['z_cells'] * VSCALE
    if abs(h_w) < 1e-6:
        continue
    # Slice [lo, hi) writes cells [lo, hi-1] inclusive. Box top face = vertex range [lo, hi-1].
    x_lo = cells_to_world_x(w['x_lo_cells'])
    x_hi = cells_to_world_x(w['x_hi_cells'] - 1)
    y_lo = cells_to_world_y(w['y_lo_cells'])
    y_hi = cells_to_world_y(w['y_hi_cells'] - 1)
    cx = (x_lo + x_hi) / 2
    sx = (x_hi - x_lo) / 2
    cy = (y_lo + y_hi) / 2
    sy = (y_hi - y_lo) / 2
    xml_geoms.append(
        f'    <geom name="hurdle_{i}" type="box" pos="{cx:.4f} {cy:.4f} {h_w/2:.4f}" '
        f'size="{sx:.4f} {sy:.4f} {h_w/2:.4f}" friction="1.0 0.005 0.0001" '
        f'condim="3" material="groundplane"/>'
    )

print(f"hurdles: n={len(data['walls'])}, half_valid={meta['half_valid_width_cells']*HSCALE:.3f}m, "
      f"stone_len={meta['stone_len_cells']*HSCALE:.3f}m")
for i, w in enumerate(data['walls']):
    cx = (cells_to_world_x(w['x_lo_cells']) + cells_to_world_x(w['x_hi_cells'])) / 2
    cy = (cells_to_world_y(w['y_lo_cells']) + cells_to_world_y(w['y_hi_cells'])) / 2
    print(f"  {i}: cx={cx:+.3f} cy={cy:+.3f} h={w['z_cells']*VSCALE:.3f}")

scene_xml = f'''<mujoco model="go2 aligned parkour parkour_hurdle d{args.difficulty} per-box">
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
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
{chr(10).join(xml_geoms)}
  </worldbody>
</mujoco>
'''

_tag_suffix = f'_{args.tag}' if args.tag else ''
OUT = f'sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_hurdle_d{args.difficulty}{_tag_suffix}_perbox.xml'
with open(OUT, 'w') as f:
    f.write(scene_xml)
print(f"\nwrote {OUT}")
