"""Per-stone box scene for parkour from JSON dump.

Reads `sim2sim/artifacts/terrain_dumps/parkour_d<DIFF>_seed<SEED>.json`
(produced by `dump_il_terrain_primitives.py`) and emits a MuJoCo scene with:
  - pit floor (full tile, at pit_depth)
  - spawn platform (trimmed to avoid first stone)
  - tilted stones (thin plates with euler roll)
  - end landing platform (trimmed to avoid last stone)

Slope formula uses (stone_width - HSCALE) to span (stone_width-1) intervals,
matching IL `np.linspace(-ih, +ih, stone_width)` discretization. This gives
~0.5° tilt residual vs IL physics (already measured).

Usage:
    python sim2sim/build_parkour_per_stone_box.py --difficulty 0.6 --seed 42
"""
import argparse
import json
import math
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
    dump_path = Path(args.dump_dir) / f'parkour_d{args.difficulty}_seed{args.seed}_{args.tag}.json'
else:
    dump_path = Path(args.dump_dir) / f'parkour_d{args.difficulty}_seed{args.seed}.json'
with open(dump_path) as f:
    data = json.load(f)

meta = data['meta']
HSCALE = meta['horizontal_scale']
VSCALE = meta['vertical_scale']
TILE_SIZE = meta['tile_size']
pit_z_world = meta['pit_depth_cells'] * VSCALE


def cells_to_world_x(c):
    return c * HSCALE - TILE_SIZE[0] / 2


def cells_to_world_y(c):
    return c * HSCALE - TILE_SIZE[1] / 2


# Spawn / end raw extents — slice end is exclusive; use hi-1 for top vertex.
spawn = data['spawn_platform']
end = data['end_landing']
spawn_x_min_world = cells_to_world_x(spawn['x_lo_cells'])
spawn_x_max_world = cells_to_world_x(spawn['x_hi_cells'] - 1)
end_x_min_world = cells_to_world_x(end['x_lo_cells'])
end_x_max_world = cells_to_world_x(end['x_hi_cells'] - 1)

# Stone first/last x bounds for trimming
stones = data['stones']
first_stone = stones[0]
last_stone = stones[-1]
first_stone_x_min = cells_to_world_x(first_stone['x_lo_cells'])
last_stone_x_max = cells_to_world_x(last_stone['x_hi_cells'] - 1)

EPS = 0.005
spawn_x_max_trimmed = min(spawn_x_max_world, first_stone_x_min - EPS)
end_x_min_trimmed = max(end_x_min_world, last_stone_x_max + EPS)

print(f"original spawn x_max: {spawn_x_max_world:.4f}")
print(f"first stone x_min:    {first_stone_x_min:.4f}")
print(f"trimmed spawn x_max:  {spawn_x_max_trimmed:.4f}")
print(f"original end x_min:   {end_x_min_world:.4f}")
print(f"last stone x_max:     {last_stone_x_max:.4f}")
print(f"trimmed end x_min:    {end_x_min_trimmed:.4f}")

print(f"\nstones (n={len(stones)}):")
for i, s in enumerate(stones):
    # Slice [lo, hi) writes cells [lo, hi-1] inclusive. Box top vertex range = [lo, hi-1].
    cx_cells = (s['x_lo_cells'] + s['x_hi_cells'] - 1) / 2
    cy_cells = (s['y_lo_cells'] + s['y_hi_cells'] - 1) / 2
    cx = cells_to_world_x(cx_cells)
    cy = cells_to_world_y(cy_cells)
    cz = s['z_offset_cells'] * VSCALE
    sl = (s['stone_len_cells'] - 1) * HSCALE
    sw = (s['stone_width_cells'] - 1) * HSCALE
    ih_world = s['incline_height_cells'] * VSCALE
    slope = (2 * ih_world) / sw  # sw already accounts for vertex span
    roll_rad = s['pos_neg'] * math.atan(slope)
    print(f"  stone {i}: cx={cx:+.3f} cy={cy:+.3f} cz={cz:+.3f} len={sl:.2f} w={sw:.2f} "
          f"pos_neg={s['pos_neg']:+d} roll={math.degrees(roll_rad):+.2f}° "
          f"{'(LAST)' if s['is_last'] else ''}")

xml_geoms = []
plat_thick = 0.05

# Pit floor
pit_thick = 0.30
xml_geoms.append(
    f'    <geom name="pit_floor" type="box" pos="0 0 {pit_z_world - pit_thick/2:.4f}" '
    f'size="{TILE_SIZE[0]/2:.3f} {TILE_SIZE[1]/2:.3f} {pit_thick/2:.3f}" '
    f'rgba="0.4 0.35 0.3 1" friction="1.0 0.005 0.0001" condim="3"/>'
)

# Spawn platform (trimmed)
spawn_cx = (spawn_x_min_world + spawn_x_max_trimmed) / 2
spawn_sx = (spawn_x_max_trimmed - spawn_x_min_world) / 2
xml_geoms.append(
    f'    <geom name="spawn_plat" type="box" pos="{spawn_cx:.4f} 0 {-plat_thick/2:.4f}" '
    f'size="{spawn_sx:.4f} {TILE_SIZE[1]/2:.3f} {plat_thick/2:.4f}" '
    f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
)

# End platform (trimmed)
end_cx = (end_x_min_trimmed + end_x_max_world) / 2
end_sx = (end_x_max_world - end_x_min_trimmed) / 2
xml_geoms.append(
    f'    <geom name="end_plat" type="box" pos="{end_cx:.4f} 0 {-plat_thick/2:.4f}" '
    f'size="{end_sx:.4f} {TILE_SIZE[1]/2:.3f} {plat_thick/2:.4f}" '
    f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
)

# Stones — thin tilted plates with euler roll. Use vertex range [lo, hi-1].
stone_thick = 0.05
for i, s in enumerate(stones):
    cx_cells = (s['x_lo_cells'] + s['x_hi_cells'] - 1) / 2
    cy_cells = (s['y_lo_cells'] + s['y_hi_cells'] - 1) / 2
    cx = cells_to_world_x(cx_cells)
    cy = cells_to_world_y(cy_cells)
    sl = (s['stone_len_cells'] - 1) * HSCALE
    sw = (s['stone_width_cells'] - 1) * HSCALE
    ih_world = s['incline_height_cells'] * VSCALE
    slope = (2 * ih_world) / sw  # sw is vertex span (stone_width-1)*HSCALE matching IL linspace
    roll_rad = s['pos_neg'] * math.atan(slope)
    cz_world = s['z_offset_cells'] * VSCALE
    box_cy = cy + math.sin(roll_rad) * stone_thick / 2
    box_cz = cz_world - (stone_thick / 2) * math.cos(roll_rad)
    box_sw = sw / math.cos(roll_rad)
    xml_geoms.append(
        f'    <geom name="stone_{i}" type="box" pos="{cx:.4f} {box_cy:.4f} {box_cz:.4f}" '
        f'size="{sl/2:.4f} {box_sw/2:.4f} {stone_thick/2:.4f}" '
        f'euler="{roll_rad:.6f} 0 0" friction="1.0 0.005 0.0001" '
        f'condim="3" material="groundplane"/>'
    )

scene_xml = f'''<mujoco model="go2 aligned parkour parkour d{args.difficulty} per-stone box v2">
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
OUT = f'sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_d{args.difficulty}{_tag_suffix}_perstone_v2.xml'
with open(OUT, 'w') as f:
    f.write(scene_xml)
print(f"\nwrote {OUT}")
