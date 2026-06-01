"""Per-primitive box scene for parkour_gap from JSON dump.

Reads `sim2sim/artifacts/terrain_dumps/parkour_gap_d<DIFF>_seed<SEED>.json`
(produced by `dump_il_terrain_primitives.py`) and emits a MuJoCo scene with
pit floor + spawn + N narrow bridges + end landing.

Usage:
    python sim2sim/build_parkour_gap_per_box.py --difficulty 0.6 --seed 42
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
    dump_path = Path(args.dump_dir) / f'parkour_gap_d{args.difficulty}_seed{args.seed}_{args.tag}.json'
else:
    dump_path = Path(args.dump_dir) / f'parkour_gap_d{args.difficulty}_seed{args.seed}.json'
with open(dump_path) as f:
    data = json.load(f)

meta = data['meta']
HSCALE = meta['horizontal_scale']
VSCALE = meta['vertical_scale']
TILE_SIZE = meta['tile_size']
gap_depth_world = meta['gap_depth_cells'] * VSCALE
half_valid_world = meta['half_valid_width_cells'] * HSCALE
gap_size_world = meta['gap_size_cells'] * HSCALE


def cells_to_world_x(c):
    return c * HSCALE - TILE_SIZE[0] / 2


def cells_to_world_y(c):
    return c * HSCALE - TILE_SIZE[1] / 2


print(f"gap params: depth={gap_depth_world:.3f}m, size={gap_size_world:.3f}m, "
      f"half_valid={half_valid_world:.3f}m")
print(f"bridges (n={len(data['bridges'])}):")
for i, b in enumerate(data['bridges']):
    cx = (cells_to_world_x(b['x_lo_cells']) + cells_to_world_x(b['x_hi_cells'])) / 2
    cy = (cells_to_world_y(b['y_lo_cells']) + cells_to_world_y(b['y_hi_cells'])) / 2
    print(f"  {i}: cx={cx:+.3f} cy={cy:+.3f}")

xml_geoms = []

# Pit floor (full tile) at gap_depth
pit_thick = 0.30
xml_geoms.append(
    f'    <geom name="pit_floor" type="box" pos="0 0 {gap_depth_world - pit_thick/2:.4f}" '
    f'size="{TILE_SIZE[0]/2:.3f} {TILE_SIZE[1]/2:.3f} {pit_thick/2:.3f}" '
    f'rgba="0.4 0.35 0.3 1" friction="1.0 0.005 0.0001" condim="3"/>'
)

plat_thick = 0.05  # thin walking plates at z=0

# Spawn platform / bridges / end landing are all flat at z=0 and adjacent in x.
# IL hf-to-mesh leaves the mesh face between cell hi-1 and cell hi continuous
# (slope_threshold doesn't trigger at same-height neighbors), so the world
# region [hi-1, hi]*hscale is part of the walkable surface. To match this in
# MJ box geometry, adjacent flat boxes use the FULL slice extent [lo, hi)*hscale
# (NOT the hi-1 inclusive convention used for isolated elevated features
# like hurdle walls, which need vertical edges at hi-1 cells where IL's
# slope_threshold collapses vertices). Without this, MJ shows a 1-cell gap
# (~hscale meters) between spawn_plat and bridge 0 that doesn't exist in IL.
def cells_to_world_x_slice_end(c):
    """Use full slice end (exclusive in cells, inclusive in world) for flat-adjacent boxes."""
    return c * HSCALE - TILE_SIZE[0] / 2

# Spawn platform — flat at z=0, adjacent to bridge 0; use full slice extent.
sp = data['spawn_platform']
sp_x_lo = cells_to_world_x(sp['x_lo_cells'])
sp_x_hi = cells_to_world_x_slice_end(sp['x_hi_cells'])
sp_cx = (sp_x_lo + sp_x_hi) / 2
sp_sx = (sp_x_hi - sp_x_lo) / 2
xml_geoms.append(
    f'    <geom name="spawn_plat" type="box" pos="{sp_cx:.4f} 0 {-plat_thick/2:.4f}" '
    f'size="{sp_sx:.4f} {TILE_SIZE[1]/2:.3f} {plat_thick/2:.4f}" '
    f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
)

# Bridges — flat at z=0, separated by pit slabs in x. At each bridge.x_hi the hf
# drops to gap_depth, so IL slope_threshold pulls the pit-side vertex back to
# (x_hi - 1)*h. Match IL physical wall: use (x_hi - 1) for the right edge.
# Left edge: matches IL since slope pulls pit-slab side vertex toward x_lo
# (or for bridge[0], spawn is flat-adjacent at z=0, no slope, x_lo*h matches).
# y uses hi-1 inclusive (corridor narrowing → slope pulls pit-side y vertex).
for i, b in enumerate(data['bridges']):
    bx_lo = cells_to_world_x(b['x_lo_cells'])
    bx_hi = cells_to_world_x(b['x_hi_cells'] - 1)
    by_lo = cells_to_world_y(b['y_lo_cells'])
    by_hi = cells_to_world_y(b['y_hi_cells'] - 1)
    cx = (bx_lo + bx_hi) / 2
    sx = (bx_hi - bx_lo) / 2
    cy = (by_lo + by_hi) / 2
    sy = (by_hi - by_lo) / 2
    if sx <= 0 or sy <= 0:
        continue
    xml_geoms.append(
        f'    <geom name="bridge_{i}" type="box" pos="{cx:.4f} {cy:.4f} {-plat_thick/2:.4f}" '
        f'size="{sx:.4f} {sy:.4f} {plat_thick/2:.4f}" '
        f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
    )

# End landing — flat at z=0, adjacent to last bridge; use full slice extent.
el = data['end_landing']
el_x_lo = cells_to_world_x(el['x_lo_cells'])
el_x_hi = cells_to_world_x_slice_end(el['x_hi_cells'])
el_cx = (el_x_lo + el_x_hi) / 2
el_sx = (el_x_hi - el_x_lo) / 2
xml_geoms.append(
    f'    <geom name="end_plat" type="box" pos="{el_cx:.4f} 0 {-plat_thick/2:.4f}" '
    f'size="{el_sx:.4f} {TILE_SIZE[1]/2:.3f} {plat_thick/2:.4f}" '
    f'friction="1.0 0.005 0.0001" condim="3" material="groundplane"/>'
)

scene_xml = f'''<mujoco model="go2 aligned parkour parkour_gap d{args.difficulty} per-box">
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
OUT = f'sim2sim/assets/mujoco_menagerie/unitree_go2/scene_aligned_parkour_gap_d{args.difficulty}{_tag_suffix}_perbox.xml'
with open(OUT, 'w') as f:
    f.write(scene_xml)
print(f"\nwrote {OUT}")
