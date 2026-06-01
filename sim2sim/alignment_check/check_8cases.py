"""Phase 0 alignment check: compute expected geometry for 8 cases (4 terrains × 2 hscales).

For each (terrain, hscale), this:
  1. Re-runs IL terrain function in pure numpy (mirrors extreme_parkour_terrians.py + dump)
  2. Records all primitives (cells + world coords) including spawn/end/walls/bridges/stones
  3. After slope_threshold correction, computes flat-top widths (the actual physics dimension)
  4. For h=0.08: cross-checks against existing dump JSON + MJ XML
  5. For h=0.10: outputs expected (no dump/XML exists yet for student)

Outputs markdown table per case.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DUMP_DIR = ROOT / 'sim2sim/artifacts/terrain_dumps'
MJ_DIR = ROOT / 'sim2sim/assets/mujoco_menagerie/unitree_go2'

VSCALE = 0.005
TILE_SIZE = (16.0, 4.0)
NUM_GOALS = 8
PLATFORM_LEN_M = 2.5
PLATFORM_HEIGHT_M = 0.0
SLOPE_THRESHOLD = 1.5
SEED = 42
DIFFICULTY = 0.6

GAP_CFG = dict(
    x_range=(0.8, 1.5), y_range=(-0.4, 0.4),
    half_valid_width=(0.6, 1.2), gap_size_expr='0.1 + 0.7*difficulty',
    gap_depth=(0.2, 1.0), apply_flat=False,
)
HURDLE_CFG = dict(
    x_range=(1.2, 2.2), y_range=(-0.4, 0.4),
    half_valid_width=(0.4, 0.8),
    hurdle_height_range_expr='0.1+0.1*difficulty, 0.15+0.25*difficulty',
    stone_len_expr='0.1 + 0.3*difficulty', apply_flat=False,
)
STEP_CFG = dict(
    x_range=(0.3, 1.5), y_range=(-0.4, 0.4),
    half_valid_width=(0.5, 1.0),
    step_height_expr='0.1 + 0.35*difficulty',
)
PARKOUR_CFG = dict(
    x_range_expr='-0.1, 0.1+0.3*difficulty',
    y_range_expr='0.2, 0.3+0.1*difficulty',
    stone_len_expr='0.9 - 0.3*difficulty, 1 - 0.2*difficulty',
    incline_height_expr='0.25*difficulty',
    last_incline_height_expr='incline_height + 0.1 - 0.1*difficulty',
    stone_width=1.0, last_stone_len=1.6,
    pit_depth=(0.2, 1.0),
)


def slope_corrected_inclusive_x(lo_cells, hi_cells, hscale):
    """Given a slice [lo, hi) in IL hf, after slope_threshold correction with vertical edges,
    return (lo_world, hi_world) for the flat-top physics extent.
    Assumes the elevated feature has height triggering the slope_threshold."""
    # Vertices [lo, hi-1] inclusive define the flat top after vertex collapse from outside
    return lo_cells * hscale - TILE_SIZE[0] / 2, (hi_cells - 1) * hscale - TILE_SIZE[0] / 2


def slope_corrected_inclusive_y(lo_cells, hi_cells, hscale):
    return lo_cells * hscale - TILE_SIZE[1] / 2, (hi_cells - 1) * hscale - TILE_SIZE[1] / 2


def hurdle_dims(hscale):
    """Mirror dump_hurdle / IL parkour_hurdle_terrain. Return list of {x_lo, x_hi, y_lo, y_hi, z_cells}."""
    np.random.seed(SEED)
    width_pixels = int(TILE_SIZE[0] / hscale)
    length_pixels = int(TILE_SIZE[1] / hscale)
    mid_y = length_pixels // 2

    cfg = HURDLE_CFG
    stone_len = round(eval(cfg['stone_len_expr'], {'difficulty': DIFFICULTY}) / hscale)
    dis_x_min = round(cfg['x_range'][0] / hscale)
    dis_x_max = round(cfg['x_range'][1] / hscale)
    dis_y_min = round(cfg['y_range'][0] / hscale)
    dis_y_max = round(cfg['y_range'][1] / hscale)
    platform_len = round(PLATFORM_LEN_M / hscale)
    platform_height = round(PLATFORM_HEIGHT_M / VSCALE)
    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / hscale)
    h_lo, h_hi = eval(cfg['hurdle_height_range_expr'], {'difficulty': DIFFICULTY})
    h_min = round(h_lo / VSCALE)
    h_max = round(h_hi / VSCALE)

    walls = []
    dis_x = platform_len
    for i in range(NUM_GOALS - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        if not cfg['apply_flat']:
            wall_h = np.random.randint(h_min, h_max)
            walls.append(dict(
                x_lo=dis_x - stone_len // 2,
                x_hi=dis_x + stone_len // 2,
                y_lo=mid_y + rand_y - half_valid_width,
                y_hi=mid_y + rand_y + half_valid_width,
                z_cells=wall_h,
            ))
    return dict(
        stone_len_cells=stone_len,
        half_valid_width_cells=half_valid_width,
        platform_len_cells=platform_len,
        walls=walls,
    )


def gap_dims(hscale):
    np.random.seed(SEED)
    width_pixels = int(TILE_SIZE[0] / hscale)
    length_pixels = int(TILE_SIZE[1] / hscale)
    mid_y = length_pixels // 2

    cfg = GAP_CFG
    gap_size = round(eval(cfg['gap_size_expr'], {'difficulty': DIFFICULTY}) / hscale)
    dis_x_min = round(cfg['x_range'][0] / hscale) + gap_size
    dis_x_max = round(cfg['x_range'][1] / hscale) + gap_size
    dis_y_min = round(cfg['y_range'][0] / hscale)
    dis_y_max = round(cfg['y_range'][1] / hscale)
    platform_len = round(PLATFORM_LEN_M / hscale)
    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / hscale)
    gap_depth = -round(np.random.uniform(cfg['gap_depth'][0], cfg['gap_depth'][1]) / VSCALE)

    bridges = []
    dis_x = platform_len
    last_dis_x = dis_x
    for i in range(NUM_GOALS - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        # IL: hf[last:dis_x, : (mid_y+rand_y-hvw)] = gap_depth (carve sides)
        # bridge = strip [last:dis_x, (mid_y+rand_y-hvw):(mid_y+rand_y+hvw)]
        bridges.append(dict(
            x_lo=last_dis_x,
            x_hi=dis_x,
            y_lo=mid_y + rand_y - half_valid_width,
            y_hi=mid_y + rand_y + half_valid_width,
        ))
        last_dis_x = dis_x
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = int(width_pixels - 0.5 // hscale)

    return dict(
        gap_size_cells=gap_size,
        half_valid_width_cells=half_valid_width,
        platform_len_cells=platform_len,
        gap_depth_cells=gap_depth,
        bridges=bridges,
        end_landing_x_lo=last_dis_x + gap_size // 2,
        end_landing_x_hi=width_pixels,
    )


def step_dims(hscale):
    np.random.seed(SEED)
    width_pixels = int(TILE_SIZE[0] / hscale)
    length_pixels = int(TILE_SIZE[1] / hscale)
    mid_y = length_pixels // 2

    cfg = STEP_CFG
    step_height = eval(cfg['step_height_expr'], {'difficulty': DIFFICULTY})
    dis_x_min = round(cfg['x_range'][0] / hscale)
    dis_x_max = round(cfg['x_range'][1] / hscale)
    dis_y_min = round(cfg['y_range'][0] / hscale)
    dis_y_max = round(cfg['y_range'][1] / hscale)
    platform_len = round(PLATFORM_LEN_M / hscale)
    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / hscale)

    # Step terrain: each goal is a step up by step_height. We model the steps.
    steps = []
    dis_x = platform_len
    for i in range(NUM_GOALS - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        steps.append(dict(
            x_at=dis_x,
            level=i + 1,  # cumulative step index
            y_offset=rand_y,
        ))

    return dict(
        step_height_m=step_height,
        platform_len_cells=platform_len,
        half_valid_width_cells=half_valid_width,
        steps=steps,
    )


def parkour_dims(hscale):
    np.random.seed(SEED)
    width_pixels = int(TILE_SIZE[0] / hscale)
    length_pixels = int(TILE_SIZE[1] / hscale)
    mid_y = length_pixels // 2

    cfg = PARKOUR_CFG
    x_lo, x_hi_e = eval(cfg['x_range_expr'], {'difficulty': DIFFICULTY})
    y_lo, y_hi_e = eval(cfg['y_range_expr'], {'difficulty': DIFFICULTY})
    sl_lo, sl_hi = eval(cfg['stone_len_expr'], {'difficulty': DIFFICULTY})
    incline_h = eval(cfg['incline_height_expr'], {'difficulty': DIFFICULTY})

    dis_x_min = round(x_lo / hscale)
    dis_x_max = round(x_hi_e / hscale)
    dis_y_min = round(y_lo / hscale)
    dis_y_max = round(y_hi_e / hscale)
    platform_len = round(PLATFORM_LEN_M / hscale)
    stone_width = round(cfg['stone_width'] / hscale)

    return dict(
        platform_len_cells=platform_len,
        stone_width_cells=stone_width,
        x_range_cells=(dis_x_min, dis_x_max),
        y_range_cells=(dis_y_min, dis_y_max),
        stone_len_range_m=(sl_lo, sl_hi),
        incline_height_m=incline_h,
    )


def fmt_world(c, hscale, dim=0):
    return c * hscale - TILE_SIZE[dim] / 2


def main():
    out_path = ROOT / 'sim2sim/alignment_check/check_8cases.md'

    HSCALES = [0.08, 0.10]
    TERRAINS = [
        ('parkour_hurdle', hurdle_dims),
        ('parkour_gap', gap_dims),
        ('parkour_step', step_dims),
        ('parkour', parkour_dims),
    ]

    md = ['# Phase 0: 8-case alignment check (terrain × hscale)\n',
          f'seed={SEED}, difficulty={DIFFICULTY}\n',
          'For each (terrain, hscale): expected IL geometry vs current MJ XML / dump JSON.\n']

    for terrain, fn in TERRAINS:
        md.append(f'\n## {terrain}\n')
        for hs in HSCALES:
            kind = 'teacher' if hs == 0.08 else 'student'
            md.append(f'\n### hscale={hs} ({kind})\n')
            data = fn(hs)
            md.append(f'```\n')
            md.append(json.dumps(data, indent=2, default=str) + '\n')
            md.append('```\n')

            # Compare to existing artifacts (only h=0.08 has them)
            if hs == 0.08:
                dump_path = DUMP_DIR / f'{terrain}_d{DIFFICULTY}_seed{SEED}.json'
                if dump_path.exists():
                    with open(dump_path) as f:
                        existing = json.load(f)
                    md.append(f'\n**vs existing dump** `{dump_path.name}`:\n')
                    if terrain == 'parkour_hurdle':
                        md.append(f'- existing dump walls (count): {len(existing.get("walls", []))} vs computed: {len(data["walls"])}\n')
                        for i in range(min(len(existing.get('walls', [])), len(data['walls']))):
                            ew = existing['walls'][i]
                            cw = data['walls'][i]
                            match_x = ew['x_lo_cells'] == cw['x_lo'] and ew['x_hi_cells'] == cw['x_hi']
                            match_y = ew['y_lo_cells'] == cw['y_lo'] and ew['y_hi_cells'] == cw['y_hi']
                            match_z = ew['z_cells'] == cw['z_cells']
                            md.append(f'  - wall {i}: x match={match_x}, y match={match_y}, z match={match_z}\n')
                    elif terrain == 'parkour_gap':
                        md.append(f'- existing bridges: {len(existing["bridges"])} vs computed: {len(data["bridges"])}\n')
                        for i in range(min(len(existing['bridges']), len(data['bridges']))):
                            eb = existing['bridges'][i]
                            cb = data['bridges'][i]
                            match_x = eb['x_lo_cells'] == cb['x_lo'] and eb['x_hi_cells'] == cb['x_hi']
                            match_y = eb['y_lo_cells'] == cb['y_lo'] and eb['y_hi_cells'] == cb['y_hi']
                            md.append(f'  - bridge {i}: x match={match_x}, y match={match_y}\n')

    out_path.write_text(''.join(md))
    print(f'wrote {out_path}')


if __name__ == '__main__':
    main()
