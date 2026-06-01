"""Dump IL parkour sub_terrain primitives to JSON for MJ perbox build scripts.

Mirrors `extreme_parkour_terrians.py` function bodies VERBATIM, with primitive
collection injected. Output is the canonical source-of-truth used by MJ
`build_*_per_box.py` to construct geometry-aligned scenes.

Constants from `parkour_isaaclab/terrains/extreme_parkour/config/parkour.py`
(EXTREME_PARKOUR_TERRAINS_CFG) and the per-subterrain Cfg defaults.

RNG model: each terrain's primitives are produced by calling its IL function
under `np.random.seed(SEED)` (legacy MT19937), matching what
`record_isaaclab.py` does (`np.random.seed(args_cli.terrain_seed)` before
`gym.make`) when the env has 1 tile + 1 sub_terrain (proportion=1.0).

Usage:
    python sim2sim/dump_il_terrain_primitives.py --difficulty 0.6 --seed 42

Output:
    sim2sim/artifacts/terrain_dumps/
        parkour_d0.6_seed42.json
        parkour_hurdle_d0.6_seed42.json
        parkour_step_d0.6_seed42.json
        parkour_gap_d0.6_seed42.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# ---- Shared constants (EXTREME_PARKOUR_TERRAINS_CFG) ---------------------
# HSCALE is overwritten by --hscale CLI arg in main(). Default 0.08 matches
# teacher cfg (EXTREME_PARKOUR_TERRAINS_CFG.horizontal_scale). Student cfg
# overrides to 0.1 (parkour_student_cfg.py:20,24); pass --hscale 0.1 for
# student-aligned dumps.
HSCALE = 0.08
VSCALE = 0.005
TILE_SIZE = (16.0, 4.0)
NUM_GOALS = 8
PLATFORM_LEN = 2.5         # ParkourSubTerrainBaseCfg
PLATFORM_HEIGHT = 0.0      # ParkourSubTerrainBaseCfg

# Per-terrain cfg (config/parkour.py overrides + cfg class defaults)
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


# ---- Cell -> world helpers (tile-local: cells = world + TILE_SIZE/2) -----
def cells_to_world_x(c):
    return c * HSCALE - TILE_SIZE[0] / 2


def cells_to_world_y(c):
    return c * HSCALE - TILE_SIZE[1] / 2


# =========================================================================
# parkour_gap_terrain
# =========================================================================
def dump_gap(difficulty: float):
    cfg = GAP_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    mid_y = length_pixels // 2

    gap_size = round(eval(cfg['gap_size_expr'], {'difficulty': difficulty}) / HSCALE)
    dis_x_min = round(cfg['x_range'][0] / HSCALE) + gap_size
    dis_x_max = round(cfg['x_range'][1] / HSCALE) + gap_size
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    platform_len = round(PLATFORM_LEN / HSCALE)
    platform_height = round(PLATFORM_HEIGHT / VSCALE)

    # IL: hf[0:platform_len, :] = platform_height  (spawn platform)
    spawn_section = dict(
        x_lo_cells=0, x_hi_cells=platform_len,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=platform_height,
    )

    gap_depth = -round(np.random.uniform(cfg['gap_depth'][0], cfg['gap_depth'][1]) / VSCALE)
    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / HSCALE)

    goals = np.zeros((NUM_GOALS, 2))
    goal_heights = np.ones((NUM_GOALS,)) * platform_height
    goals[0] = [platform_len - 1, mid_y]

    # IL semantics per iter:
    #   1) hf[dis_x - gap_size//2 : dis_x + gap_size//2, :] = gap_depth   (full-y gap at dis_x)
    #   2) hf[last_dis_x:dis_x, sides] = gap_depth                         (carve sides)
    #   → walkable bridge central band = [last_dis_x, dis_x] EXCEPT
    #     - [dis_x_{i-1} - gap_size//2, dis_x_{i-1} + gap_size//2] (prev gap, full-y)
    #     - [dis_x - gap_size//2, dis_x + gap_size//2] (this gap, full-y)
    #   So practical bridge x range = [prev_gap_right, this_gap_left]
    bridges = []
    dis_x = platform_len
    last_dis_x = dis_x
    prev_dis_x = None  # dis_x of previous iter (for prev_gap_right calc)
    for i in range(NUM_GOALS - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        dis_x += rand_x
        rand_y = np.random.randint(dis_y_min, dis_y_max)

        if i == 0:
            bridge_x_lo = platform_len  # no prev gap; bridge starts at spawn end
        else:
            bridge_x_lo = prev_dis_x + gap_size // 2  # after prev gap
        bridge_x_hi = dis_x - gap_size // 2           # before this gap

        bridges.append(dict(
            x_lo_cells=bridge_x_lo,
            x_hi_cells=bridge_x_hi,
            y_lo_cells=mid_y + rand_y - half_valid_width,
            y_hi_cells=mid_y + rand_y + half_valid_width,
            z_cells=0,
        ))

        prev_dis_x = dis_x
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]

    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - 0.5 // HSCALE
    goals[-1] = [final_dis_x, mid_y]

    # End landing starts after last gap (full-y at gap_depth ends at dis_x_last + gap_size//2).
    end_landing = dict(
        x_lo_cells=last_dis_x + gap_size // 2,
        x_hi_cells=width_pixels,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=0,
    )

    return dict(
        terrain='parkour_gap',
        difficulty=difficulty,
        meta=dict(
            horizontal_scale=HSCALE, vertical_scale=VSCALE,
            tile_size=list(TILE_SIZE), num_goals=NUM_GOALS,
            platform_len=PLATFORM_LEN, platform_height=PLATFORM_HEIGHT,
            mid_y_cells=mid_y, gap_size_cells=gap_size,
            half_valid_width_cells=half_valid_width,
            gap_depth_cells=gap_depth,
        ),
        spawn_platform=spawn_section,
        bridges=bridges,
        end_landing=end_landing,
        goals_cells=goals.tolist(),
        goal_heights_cells=goal_heights.tolist(),
    )


# =========================================================================
# parkour_hurdle_terrain
# =========================================================================
def dump_hurdle(difficulty: float):
    cfg = HURDLE_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    mid_y = length_pixels // 2

    stone_len = round(eval(cfg['stone_len_expr'], {'difficulty': difficulty}) / HSCALE)
    dis_x_min = round(cfg['x_range'][0] / HSCALE)
    dis_x_max = round(cfg['x_range'][1] / HSCALE)
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    platform_len = round(PLATFORM_LEN / HSCALE)
    platform_height = round(PLATFORM_HEIGHT / VSCALE)

    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / HSCALE)
    hurdle_h_lo, hurdle_h_hi = eval(cfg['hurdle_height_range_expr'], {'difficulty': difficulty})
    hurdle_height_min = round(hurdle_h_lo / VSCALE)
    hurdle_height_max = round(hurdle_h_hi / VSCALE)

    spawn_section = dict(
        x_lo_cells=0, x_hi_cells=platform_len,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=platform_height,
    )

    goals = np.zeros((NUM_GOALS, 2))
    goal_heights = np.ones((NUM_GOALS,)) * platform_height
    goals[0] = [platform_len - 1, mid_y]

    walls = []
    dis_x = platform_len
    for i in range(NUM_GOALS - 2):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        dis_x += rand_x
        if not cfg['apply_flat']:
            wall_h = np.random.randint(hurdle_height_min, hurdle_height_max)
            # IL: hf[dis_x-stone_len//2:dis_x+stone_len//2, :] = wall_h, then sides cleared to 0
            walls.append(dict(
                x_lo_cells=dis_x - stone_len // 2,
                x_hi_cells=dis_x + stone_len // 2,
                y_lo_cells=mid_y + rand_y - half_valid_width,
                y_hi_cells=mid_y + rand_y + half_valid_width,
                z_cells=wall_h,
            ))
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]

    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - 0.5 // HSCALE
    goals[-1] = [final_dis_x, mid_y]

    return dict(
        terrain='parkour_hurdle',
        difficulty=difficulty,
        meta=dict(
            horizontal_scale=HSCALE, vertical_scale=VSCALE,
            tile_size=list(TILE_SIZE), num_goals=NUM_GOALS,
            platform_len=PLATFORM_LEN, platform_height=PLATFORM_HEIGHT,
            mid_y_cells=mid_y, stone_len_cells=stone_len,
            half_valid_width_cells=half_valid_width,
            hurdle_height_range_cells=[hurdle_height_min, hurdle_height_max],
        ),
        spawn_platform=spawn_section,
        walls=walls,
        goals_cells=goals.tolist(),
        goal_heights_cells=goal_heights.tolist(),
    )


# =========================================================================
# parkour_step_terrain
# =========================================================================
def dump_step(difficulty: float):
    cfg = STEP_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    mid_y = length_pixels // 2

    step_h_m = eval(cfg['step_height_expr'], {'difficulty': difficulty})
    step_height = round(step_h_m / VSCALE)
    dis_x_min = round(cfg['x_range'][0] / HSCALE)
    dis_x_max = round(cfg['x_range'][1] / HSCALE)
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    platform_len = round(PLATFORM_LEN / HSCALE)
    platform_height = round(PLATFORM_HEIGHT / VSCALE)

    half_valid_width = round(np.random.uniform(cfg['half_valid_width'][0], cfg['half_valid_width'][1]) / HSCALE)

    spawn_section = dict(
        x_lo_cells=0, x_hi_cells=platform_len,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=platform_height,
    )

    goals = np.zeros((NUM_GOALS, 2))
    goal_heights = np.ones((NUM_GOALS,)) * platform_height
    goals[0] = [platform_len - round(1 / HSCALE), mid_y]

    num_stones = NUM_GOALS - 2
    steps = []
    dis_x = platform_len
    last_dis_x = dis_x
    stair_height = 0
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        rand_y = np.random.randint(dis_y_min, dis_y_max)
        if i < num_stones // 2:
            stair_height += step_height
        elif i > num_stones // 2:
            stair_height -= step_height

        # IL: hf[dis_x:dis_x+rand_x, :] = stair_height, then sides carved to 0 between last_dis_x..dis_x
        # Effective step pad = strip [dis_x, dis_x+rand_x] x central band at stair_height.
        # Section between last_dis_x and dis_x: pad covers only the strip from dis_x onward,
        # sides at z=0. Skip pad if stair_height == 0.
        steps.append(dict(
            x_lo_cells=dis_x,                # IL fills [dis_x : dis_x+rand_x]
            x_hi_cells=dis_x + rand_x,
            y_lo_cells=mid_y + rand_y - half_valid_width,
            y_hi_cells=mid_y + rand_y + half_valid_width,
            z_cells=stair_height,
        ))
        dis_x += rand_x
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
        goal_heights[i + 1] = stair_height

    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - 0.5 // HSCALE
    goals[-1] = [final_dis_x, mid_y]

    return dict(
        terrain='parkour_step',
        difficulty=difficulty,
        meta=dict(
            horizontal_scale=HSCALE, vertical_scale=VSCALE,
            tile_size=list(TILE_SIZE), num_goals=NUM_GOALS,
            platform_len=PLATFORM_LEN, platform_height=PLATFORM_HEIGHT,
            mid_y_cells=mid_y, step_height_cells=step_height,
            half_valid_width_cells=half_valid_width,
        ),
        spawn_platform=spawn_section,
        steps=steps,
        goals_cells=goals.tolist(),
        goal_heights_cells=goal_heights.tolist(),
    )


# =========================================================================
# parkour_terrain (tilted stones)
# =========================================================================
def dump_parkour(difficulty: float):
    cfg = PARKOUR_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    mid_y = length_pixels // 2

    pit_depth_cells = -round(np.random.uniform(cfg['pit_depth'][0], cfg['pit_depth'][1]) / VSCALE)

    stone_len_lo, stone_len_hi = eval(cfg['stone_len_expr'], {'difficulty': difficulty})
    stone_len_m = np.random.uniform(stone_len_lo, stone_len_hi)
    stone_len_m = 2 * round(stone_len_m / 2.0, 1)
    stone_len = round(stone_len_m / HSCALE)

    x_range = eval(cfg['x_range_expr'], {'difficulty': difficulty})
    y_range = eval(cfg['y_range_expr'], {'difficulty': difficulty})
    dis_x_min = stone_len + round(x_range[0] / HSCALE)
    dis_x_max = stone_len + round(x_range[1] / HSCALE)
    dis_y_min = round(y_range[0] / HSCALE)
    dis_y_max = round(y_range[1] / HSCALE)

    platform_len = round(PLATFORM_LEN / HSCALE)
    platform_height = round(PLATFORM_HEIGHT / VSCALE)

    stone_width = round(cfg['stone_width'] / HSCALE)
    last_stone_len = round(cfg['last_stone_len'] / HSCALE)

    incline_height_m = eval(cfg['incline_height_expr'], {'difficulty': difficulty})
    last_incline_height_m = eval(
        cfg['last_incline_height_expr'],
        {'difficulty': difficulty, 'incline_height': incline_height_m},
    )
    incline_height = round(incline_height_m / VSCALE)
    last_incline_height = round(last_incline_height_m / VSCALE)

    spawn_section = dict(
        x_lo_cells=0, x_hi_cells=platform_len,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=platform_height,
    )

    dis_x = platform_len - np.random.randint(dis_x_min, dis_x_max) + stone_len // 2
    goals = np.zeros((NUM_GOALS, 2))
    goal_heights = np.ones((NUM_GOALS,)) * platform_height
    goals[0] = [platform_len - stone_len // 2, mid_y]
    left_right_flag = np.random.randint(0, 2)
    dis_z = 0
    num_stones = NUM_GOALS - 2

    stones = []
    for i in range(num_stones):
        dis_x += np.random.randint(dis_x_min, dis_x_max)
        pos_neg = round(2 * (left_right_flag - 0.5))
        dis_y = mid_y + pos_neg * np.random.randint(dis_y_min, dis_y_max)
        if i == num_stones - 1:
            dis_x += last_stone_len // 4
            this_stone_len = last_stone_len
            this_ih = last_incline_height
        else:
            this_stone_len = stone_len
            this_ih = incline_height
        stones.append(dict(
            x_lo_cells=dis_x - this_stone_len // 2,
            x_hi_cells=dis_x + this_stone_len // 2,
            y_lo_cells=dis_y - stone_width // 2,
            y_hi_cells=dis_y + stone_width // 2,
            stone_len_cells=this_stone_len,
            stone_width_cells=stone_width,
            incline_height_cells=this_ih,
            pos_neg=int(pos_neg),
            z_offset_cells=int(dis_z),
            is_last=(i == num_stones - 1),
        ))
        # IL: goal_heights[i+1] = np.mean(heights.astype(int))  where heights is the linspace tile
        # For our purposes (non-rasterized primitive), mean = 0 (linspace -ih..+ih * pos_neg has zero mean
        # before astype(int) truncation). Approximate with z_offset.
        goals[i + 1] = [dis_x, dis_y]
        goal_heights[i + 1] = dis_z

        left_right_flag = 1 - left_right_flag

    final_dis_x = dis_x + 2 * np.random.randint(dis_x_min, dis_x_max)
    final_platform_start = dis_x + last_stone_len // 2 + round(0.05 // HSCALE)
    end_landing = dict(
        x_lo_cells=final_platform_start, x_hi_cells=width_pixels,
        y_lo_cells=0, y_hi_cells=length_pixels,
        z_cells=platform_height,
    )
    goals[-1] = [final_dis_x, mid_y]

    return dict(
        terrain='parkour',
        difficulty=difficulty,
        meta=dict(
            horizontal_scale=HSCALE, vertical_scale=VSCALE,
            tile_size=list(TILE_SIZE), num_goals=NUM_GOALS,
            platform_len=PLATFORM_LEN, platform_height=PLATFORM_HEIGHT,
            mid_y_cells=mid_y, stone_len_cells=stone_len,
            stone_width_cells=stone_width, last_stone_len_cells=last_stone_len,
            incline_height_cells=incline_height,
            last_incline_height_cells=last_incline_height,
            pit_depth_cells=pit_depth_cells,
        ),
        pit_floor=dict(
            x_lo_cells=0, x_hi_cells=width_pixels,
            y_lo_cells=0, y_hi_cells=length_pixels,
            z_cells=pit_depth_cells,
        ),
        spawn_platform=spawn_section,
        stones=stones,
        end_landing=end_landing,
        goals_cells=goals.tolist(),
        goal_heights_cells=goal_heights.tolist(),
    )


# =========================================================================
# Main
# =========================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--difficulty', type=float, default=0.6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--hscale', type=float, default=0.08,
                   help='horizontal_scale (m/cell). Teacher cfg uses 0.08, student cfg uses 0.10.')
    p.add_argument('--out_dir', default='sim2sim/artifacts/terrain_dumps')
    p.add_argument('--tag', type=str, default=None,
                   help='Optional filename suffix (e.g. h0.10). Default: h<hscale>')
    args = p.parse_args()

    # Patch the module-level HSCALE used by all dump_* functions.
    global HSCALE
    HSCALE = args.hscale

    os.makedirs(args.out_dir, exist_ok=True)

    dumpers = [
        ('parkour', dump_parkour),
        ('parkour_hurdle', dump_hurdle),
        ('parkour_step', dump_step),
        ('parkour_gap', dump_gap),
    ]

    tag = args.tag if args.tag is not None else f'h{args.hscale}'

    for name, fn in dumpers:
        np.random.seed(args.seed)
        data = fn(args.difficulty)
        # Add deploy_mujoco-compatible world-frame fields.
        goals_xy = [
            [c[0] * HSCALE - TILE_SIZE[0] / 2, c[1] * HSCALE - TILE_SIZE[1] / 2]
            for c in data['goals_cells']
        ]
        # Spawn at -tile_x/2 + 1 m on x, y=0, z=0.42 (matches existing terrain_hfields/*.json convention).
        spawn_xyz = [-TILE_SIZE[0] / 2 + 1.0, 0.0, 0.42]
        data['goals_xy'] = goals_xy
        data['spawn_xyz'] = spawn_xyz
        out = Path(args.out_dir) / f'{name}_d{args.difficulty}_seed{args.seed}_{tag}.json'
        with open(out, 'w') as f:
            json.dump(data, f, indent=2)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
