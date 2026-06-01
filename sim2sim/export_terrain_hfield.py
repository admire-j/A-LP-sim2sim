"""Export IsaacLab parkour sub-terrain heightfields as PNG + JSON for MuJoCo <hfield>.

Re-implementation of the generator logic in pure numpy (no IsaacLab dependency)
because IsaacLab's terrain modules transitively pull in omni.log (requires SimApp).

Source of truth (verbatim ported):
  parkour_isaaclab/terrains/extreme_parkour/extreme_parkour_terrians.py
  parkour_isaaclab/terrains/extreme_parkour/config/parkour.py
  parkour_isaaclab/terrains/utils.py (parkour_field_to_mesh wrapper)

Output:
  sim2sim/assets/terrain_hfields/<terrain>_d<diff>.png   uint8 grayscale, MuJoCo hfield-compatible
  sim2sim/assets/terrain_hfields/<terrain>_d<diff>.json  size, scales, goals, spawn

Usage:
    python sim2sim/export_terrain_hfield.py --difficulty 0.6
"""
from __future__ import annotations
import os
import json
import argparse
import numpy as np
from PIL import Image
from scipy import interpolate

# ---- IsaacLab cfg constants (from config/parkour.py + parkour_terrain_generator_cfg.py) ----
HSCALE = 0.08          # horizontal_scale
VSCALE = 0.005         # vertical_scale
TILE_SIZE = (16.0, 4.0)  # (size_x, size_y) in meters
NUM_GOALS = 8
PLATFORM_LEN = 2.5
PLATFORM_HEIGHT = 0.0  # at z=0
PIT_DEPTH = (0.2, 1.0)
GAP_DEPTH = (0.2, 1.0)

# Roughness (base ExtremeParkourRoughTerrainCfg)
NOISE_RANGE = (0.02, 0.06)
NOISE_STEP = 0.005
DOWNSAMPLED_SCALE = 0.075
PAD_WIDTH = 0.1
PAD_HEIGHT = 0.0

# Per-subterrain cfg (from parkour.py overrides + class defaults)
# y_range inherited from base RoughTerrainCfg = (-0.4, 0.4) for gap/hurdle/step.
# parkour overrides y_range as STRING expression.
GAP_CFG = dict(x_range=(0.8, 1.5), y_range=(-0.4, 0.4), half_valid_width=(0.6, 1.2),
               gap_size_expr='0.1 + 0.7*difficulty', apply_flat=False, apply_roughness=True)
HURDLE_CFG = dict(x_range=(1.2, 2.2), y_range=(-0.4, 0.4), half_valid_width=(0.4, 0.8),
                  hurdle_height_range_expr='0.1+0.1*difficulty, 0.15+0.25*difficulty',
                  stone_len_expr='0.1 + 0.3*difficulty', apply_flat=False, apply_roughness=True)
STEP_CFG = dict(x_range=(0.3, 1.5), y_range=(-0.4, 0.4), half_valid_width=(0.5, 1.0),
                step_height_expr='0.1 + 0.35*difficulty', apply_roughness=True)
PARKOUR_CFG = dict(x_range_expr='-0.1, 0.1+0.3*difficulty',
                   y_range_expr='0.2, 0.3+0.1*difficulty',
                   stone_len_expr='0.9 - 0.3*difficulty, 1 - 0.2*difficulty',
                   incline_height_expr='0.25*difficulty',
                   last_incline_height_expr='incline_height + 0.1 - 0.1*difficulty',
                   stone_width=1.0, last_stone_len=1.6, apply_roughness=True)


def _padding_height_field_raw(hf: np.ndarray) -> np.ndarray:
    """Port of padding_height_field_raw (utils-side helper). pad_width 1px → 0."""
    pad_w = int(PAD_WIDTH // HSCALE)
    pad_h = int(PAD_HEIGHT // VSCALE)
    hf[:, :pad_w] = pad_h
    hf[:, -pad_w:] = pad_h
    hf[:pad_w, :] = pad_h
    hf[-pad_w:, :] = pad_h
    return np.rint(hf).astype(np.int16)


def _random_uniform_terrain(difficulty: float, hf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Port of random_uniform_terrain (extreme_parkour_terrians.py:29-63).

    Adds spline-interpolated random noise to the heightfield. At difficulty 0.6,
    noise spans ~[-0.02, 0.044] m on a downsampled grid then upsampled back.
    """
    width_pixels, length_pixels = hf.shape
    # Downsampled grid (independent of width_pixels/length_pixels because TILE_SIZE in meters):
    width_down = int(TILE_SIZE[0] / DOWNSAMPLED_SCALE)
    length_down = int(TILE_SIZE[1] / DOWNSAMPLED_SCALE)

    max_height = (NOISE_RANGE[1] - NOISE_RANGE[0]) * difficulty + NOISE_RANGE[0]
    h_min = int(-NOISE_RANGE[0] / VSCALE)
    h_max = int(max_height / VSCALE)
    h_step = int(NOISE_STEP / VSCALE)
    height_range = np.arange(h_min, h_max + h_step, h_step)

    hf_down = rng.choice(height_range, size=(width_down, length_down))
    # Coordinate system arbitrary as long as both grids share it (per IsaacLab source).
    x = np.linspace(0, TILE_SIZE[0] * HSCALE, width_down)
    y = np.linspace(0, TILE_SIZE[1] * HSCALE, length_down)
    func = interpolate.RectBivariateSpline(x, y, hf_down)
    x_up = np.linspace(0, TILE_SIZE[0] * HSCALE, width_pixels)
    y_up = np.linspace(0, TILE_SIZE[1] * HSCALE, length_pixels)
    z_up = func(x_up, y_up)
    z_up = np.rint(z_up).astype(np.int16)
    return hf + z_up


_DISABLE_ROUGHNESS = False  # toggled via --no_roughness CLI flag


def convert_height_field_to_mesh(height_field: np.ndarray, hscale: float, vscale: float,
                                 slope_threshold: float | None = 1.5):
    """Port of IsaacLab utils.convert_height_field_to_mesh. Returns (vertices, triangles).

    With slope_threshold=1.5, vertical walls are preserved as sharp edges (vertices on
    either side of a steep height step are nudged to the same x/y, creating a vertical
    triangle face instead of a slanted one).
    """
    num_rows, num_cols = height_field.shape
    y = np.linspace(0, (num_cols - 1) * hscale, num_cols)
    x = np.linspace(0, (num_rows - 1) * hscale, num_rows)
    yy, xx = np.meshgrid(y, x)
    hf = height_field.copy()
    if slope_threshold is not None:
        thr = slope_threshold * hscale / vscale
        move_x = np.zeros((num_rows, num_cols))
        move_y = np.zeros((num_rows, num_cols))
        move_corners = np.zeros((num_rows, num_cols))
        move_x[: num_rows - 1, :] += hf[1:num_rows, :] - hf[: num_rows - 1, :] > thr
        move_x[1:num_rows, :] -= hf[: num_rows - 1, :] - hf[1:num_rows, :] > thr
        move_y[:, : num_cols - 1] += hf[:, 1:num_cols] - hf[:, : num_cols - 1] > thr
        move_y[:, 1:num_cols] -= hf[:, : num_cols - 1] - hf[:, 1:num_cols] > thr
        move_corners[: num_rows - 1, : num_cols - 1] += (
            hf[1:num_rows, 1:num_cols] - hf[: num_rows - 1, : num_cols - 1] > thr
        )
        move_corners[1:num_rows, 1:num_cols] -= (
            hf[: num_rows - 1, : num_cols - 1] - hf[1:num_rows, 1:num_cols] > thr
        )
        xx += (move_x + move_corners * (move_x == 0)) * hscale
        yy += (move_y + move_corners * (move_y == 0)) * hscale

    verts = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    verts[:, 0] = xx.flatten()
    verts[:, 1] = yy.flatten()
    verts[:, 2] = hf.flatten() * vscale
    tris = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        tris[start:stop:2, 0] = ind0
        tris[start:stop:2, 1] = ind3
        tris[start:stop:2, 2] = ind1
        tris[start + 1:stop:2, 0] = ind0
        tris[start + 1:stop:2, 1] = ind2
        tris[start + 1:stop:2, 2] = ind3
    return verts, tris


def write_stl_binary(path: str, vertices: np.ndarray, triangles: np.ndarray):
    """Write binary STL. Triangle normals computed from vertex order (right-hand rule)."""
    n_tri = triangles.shape[0]
    v = vertices[triangles]  # (n_tri, 3, 3)
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    n = np.cross(e1, e2)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    n = (n / norm).astype(np.float32)
    with open(path, 'wb') as f:
        f.write(b'\0' * 80)  # header
        f.write(np.array([n_tri], dtype=np.uint32).tobytes())
        rec = np.zeros(n_tri, dtype=[
            ('n', np.float32, 3), ('v0', np.float32, 3),
            ('v1', np.float32, 3), ('v2', np.float32, 3),
            ('attr', np.uint16),
        ])
        rec['n'] = n
        rec['v0'] = v[:, 0]
        rec['v1'] = v[:, 1]
        rec['v2'] = v[:, 2]
        f.write(rec.tobytes())


def _post_process(hf: np.ndarray, difficulty: float, apply_roughness: bool, rng: np.random.Generator) -> np.ndarray:
    """Run padding then optional roughness. Mirrors order in IsaacLab inner generator."""
    hf = _padding_height_field_raw(hf)
    if apply_roughness and not _DISABLE_ROUGHNESS:
        hf = _random_uniform_terrain(difficulty, hf, rng)
    return hf


def _parkour_gap(difficulty: float, rng: np.random.Generator):
    """Port of parkour_gap_terrain (extreme_parkour_terrians.py:66-115)."""
    cfg = GAP_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    hf = np.zeros((width_pixels, length_pixels), dtype=np.int32)
    mid_y = length_pixels // 2
    gap_size = round(eval(cfg['gap_size_expr'], {'difficulty': difficulty}) / HSCALE)
    dis_x_min = round(cfg['x_range'][0] / HSCALE) + gap_size
    dis_x_max = round(cfg['x_range'][1] / HSCALE) + gap_size
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    plat_len = round(PLATFORM_LEN / HSCALE)
    plat_h = round(PLATFORM_HEIGHT / VSCALE)
    hf[0:plat_len, :] = plat_h
    gap_depth = -round(rng.uniform(*GAP_DEPTH) / VSCALE)
    half_valid = round(rng.uniform(*cfg['half_valid_width']) / HSCALE)
    goals = np.zeros((NUM_GOALS, 2)); goal_h = np.ones(NUM_GOALS) * plat_h
    goals[0] = [plat_len - 1, mid_y]
    dis_x = plat_len; last_dis_x = dis_x
    for i in range(NUM_GOALS - 2):
        rand_x = rng.integers(dis_x_min, dis_x_max)
        dis_x += rand_x
        rand_y = rng.integers(dis_y_min, dis_y_max)
        if not cfg['apply_flat']:
            hf[dis_x - gap_size // 2: dis_x + gap_size // 2, :] = gap_depth
        hf[last_dis_x:dis_x, :mid_y + rand_y - half_valid] = gap_depth
        hf[last_dis_x:dis_x, mid_y + rand_y + half_valid:] = gap_depth
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + rng.integers(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - int(0.5 / HSCALE)
    goals[-1] = [final_dis_x, mid_y]
    hf = _post_process(hf, difficulty, cfg['apply_roughness'], rng)
    return hf, goals * HSCALE, goal_h * VSCALE


def _parkour_hurdle(difficulty: float, rng: np.random.Generator):
    """Port of parkour_hurdle_terrain (lines 118-168)."""
    cfg = HURDLE_CFG
    stone_len = round(eval(cfg['stone_len_expr'], {'difficulty': difficulty}) / HSCALE)
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    hf = np.zeros((width_pixels, length_pixels), dtype=np.int32)
    mid_y = length_pixels // 2
    dis_x_min = round(cfg['x_range'][0] / HSCALE)
    dis_x_max = round(cfg['x_range'][1] / HSCALE)
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    half_valid = round(rng.uniform(*cfg['half_valid_width']) / HSCALE)
    h_lo, h_hi = eval(f"({cfg['hurdle_height_range_expr']})", {'difficulty': difficulty})
    h_max = round(h_hi / VSCALE); h_min = round(h_lo / VSCALE)
    plat_len = round(PLATFORM_LEN / HSCALE)
    plat_h = round(PLATFORM_HEIGHT / VSCALE)
    hf[0:plat_len, :] = plat_h
    dis_x = plat_len
    goals = np.zeros((NUM_GOALS, 2)); goal_h = np.ones(NUM_GOALS) * plat_h
    goals[0] = [plat_len - 1, mid_y]
    for i in range(NUM_GOALS - 2):
        rand_x = rng.integers(dis_x_min, dis_x_max)
        rand_y = rng.integers(dis_y_min, dis_y_max)
        dis_x += rand_x
        if not cfg['apply_flat']:
            h = rng.integers(h_min, h_max)
            hf[dis_x - stone_len // 2: dis_x + stone_len // 2, :] = h
            hf[dis_x - stone_len // 2: dis_x + stone_len // 2, :mid_y + rand_y - half_valid] = 0
            hf[dis_x - stone_len // 2: dis_x + stone_len // 2, mid_y + rand_y + half_valid:] = 0
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + rng.integers(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - int(0.5 / HSCALE)
    goals[-1] = [final_dis_x, mid_y]
    hf = _post_process(hf, difficulty, cfg['apply_roughness'], rng)
    return hf, goals * HSCALE, goal_h * VSCALE


def _parkour_step(difficulty: float, rng: np.random.Generator):
    """Port of parkour_step_terrain (lines 172-227).

    NOTE: source returns goal_heights raw int (NOT * VSCALE) — line 227 differs from
    other generators. Faithfully preserved here so the policy sees same training values.
    """
    cfg = STEP_CFG
    step_h_m = eval(cfg['step_height_expr'], {'difficulty': difficulty})
    step_h = round(step_h_m / VSCALE)
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    hf = np.zeros((width_pixels, length_pixels), dtype=np.int32)
    mid_y = length_pixels // 2
    dis_x_min = round(cfg['x_range'][0] / HSCALE)
    dis_x_max = round(cfg['x_range'][1] / HSCALE)
    dis_y_min = round(cfg['y_range'][0] / HSCALE)
    dis_y_max = round(cfg['y_range'][1] / HSCALE)
    half_valid = round(rng.uniform(*cfg['half_valid_width']) / HSCALE)
    plat_len = round(PLATFORM_LEN / HSCALE)
    plat_h = round(PLATFORM_HEIGHT / VSCALE)
    hf[0:plat_len, :] = plat_h
    dis_x = plat_len; last_dis_x = dis_x
    stair_h = 0
    goals = np.zeros((NUM_GOALS, 2))
    goals[0] = [plat_len - round(1 / HSCALE), mid_y]
    goal_h = np.ones(NUM_GOALS) * plat_h
    n_stones = NUM_GOALS - 2
    for i in range(n_stones):
        rand_x = rng.integers(dis_x_min, dis_x_max)
        rand_y = rng.integers(dis_y_min, dis_y_max)
        if i < n_stones // 2:
            stair_h += step_h
        elif i > n_stones // 2:
            stair_h -= step_h
        hf[dis_x: dis_x + rand_x, :] = stair_h
        dis_x += rand_x
        hf[last_dis_x:dis_x, :mid_y + rand_y - half_valid] = 0
        hf[last_dis_x:dis_x, mid_y + rand_y + half_valid:] = 0
        last_dis_x = dis_x
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
        goal_h[i + 1] = stair_h
    final_dis_x = dis_x + rng.integers(dis_x_min, dis_x_max)
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - int(0.5 / HSCALE)
    goals[-1] = [final_dis_x, mid_y]
    hf = _post_process(hf, difficulty, cfg['apply_roughness'], rng)
    return hf, goals * HSCALE, goal_h  # goal_h NOT scaled by VSCALE — matches IsaacLab line 227


def _parkour(difficulty: float, rng: np.random.Generator):
    """Port of parkour_terrain (lines 230-294).

    Final landing platform written over pit (lines 286-288 of source) is critical —
    earlier port omitted both `2*` on final_dis_x and the trailing platform fill.
    """
    cfg = PARKOUR_CFG
    width_pixels = int(TILE_SIZE[0] / HSCALE)
    length_pixels = int(TILE_SIZE[1] / HSCALE)
    hf = np.zeros((width_pixels, length_pixels), dtype=np.int32)
    pit_d = round(rng.uniform(*PIT_DEPTH) / VSCALE)
    hf[:] = -pit_d
    mid_y = length_pixels // 2
    sl_lo, sl_hi = eval(f"({cfg['stone_len_expr']})", {'difficulty': difficulty})
    stone_len_m = rng.uniform(sl_lo, sl_hi)
    stone_len_m = 2 * round(stone_len_m / 2.0, 1)
    stone_len = round(stone_len_m / HSCALE)
    x_lo, x_hi = eval(f"({cfg['x_range_expr']})", {'difficulty': difficulty})
    y_lo, y_hi = eval(f"({cfg['y_range_expr']})", {'difficulty': difficulty})
    dis_x_min = stone_len + round(x_lo / HSCALE)
    dis_x_max = stone_len + round(x_hi / HSCALE)
    dis_y_min = round(y_lo / HSCALE)
    dis_y_max = round(y_hi / HSCALE)
    plat_len = round(PLATFORM_LEN / HSCALE)
    plat_h = round(PLATFORM_HEIGHT / VSCALE)
    hf[0:plat_len, :] = plat_h
    stone_w = round(cfg['stone_width'] / HSCALE)
    last_sl = round(cfg['last_stone_len'] / HSCALE)
    incl_h_m = eval(cfg['incline_height_expr'], {'difficulty': difficulty})
    last_incl_h_m = eval(cfg['last_incline_height_expr'],
                        {'difficulty': difficulty, 'incline_height': incl_h_m})
    incl_h = round(incl_h_m / VSCALE)
    last_incl_h = round(last_incl_h_m / VSCALE)
    dis_x = plat_len - rng.integers(dis_x_min, dis_x_max) + stone_len // 2
    goals = np.zeros((NUM_GOALS, 2)); goal_h = np.ones(NUM_GOALS) * plat_h
    goals[0] = [plat_len - stone_len // 2, mid_y]
    lr_flag = rng.integers(0, 2); dis_z = 0
    n_stones = NUM_GOALS - 2
    for i in range(n_stones):
        dis_x += rng.integers(dis_x_min, dis_x_max)
        pos_neg = round(2 * (lr_flag - 0.5))
        dis_y = mid_y + pos_neg * rng.integers(dis_y_min, dis_y_max)
        if i == n_stones - 1:
            dis_x += last_sl // 4
            heights = np.tile(np.linspace(-last_incl_h, last_incl_h, stone_w), (last_sl, 1)) * pos_neg
            hf[dis_x - last_sl // 2: dis_x + last_sl // 2, dis_y - stone_w // 2: dis_y + stone_w // 2] = heights.astype(int) + dis_z
        else:
            heights = np.tile(np.linspace(-incl_h, incl_h, stone_w), (stone_len, 1)) * pos_neg
            hf[dis_x - stone_len // 2: dis_x + stone_len // 2, dis_y - stone_w // 2: dis_y + stone_w // 2] = heights.astype(int) + dis_z
        goals[i + 1] = [dis_x, dis_y]
        goal_h[i + 1] = float(np.mean(heights.astype(int)))
        lr_flag = 1 - lr_flag
    # IsaacLab: 2x on final_dis_x + write trailing platform.
    final_dis_x = dis_x + 2 * rng.integers(dis_x_min, dis_x_max)
    final_platform_start = dis_x + last_sl // 2 + round(0.05 // HSCALE)
    hf[final_platform_start:, :] = plat_h
    if final_dis_x > width_pixels:
        final_dis_x = width_pixels - int(0.5 / HSCALE)
    goals[-1] = [final_dis_x, mid_y]
    hf = _post_process(hf, difficulty, cfg['apply_roughness'], rng)
    return hf, goals * HSCALE, goal_h * VSCALE


GENERATORS = {
    'parkour_gap': _parkour_gap,
    'parkour_hurdle': _parkour_hurdle,
    'parkour_step': _parkour_step,
    'parkour': _parkour,
}


def export_one(name: str, difficulty: float, seed: int, out_dir: str):
    fn = GENERATORS[name]
    rng = np.random.default_rng(seed)
    hf, goals, goal_h = fn(difficulty, rng)

    hf_m = hf.astype(np.float32) * VSCALE
    z_min = float(hf_m.min())
    z_max = float(hf_m.max())

    if z_max > z_min:
        hf_u8 = ((hf_m - z_min) / (z_max - z_min) * 255.0).astype(np.uint8)
    else:
        hf_u8 = np.zeros_like(hf_m, dtype=np.uint8)
    hf_img = hf_u8.T  # MuJoCo PNG: rows=ny, cols=nx
    img = Image.fromarray(hf_img, mode='L')

    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{name}_d{difficulty:.1f}.png")
    json_path = os.path.join(out_dir, f"{name}_d{difficulty:.1f}.json")
    stl_path = os.path.join(out_dir, f"{name}_d{difficulty:.1f}.stl")
    img.save(png_path)

    # Generate trimesh for raycast (matches IsaacLab geometry pixel-perfect with
    # slope_threshold=1.5 from ParkourTerrainGeneratorCfg). Recenter mesh to tile-centered
    # frame so MJ can place geom at world (0,0).
    verts, tris = convert_height_field_to_mesh(hf, HSCALE, VSCALE, slope_threshold=1.5)
    verts[:, 0] -= TILE_SIZE[0] / 2.0
    verts[:, 1] -= TILE_SIZE[1] / 2.0
    write_stl_binary(stl_path, verts, tris)

    radius_x = TILE_SIZE[0] / 2.0
    radius_y = TILE_SIZE[1] / 2.0
    elevation = z_max - z_min
    base_z = z_min

    # Match IsaacLab reset_root_state: spawn_x = env_origin_x - (size[1] + offset)
    # env_origin = tile center → in centered frame env_origin_x=0; offset=3.0 from
    # parkour_mdp_cfg.py:264; size[1]=4 (y-dim). So spawn_x = -(4 + 3) = -7.0.
    spawn_x = -(TILE_SIZE[1] + 3.0)
    spawn_xyz = [spawn_x, 0.0, 0.42]

    metadata = dict(
        terrain_name=name,
        difficulty=difficulty,
        seed=seed,
        size_xy=list(TILE_SIZE),
        horizontal_scale=HSCALE,
        vertical_scale=VSCALE,
        z_min=z_min, z_max=z_max,
        elevation=elevation, base_z=base_z,
        radius_x=radius_x, radius_y=radius_y,
        png_shape=list(hf_img.shape),
        goals_xy=[(float(g[0] - TILE_SIZE[0]/2), float(g[1] - TILE_SIZE[1]/2)) for g in goals],
        goal_heights=[float(h) for h in goal_h],
        spawn_xyz=spawn_xyz,
        stl_path=os.path.basename(stl_path),
        n_vertices=int(verts.shape[0]),
        n_triangles=int(tris.shape[0]),
    )
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"[export] {name} d={difficulty:.1f}: png={png_path}")
    print(f"           shape={hf_img.shape}, z range=[{z_min:.3f}, {z_max:.3f}]m")
    print(f"           {NUM_GOALS} goals, x range=[{min(g[0] for g in metadata['goals_xy']):+.2f}, {max(g[0] for g in metadata['goals_xy']):+.2f}]")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--difficulty', type=float, default=0.6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', default='sim2sim/assets/terrain_hfields')
    p.add_argument('--terrain', default='all',
                   choices=['all', 'parkour_gap', 'parkour_hurdle', 'parkour_step', 'parkour'])
    p.add_argument('--no_roughness', action='store_true', help='Skip apply_roughness noise (debug)')
    args = p.parse_args()
    if args.no_roughness:
        _DISABLE_ROUGHNESS = True
        globals()['_DISABLE_ROUGHNESS'] = True
    targets = list(GENERATORS.keys()) if args.terrain == 'all' else [args.terrain]
    for t in targets:
        export_one(t, args.difficulty, args.seed, args.out_dir)
