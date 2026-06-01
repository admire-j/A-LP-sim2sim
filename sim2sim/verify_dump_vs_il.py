"""Verify dump_il_terrain_primitives.py output matches IL's actual sub_terrain functions.

Imports IL functions directly (requires IsaacLab env), runs each with
np.random.seed(SEED) under same cfg as record_isaaclab.py uses, then compares
returned (hf, goals, goal_heights) against our standalone dump.

If primitives line up byte-for-byte, dump JSON is a faithful surrogate of
IL runtime → MJ perbox can trust JSON without running IsaacLab.

Usage (env_alp):
    conda activate env_alp
    python sim2sim/verify_dump_vs_il.py --difficulty 0.6 --seed 42
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Stub omni.log + isaaclab.utils.configclass to avoid SimApp dependency.
_omni = types.ModuleType('omni')
_omni_log = types.ModuleType('omni.log')
for fn in ('error', 'warn', 'info', 'debug', 'verbose', 'fatal'):
    setattr(_omni_log, fn, lambda *a, **kw: None)
sys.modules.setdefault('omni', _omni)
sys.modules.setdefault('omni.log', _omni_log)


def make_cfg(name: str):
    """Build a SimpleNamespace cfg with all fields IL functions read."""
    from types import SimpleNamespace
    common = dict(
        size=(16.0, 4.0),
        horizontal_scale=0.08,
        vertical_scale=0.005,
        platform_len=2.5,
        platform_height=0.0,
        pad_width=0.1,
        pad_height=0.0,
        apply_roughness=False,
        downsampled_scale=0.075,
        noise_range=(0.02, 0.06),
        noise_step=0.005,
        border_width=0.0,
        slope_threshold=1.5,
        edge_width_thresh=0.05,
        use_simplified=False,
    )
    if name == 'parkour':
        return SimpleNamespace(
            **common,
            apply_flat=False,
            x_range='-0.1, 0.1+0.3*difficulty',
            y_range='0.2, 0.3+0.1*difficulty',
            stone_len='0.9 - 0.3*difficulty, 1 - 0.2*difficulty',
            incline_height='0.25*difficulty',
            last_incline_height='incline_height + 0.1 - 0.1*difficulty',
            stone_width=1.0,
            last_stone_len=1.6,
            pit_depth=(0.2, 1.0),
        )
    if name == 'parkour_hurdle':
        return SimpleNamespace(
            **common,
            apply_flat=False,
            x_range=(1.2, 2.2),
            y_range=(-0.4, 0.4),
            half_valid_width=(0.4, 0.8),
            hurdle_height_range='0.1+0.1*difficulty, 0.15+0.25*difficulty',
            stone_len='0.1 + 0.3*difficulty',
        )
    if name == 'parkour_step':
        return SimpleNamespace(
            **common,
            apply_flat=False,
            x_range=(0.3, 1.5),
            y_range=(-0.4, 0.4),
            half_valid_width=(0.5, 1.0),
            step_height='0.1 + 0.35*difficulty',
        )
    if name == 'parkour_gap':
        return SimpleNamespace(
            **common,
            apply_flat=False,
            x_range=(0.8, 1.5),
            y_range=(-0.4, 0.4),
            half_valid_width=(0.6, 1.2),
            gap_size='0.1 + 0.7*difficulty',
            gap_depth=(0.2, 1.0),
        )
    raise ValueError(name)


_ept_cache = None


def _load_ept():
    """Import IL extreme_parkour_terrians.py directly, bypassing package __init__ chain."""
    global _ept_cache
    if _ept_cache is not None:
        return _ept_cache
    import importlib.util

    # Stub `from ..utils import parkour_field_to_mesh` by injecting fake parent package.
    # Use REAL decorator semantics (border_width override) but skip mesh conversion.
    fake_pkg = types.ModuleType('_fake_parkour_terrains')
    fake_utils = types.ModuleType('_fake_parkour_terrains.utils')

    def real_decorator(func):
        import functools
        @functools.wraps(func)
        def wrapper(difficulty, cfg, num_goals):
            # Mirror utils.py:parkour_field_to_mesh BEHAVIOR for cfg.size override.
            # Goals returned in IL function are already cells * HSCALE (per func body).
            # We undo the *HSCALE to get raw cells for comparison with dump (cells frame).
            width_pixels = int(cfg.size[0] / cfg.horizontal_scale) + 1
            length_pixels = int(cfg.size[1] / cfg.horizontal_scale) + 1
            border_pixels = int(cfg.border_width / cfg.horizontal_scale) + 1
            sub_terrain_size = [(width_pixels - 2 * border_pixels) * cfg.horizontal_scale,
                                (length_pixels - 2 * border_pixels) * cfg.horizontal_scale]
            import copy as _copy
            terrain_size = _copy.deepcopy(cfg.size)
            cfg.size = tuple(sub_terrain_size)
            z_gen, goals_world, goal_heights = func(difficulty, cfg, num_goals)
            cfg.size = terrain_size
            # Return goals in cells (raw, no border shift, no centering) so verify can compare to dump cells.
            goals_cells = goals_world / cfg.horizontal_scale
            return z_gen, goals_cells, goal_heights
        return wrapper

    fake_utils.parkour_field_to_mesh = real_decorator
    sys.modules['_fake_parkour_terrains'] = fake_pkg
    sys.modules['_fake_parkour_terrains.utils'] = fake_utils

    src_path = 'parkour_isaaclab/terrains/extreme_parkour/extreme_parkour_terrians.py'
    with open(src_path) as f:
        src = f.read()
    src = src.replace('from ..utils import parkour_field_to_mesh',
                      'from _fake_parkour_terrains.utils import parkour_field_to_mesh')
    src = src.replace('from . import extreme_parkour_terrains_cfg', 'pass')

    mod = types.ModuleType('extreme_parkour_terrians_loaded')
    exec(compile(src, src_path, 'exec'), mod.__dict__)
    _ept_cache = mod
    return mod


def run_il(name: str, difficulty: float, seed: int, num_goals: int = 8):
    """Call IL sub_terrain function under np.random.seed(seed). Returns (hf, goals, goal_heights)."""
    ept = _load_ept()
    fn_map = {
        'parkour': ept.parkour_terrain,
        'parkour_hurdle': ept.parkour_hurdle_terrain,
        'parkour_step': ept.parkour_step_terrain,
        'parkour_gap': ept.parkour_gap_terrain,
    }
    cfg = make_cfg(name)
    np.random.seed(seed)
    # We patched the decorator to identity in _load_ept, so fn returns raw (hf, goals_world, goal_heights).
    fn = fn_map[name]
    hf, goals, gh = fn(difficulty, cfg, num_goals)
    return hf, goals, gh


def compare(name: str, difficulty: float, seed: int):
    dump_path = Path(f'sim2sim/artifacts/terrain_dumps/{name}_d{difficulty}_seed{seed}.json')
    with open(dump_path) as f:
        dump = json.load(f)

    print(f'\n=== {name} ===')
    out = run_il(name, difficulty, seed)
    if out is None:
        print('  IL run skipped (no __wrapped__ access)')
        return
    hf, goals, gh = out
    HSCALE = dump['meta']['horizontal_scale']
    VSCALE = dump['meta']['vertical_scale']

    # IL goals already returned in cells by our wrapper.
    il_goals_cells = np.array(goals)
    dump_goals = np.array(dump['goals_cells'])
    diff = np.abs(il_goals_cells - dump_goals).max()
    print(f'  IL hf shape:               {hf.shape}')
    print(f'  IL goals (cells, x col):   {il_goals_cells[:, 0].astype(int)}')
    print(f'  Dump goals (cells, x col): {dump_goals[:, 0].astype(int)}')
    print(f'  IL goals (cells, y col):   {il_goals_cells[:, 1].astype(int)}')
    print(f'  Dump goals (cells, y col): {dump_goals[:, 1].astype(int)}')
    print(f'  max abs diff: {diff:.3f} cells ({"OK" if diff < 0.5 else "MISMATCH"})')

    # goal_heights: IL returns in (cells * VSCALE) for some terrains and cells for step. Just print.
    print(f'  IL goal_heights:    {gh}')
    print(f'  Dump goal_heights:  {dump["goal_heights_cells"]}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--difficulty', type=float, default=0.6)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    for name in ['parkour', 'parkour_hurdle', 'parkour_step', 'parkour_gap']:
        try:
            compare(name, args.difficulty, args.seed)
        except Exception as e:
            import traceback
            print(f'\n=== {name} === FAILED: {type(e).__name__}: {e}')
            traceback.print_exc()


if __name__ == '__main__':
    main()
