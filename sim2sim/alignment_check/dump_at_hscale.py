"""Dump IL terrain primitives at arbitrary HSCALE by patching the dump module.

Outputs to alignment_check/ for diff against existing dumps.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'sim2sim'))

import importlib
import dump_il_terrain_primitives as dump_mod
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--hscale', type=float, required=True)
p.add_argument('--difficulty', type=float, default=0.6)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--out_dir', default=str(ROOT / 'sim2sim/alignment_check'))
args = p.parse_args()

dump_mod.HSCALE = args.hscale
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

dumpers = [
    ('parkour', dump_mod.dump_parkour),
    ('parkour_hurdle', dump_mod.dump_hurdle),
    ('parkour_step', dump_mod.dump_step),
    ('parkour_gap', dump_mod.dump_gap),
]

for name, fn in dumpers:
    np.random.seed(args.seed)
    data = fn(args.difficulty)
    goals_xy = [
        [c[0] * args.hscale - dump_mod.TILE_SIZE[0] / 2,
         c[1] * args.hscale - dump_mod.TILE_SIZE[1] / 2]
        for c in data['goals_cells']
    ]
    spawn_xyz = [-dump_mod.TILE_SIZE[0] / 2 + 1.0, 0.0, 0.42]
    data['goals_xy'] = goals_xy
    data['spawn_xyz'] = spawn_xyz
    out = out_dir / f'{name}_d{args.difficulty}_seed{args.seed}_h{args.hscale}.json'
    with open(out, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'wrote {out}')
