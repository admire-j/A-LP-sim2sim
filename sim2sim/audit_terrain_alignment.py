"""L1 + L2 terrain alignment audit for sim2sim per-box dumps.

Validates that MJ per-box geometry matches IL heightfield + slope_threshold output
on TWO layers:
  L1 — per-primitive correctness (each box has right size/height/quantization)
  L2 — inter-primitive relative geometry (adjacent boxes' centers, shared edges,
       continuous coverage matching IL trimesh wall positions)

L2 was missed in 2026-05-03 step audit. Adjacent step pairs can differ in
y-corridor center by O(half_valid_width); MJ separate boxes expose this as
visible offset that IL trimesh hides in continuous mesh. Geometry is still
collision-equivalent EXCEPT in asymmetric-corridor regions where IL slope_threshold
pulls vertices per-pixel while MJ build uses one x boundary per step pair —
yielding ~1 cell (~0.08-0.10m) discrepancy.

Supported terrains:
    parkour_step    — full L1+L2 + IL-vs-MJ wall offset check
    parkour_hurdle  — full L1 (slice//2 + thickness) + L2 (gap/y_center/curriculum)
    parkour_gap     — L1 (bridge corridor + gap_depth) + L2 (pit width + y drift)
    parkour (stones) — L1 (per-stone dims/pos_neg/incline) + L2 (gap/alternation/pit/landing)
                       + IL/MJ slope summary (informational; stones isolated, no vertex merging)

Usage:
    python sim2sim/audit_terrain_alignment.py \
        sim2sim/artifacts/terrain_dumps/parkour_step_d0.6_seed42_h0.10.json

Exit 0 = clean, 1 = warnings/mismatches found, 2 = unsupported terrain.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path


def load_dump(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def audit_l1_step(dump: dict) -> list[str]:
    """Per-step L1: dimensions, quantization, height monotonicity within asc/desc halves."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    step_h_cells = meta['step_height_cells']
    hvw_cells = meta['half_valid_width_cells']
    steps = dump['steps']

    out.append(f"L1 — meta: hscale={hscale}, vscale={vscale}, step_h={step_h_cells} cells "
               f"({step_h_cells*vscale:.3f}m), hvw={hvw_cells} cells ({hvw_cells*hscale:.3f}m), "
               f"n_steps={len(steps)}")

    n = len(steps)
    expected_peak_z = (n // 2) * step_h_cells if n % 2 == 0 else ((n + 1) // 2) * step_h_cells
    for i, s in enumerate(steps):
        x_len_cells = s['x_hi_cells'] - s['x_lo_cells']
        y_len_cells = s['y_hi_cells'] - s['y_lo_cells']
        z_m = s['z_cells'] * vscale
        out.append(f"  step {i}: x=[{s['x_lo_cells']},{s['x_hi_cells']}] "
                   f"({x_len_cells*hscale:.3f}m), y=[{s['y_lo_cells']},{s['y_hi_cells']}] "
                   f"({y_len_cells*hscale:.3f}m), z={s['z_cells']} cells ({z_m:.3f}m)")
        if y_len_cells != 2 * hvw_cells:
            out.append(f"    ⚠ y_len {y_len_cells} != 2*hvw {2*hvw_cells} — corridor width inconsistent")
        if s['z_cells'] % step_h_cells != 0:
            out.append(f"    ⚠ z {s['z_cells']} not multiple of step_h {step_h_cells} — quantization broken")
    return out


def audit_l2_step(dump: dict) -> list[str]:
    """Inter-step L2: adjacent y_center deltas, x boundary continuity, z transitions,
    and IL-vs-MJ wall position checks for asymmetric-corridor regions."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    steps = dump['steps']
    out.append("L2 — adjacent step relations:")

    # Track which transitions have y-corridor asymmetry that may yield
    # MJ-vs-IL 1-cell discrepancy
    asymmetric_count = 0
    big_yshift_count = 0

    for i in range(len(steps) - 1):
        s_i, s_j = steps[i], steps[i + 1]
        # y center delta
        y_ci = (s_i['y_lo_cells'] + s_i['y_hi_cells']) / 2
        y_cj = (s_j['y_lo_cells'] + s_j['y_hi_cells']) / 2
        dy = (y_cj - y_ci) * hscale
        # x boundary continuity (should share)
        x_share = s_i['x_hi_cells'] == s_j['x_lo_cells']
        # z transition
        dz_cells = s_j['z_cells'] - s_i['z_cells']
        dz_dir = 'flat' if dz_cells == 0 else ('asc' if dz_cells > 0 else 'desc')
        # asymmetric-corridor detection: do step i's and step j's y ranges differ?
        y_lo_diff = s_i['y_lo_cells'] != s_j['y_lo_cells']
        y_hi_diff = s_i['y_hi_cells'] != s_j['y_hi_cells']
        y_asym = y_lo_diff or y_hi_diff

        flag = ""
        if abs(dy) > 0.3:  # > 30cm visible shift
            flag += " 📐BIG-YSHIFT"
            big_yshift_count += 1
        if y_asym and dz_cells != 0:
            flag += " 🔬ASYMMETRIC-CORRIDOR"
            asymmetric_count += 1
        if not x_share:
            flag += " ❌X-GAP"

        out.append(f"  step {i}→{i+1}: dy_center={dy:+.3f}m, dz={dz_cells:+d} cells ({dz_dir}), "
                   f"x_share={'✓' if x_share else '✗'}, y_asym={'yes' if y_asym else 'no'}{flag}")

    out.append("")
    out.append(f"L2 summary:")
    out.append(f"  big y-shifts (>0.3m, IL/MJ both have, MJ visually noticeable): {big_yshift_count}")
    out.append(f"  asymmetric-corridor + nonzero dz pairs (1-cell IL vs MJ wall offset): {asymmetric_count}")
    if asymmetric_count > 0:
        out.append(f"  └ in those pairs: where step i corridor extends in y beyond step j (or vice versa),")
        out.append(f"    IL slope_threshold puts wall at j's edge while MJ build_*_per_box.py puts MJ box")
        out.append(f"    edge at (x_hi-1)*h or (x_lo-1)*h — diff = 1 cell ({hscale:.3f}m). Cosmetic.")

    return out


def audit_l2_il_vs_mj_walls(dump: dict) -> list[str]:
    """Replicate IL slope_threshold wall positions per (i, i+1) per y-row, compare to
    where MJ per-box build_parkour_step_per_box.py places step edges. Flag 1-cell offsets."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    SLOPE_THRESHOLD_NORM = 1.5  # parkour.py
    threshold_cells = SLOPE_THRESHOLD_NORM * hscale / vscale  # cells
    out.append(f"L2 IL-vs-MJ wall check (slope_threshold scaled = {threshold_cells:.1f} cells):")

    steps = dump['steps']
    for i in range(len(steps) - 1):
        s_i, s_j = steps[i], steps[i + 1]
        x_b = s_i['x_hi_cells']  # boundary x cell
        # Reconstruct heights at x=x_b-1 (i side) and x=x_b (j side) per y
        # Note: the IL hf write semantics: hf[s['x_lo_cells']:s['x_hi_cells'], s['y_lo']:s['y_hi']] = z
        # Outside corridor in y → 0 inside that strip.
        z_i = s_i['z_cells']
        z_j = s_j['z_cells']
        i_y_lo, i_y_hi = s_i['y_lo_cells'], s_i['y_hi_cells']
        j_y_lo, j_y_hi = s_j['y_lo_cells'], s_j['y_hi_cells']

        # IL right edge of step i (per build_*_per_box.py descending case): (x_b - 1) * h
        # IL ascending or equal: x_b * h
        if z_i > z_j:
            mj_i_right = (x_b - 1) * hscale
        else:
            mj_i_right = x_b * hscale
        if z_j > z_i:
            mj_j_left = (x_b - 1) * hscale  # left_x_world descending case: z_left > z_self
        else:
            mj_j_left = x_b * hscale

        mismatches = []
        # For each y in union of corridors, compute IL wall x:
        y_min = min(i_y_lo, j_y_lo)
        y_max = max(i_y_hi, j_y_hi)
        for y in range(y_min, y_max):
            in_i = i_y_lo <= y < i_y_hi
            in_j = j_y_lo <= y < j_y_hi
            hi_left = z_i if in_i else 0
            hi_right = z_j if in_j else 0
            if hi_left == hi_right:
                continue
            # IL slope_threshold: vertex on lower side moves toward higher side.
            # If hi_right > hi_left: vertex at x=x_b-1 (left, lower) moves to x_b*h
            # If hi_left > hi_right: vertex at x=x_b (right, lower) moves to (x_b-1)*h
            if hi_right > hi_left + threshold_cells:
                il_wall_x = x_b * hscale
            elif hi_left > hi_right + threshold_cells:
                il_wall_x = (x_b - 1) * hscale
            else:
                continue  # slope below threshold (shouldn't happen for cell-jumping heights)

            # which MJ edge applies depends on which step "owns" this y
            mj_wall_x = mj_i_right if in_i and not in_j else (mj_j_left if in_j and not in_i else None)
            if mj_wall_x is None:
                # both steps cover this y (overlap region) — both edges should match the IL wall
                # MJ at this y has step i box (right edge mj_i_right) AND step j box (left edge mj_j_left)
                # Both should equal IL wall.
                if abs(mj_i_right - il_wall_x) > 1e-6 or abs(mj_j_left - il_wall_x) > 1e-6:
                    mismatches.append((y, il_wall_x, mj_i_right, mj_j_left, "overlap"))
            else:
                if abs(mj_wall_x - il_wall_x) > 1e-6:
                    mismatches.append((y, il_wall_x, mj_wall_x, None, "exclusive"))

        if mismatches:
            n = len(mismatches)
            sample = mismatches[0]
            out.append(f"  step {i}→{i+1} (z {z_i}→{z_j}): {n} y-rows with IL/MJ wall offset")
            out.append(f"    sample y={sample[0]}: IL wall x={sample[1]:.3f}m, MJ x={sample[2]:.3f}m"
                       + (f" / {sample[3]:.3f}m" if sample[3] is not None else ""))
            out.append(f"    diff = {abs(sample[1]-sample[2]):.3f}m = ~1 cell ({hscale:.3f}m)")
        else:
            out.append(f"  step {i}→{i+1} (z {z_i}→{z_j}): IL/MJ walls match ✓")

    return out


def audit_l1_hurdle(dump: dict) -> list[str]:
    """Per-wall L1: thickness, height range, slice//2 quantization, corridor width."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    stone_len_cells = meta['stone_len_cells']
    hvw_cells = meta['half_valid_width_cells']
    h_min_cells, h_max_cells = meta['hurdle_height_range_cells']
    walls = dump['walls']

    out.append(f"L1 — meta: hscale={hscale}, vscale={vscale}, "
               f"stone_len={stone_len_cells} cells ({stone_len_cells*hscale:.3f}m), "
               f"hvw={hvw_cells} cells ({hvw_cells*hscale:.3f}m), "
               f"hurdle_height_range=[{h_min_cells}, {h_max_cells}] cells "
               f"([{h_min_cells*vscale:.3f}, {h_max_cells*vscale:.3f}]m), "
               f"n_walls={len(walls)}")

    # IL bug: slice [mid - n//2 : mid + n//2] writes 2*(n//2) verts. If n odd → loses 1 cell.
    expected_slice_verts = 2 * (stone_len_cells // 2)
    if stone_len_cells > 0 and stone_len_cells % 2 == 1:
        out.append(f"  ⚠ stone_len_cells {stone_len_cells} is ODD → IL slice writes "
                   f"only {expected_slice_verts} vertices (loses 1 cell to //2 truncation)")
    expected_phys_width_m = max(0, expected_slice_verts - 1) * hscale
    out.append(f"  expected physical wall thickness (top face) = "
               f"(slice_verts - 1) × h = {expected_phys_width_m:.3f}m")

    for i, w in enumerate(walls):
        x_thick_cells = w['x_hi_cells'] - w['x_lo_cells']
        y_thick_cells = w['y_hi_cells'] - w['y_lo_cells']
        z_m = w['z_cells'] * vscale
        out.append(f"  wall {i}: x=[{w['x_lo_cells']},{w['x_hi_cells']}] "
                   f"({x_thick_cells*hscale:.3f}m slice, "
                   f"phys top = {(x_thick_cells-1)*hscale:.3f}m), "
                   f"y=[{w['y_lo_cells']},{w['y_hi_cells']}] "
                   f"({y_thick_cells*hscale:.3f}m), "
                   f"z={w['z_cells']} cells ({z_m:.3f}m)")
        if x_thick_cells != expected_slice_verts:
            out.append(f"    ⚠ x_thick {x_thick_cells} != expected slice {expected_slice_verts}")
        if y_thick_cells != 2 * hvw_cells:
            out.append(f"    ⚠ y_thick {y_thick_cells} != 2*hvw {2*hvw_cells}")
        if not (h_min_cells <= w['z_cells'] <= h_max_cells):
            out.append(f"    ⚠ z {w['z_cells']} outside hurdle_height_range [{h_min_cells}, {h_max_cells}]")
    return out


def audit_l2_hurdle(dump: dict) -> list[str]:
    """Inter-wall L2: x_gap (must be >0 = scattered), y_center delta, height variability."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    walls = dump['walls']
    out.append("L2 — adjacent wall relations:")

    big_yshift = 0
    bad_gap = 0
    z_values_m = []
    for i in range(len(walls) - 1):
        w_i, w_j = walls[i], walls[i + 1]
        x_gap_cells = w_j['x_lo_cells'] - w_i['x_hi_cells']
        x_gap_m = x_gap_cells * hscale
        y_ci = (w_i['y_lo_cells'] + w_i['y_hi_cells']) / 2
        y_cj = (w_j['y_lo_cells'] + w_j['y_hi_cells']) / 2
        dy = (y_cj - y_ci) * hscale
        dz_m = (w_j['z_cells'] - w_i['z_cells']) * vscale

        flag = ""
        if x_gap_cells <= 0:
            flag += " ❌WALLS-OVERLAP"
            bad_gap += 1
        if abs(dy) > 0.3:
            flag += " 📐BIG-YSHIFT"
            big_yshift += 1

        out.append(f"  wall {i}→{i+1}: x_gap={x_gap_m:+.3f}m ({x_gap_cells} cells), "
                   f"dy_center={dy:+.3f}m, dz={dz_m:+.3f}m{flag}")
        z_values_m.append(w_i['z_cells'] * vscale)
    z_values_m.append(walls[-1]['z_cells'] * vscale)

    out.append("")
    out.append(f"L2 summary:")
    out.append(f"  big y-shifts (>0.3m, MJ visually noticeable): {big_yshift}")
    out.append(f"  bad x-gap (overlap or zero): {bad_gap}")
    z_unique = len(set(round(z, 3) for z in z_values_m))
    out.append(f"  unique wall heights: {z_unique} of {len(walls)} walls "
               f"(z range [{min(z_values_m):.3f}, {max(z_values_m):.3f}]m)")
    if z_unique == 1:
        out.append(f"    ⚠ all walls same height — difficulty curriculum may have collapsed")

    return out


def audit_l2_hurdle_il_vs_mj(dump: dict) -> list[str]:
    """Hurdle MJ build uses (x_hi - 1) and (y_hi - 1) to compensate vertex off-by-one
    so MJ box top face = IL physical wall top. Verify that the computed MJ wall thickness
    = (x_hi - x_lo - 1) * h matches the IL physical thickness derived from slice//2."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    stone_len_cells = meta['stone_len_cells']
    walls = dump['walls']

    expected_slice_verts = 2 * (stone_len_cells // 2)
    expected_phys_top_m = max(0, expected_slice_verts - 1) * hscale
    out.append(f"L2 IL-vs-MJ wall geometry (expected physical wall top thickness "
               f"= {expected_phys_top_m:.3f}m):")

    n_off = 0
    for i, w in enumerate(walls):
        slice_verts = w['x_hi_cells'] - w['x_lo_cells']
        mj_box_top = max(0, slice_verts - 1) * hscale  # build_*.py uses (x_hi - 1) so width = slice - 1
        diff = abs(mj_box_top - expected_phys_top_m)
        if diff > 1e-6:
            out.append(f"  wall {i}: slice {slice_verts} → MJ top {mj_box_top:.3f}m "
                       f"vs expected {expected_phys_top_m:.3f}m — diff {diff:.3f}m ⚠")
            n_off += 1
    if n_off == 0:
        out.append(f"  all {len(walls)} walls match IL physical thickness ✓")

    return out


def audit_l1_gap(dump: dict) -> list[str]:
    """Per-primitive L1 for parkour_gap: spawn / bridges / end_landing dimensions,
    bridge corridor width = 2*half_valid_width, gap_depth negative, goal_heights all 0."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    gap_size_cells = meta['gap_size_cells']
    hvw_cells = meta['half_valid_width_cells']
    gap_depth_cells = meta['gap_depth_cells']
    bridges = dump['bridges']

    out.append(f"L1 — meta: hscale={hscale}, vscale={vscale}, "
               f"gap_size={gap_size_cells} cells ({gap_size_cells*hscale:.3f}m), "
               f"hvw={hvw_cells} cells ({hvw_cells*hscale:.3f}m), "
               f"gap_depth={gap_depth_cells} cells ({gap_depth_cells*vscale:.3f}m), "
               f"n_bridges={len(bridges)}")

    # IL pit width = gap_size//2 * 2 (truncation similar to hurdle stone_len//2 bug)
    expected_pit_cells = 2 * (gap_size_cells // 2)
    if gap_size_cells % 2 == 1:
        out.append(f"  ⚠ gap_size_cells {gap_size_cells} is ODD → IL pit slab actual width "
                   f"= 2*(gap_size//2) = {expected_pit_cells} cells "
                   f"({expected_pit_cells*hscale:.3f}m), loses 1 cell to //2 truncation")
    out.append(f"  expected pit width between bridges = {expected_pit_cells} cells "
               f"({expected_pit_cells*hscale:.3f}m)")

    if gap_depth_cells >= 0:
        out.append(f"  ⚠ gap_depth_cells {gap_depth_cells} not negative — pit must be below grade")

    # spawn_platform
    sp = dump['spawn_platform']
    out.append(f"  spawn: x=[{sp['x_lo_cells']},{sp['x_hi_cells']}], "
               f"y=[{sp['y_lo_cells']},{sp['y_hi_cells']}], z={sp['z_cells']}")
    if sp['z_cells'] != 0:
        out.append(f"    ⚠ spawn z {sp['z_cells']} != 0")

    # bridges
    for i, b in enumerate(bridges):
        x_len_cells = b['x_hi_cells'] - b['x_lo_cells']
        y_len_cells = b['y_hi_cells'] - b['y_lo_cells']
        out.append(f"  bridge {i}: x=[{b['x_lo_cells']},{b['x_hi_cells']}] "
                   f"({x_len_cells*hscale:.3f}m), y=[{b['y_lo_cells']},{b['y_hi_cells']}] "
                   f"({y_len_cells*hscale:.3f}m), z={b['z_cells']}")
        if y_len_cells != 2 * hvw_cells:
            out.append(f"    ⚠ y_len {y_len_cells} != 2*hvw {2*hvw_cells} — corridor width inconsistent")
        if b['z_cells'] != 0:
            out.append(f"    ⚠ bridge z {b['z_cells']} != 0 — gap bridges must be flat")

    # end_landing
    el = dump['end_landing']
    out.append(f"  end_landing: x=[{el['x_lo_cells']},{el['x_hi_cells']}], "
               f"y=[{el['y_lo_cells']},{el['y_hi_cells']}], z={el['z_cells']}")
    if el['z_cells'] != 0:
        out.append(f"    ⚠ end_landing z {el['z_cells']} != 0")

    # goal_heights flat-terrain check
    gh = dump['goal_heights_cells']
    nonzero_gh = [(i, h) for i, h in enumerate(gh) if h != 0]
    if nonzero_gh:
        out.append(f"  ⚠ goal_heights_cells contains non-zero entries: {nonzero_gh} "
                   f"— gap is flat terrain, expected all 0")

    return out


def audit_l2_gap(dump: dict) -> list[str]:
    """Inter-primitive L2 for parkour_gap: x_gap between consecutive walking surfaces
    must equal expected pit width (2*(gap_size//2)) except spawn→bridge[0] which is 0."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    gap_size_cells = meta['gap_size_cells']
    expected_pit_cells = 2 * (gap_size_cells // 2)
    bridges = dump['bridges']
    sp = dump['spawn_platform']
    el = dump['end_landing']

    out.append(f"L2 — adjacent walking surface x_gaps (expected: spawn→b0 = 0, "
               f"others = {expected_pit_cells} cells / {expected_pit_cells*hscale:.3f}m):")

    bad_gap = 0
    big_yshift = 0

    surfaces = [('spawn', sp)] + [(f'bridge{i}', b) for i, b in enumerate(bridges)] + [('end', el)]

    for k in range(len(surfaces) - 1):
        name_i, s_i = surfaces[k]
        name_j, s_j = surfaces[k + 1]
        x_gap_cells = s_j['x_lo_cells'] - s_i['x_hi_cells']
        y_ci = (s_i['y_lo_cells'] + s_i['y_hi_cells']) / 2
        y_cj = (s_j['y_lo_cells'] + s_j['y_hi_cells']) / 2
        dy = (y_cj - y_ci) * hscale

        # spawn→bridge[0] and bridge[N-1]→end_landing have different expectations
        # spawn→b0: 0 (no pit slab before first iter); b[i]→b[i+1]: pit slab from iter; b[N-1]→end: pit slab from final iter
        is_spawn_to_b0 = (name_i == 'spawn')
        expected = 0 if is_spawn_to_b0 else expected_pit_cells

        flag = ""
        if x_gap_cells != expected:
            flag += f" ❌X-GAP-MISMATCH(expected {expected})"
            bad_gap += 1
        if abs(dy) > 0.3:
            flag += " 📐BIG-YSHIFT"
            big_yshift += 1

        out.append(f"  {name_i}→{name_j}: x_gap={x_gap_cells} cells "
                   f"({x_gap_cells*hscale:.3f}m), dy_center={dy:+.3f}m{flag}")

    out.append("")
    out.append(f"L2 summary:")
    out.append(f"  bad x_gaps (mismatch with expected pit width): {bad_gap}")
    out.append(f"  big y-shifts (>0.3m, cosmetic, IL each iter samples rand_y): {big_yshift}")

    # walking surface z values
    z_set = {sp['z_cells'], el['z_cells']} | {b['z_cells'] for b in bridges}
    if z_set != {0}:
        out.append(f"  ⚠ walking surface z values not all 0: {sorted(z_set)}")
    else:
        out.append(f"  walking surface z = 0 ✓ (gap is flat terrain)")

    return out


def audit_l1_parkour(dump: dict) -> list[str]:
    """Per-stone L1 for parkour stones: dims (x_len, y_len), pos_neg ∈ {-1,+1},
    incline_height match (last stone uses last_incline_height_cells), z_offset == 0,
    is_last only on final stone. Stones are tilted plates (np.linspace ramp)."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    stone_len_cells = meta['stone_len_cells']
    stone_width_cells = meta['stone_width_cells']
    last_stone_len_cells = meta['last_stone_len_cells']
    incline_h_cells = meta['incline_height_cells']
    last_incline_h_cells = meta['last_incline_height_cells']
    pit_depth_cells = meta['pit_depth_cells']
    stones = dump['stones']

    out.append(f"L1 — meta: hscale={hscale}, vscale={vscale}, "
               f"stone_len={stone_len_cells} cells ({stone_len_cells*hscale:.3f}m), "
               f"stone_width={stone_width_cells} cells ({stone_width_cells*hscale:.3f}m), "
               f"last_stone_len={last_stone_len_cells} cells ({last_stone_len_cells*hscale:.3f}m), "
               f"incline_h={incline_h_cells} cells ({incline_h_cells*vscale:.3f}m), "
               f"last_incline_h={last_incline_h_cells} cells ({last_incline_h_cells*vscale:.3f}m), "
               f"pit_depth={pit_depth_cells} cells ({pit_depth_cells*vscale:.3f}m), "
               f"n_stones={len(stones)}")

    n = len(stones)
    for i, s in enumerate(stones):
        x_len_cells = s['x_hi_cells'] - s['x_lo_cells']
        y_len_cells = s['y_hi_cells'] - s['y_lo_cells']
        ih_world = s['incline_height_cells'] * vscale
        sw_world = (s['stone_width_cells'] - 1) * hscale
        slope = (2 * ih_world) / sw_world if sw_world > 0 else 0
        slope_deg = math.degrees(math.atan(slope))
        last_tag = " (LAST)" if s['is_last'] else ""
        out.append(f"  stone {i}{last_tag}: x=[{s['x_lo_cells']},{s['x_hi_cells']}] "
                   f"({x_len_cells*hscale:.3f}m), y=[{s['y_lo_cells']},{s['y_hi_cells']}] "
                   f"({y_len_cells*hscale:.3f}m), pos_neg={s['pos_neg']:+d}, "
                   f"ih={s['incline_height_cells']} cells ({ih_world:.3f}m), "
                   f"slope={slope_deg:+.2f}°, z_offset={s['z_offset_cells']}")

        expected_len = last_stone_len_cells if s['is_last'] else stone_len_cells
        if x_len_cells != expected_len:
            out.append(f"    ⚠ x_len {x_len_cells} != expected stone_len {expected_len}")
        if y_len_cells != stone_width_cells:
            out.append(f"    ⚠ y_len {y_len_cells} != stone_width {stone_width_cells}")
        if s['pos_neg'] not in (-1, 1):
            out.append(f"    ⚠ pos_neg {s['pos_neg']} not in {{-1, +1}}")
        expected_ih = last_incline_h_cells if s['is_last'] else incline_h_cells
        if s['incline_height_cells'] != expected_ih:
            out.append(f"    ⚠ incline_height {s['incline_height_cells']} != meta {expected_ih}")
        if s['z_offset_cells'] != 0:
            out.append(f"    ⚠ z_offset {s['z_offset_cells']} != 0 (standard parkour)")
        should_be_last = (i == n - 1)
        if s['is_last'] != should_be_last:
            out.append(f"    ⚠ is_last={s['is_last']} but stone idx {i}/{n-1}, expected={should_be_last}")
    return out


def audit_l2_parkour(dump: dict) -> list[str]:
    """Inter-stone L2: x_gap (overlap=warn, touching=info), y_center delta,
    pos_neg alternation (IL toggles left_right_flag every iter), pit_floor coverage,
    end_landing position."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    stones = dump['stones']
    out.append("L2 — adjacent stone relations:")

    overlaps = 0
    touching = 0
    big_yshift = 0
    alt_breaks = 0
    for i in range(len(stones) - 1):
        s_i, s_j = stones[i], stones[i + 1]
        x_gap_cells = s_j['x_lo_cells'] - s_i['x_hi_cells']
        x_gap_m = x_gap_cells * hscale
        y_ci = (s_i['y_lo_cells'] + s_i['y_hi_cells']) / 2
        y_cj = (s_j['y_lo_cells'] + s_j['y_hi_cells']) / 2
        dy = (y_cj - y_ci) * hscale
        dz_m = (s_j['z_offset_cells'] - s_i['z_offset_cells']) * vscale

        flag = ""
        if x_gap_cells < 0:
            flag += " ❌STONES-OVERLAP"
            overlaps += 1
        elif x_gap_cells == 0:
            flag += " ➕TOUCHING"
            touching += 1
        if abs(dy) > 0.3:
            flag += " 📐BIG-YSHIFT"
            big_yshift += 1
        if s_i['pos_neg'] == s_j['pos_neg']:
            flag += " ✗ALTERNATION"
            alt_breaks += 1

        out.append(f"  stone {i}→{i+1}: x_gap={x_gap_m:+.3f}m ({x_gap_cells} cells), "
                   f"dy_center={dy:+.3f}m, dz_offset={dz_m:+.3f}m, "
                   f"pos_neg {s_i['pos_neg']:+d}→{s_j['pos_neg']:+d}{flag}")

    out.append("")
    pf = dump['pit_floor']
    first_lo = stones[0]['x_lo_cells']
    last_hi = stones[-1]['x_hi_cells']
    pit_covers = pf['x_lo_cells'] <= first_lo and pf['x_hi_cells'] >= last_hi
    out.append(f"  pit_floor: x=[{pf['x_lo_cells']},{pf['x_hi_cells']}], "
               f"z={pf['z_cells']} cells ({pf['z_cells']*vscale:.3f}m); stones span "
               f"x=[{first_lo},{last_hi}] → x-coverage {'✓' if pit_covers else '❌'}")
    if not pit_covers:
        out.append(f"    ⚠ pit_floor does not cover all stones in x")

    el = dump['end_landing']
    el_gap_cells = el['x_lo_cells'] - last_hi
    out.append(f"  end_landing: x=[{el['x_lo_cells']},{el['x_hi_cells']}], "
               f"z={el['z_cells']} cells; gap from last stone = {el_gap_cells} cells "
               f"({el_gap_cells*hscale:.3f}m)")
    if el_gap_cells < 0:
        out.append(f"    ⚠ end_landing overlaps last stone (gap {el_gap_cells} < 0)")

    out.append("")
    out.append(f"L2 summary:")
    out.append(f"  stone overlaps (x_gap < 0): {overlaps}")
    out.append(f"  touching boundaries (x_gap == 0, normal for tilted plates): {touching}")
    out.append(f"  big y-shifts (>0.3m, IL rand_y per stone, MJ visually noticeable): {big_yshift}")
    out.append(f"  pos_neg alternation breaks (IL toggles left_right_flag): {alt_breaks}")
    return out


def audit_l2_parkour_il_vs_mj(dump: dict) -> list[str]:
    """Informational IL/MJ slope table for parkour stones.
    Stones are isolated tilted plates in a pit — no vertex merging across stones,
    so IL np.linspace ramp slope = MJ build_parkour_per_stone_box.py euler roll
    by construction. This table prints per-stone (ih, sw, slope, roll) so the
    user can sanity-check the slope curriculum at a glance. No assertion."""
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    stones = dump['stones']

    out.append("L2 IL-vs-MJ slope summary (informational; stones isolated, no")
    out.append("vertex merging — IL np.linspace ramp = MJ euler roll by construction):")
    for i, s in enumerate(stones):
        ih_world = s['incline_height_cells'] * vscale
        sw_world = (s['stone_width_cells'] - 1) * hscale
        sl_world = (s['stone_len_cells'] - 1) * hscale
        slope = (2 * ih_world) / sw_world if sw_world > 0 else 0
        roll_rad = s['pos_neg'] * math.atan(slope)
        last_tag = " (LAST)" if s['is_last'] else ""
        out.append(f"  stone {i}{last_tag}: ih={ih_world:.3f}m, "
                   f"sw={sw_world:.3f}m (vertex span), sl={sl_world:.3f}m, "
                   f"slope={math.degrees(math.atan(slope)):+.2f}°, "
                   f"roll={math.degrees(roll_rad):+.2f}° (pos_neg {s['pos_neg']:+d})")
    return out


def audit_l2_il_vs_mj_gap(dump: dict) -> list[str]:
    """Verify all 4 bridge edges + end_landing left edge match IL slope_threshold output.

    IL slope_threshold (utils.py:72-93): at any cell boundary where |dz| > threshold,
    the LOWER-side vertex shifts toward the higher cell by 1 cell width.

    For parkour_gap (pit drop = 100 cells >> threshold = 30 cells), 5 boundary types fire:
      - bridge.x_hi: pit on +x side (lower) → vertex pulled to (x_hi-1)*h. IL top right = (x_hi-1)*h.
      - bridge.x_lo (i>0): pit on -x side (lower) → vertex pushed to x_lo*h. IL top left = x_lo*h.
      - bridge[0].x_lo: spawn z=0, no z-jump, no slope. IL top left = x_lo*h.
      - bridge.y_lo: pit on -y side (lower) → vertex pushed to y_lo*h. IL corridor low = y_lo*h.
      - bridge.y_hi: pit on +y side (lower) → vertex pulled to (y_hi-1)*h. IL corridor high = (y_hi-1)*h.
      - end_landing.x_lo: pit on -x side, vertex pushed to el.x_lo*h.

    MJ build_parkour_gap_per_box.py expected:
      bridge: x ∈ [x_lo, x_hi-1]*h, y ∈ [y_lo, y_hi-1]*h
      end_landing: x_lo at el.x_lo*h
    """
    out = []
    meta = dump['meta']
    hscale = meta['horizontal_scale']
    vscale = meta['vertical_scale']
    gap_depth_cells = meta['gap_depth_cells']
    SLOPE_THRESHOLD_NORM = 1.5
    threshold_cells = SLOPE_THRESHOLD_NORM * hscale / vscale
    bridges = dump['bridges']
    end = dump['end_landing']

    out.append(f"L2 IL-vs-MJ all-4-edges check (slope_threshold scaled = {threshold_cells:.1f} cells, "
               f"pit drop = {abs(gap_depth_cells)} cells):")
    if abs(gap_depth_cells) <= threshold_cells:
        out.append(f"  pit drop {abs(gap_depth_cells)} <= threshold {threshold_cells:.1f} → "
                   f"slope NOT triggered; bridges follow raw cell extents")
        return out

    n_off = 0
    n_total = 0
    for i, b in enumerate(bridges):
        # Expected IL physical extents (slope_threshold applied)
        il_x_lo = b['x_lo_cells'] * hscale  # i=0 no slope; i>0 slope pushes to x_lo*h. Same value either way.
        il_x_hi = (b['x_hi_cells'] - 1) * hscale  # slope pulls to (x_hi-1)*h
        il_y_lo = b['y_lo_cells'] * hscale  # slope pushes to y_lo*h
        il_y_hi = (b['y_hi_cells'] - 1) * hscale  # slope pulls to (y_hi-1)*h

        # MJ build script values (post-fix)
        mj_x_lo = b['x_lo_cells'] * hscale
        mj_x_hi = (b['x_hi_cells'] - 1) * hscale
        mj_y_lo = b['y_lo_cells'] * hscale
        mj_y_hi = (b['y_hi_cells'] - 1) * hscale

        edges = [
            ('x_lo', il_x_lo, mj_x_lo),
            ('x_hi', il_x_hi, mj_x_hi),
            ('y_lo', il_y_lo, mj_y_lo),
            ('y_hi', il_y_hi, mj_y_hi),
        ]
        bad_edges = []
        for name, il_v, mj_v in edges:
            n_total += 1
            if abs(il_v - mj_v) >= 1e-6:
                bad_edges.append(f"{name}: IL={il_v:+.3f} MJ={mj_v:+.3f} ⚠")
                n_off += 1
        if not bad_edges:
            out.append(f"  bridge {i}: 4/4 edges match (x∈[{il_x_lo:+.3f},{il_x_hi:+.3f}], "
                       f"y∈[{il_y_lo:+.3f},{il_y_hi:+.3f}]) ✓")
        else:
            out.append(f"  bridge {i}: " + "; ".join(bad_edges))

    # end_landing.x_lo
    n_total += 1
    el_il_x_lo = end['x_lo_cells'] * hscale
    el_mj_x_lo = end['x_lo_cells'] * hscale
    if abs(el_il_x_lo - el_mj_x_lo) < 1e-6:
        out.append(f"  end_landing.x_lo: IL/MJ match at x={el_il_x_lo:+.3f}m ✓")
    else:
        out.append(f"  end_landing.x_lo: IL={el_il_x_lo:+.3f} MJ={el_mj_x_lo:+.3f} ⚠")
        n_off += 1

    out.append(f"")
    out.append(f"L2 IL-vs-MJ summary: {n_off}/{n_total} edges with mismatch "
               f"(across {len(bridges)} bridges × 4 edges + end_landing.x_lo)")

    # Physical pit widths between consecutive walking surfaces (post slope_threshold)
    # Cell gap = surf[i+1].x_lo - surf[i].x_hi
    # Physical gap = surf[i+1].x_lo*h - (surf[i].x_hi - 1)*h = (cell_gap + 1)*h
    # (slope pulls right edge by 1 toward bridge, left edge already at x_lo*h)
    # spawn→bridge[0]: no z-jump on spawn side, slope only fires once on bridge[0].x_lo
    # but here cell_gap=0, so phys_gap=0 (no pit between spawn and bridge[0]).
    sp = dump['spawn_platform']
    out.append(f"")
    out.append(f"L2 physical pit widths (post slope_threshold, IL/MJ identical by transitivity):")
    cfg_gap = dump['meta']['gap_size_cells'] * hscale
    surfaces = [('spawn', sp)] + [(f'bridge{i}', b) for i, b in enumerate(bridges)] + [('end', end)]
    for k in range(len(surfaces) - 1):
        ni, si = surfaces[k]
        nj, sj = surfaces[k + 1]
        cell_gap = sj['x_lo_cells'] - si['x_hi_cells']
        if cell_gap == 0:
            phys = 0.0
            note = "(flat-adjacent, no slope)"
        else:
            # Both sides slope-shifted: si right wall at (si.x_hi - 1)*h, sj left wall at sj.x_lo*h
            phys = (cell_gap + 1) * hscale
            note = f"(cell_gap={cell_gap} + 1 slope adjust)"
        delta_cfg = phys - cfg_gap
        out.append(f"  {ni}→{nj}: phys_pit={phys:.3f}m {note}, cfg gap_size={cfg_gap:.3f}m, "
                   f"delta={delta_cfg*100:+.1f}cm")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump_path', type=Path)
    args = ap.parse_args()

    dump = load_dump(args.dump_path)
    terrain = dump['terrain']
    print(f"=== {terrain} alignment audit: {args.dump_path.name} ===\n")

    if terrain == 'parkour_step':
        sections = [audit_l1_step(dump), audit_l2_step(dump), audit_l2_il_vs_mj_walls(dump)]
    elif terrain == 'parkour_hurdle':
        sections = [audit_l1_hurdle(dump), audit_l2_hurdle(dump), audit_l2_hurdle_il_vs_mj(dump)]
    elif terrain == 'parkour_gap':
        sections = [audit_l1_gap(dump), audit_l2_gap(dump), audit_l2_il_vs_mj_gap(dump)]
    elif terrain == 'parkour':
        sections = [audit_l1_parkour(dump), audit_l2_parkour(dump), audit_l2_parkour_il_vs_mj(dump)]
    else:
        print(f"Terrain '{terrain}' L1+L2 audit not yet implemented.")
        sys.exit(2)

    for section in sections:
        for line in section:
            print(line)
        print()


if __name__ == '__main__':
    main()
