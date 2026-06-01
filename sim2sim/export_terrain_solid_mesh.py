"""Convert heightfield PNG → CLOSED SOLID STL mesh.

Each cell becomes a solid box from base_z to cell height. Top face + 4 side faces
+ bottom face per cell. Result is watertight: sphere can't wedge on thin walls.

Visually identical to open-shell mesh from above. Physically accurate (no air walls).

Usage: python export_terrain_solid_mesh.py <terrain_name> <difficulty>
"""
import sys, os, json
import numpy as np
from PIL import Image

def make_solid_mesh(hf, hscale, elevation, z_min, tile_size, base_depth=0.3):
    """hf: (rows, cols) heightfield in [0, 1]. Returns (verts, tris).

    Top-left of grid corresponds to (x=0, y=0) in tile-corner frame.
    rows = X dim, cols = Y dim (matches export_terrain_hfield convention).
    """
    rows, cols = hf.shape
    base_z = z_min - base_depth

    # Per-cell heights (rows, cols)
    z_top = z_min + hf * elevation

    # Generate cell corner vertices and triangles per cell
    n_cells = rows * cols
    verts = np.zeros((n_cells * 8, 3), dtype=np.float32)
    tris = np.zeros((n_cells * 12, 3), dtype=np.uint32)

    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j
            x0 = i * hscale
            x1 = x0 + hscale
            y0 = j * hscale
            y1 = y0 + hscale
            zt = z_top[i, j]
            zb = base_z

            # 8 corners: 0-3 bottom, 4-7 top (CCW from above)
            v_off = idx * 8
            verts[v_off + 0] = [x0, y0, zb]
            verts[v_off + 1] = [x1, y0, zb]
            verts[v_off + 2] = [x1, y1, zb]
            verts[v_off + 3] = [x0, y1, zb]
            verts[v_off + 4] = [x0, y0, zt]
            verts[v_off + 5] = [x1, y0, zt]
            verts[v_off + 6] = [x1, y1, zt]
            verts[v_off + 7] = [x0, y1, zt]

            # 12 triangles (CCW from outside):
            #   bottom (normal -Z): 0-2-1, 0-3-2
            #   top    (normal +Z): 4-5-6, 4-6-7
            #   side -Y: 0-1-5, 0-5-4
            #   side +X: 1-2-6, 1-6-5
            #   side +Y: 2-3-7, 2-7-6
            #   side -X: 3-0-4, 3-4-7
            t_off = idx * 12
            tris[t_off + 0] = [v_off+0, v_off+2, v_off+1]
            tris[t_off + 1] = [v_off+0, v_off+3, v_off+2]
            tris[t_off + 2] = [v_off+4, v_off+5, v_off+6]
            tris[t_off + 3] = [v_off+4, v_off+6, v_off+7]
            tris[t_off + 4] = [v_off+0, v_off+1, v_off+5]
            tris[t_off + 5] = [v_off+0, v_off+5, v_off+4]
            tris[t_off + 6] = [v_off+1, v_off+2, v_off+6]
            tris[t_off + 7] = [v_off+1, v_off+6, v_off+5]
            tris[t_off + 8] = [v_off+2, v_off+3, v_off+7]
            tris[t_off + 9] = [v_off+2, v_off+7, v_off+6]
            tris[t_off + 10] = [v_off+3, v_off+0, v_off+4]
            tris[t_off + 11] = [v_off+3, v_off+4, v_off+7]

    # Center to tile frame
    verts[:, 0] -= tile_size[0] / 2.0
    verts[:, 1] -= tile_size[1] / 2.0
    return verts, tris


def write_stl_binary(path, vertices, triangles):
    n_tri = triangles.shape[0]
    v = vertices[triangles]
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    n = np.cross(e1, e2)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    n = (n / norm).astype(np.float32)
    with open(path, 'wb') as f:
        f.write(b'\0' * 80)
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


def main():
    if len(sys.argv) < 3:
        print("Usage: python export_terrain_solid_mesh.py <terrain_name> <difficulty>")
        sys.exit(1)
    name = sys.argv[1]
    diff = float(sys.argv[2])

    base_dir = os.path.dirname(os.path.abspath(__file__))
    asset_dir = os.path.join(base_dir, "assets", "terrain_hfields")

    json_path = os.path.join(asset_dir, f"{name}_d{diff:.1f}.json")
    png_path = os.path.join(asset_dir, f"{name}_d{diff:.1f}.png")

    with open(json_path) as f:
        meta = json.load(f)
    hscale = meta['horizontal_scale']
    elevation = meta['elevation']
    z_min = meta['z_min']
    tile = meta['size_xy']

    img = np.array(Image.open(png_path)).astype(np.float32) / 255.0
    # PNG saved as hf.T (rows=ny, cols=nx). Transpose back to (nx, ny).
    img = img.T
    print(f"loaded {name}_d{diff:.1f}: shape (after .T)={img.shape}, hscale={hscale}, elevation={elevation:.3f}, z_min={z_min:.3f}")

    verts, tris = make_solid_mesh(img, hscale, elevation, z_min, tile, base_depth=0.3)
    print(f"generated {len(verts)} verts, {len(tris)} tris")

    out_path = os.path.join(asset_dir, f"{name}_d{diff:.1f}_solid.stl")
    write_stl_binary(out_path, verts, tris)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
