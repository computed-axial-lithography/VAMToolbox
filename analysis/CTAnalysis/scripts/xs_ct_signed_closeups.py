"""3D close-ups of the CT isosurface coloured by within-cell signed CT -> target error.

Reads ct_render_signed.npz written by each mesh-validation script (CT marching-
cubes surface in CT-voxel coordinates, plus every reported cell's CT query
vertices and their signed CT->target distances).  The surface shown is exactly
the surface the statistics were computed on.  Each mesh vertex gets the value
of the coincident query vertex; vertices that were not scored (outside the
reported cells or outside the overlap thickness) are drawn grey.

Per geometry, a block of cells is selected (default: rows around the middle of
the strip, two interior columns) and rendered with simple Lambert shading.
A PLY with per-vertex colour and the signed value is written alongside, for
viewing in MATLAB / CloudCompare / ParaView.

Outputs: standardized_ct_analysis/signed_summary/closeups/
Usage:   python xs_ct_signed_closeups.py [geometry ...]
"""

from __future__ import annotations

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from scipy import sparse
from scipy.spatial import cKDTree

import xs_ct_signed_table_and_histograms as table
from xs_ct_signed_figure_histograms import CLIM_UM, CMAP

OUT = table.OUT / "closeups"
VOXEL_MM = 0.046
GREY = np.array([0.72, 0.72, 0.72, 1.0])
LIGHT = np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])  # in view frame
IMAGE_PX = 2400
SCALE_BAR_MM = 1.0

# rows/columns are lattice indices of the block to show; None = automatic.
VIEWS = {
    "Sheet gyroid": dict(rows=None, cols=(1, 2), elev=28, azim=-58),
    "Skeletal gyroid": dict(rows=None, cols=None, elev=28, azim=-58),
    "Sheet Schwarz P": dict(rows=None, cols=(1, 2), elev=28, azim=-58),
    "Skeletal diamond": dict(rows=None, cols=None, elev=28, azim=-58),
    "Octet truss": dict(rows=None, cols=(1, 2), elev=28, azim=-58),
}
N_ROWS_SHOWN = 3


def rc(cell_id: str) -> tuple[int, int]:
    m = re.search(r"r(\d+)_c(\d+)", cell_id)
    return int(m.group(1)), int(m.group(2))


def load(name: str):
    geometry = next(g for g, p in table.PAPER_NAME.items() if p == name)
    folder, csv_name, _, keep = table.SOURCES[geometry]
    reported = [r["cell_id"] for r in table.read_rows(folder / csv_name, keep)]
    z = np.load(folder / "ct_render_signed.npz")
    cells = {k[: -len("_query_vox")]: (z[k], z[k[: -len("_query_vox")] + "_ct_to_target_signed_um"])
             for k in z.files if k.endswith("_query_vox")}
    cells = {k: v for k, v in cells.items() if k in reported}
    return z["mesh_vertices_vox"].astype(float), z["mesh_faces"], cells


def choose_block(cells: dict, view: dict) -> list[str]:
    ids = list(cells)
    rows = sorted({rc(i)[0] for i in ids}); cols = sorted({rc(i)[1] for i in ids})
    pick_cols = view["cols"] or (cols[len(cols) // 2 - 1], cols[len(cols) // 2]) if len(cols) > 1 else cols
    if view["rows"]:
        pick_rows = view["rows"]
    else:
        mid = rows[len(rows) // 2]
        pick_rows = range(mid - N_ROWS_SHOWN // 2, mid - N_ROWS_SHOWN // 2 + N_ROWS_SHOWN)
    return [i for i in ids if rc(i)[0] in pick_rows and rc(i)[1] in pick_cols]


def vertex_values(vertices: np.ndarray, cells: dict, block: list[str]):
    """Signed value and cell label for every mesh vertex (NaN / '' where not scored)."""
    q = np.vstack([cells[k][0] for k in cells]); s = np.concatenate([cells[k][1] for k in cells])
    lab = np.concatenate([[k] * len(cells[k][0]) for k in cells])
    d, idx = cKDTree(q).query(vertices, workers=-1)
    hit = d < 1e-3
    value = np.where(hit, s[idx], np.nan)
    label = np.where(hit, lab[idx], "")
    in_block = np.isin(label, block)
    return value, label, in_block, float(np.mean(hit))


def taubin(points: np.ndarray, faces: np.ndarray, iterations: int = 12,
           lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving smoothing, for display only (removes the voxel staircase;
    colours are the unsmoothed values)."""
    n = len(points)
    i = np.r_[faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    j = np.r_[faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    a = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n)); a.data[:] = 1.0
    deg = np.asarray(a.sum(1)).ravel(); deg[deg == 0] = 1
    x = points.copy()
    for _ in range(iterations):
        for w in (lam, mu):
            x = x + w * (a @ x / deg[:, None] - x)
    return x


def vertex_normals(points, faces):
    fn = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    vn = np.zeros_like(points)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def rasterize(points, faces, vrgba, elev, azim, width=2400, margin=0.04, bar_half=None):
    """Orthographic z-buffer render with per-pixel (Phong-interpolated) normals."""
    a, e = np.radians(azim), np.radians(elev)
    rz = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.sin(e), np.cos(e)], [0, -np.cos(e), np.sin(e)]])
    rot = rx @ rz                      # rows: screen-x, screen-y (up), towards viewer
    q = points @ rot.T
    nrm = vertex_normals(points, faces) @ rot.T
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    scale = width * (1 - 2 * margin) / (hi - lo).max()
    height = int(np.ceil((hi[1] - lo[1]) * scale + 2 * margin * width))
    px = (q[:, 0] - lo[0]) * scale + margin * width
    py = height - ((q[:, 1] - lo[1]) * scale + margin * width)
    depth = -q[:, 2]                   # smaller = closer
    zbuf = np.full(width * height, np.inf); tbuf = np.full(width * height, -1)
    b0 = np.zeros(width * height); b1 = np.zeros(width * height)
    X, Y = px[faces], py[faces]
    xmin = np.floor(X.min(1)).astype(int); ymin = np.floor(Y.min(1)).astype(int)
    size = np.maximum(np.ceil(X.max(1)).astype(int) - xmin, np.ceil(Y.max(1)).astype(int) - ymin) + 1
    order = np.argsort(size)
    for chunk in np.array_split(order, max(1, len(order) // 20000)):
        s = int(size[chunk].max())
        ox, oy = np.meshgrid(np.arange(s), np.arange(s)); ox, oy = ox.ravel(), oy.ravel()
        cx = xmin[chunk, None] + ox[None] + 0.5; cy = ymin[chunk, None] + oy[None] + 0.5
        x0, x1, x2 = (X[chunk, k, None] for k in range(3)); y0, y1, y2 = (Y[chunk, k, None] for k in range(3))
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        l0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / den
        l1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
        ti, si = np.nonzero(ins)
        tri = chunk[ti]
        zz = (l0[ti, si] * depth[faces[tri, 0]] + l1[ti, si] * depth[faces[tri, 1]] + l2[ti, si] * depth[faces[tri, 2]])
        pix = cy[ti, si].astype(int) * width + cx[ti, si].astype(int)
        srt = np.lexsort((zz, pix)); pix, zz, tri = pix[srt], zz[srt], tri[srt]
        first = np.r_[True, pix[1:] != pix[:-1]]
        pix, zz, tri, k0, k1 = pix[first], zz[first], tri[first], l0[ti, si][srt][first], l1[ti, si][srt][first]
        better = zz < zbuf[pix]
        pix = pix[better]
        zbuf[pix] = zz[better]; tbuf[pix] = tri[better]; b0[pix] = k0[better]; b1[pix] = k1[better]
    hit = tbuf >= 0
    f = faces[tbuf[hit]]; w0, w1 = b0[hit], b1[hit]; w2 = 1 - w0 - w1
    n = w0[:, None] * nrm[f[:, 0]] + w1[:, None] * nrm[f[:, 1]] + w2[:, None] * nrm[f[:, 2]]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[n[:, 2] < 0] *= -1               # two-sided
    col = w0[:, None] * vrgba[f[:, 0], :3] + w1[:, None] * vrgba[f[:, 1], :3] + w2[:, None] * vrgba[f[:, 2], :3]
    diff = np.clip(n @ LIGHT, 0, 1)
    half = (LIGHT + np.array([0, 0, 1.0])); half /= np.linalg.norm(half)
    spec = np.clip(n @ half, 0, 1) ** 40
    rgb = np.clip(col * (0.38 + 0.62 * diff)[:, None] + 0.18 * spec[:, None], 0, 1)
    img = np.ones((width * height, 4)); img[:, 3] = 0; img[hit, :3] = rgb; img[hit, 3] = 1
    img = img.reshape(height, width, 4)
    # scale bar (true length in the image plane; orthographic projection)
    bar = int(round(SCALE_BAR_MM * scale)); y = height - int(margin * width * 0.5)
    half = bar_half or max(6, int(round(width / 160)))      # bar thickness ~1.25% of image width
    img[y - half:y + half, int(margin * width):int(margin * width) + bar] = (0, 0, 0, 1)
    return img


def write_ply(path, verts_mm, faces, rgba, value):
    with open(path, "wb") as f:
        head = ("ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(verts_mm)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float signed_um\n"
                f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        f.write(head.encode())
        vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("s", "<f4")])
        v = np.empty(len(verts_mm), vdt)
        v["x"], v["y"], v["z"] = verts_mm.T
        v["r"], v["g"], v["b"] = (np.clip(rgba[:, :3], 0, 1) * 255).astype(np.uint8).T
        v["s"] = np.nan_to_num(value, nan=np.nan)
        f.write(v.tobytes())
        fdt = np.dtype([("n", "u1"), ("i", "<i4", 3)])
        fa = np.empty(len(faces), fdt); fa["n"] = 3; fa["i"] = faces
        f.write(fa.tobytes())


def block_mesh(name: str):
    """CT surface of the selected cell block in display coordinates (mm):
    x = z, y = l, up = -rho (air side on top).  Returns points, faces, signed values (NaN = not scored)."""
    vertices, faces, cells = load(name)
    block = choose_block(cells, VIEWS[name])
    value, label, in_block, coverage = vertex_values(vertices, cells, block)
    # keep faces whose vertices lie in the block, plus unscored vertices enclosed by it
    keep_v = in_block.copy()
    lo, hi = vertices[in_block].min(0), vertices[in_block].max(0)
    inside_box = np.all((vertices >= lo) & (vertices <= hi), axis=1)
    keep_v |= inside_box & (label == "")
    fkeep = np.all(keep_v[faces], axis=1)
    f = faces[fkeep]
    used = np.unique(f); remap = np.full(len(vertices), -1); remap[used] = np.arange(len(used))
    f = remap[f]; v = vertices[used]; val = value[used]
    p = np.column_stack((v[:, 2], v[:, 0], -v[:, 1])) * VOXEL_MM
    p -= p.min(0)
    return p, f, val, block, coverage


def colour(val: np.ndarray) -> np.ndarray:
    norm = colors.Normalize(-CLIM_UM, CLIM_UM)
    return np.where(np.isnan(val)[:, None], GREY, CMAP(norm(np.nan_to_num(val))))


def load_views() -> None:
    """Views saved from the interactive viewer (closeup_views.json) override the defaults."""
    path = OUT / "closeup_views.json"
    if path.exists():
        for name, v in json.loads(path.read_text(encoding="utf-8")).items():
            if name in VIEWS:
                VIEWS[name].update({k: float(v[k]) for k in ("elev", "azim") if k in v})


def render(name: str) -> dict:
    view = VIEWS[name]
    p, f, val, block, coverage = block_mesh(name)
    vrgba = colour(val)

    stem = "closeup_" + name.replace(" ", "_")
    write_ply(OUT / f"{stem}.ply", p, f, vrgba, val)

    smooth = taubin(p, f)
    image = rasterize(smooth, f, vrgba, view["elev"], view["azim"], width=IMAGE_PX)
    plt.imsave(OUT / f"{stem}.png", image)
    scored = val[~np.isnan(val)]
    info = {"geometry": name, "elev": view["elev"], "azim": view["azim"], "cells": sorted(block, key=rc), "triangles": int(len(f)),
            "scored_vertex_fraction_in_view": float(np.mean(~np.isnan(val))),
            "block_mean_um": float(scored.mean()), "block_sd_um": float(scored.std(ddof=1)),
            "mesh_vertices_scored_overall": coverage}
    print(info, flush=True)
    return info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    load_views()
    names = sys.argv[1:] or list(VIEWS)
    for n in names:
        render(n)


if __name__ == "__main__":
    main()
