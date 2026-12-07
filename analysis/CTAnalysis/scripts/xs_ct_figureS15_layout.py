"""Figure S15: (i) 3D renders of each full micro-CT strip, (ii) the existing CT cross-sections.

Row i: each cropped CT volume is segmented exactly as in its analysis pipeline
(Gaussian sigma 0.8, fixed raw threshold, closing, small-object removal), meshed by
marching cubes and rendered in silver-grey with the same z-buffer renderer as Fig 6,
viewed from the air side with l vertical to match the sections below.
Row ii: the page of "CT sections.ai" is placed unchanged as vector content (its
section images, 1 cm scale bars and axis glyphs are kept as they are).

Output: signed_summary/figureS15/figureS15_draft.pdf (+ .ai copy, .png preview) and
strip_<geometry>.png renders.
Usage:  python xs_ct_figureS15_layout.py [--preview]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage import measure

import xs_ct_gyroid_sheet_final_analysis as core
import xs_ct_signed_closeups as cu
import xs_ct_signed_table_and_histograms as table

from reproduction_paths import dataset_root

OUT = table.OUT / "figureS15"
GEOM = table.GEOM
# columns A-E left to right, as in the existing section figure
COLUMNS = [
    ("Sheet gyroid", "007-tpms_gyroid_sheet0", "final_analysis_gyroid_sheet_23x4/final_gyroid_sheet_summary.json"),
    ("Skeletal gyroid", "005-tpms_gyroid_skel10", "final_analysis_gyroid_skeleton_smooth_displacement/final_summary.json"),
    ("Sheet Schwarz P", "002-tpms_schwarzp", "final_analysis_schwarzp_22x4/final_schwarzp_summary.json"),
    ("Skeletal diamond", "006-tpms_diamond_skel", "final_analysis_diamond_skeleton_17x4/final_diamond_skeleton_summary.json"),
    ("Octet truss", "004-octettruss2", None),
]
OCTET_THRESHOLD = 31798.0  # xs_ct_octet_final_sparse_anchor_analysis.THRESHOLD
SILVER = np.array([0.74, 0.75, 0.77, 1.0])
# azim 180: l increasing downward and z mirrored, matching the section images (a proper
# 180-degree in-plane rotation of the air-side view; checked by correlating sections with CT projections)
VIEW = {"elev": 60.0, "azim": 180.0}
# rho slices kept in each pipeline (beyond: tape/substrate), as Y_STOP / OVERLAP_Y_STOP
RHO_STOP = {"Sheet gyroid": 52, "Skeletal gyroid": 62, "Sheet Schwarz P": 59, "Skeletal diamond": 52, "Octet truss": 49}
# Skeletal gyroid: beyond z = 286 voxels the CT holds only a ~2-voxel-thick sheet spanning the
# strip (not lattice); it is trimmed from the rendering.
Z_STOP = {"Skeletal gyroid": 287}
FLIP_L = {}  # per geometry, rotate 180 deg in-plane if the strip runs opposite to the sections


def threshold(summary: str | None) -> float:
    if summary is None:
        return OCTET_THRESHOLD
    return float(json.loads((GEOM / summary).read_text(encoding="utf-8"))["fixed_raw_threshold"])


def strip_mesh(dataset: str, thr: float, rho_stop: int, step: int = 1, z_stop: int | None = None):
    path = next(dataset_root(dataset).glob("*_crop.tif"))  # set CT_REPRO_TIFF_ROOT to the CT volumes
    ct = tifffile.imread(path).astype(np.float32)[:, :rho_stop, :z_stop]
    mask = core.segment(ct, thr)[::step, ::step, ::step]
    v, f, _, _ = measure.marching_cubes(np.pad(mask, 1).astype(float), 0.5, allow_degenerate=False)
    v = (v - 1.0) * step
    p = np.column_stack((v[:, 2], v[:, 0], -v[:, 1])) * cu.VOXEL_MM  # x = z, y = l, up = -rho (air side up)
    return p - p.min(0), f


def render(name: str, dataset: str, summary: str | None, width: int, step: int = 1):
    """Returns the cropped RGBA render (no raster scale bar) and its scale in px per mm."""
    p, f = strip_mesh(dataset, threshold(summary), RHO_STOP[name], step, Z_STOP.get(name))
    azim = VIEW["azim"] + (180.0 if FLIP_L.get(name) else 0.0)
    smooth = cu.taubin(p, f, iterations=6)
    img = cu.rasterize(smooth, f, np.tile(SILVER, (len(p), 1)), VIEW["elev"], azim, width=width)
    # same projection as rasterize(), to recover its pixel scale
    a, e = np.radians(azim), np.radians(VIEW["elev"])
    rz = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.sin(e), np.cos(e)], [0, -np.cos(e), np.sin(e)]])
    q = smooth @ (rx @ rz).T
    px_per_mm = width * (1 - 2 * 0.04) / (q[:, :2].max(0) - q[:, :2].min(0)).max()
    bar = np.all(img == (0, 0, 0, 1), axis=-1)  # remove the raster scale bar (a vector bar is drawn instead)
    img[bar] = (1, 1, 1, 0)
    return img, float(px_per_mm)

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    preview = "--preview" in sys.argv
    scales = {}
    for name, dataset, summary in COLUMNS:
        img, ppm = render(name, dataset, summary, width=900 if preview else 2600, step=2 if preview else 1)
        ys, xs = np.nonzero(img[..., 3] > 0)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        stem = f"strip_{name.replace(' ', '_')}{'_preview' if preview else ''}"
        plt.imsave(OUT / f"{stem}.png", img)
        scales[name] = {"png": f"{stem}.png", "px_per_mm": ppm, "shape": list(img.shape[:2])}
        print(name, "rendered", img.shape, f"{ppm:.1f} px/mm", flush=True)
    (OUT / ("strip_scales_preview.json" if preview else "strip_scales.json")).write_text(json.dumps(scales, indent=1))


if __name__ == "__main__":
    main()
