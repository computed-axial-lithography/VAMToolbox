"""Draft layout for the revised Figure 6 (one row per geometry).

  i   target cells: 3 (l) x 2 (z) x 1 (rho) block, in the registered orientation and
      with the same camera as iii
  ii  histogram: filled = within-cell signed CT->target error of all CT surface
      points of all reported cells; black line = residual non-affine landmark
      displacements (l and z components pooled) after the global l-z affine
      lattice fit of Table S6.  Both as probability density, same axis.
  iii 3D close-up of the CT isosurface coloured by signed error
      (signed_summary/closeups/closeup_<geometry>.png)
  iv  SEM placeholder

Statistics are not printed on the panels (they go in the table).
Outputs (signed_summary/figure6/): figure6_draft.svg/.pdf/.png, plus each
column-i unit-cell render and each column-ii histogram as separate files.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.transforms
import matplotlib.legend_handler

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from skimage import measure

import xs_ct_signed_closeups as cu
import xs_ct_signed_table_and_histograms as table
from reproduction_paths import target_path
from xs_ct_signed_figure_histograms import CLIM_UM, CMAP

OUT = table.OUT / "figure6"
ROWS = ["Sheet gyroid", "Skeletal gyroid", "Sheet Schwarz P", "Skeletal diamond", "Octet truss"]
DATASET = {"Sheet gyroid": "007-tpms_gyroid_sheet0", "Skeletal gyroid": "005-tpms_gyroid_skel10",
           "Sheet Schwarz P": "002-tpms_schwarzp", "Skeletal diamond": "006-tpms_diamond_skel",
           "Octet truss": "004-octettruss2"}
XLIM_MM = 0.8
BIN_MM = 0.02
LANDMARK_BIN_MM = 0.1

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial",
                     "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def stem(name: str) -> str:
    return name.replace(" ", "_")


# Orientation the registration selected when mapping the target unit cell onto the
# CT (applied to local (l, rho, z) coordinates as  oriented = local @ M.T  in every
# pipeline).  Names are checked against the saved summaries at run time.
BLOCK_CELLS = (3, 1, 2)  # cells along CT l, rho, z: the same block as the column-iii CT render
_OCTET_ROT270 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
TARGET_ORIENTATION = {
    "Sheet gyroid": ("sign_l+1_rho-1_z-1", np.diag((1.0, -1.0, -1.0)),
                     "final_analysis_gyroid_sheet_23x4/final_gyroid_sheet_summary.json"),
    "Skeletal gyroid": ("fitted rotation, < 0.6 deg from identity", np.eye(3), None),
    "Sheet Schwarz P": ("sign_l+1_rho-1_z+1", np.diag((1.0, -1.0, 1.0)),
                        "final_analysis_schwarzp_22x4/final_schwarzp_summary.json"),
    "Skeletal diamond": ("sign_l-1_rho-1_z-1", np.diag((-1.0, -1.0, -1.0)),
                         "final_analysis_diamond_skeleton_17x4/final_diamond_skeleton_summary.json"),
    "Octet truss": ("rot270_flipx1", _OCTET_ROT270, "final_analysis_octet_22x4/final_octet_summary.json"),
}


def check_orientations() -> None:
    import json
    for name, (label, _, summary) in TARGET_ORIENTATION.items():
        if summary:
            saved = json.loads((table.GEOM / summary).read_text(encoding="utf-8"))["selected_orientation"]
            assert saved == label, (name, saved, label)


def array_mesh(mask: np.ndarray, orientation: np.ndarray, step: int = 1):
    """3 (l) x 1 (rho) x 2 (z) periodic block of the unit cell (first slice == last slice in the stored
    cells, so the period is n-1), closed with caps at the array boundary, then put in
    the CT frame with the registration's orientation."""
    # The octet cell is stored in a 92x92x65 box with empty 13-voxel margins on two
    # axes; the repeating cell is the material extent (as in the pipeline's mapping).
    keep = [np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    mask = mask[keep[0][0]:keep[0][-1] + 1, keep[1][0]:keep[1][-1] + 1, keep[2][0]:keep[2][-1] + 1]
    for ax in range(3):
        assert np.mean(np.take(mask, 0, axis=ax) == np.take(mask, -1, axis=ax)) > 0.97, "cell not periodic"
    period = mask[:-1, :-1, :-1]
    # BLOCK_CELLS counts cells along CT (l, rho, z); map them back to local axes
    # through the orientation (the octet's exchanges l and z).
    reps = [0, 0, 0]
    for i, count in enumerate(BLOCK_CELLS):
        reps[int(np.argmax(np.abs(orientation[i])))] = count
    tiled = np.pad(np.tile(period, reps), ((0, 1), (0, 1), (0, 1)), mode="wrap")[::step, ::step, ::step]
    v, f, _, _ = measure.marching_cubes(np.pad(tiled, 1).astype(float), 0.5, allow_degenerate=False)
    v = (v - 1.0) * step
    v = (v - v.mean(0)) @ orientation.T
    if np.linalg.det(orientation) < 0:      # a reflection reverses triangle winding
        f = f[:, ::-1]
    p = np.column_stack((v[:, 2], v[:, 0], -v[:, 1])) * cu.VOXEL_MM  # same display frame as iii
    return p - p.min(0), f


def see_through_fraction(img: np.ndarray) -> float:
    """Background pixels enclosed by the lattice silhouette, as a fraction of its area."""
    from scipy import ndimage
    solid = img[..., 3] > 0
    background, n = ndimage.label(~solid)
    border = np.unique(np.r_[background[0], background[-1], background[:, 0], background[:, -1]])
    holes = ~solid & ~np.isin(background, border)
    return float(holes.sum() / max(solid.sum() + holes.sum(), 1))


def unit_cell_render(name: str, width: int = 1400) -> np.ndarray:
    mask = np.load(target_path(DATASET[name], "target_unitcell.npy")).astype(bool)
    grey = lambda p: np.tile([0.70, 0.70, 0.72, 1.0], (len(p), 1))
    # same CT-frame orientation and camera as the column-iii render of this geometry
    elev, azim = cu.VIEWS[name]["elev"], cu.VIEWS[name]["azim"]
    p, f = array_mesh(mask, TARGET_ORIENTATION[name][1])
    img = cu.rasterize(cu.taubin(p, f, iterations=4), f, grey(p), elev=elev, azim=azim, width=width, bar_half=16)
    print(f"{name}: unit-cell array, orientation {TARGET_ORIENTATION[name][0]}, view elev {elev}, azim {azim}, "
          f"see-through {see_through_fraction(img):.3f}", flush=True)
    return img


def crop(img: np.ndarray, pad: int = 10) -> np.ndarray:
    alpha = img[..., 3] if img.shape[-1] == 4 else np.ones(img.shape[:2])
    ys, xs = np.nonzero(alpha > 0)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


class GradientSwatch(matplotlib.legend_handler.HandlerBase):
    """Legend key drawn as a blue-to-red strip of the histogram colour map."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        n = 24
        return [plt.Rectangle((-xdescent + width * i / n, -ydescent), width / n * 1.02, height,
                              fc=CMAP(i / (n - 1)), lw=0, transform=trans) for i in range(n)]


# SEM images (FEI/Thermo, 2048 px wide): file, horizontal field width (mm) and stage tilt
# read from each image's data bar.  The 119-px data bar is cropped and replaced by a
# 1 mm scale bar (horizontal; valid in the image plane, foreshortened vertically when tilted).
SEM_DIR = OUT / "selected_SEMs"
SEM = {"Sheet gyroid": ("sheet-gyroid.jpg", 2.98, 52), "Skeletal gyroid": ("skeletal gyroud.jpg", 6.94, 5),
       "Sheet Schwarz P": ("sheet-schwarz.jpg", 5.23, 12), "Skeletal diamond": ("diamond-skeleton.jpg", 4.67, 52),
       "Octet truss": ("octet truss.jpg", 4.94, 52)}
SEM_DATABAR_PX = 119
SEM_BAR_MM = 1.0


def sem_panel(ax, name: str) -> None:
    from PIL import Image
    file, hfw_mm, _ = SEM[name]
    img = np.asarray(Image.open(SEM_DIR / file).convert("L"))
    width = img.shape[1]
    img = img[:-SEM_DATABAR_PX]
    h = img.shape[0]
    Image.fromarray(img).save(OUT / f"sem_{stem(name)}_cropped.png")
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none")
    bar_px = SEM_BAR_MM / hfw_mm * width
    pad, box_h = 0.035 * width, 0.075 * width
    x1, y1 = width - pad, h - pad
    ax.add_patch(plt.Rectangle((x1 - bar_px - 2 * pad, y1 - box_h), bar_px + 2 * pad, box_h + pad * 0.0,
                               fc=(0.2, 0.2, 0.2, 0.8), ec="none", gid=f"SEM_scalebar_box_{stem(name)}"))
    ax.plot([x1 - bar_px - pad, x1 - pad], [y1 - box_h / 2] * 2, color="white", lw=2.0, solid_capstyle="butt",
            gid=f"SEM_scalebar_{stem(name)}")
    ax.set_xlim(0, width); ax.set_ylim(h, 0)
    ax.axis("off")


def histogram(ax, name: str) -> None:
    d = np.load(table.OUT / f"histogram_data_{stem(name)}.npz")
    within = d["within_cell_signed_ct_to_target_um"] / 1000.0
    landmark = np.r_[d["landmark_residual_l_um"], d["landmark_residual_z_um"]] / 1000.0
    edges = np.arange(-XLIM_MM, XLIM_MM + BIN_MM / 2, BIN_MM)
    dens, _ = np.histogram(np.clip(within, edges[0], edges[-1] - 1e-9), edges, density=True)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ax.bar(centres, dens, width=BIN_MM, color=CMAP(colors.Normalize(-CLIM_UM / 1000, CLIM_UM / 1000)(centres)), lw=0)
    ax.stairs(dens, edges, color="0.35", lw=0.4)
    ledges = np.arange(-XLIM_MM, XLIM_MM + LANDMARK_BIN_MM / 2, LANDMARK_BIN_MM)
    ldens, _ = np.histogram(np.clip(landmark, ledges[0], ledges[-1] - 1e-9), ledges, density=True)
    ax.stairs(ldens, ledges, color="black", lw=1.1)
    ax.axvline(0, color="0.5", lw=0.4, ls=":")
    ax.set_xlim(-XLIM_MM, XLIM_MM)
    ax.set_ylim(0, max(dens.max(), ldens.max()) * 1.08)
    ax.tick_params(direction="out", length=2, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cu.load_views()
    check_orientations()
    cells = {}
    for name in ROWS:
        img = crop(unit_cell_render(name))
        plt.imsave(OUT / f"unitcell_{stem(name)}.png", img)
        cells[name] = img
        fig, ax = plt.subplots(figsize=(1.9, 1.3), constrained_layout=True)
        histogram(ax, name); ax.set_xlabel("Signed deviation (mm)"); ax.set_ylabel("Density (1/mm)")
        for ext in ("svg", "pdf"):
            fig.savefig(OUT / f"histogram_{stem(name)}.{ext}")
        plt.close(fig)

    # Built at the printed size: 6.5 in = full text width of a letter page with 1 in
    # margins, so every font size below is the printed size (minimum 8 pt).
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 8})
    fig = plt.figure(figsize=(6.5, 8.9))
    gs = fig.add_gridspec(len(ROWS) + 1, 4, width_ratios=[1.05, 1.25, 1.3, 1.2],
                          height_ratios=[1] * len(ROWS) + [0.42], hspace=0.22, wspace=0.12,
                          left=0.05, right=0.995, top=0.965, bottom=0.035)
    first_row = []
    for r, name in enumerate(ROWS):
        ax = fig.add_subplot(gs[r, 0]); ax.imshow(cells[name], interpolation="none"); ax.axis("off")
        ax.set_title(name, fontsize=8, pad=1)
        row_axes = [ax]
        ax = fig.add_subplot(gs[r, 1]); histogram(ax, name); row_axes.append(ax)
        if r == len(ROWS) - 1:
            ax.set_xlabel("Signed deviation (mm)")
        else:
            ax.set_xticklabels([])
        ax.set_ylabel("Density (1/mm)")
        ax.yaxis.set_label_coords(-0.12, 0.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))
        ax.set_position(matplotlib.transforms.Bbox.from_extents(
            ax.get_position().x0 + 0.045, ax.get_position().y0, ax.get_position().x1, ax.get_position().y1))
        ax = fig.add_subplot(gs[r, 2]); row_axes.append(ax)
        render = OUT.parent / "closeups" / f"closeup_{stem(name)}.png"
        ax.imshow(crop(mpimg.imread(render)), interpolation="none"); ax.axis("off")
        ax = fig.add_subplot(gs[r, 3]); row_axes.append(ax)
        sem_panel(ax, name)
        pos = row_axes[0].get_position()
        fig.text(0.005, 0.5 * (pos.y0 + pos.y1), "ABCDE"[r], fontsize=11, fontweight="bold", va="center")
        if r == 0:
            first_row = row_axes
    for ax, lab in zip(first_row, ["i", "ii", "iii", "iv"]):
        pos = ax.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.988, lab, ha="center", va="top", fontsize=10, fontweight="bold")
    # legend for column ii and shared colour bar for ii/iii
    lax = fig.add_subplot(gs[-1, 0:2]); lax.axis("off")
    swatch = plt.Rectangle((0, 0), 1, 1, lw=0)
    lax.legend(handles=[swatch, plt.Line2D([], [], color="black", lw=1.1)],
               labels=["Within-cell surface deviation", "Lattice: non-affine landmark residual"],
               handler_map={swatch: GradientSwatch()},
               loc="lower right", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=8, handlelength=1.8)
    cax = fig.add_axes([0.56, 0.05, 0.3, 0.009])
    cb = fig.colorbar(plt.cm.ScalarMappable(colors.Normalize(-CLIM_UM / 1000, CLIM_UM / 1000), CMAP),
                      cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Signed deviation, CT → target (mm)", fontsize=8); cb.ax.tick_params(labelsize=8, length=2)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"figure6_draft.{ext}", dpi=300)
    # Illustrator opens PDF-format .ai files directly: vectors and text stay editable,
    # the unit-cell and error renders are embedded at their native resolution.
    import shutil
    shutil.copyfile(OUT / "figure6_draft.pdf", OUT / "figure6_draft.ai")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
