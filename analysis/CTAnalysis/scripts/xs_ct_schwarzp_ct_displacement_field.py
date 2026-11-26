"""Overlay the finalized Schwarz-P displacement field on the CT projection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from reproduction_paths import dataset_root

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib import colors
from matplotlib.cm import ScalarMappable


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402


ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = (
    HERE
    / "standardized_ct_analysis"
    / "Figures"
    / "registration_confidence_proposals_schwarzp"
)
VOXEL_MM = 0.046
Y_STOP = 59
ARROW_DISPLAY_SCALE = 110.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "final_schwarzp_summary.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field_mm = np.asarray(saved["smooth_field_vox"], dtype=float) * VOXEL_MM

    raw = tifffile.imread(dataset_root("002-tpms_schwarzp") / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    projection = np.mean(segmented, axis=1)

    dl_mm = field_mm[:, :, 0]
    dz_mm = field_mm[:, :, 2]
    magnitude_mm = np.hypot(dl_mm, dz_mm)
    l_mm = grid[:, :, 0] * VOXEL_MM
    z_mm = grid[:, :, 1] * VOXEL_MM
    norm = colors.Normalize(vmin=0.0, vmax=max(0.001, float(np.nanmax(magnitude_mm))))
    cmap = plt.get_cmap("viridis")

    fig = plt.figure(figsize=(8.27, 3.00), facecolor="white")
    axis = fig.add_axes((0.080, 0.225, 0.805, 0.730))
    upper = max(0.02, float(np.percentile(projection, 99.7)))
    axis.imshow(
        projection.T,
        origin="lower",
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
        extent=(
            -0.5 * VOXEL_MM,
            (projection.shape[0] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (projection.shape[1] - 0.5) * VOXEL_MM,
        ),
        zorder=0,
    )

    # White underlay keeps the larger dark vectors legible over both bright
    # voids and dark segmented material.
    axis.quiver(
        l_mm,
        z_mm,
        dl_mm * ARROW_DISPLAY_SCALE,
        dz_mm * ARROW_DISPLAY_SCALE,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0085,
        headwidth=3.4,
        headlength=4.2,
        headaxislength=3.7,
        zorder=4,
    )
    arrows = axis.quiver(
        l_mm,
        z_mm,
        dl_mm * ARROW_DISPLAY_SCALE,
        dz_mm * ARROW_DISPLAY_SCALE,
        magnitude_mm,
        cmap=cmap,
        norm=norm,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0046,
        headwidth=3.2,
        headlength=4.0,
        headaxislength=3.5,
        edgecolors="#080B0D",
        linewidths=0.35,
        zorder=5,
    )
    axis.scatter(
        l_mm,
        z_mm,
        c=magnitude_mm,
        cmap=cmap,
        norm=norm,
        s=26,
        edgecolors="black",
        linewidths=0.55,
        zorder=6,
    )
    arrow_key = axis.quiverkey(
        arrows,
        0.705,
        0.955,
        0.020 * ARROW_DISPLAY_SCALE,
        "0.020 mm displacement (110× display)",
        coordinates="axes",
        labelpos="E",
        fontproperties={"size": 8},
    )

    axis.set_xlim(-0.5 * VOXEL_MM, (projection.shape[0] - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (projection.shape[1] - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=3)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=3)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    color_axis = fig.add_axes((0.905, 0.300, 0.016, 0.535))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis)
    colorbar.set_label("True in-plane displacement (mm)", fontsize=8, labelpad=4)
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    stem = OUT / "schwarzp_ct_scan_displacement_field_A4_width"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")

    # Clean publication variant without the reference arrow or its text.
    arrow_key.remove()
    clean_stem = OUT / "schwarzp_ct_scan_displacement_field_no_arrow_key_A4_width"
    fig.savefig(clean_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(clean_stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {clean_stem.with_suffix('.png')}")
    print(f"Saved {clean_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
