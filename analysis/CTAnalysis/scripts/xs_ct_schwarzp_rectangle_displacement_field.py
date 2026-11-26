"""Render the Schwarz-P smooth field on its unit-cell ownership rectangles."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent.parent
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
ARROW_DISPLAY_SCALE = 80.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field_mm = np.asarray(saved["smooth_field_vox"], dtype=float) * VOXEL_MM

    with (ROOT / "manual_visible_lattice.csv").open(newline="", encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    metadata = json.loads((ROOT / "manual_visible_lattice.json").read_text(encoding="utf-8"))

    dl_mm = field_mm[:, :, 0]
    dz_mm = field_mm[:, :, 2]
    magnitude_mm = np.hypot(dl_mm, dz_mm)
    l_mm = grid[:, :, 0] * VOXEL_MM
    z_mm = grid[:, :, 1] * VOXEL_MM

    # Match the coordinate division map's exact canvas and typography.
    fig = plt.figure(figsize=(8.27, 3.00), facecolor="white")
    axis = fig.add_axes((0.080, 0.225, 0.805, 0.730))
    cmap = plt.get_cmap("viridis")
    norm = colors.Normalize(vmin=0.0, vmax=max(0.001, float(np.nanmax(magnitude_mm))))

    analyzed_edge = "#062536"
    for item in records:
        row = int(item["row"])
        column = int(item["column"])
        l0 = float(item["z_start_initial"]) * VOXEL_MM
        l1 = float(item["z_stop_initial"]) * VOXEL_MM
        z0 = float(item["x_start_initial"]) * VOXEL_MM
        z1 = float(item["x_stop_initial"]) * VOXEL_MM
        axis.add_patch(
            Rectangle(
                (l0, z0),
                l1 - l0,
                z1 - z0,
                facecolor=cmap(norm(magnitude_mm[row, column])),
                edgecolor=analyzed_edge,
                linewidth=1.55,
                alpha=0.52,
                zorder=1,
            )
        )
        if row == 0:
            axis.add_patch(
                Rectangle(
                    (l0, z0),
                    l1 - l0,
                    z1 - z0,
                    facecolor="#D1495B",
                    edgecolor="#68121F",
                    linewidth=1.75,
                    alpha=0.25,
                    hatch="////",
                    zorder=2,
                )
            )

    # The intended 22nd row is schematic only and has no fitted vector.
    last_row = sorted(
        (item for item in records if int(item["row"]) == 20),
        key=lambda item: int(item["column"]),
    )
    unobserved_start = max(float(item["z_stop_initial"]) for item in last_row) * VOXEL_MM
    unobserved_stop = (float(metadata["ct_shape_zyx"][0]) - 0.5) * VOXEL_MM
    if unobserved_stop > unobserved_start:
        for item in last_row:
            z0 = float(item["x_start_initial"]) * VOXEL_MM
            z1 = float(item["x_stop_initial"]) * VOXEL_MM
            axis.add_patch(
                Rectangle(
                    (unobserved_start, z0),
                    unobserved_stop - unobserved_start,
                    z1 - z0,
                    facecolor="#6B7280",
                    edgecolor="#16181C",
                    linewidth=1.75,
                    alpha=0.24,
                    hatch="xx",
                    linestyle="--",
                    zorder=2,
                )
            )

    # A broad white underlay separates every arrow from the colored cells;
    # the second quiver supplies the dark, high-contrast vector itself.
    axis.quiver(
        l_mm,
        z_mm,
        dl_mm * ARROW_DISPLAY_SCALE,
        dz_mm * ARROW_DISPLAY_SCALE,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0105,
        headwidth=5.2,
        headlength=6.6,
        headaxislength=5.6,
        zorder=5,
    )
    arrows = axis.quiver(
        l_mm,
        z_mm,
        dl_mm * ARROW_DISPLAY_SCALE,
        dz_mm * ARROW_DISPLAY_SCALE,
        color="#080B0D",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0058,
        headwidth=5.0,
        headlength=6.4,
        headaxislength=5.4,
        zorder=6,
    )
    axis.scatter(l_mm, z_mm, s=10, color="#080B0D", edgecolors="white", linewidths=0.35, zorder=7)

    axis.quiverkey(
        arrows,
        0.705,
        0.955,
        0.020 * ARROW_DISPLAY_SCALE,
        "0.020 mm displacement (80× display)",
        coordinates="axes",
        labelpos="E",
        fontproperties={"size": 8},
        color="#080B0D",
    )

    l_stop = (float(metadata["ct_shape_zyx"][0]) - 0.5) * VOXEL_MM
    z_stop = (float(metadata["ct_shape_zyx"][2]) - 0.5) * VOXEL_MM
    axis.set_xlim(-0.5 * VOXEL_MM, l_stop)
    axis.set_ylim(-0.5 * VOXEL_MM, z_stop)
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

    stem = OUT / "schwarzp_unit_cell_rectangle_displacement_field_A4_width"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
