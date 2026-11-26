"""Create a horizontal Schwarz-P combined in-plane displacement circle map."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field_mm = np.asarray(saved["smooth_field_vox"], dtype=float) * VOXEL_MM

    l_mm = grid[:, :, 0] * VOXEL_MM
    z_mm = grid[:, :, 1] * VOXEL_MM
    magnitude_mm = np.hypot(field_mm[:, :, 0], field_mm[:, :, 2])

    fig = plt.figure(figsize=(8.27, 3.00), facecolor="white")
    axis = fig.add_axes((0.080, 0.225, 0.805, 0.730))
    for column in range(l_mm.shape[1]):
        axis.plot(
            l_mm[:, column],
            z_mm[:, column],
            color="#6B7280",
            linewidth=0.65,
            alpha=0.50,
            zorder=0,
        )
    for row in range(l_mm.shape[0]):
        axis.plot(
            l_mm[row],
            z_mm[row],
            color="#6B7280",
            linewidth=0.65,
            alpha=0.50,
            zorder=0,
        )

    artist = axis.scatter(
        l_mm,
        z_mm,
        c=magnitude_mm,
        s=64,
        cmap="viridis",
        vmin=0.0,
        vmax=max(0.001, float(np.nanmax(magnitude_mm))),
        edgecolors="#111111",
        linewidths=0.60,
        zorder=2,
    )
    axis.set_xlim(-0.5 * VOXEL_MM, (880.0 - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (254.0 - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=3)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=3)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    color_axis = fig.add_axes((0.905, 0.300, 0.016, 0.535))
    colorbar = fig.colorbar(artist, cax=color_axis)
    colorbar.set_label(
        r"$|d_{lz}|=\sqrt{(\Delta l)^2+(\Delta z)^2}$ (mm)",
        fontsize=8,
        labelpad=4,
    )
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    stem = OUT / "schwarzp_combined_inplane_displacement_magnitude_circle_map_horizontal"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
