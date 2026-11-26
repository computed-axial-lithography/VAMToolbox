"""Create horizontal signed Schwarz-P in-plane displacement circle maps."""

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


def draw_component(
    axis: plt.Axes,
    l_mm: np.ndarray,
    z_mm: np.ndarray,
    values_mm: np.ndarray,
    limit_mm: float,
    title: str,
) -> object:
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
        c=values_mm,
        s=58,
        cmap="coolwarm",
        vmin=-limit_mm,
        vmax=limit_mm,
        edgecolors="#111111",
        linewidths=0.55,
        zorder=2,
    )
    axis.set_title(title, loc="left", fontsize=9, fontweight="semibold", pad=4)
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=2)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=2)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    return artist


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field_mm = np.asarray(saved["smooth_field_vox"], dtype=float) * VOXEL_MM

    l_mm = grid[:, :, 0] * VOXEL_MM
    z_mm = grid[:, :, 1] * VOXEL_MM
    dl_mm = field_mm[:, :, 0]
    dz_mm = field_mm[:, :, 2]
    limit_mm = max(
        0.001,
        float(np.nanmax(np.abs(dl_mm))),
        float(np.nanmax(np.abs(dz_mm))),
    )

    fig = plt.figure(figsize=(8.27, 5.00), facecolor="white")
    layout = fig.add_gridspec(
        2,
        1,
        left=0.090,
        right=0.855,
        bottom=0.105,
        top=0.965,
        hspace=0.43,
    )
    axes = [fig.add_subplot(layout[index, 0]) for index in range(2)]
    artist = draw_component(axes[0], l_mm, z_mm, dl_mm, limit_mm, r"Signed $\Delta l$")
    draw_component(axes[1], l_mm, z_mm, dz_mm, limit_mm, r"Signed $\Delta z$")

    l_bounds = (-0.5 * VOXEL_MM, (880.0 - 0.5) * VOXEL_MM)
    z_bounds = (-0.5 * VOXEL_MM, (254.0 - 0.5) * VOXEL_MM)
    for axis in axes:
        axis.set_xlim(*l_bounds)
        axis.set_ylim(*z_bounds)

    color_axis = fig.add_axes((0.890, 0.215, 0.018, 0.650))
    colorbar = fig.colorbar(artist, cax=color_axis)
    colorbar.set_label("Signed displacement (mm)", fontsize=8, labelpad=4)
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    stem = OUT / "schwarzp_signed_inplane_displacement_circle_maps_horizontal"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
