"""Visualize Schwarz-P global affine deformation and residual lattice warp."""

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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402
import xs_ct_schwarzp_macro_deformation_statistics as macro  # noqa: E402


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
HALF_PANEL_OUT = OUT / "panels_b_c_half_size_no_legend"
VOXEL_MM = 0.046
Y_STOP = 59
RESIDUAL_DISPLAY_SCALE = 6.0


def fit_affine(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, columns = np.indices(grid.shape[:2])
    nominal = np.stack(
        (
            rows * macro.NOMINAL_PITCH_MM,
            columns * macro.NOMINAL_PITCH_MM,
        ),
        axis=-1,
    )
    design = np.column_stack((nominal.reshape(-1, 2), np.ones(grid.size // 2)))
    coefficients, _, _, _ = np.linalg.lstsq(design, grid.reshape(-1, 2), rcond=None)
    affine = coefficients[:2].T
    translation = coefficients[2]
    fitted = (design @ coefficients).reshape(grid.shape)
    return nominal, affine, translation, fitted


def draw_grid(axis: plt.Axes, grid: np.ndarray, color: str, linestyle: str, label: str, width: float) -> None:
    for column in range(grid.shape[1]):
        axis.plot(
            grid[:, column, 0],
            grid[:, column, 1],
            color=color,
            linestyle=linestyle,
            linewidth=width,
            alpha=0.92,
            label=label if column == 0 else None,
            zorder=3,
        )
    for row in range(grid.shape[0]):
        axis.plot(
            grid[row, :, 0],
            grid[row, :, 1],
            color=color,
            linestyle=linestyle,
            linewidth=width,
            alpha=0.92,
            zorder=3,
        )


def show_ct(axis: plt.Axes, projection: np.ndarray, alpha: float = 1.0) -> None:
    upper = max(0.02, float(np.percentile(projection, 99.7)))
    axis.imshow(
        projection.T,
        origin="lower",
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        alpha=alpha,
        interpolation="nearest",
        extent=(
            -0.5 * VOXEL_MM,
            (projection.shape[0] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (projection.shape[1] - 0.5) * VOXEL_MM,
        ),
        zorder=0,
    )
    axis.set_xlim(-0.5 * VOXEL_MM, (projection.shape[0] - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (projection.shape[1] - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=2)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=2)
    axis.tick_params(labelsize=8, width=0.8, length=3)


def save_panel_a_75_percent(affine: np.ndarray) -> tuple[Path, Path]:
    """Save panel (a) at 75% of its original plotted size with 8 pt text."""

    pitch = macro.NOMINAL_PITCH_MM
    nominal_cell = np.asarray(((0.0, 0.0), (pitch, 0.0), (pitch, pitch), (0.0, pitch)))
    affine_cell = nominal_cell @ affine.T

    # In the full A4 composition panel (a) has a 2.303-inch plotted width.
    # Preserve 8 pt typography while reducing that plotted width to 75%.
    figure = plt.figure(figsize=(2.55, 2.70), facecolor="white")
    axis = figure.add_axes((0.25, 0.17, 0.68, 0.68))
    axis.add_patch(
        Polygon(
            nominal_cell,
            closed=True,
            fill=False,
            edgecolor="#555555",
            linewidth=1.6,
            linestyle="--",
            label="Nominal 3 mm cell",
        )
    )
    axis.add_patch(
        Polygon(
            affine_cell,
            closed=True,
            facecolor="#4C9BE8",
            edgecolor="#0D4F8B",
            linewidth=1.8,
            alpha=0.34,
            label="Global affine cell",
        )
    )
    axis.scatter(affine_cell[:, 0], affine_cell[:, 1], s=18, color="#0D4F8B", zorder=4)
    padding = 0.35
    low = np.minimum(np.min(nominal_cell, axis=0), np.min(affine_cell, axis=0)) - padding
    high = np.maximum(np.max(nominal_cell, axis=0), np.max(affine_cell, axis=0)) + padding
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Local l (mm)", fontsize=8)
    axis.set_ylabel("Local z (mm)", fontsize=8)
    axis.tick_params(labelsize=8, width=0.8, length=3)
    axis.grid(alpha=0.17)
    axis.set_title(
        "(a) Global affine deformation\nof one cell",
        loc="left",
        fontsize=8,
        fontweight="semibold",
    )

    stem = OUT / "schwarzp_macro_deformation_panel_a_75_percent_original_size"
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, dpi=300, facecolor="white")
    plt.close(figure)
    return png_path, pdf_path


def save_half_size_no_legend_panels(
    grid: np.ndarray,
    fitted: np.ndarray,
    residual: np.ndarray,
    residual_magnitude: np.ndarray,
    projection: np.ndarray,
) -> tuple[Path, Path, Path]:
    """Save standalone half-size Schwarz-P panels (b) and (c)."""

    HALF_PANEL_OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = HALF_PANEL_OUT / "schwarzp_macro_deformation_panels_b_c_half_size_no_legend.pdf"
    outputs: list[Path] = []
    with PdfPages(pdf_path) as pdf_pages:
        # Panel (b): CT plus affine and observed grids, intentionally no legend.
        fig_b = plt.figure(figsize=(5.845, 2.75), facecolor="white")
        axis_b = fig_b.add_axes((0.115, 0.205, 0.855, 0.690))
        show_ct(axis_b, projection, alpha=0.76)
        draw_grid(axis_b, fitted, "#1676B8", "--", "Global affine grid", 1.05)
        draw_grid(axis_b, grid, "#E66101", "-", "Manual CT lattice", 1.05)
        axis_b.scatter(
            fitted[:, :, 0],
            fitted[:, :, 1],
            s=10,
            facecolor="white",
            edgecolor="#1676B8",
            linewidth=0.65,
            zorder=4,
        )
        axis_b.scatter(
            grid[:, :, 0],
            grid[:, :, 1],
            s=9,
            color="#E66101",
            edgecolor="white",
            linewidth=0.30,
            zorder=5,
        )
        axis_b.set_title(
            "(b) Schwarz-P: affine grid versus observed CT lattice",
            loc="left",
            fontsize=9,
            fontweight="semibold",
            pad=4,
        )
        b_png = HALF_PANEL_OUT / "schwarzp_macro_deformation_panel_b_horizontal_half_size_no_legend.png"
        fig_b.savefig(b_png, dpi=300, facecolor="white")
        pdf_pages.savefig(fig_b, dpi=300, facecolor="white")
        plt.close(fig_b)
        outputs.append(b_png)

        # Panel (c): no legend/key; colorbar remains because it is the metric scale.
        fig_c = plt.figure(figsize=(5.845, 2.75), facecolor="white")
        axis_c = fig_c.add_axes((0.115, 0.205, 0.715, 0.690))
        show_ct(axis_c, projection, alpha=0.55)
        axis_c.quiver(
            fitted[:, :, 0],
            fitted[:, :, 1],
            residual[:, :, 0] * RESIDUAL_DISPLAY_SCALE,
            residual[:, :, 1] * RESIDUAL_DISPLAY_SCALE,
            color="white",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.010,
            headwidth=2.8,
            headlength=3.4,
            headaxislength=3.0,
            zorder=4,
        )
        arrows = axis_c.quiver(
            fitted[:, :, 0],
            fitted[:, :, 1],
            residual[:, :, 0] * RESIDUAL_DISPLAY_SCALE,
            residual[:, :, 1] * RESIDUAL_DISPLAY_SCALE,
            residual_magnitude,
            cmap="viridis",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.0055,
            headwidth=2.6,
            headlength=3.2,
            headaxislength=2.8,
            edgecolors="#111111",
            linewidths=0.30,
            zorder=5,
        )
        axis_c.scatter(
            fitted[:, :, 0],
            fitted[:, :, 1],
            c=residual_magnitude,
            cmap="viridis",
            s=10,
            edgecolors="black",
            linewidths=0.30,
            zorder=6,
        )
        axis_c.set_title(
            "(c) Schwarz-P: residual warp after affine removal",
            loc="left",
            fontsize=9,
            fontweight="semibold",
            pad=4,
        )
        color_axis = fig_c.add_axes((0.855, 0.285, 0.022, 0.510))
        colorbar = fig_c.colorbar(arrows, cax=color_axis)
        colorbar.set_label("Residual magnitude (mm)", fontsize=8, labelpad=3)
        colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)
        c_png = HALF_PANEL_OUT / "schwarzp_macro_deformation_panel_c_horizontal_half_size_no_legend.png"
        fig_c.savefig(c_png, dpi=300, facecolor="white")
        pdf_pages.savefig(fig_c, dpi=300, facecolor="white")
        plt.close(fig_c)
        outputs.append(c_png)

    return outputs[0], outputs[1], pdf_path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = macro.load_grid()
    _, affine, translation, fitted = fit_affine(grid)
    residual = grid - fitted
    residual_magnitude = np.linalg.norm(residual, axis=2)
    stats = json.loads(
        (
            HERE
            / "standardized_ct_analysis"
            / "five_geometry_summaries"
            / "schwarzp_macro_deformation_statistics.json"
        ).read_text(encoding="utf-8")
    )["global_affine_all_visible_rows"]

    summary = json.loads((ROOT / "final_schwarzp_summary.json").read_text(encoding="utf-8"))
    raw = tifffile.imread(dataset_root("002-tpms_schwarzp") / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    projection = np.mean(segmented, axis=1)

    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    layout = fig.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.925,
        bottom=0.105,
        top=0.925,
        width_ratios=(0.78, 2.22),
        height_ratios=(1.0, 1.0),
        wspace=0.27,
        hspace=0.34,
    )

    # (a) One-cell view of the global affine component, with translation
    # omitted because it changes placement rather than cell shape.
    left_layout = layout[:, 0].subgridspec(2, 1, height_ratios=(1.35, 0.65), hspace=0.12)
    axis_a = fig.add_subplot(left_layout[0, 0])
    pitch = macro.NOMINAL_PITCH_MM
    nominal_cell = np.asarray(((0.0, 0.0), (pitch, 0.0), (pitch, pitch), (0.0, pitch)))
    affine_cell = nominal_cell @ affine.T
    axis_a.add_patch(
        Polygon(
            nominal_cell,
            closed=True,
            fill=False,
            edgecolor="#555555",
            linewidth=1.6,
            linestyle="--",
            label="Nominal 3 mm cell",
        )
    )
    axis_a.add_patch(
        Polygon(
            affine_cell,
            closed=True,
            facecolor="#4C9BE8",
            edgecolor="#0D4F8B",
            linewidth=1.8,
            alpha=0.34,
            label="Global affine cell",
        )
    )
    axis_a.scatter(affine_cell[:, 0], affine_cell[:, 1], s=18, color="#0D4F8B", zorder=4)
    padding = 0.35
    low = np.minimum(np.min(nominal_cell, axis=0), np.min(affine_cell, axis=0)) - padding
    high = np.maximum(np.max(nominal_cell, axis=0), np.max(affine_cell, axis=0)) + padding
    axis_a.set_xlim(low[0], high[0])
    axis_a.set_ylim(low[1], high[1])
    axis_a.set_aspect("equal", adjustable="box")
    axis_a.set_xlabel("Local l (mm)", fontsize=8)
    axis_a.set_ylabel("Local z (mm)", fontsize=8)
    axis_a.tick_params(labelsize=8)
    axis_a.grid(alpha=0.17)
    axis_a.legend(frameon=False, fontsize=8, loc="upper right")
    axis_a.set_title("(a) Global affine deformation of one cell", loc="left", fontsize=9, fontweight="semibold")
    info_axis = fig.add_subplot(left_layout[1, 0])
    info_axis.axis("off")
    info_axis.text(
        0.03,
        0.98,
        "Placement translation\n"
        f"  Δl = {stats['translation_l_mm']:+.3f} mm\n"
        f"  Δz = {stats['translation_z_mm']:+.3f} mm\n\n"
        f"Rotation = {stats['polar_rotation_degrees']:+.2f}°\n"
        f"l shrinkage = {stats['global_shrinkage_l_percent']:.1f}%\n"
        f"z shrinkage = {stats['global_shrinkage_z_percent']:.1f}%\n"
        f"Axis angle = {stats['global_axis_included_angle_degrees']:.2f}°\n"
        f"Shear deviation = {stats['global_shear_angle_deviation_degrees']:+.2f}°",
        transform=info_axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#777777", "alpha": 0.94},
    )

    # (b) The affine grid is the best single parallelogram lattice; the manual
    # grid follows the actual CT bending and pitch variation.
    axis_b = fig.add_subplot(layout[0, 1])
    show_ct(axis_b, projection, alpha=0.76)
    draw_grid(axis_b, fitted, "#1676B8", "--", "Global affine grid", 1.15)
    draw_grid(axis_b, grid, "#E66101", "-", "Manual CT lattice", 1.15)
    axis_b.scatter(fitted[:, :, 0], fitted[:, :, 1], s=12, facecolor="white", edgecolor="#1676B8", linewidth=0.7, zorder=4)
    axis_b.scatter(grid[:, :, 0], grid[:, :, 1], s=11, color="#E66101", edgecolor="white", linewidth=0.35, zorder=5)
    axis_b.legend(frameon=True, fontsize=8, loc="lower left", facecolor="white", framealpha=0.90)
    axis_b.set_title("(b) One global affine grid versus the observed CT lattice", loc="left", fontsize=9, fontweight="semibold")

    # (c) Residual arrows are magnified, but their colors retain true values.
    axis_c = fig.add_subplot(layout[1, 1])
    show_ct(axis_c, projection, alpha=0.55)
    axis_c.quiver(
        fitted[:, :, 0],
        fitted[:, :, 1],
        residual[:, :, 0] * RESIDUAL_DISPLAY_SCALE,
        residual[:, :, 1] * RESIDUAL_DISPLAY_SCALE,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.011,
        headwidth=2.8,
        headlength=3.4,
        headaxislength=3.0,
        zorder=4,
    )
    arrows = axis_c.quiver(
        fitted[:, :, 0],
        fitted[:, :, 1],
        residual[:, :, 0] * RESIDUAL_DISPLAY_SCALE,
        residual[:, :, 1] * RESIDUAL_DISPLAY_SCALE,
        residual_magnitude,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.006,
        headwidth=2.6,
        headlength=3.2,
        headaxislength=2.8,
        edgecolors="#111111",
        linewidths=0.35,
        zorder=5,
    )
    axis_c.scatter(
        fitted[:, :, 0],
        fitted[:, :, 1],
        c=residual_magnitude,
        cmap="viridis",
        s=22,
        edgecolors="black",
        linewidths=0.45,
        zorder=6,
    )
    residual_scale_key = axis_c.quiverkey(
        arrows,
        0.71,
        0.955,
        0.200 * RESIDUAL_DISPLAY_SCALE,
        "0.20 mm residual (6× display)",
        coordinates="axes",
        labelpos="E",
        fontproperties={"size": 8},
    )
    residual_scale_key.remove()
    axis_c.set_title("(c) Non-affine residual warp after global affine removal", loc="left", fontsize=9, fontweight="semibold")
    color_axis = fig.add_axes((0.940, 0.165, 0.014, 0.270))
    colorbar = fig.colorbar(arrows, cax=color_axis)
    colorbar.set_label("True residual magnitude (mm)", fontsize=8, labelpad=3)
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    fig.suptitle("Schwarz-P macro-deformation decomposition", fontsize=13, fontweight="semibold", y=0.975)
    fig.text(
        0.5,
        0.035,
        "Manual CT landmark = global placement/rotation/shrinkage/shear + non-affine bending and pitch variation. "
        "Only panel (c) arrows are magnified; all coordinates and color values are true millimetres.",
        ha="center",
        va="center",
        fontsize=8,
        wrap=True,
    )

    stem = OUT / "schwarzp_macro_deformation_visual_map_A4_landscape"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")
    for output in save_panel_a_75_percent(affine):
        print(f"Saved {output}")
    for output in save_half_size_no_legend_panels(
        grid,
        fitted,
        residual,
        residual_magnitude,
        projection,
    ):
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
