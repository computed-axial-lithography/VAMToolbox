"""Create matched macro-deformation decomposition maps for four CT geometries.

The figure design matches ``xs_ct_schwarzp_macro_deformation_visual.py``:

* panel (a) shows the single-cell global affine deformation;
* panel (b) compares that one global affine lattice with the observed CT lattice;
* panel (c) shows the non-affine landmark residual after affine removal.

Panel (c) arrow directions are physical and arrow lengths are enlarged only for
legibility.  Their colors always report the true residual magnitude in mm.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from reproduction_paths import dataset_root

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_other_geometry_displacement_field_maps as source  # noqa: E402


STANDARD = HERE / "standardized_ct_analysis"
GEOMETRIES = STANDARD / "geometries"
OUT = STANDARD / "Figures" / "macro_deformation_visual_maps"
PANEL_B_OUT = OUT / "panel_b_half_size"
PANEL_B_NO_LEGEND_OUT = OUT / "panel_b_half_size_no_legend"
VOXEL_MM = 0.046
RESIDUAL_DISPLAY_SCALE = 6.0


@dataclass
class GeometryData:
    name: str
    stem: str
    observed_grid_vox: np.ndarray
    projection: np.ndarray
    nominal_pitch_l_vox: float = 65.0
    nominal_pitch_z_vox: float = 65.0
    scope_note: str = ""


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def fit_affine(
    observed_mm: np.ndarray,
    pitch_l_mm: float,
    pitch_z_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, columns = np.indices(observed_mm.shape[:2])
    nominal = np.stack((rows * pitch_l_mm, columns * pitch_z_mm), axis=-1)
    finite = np.isfinite(observed_mm).all(axis=2)
    design = np.column_stack((nominal[finite], np.ones(np.count_nonzero(finite))))
    coefficients, _, _, _ = np.linalg.lstsq(design, observed_mm[finite], rcond=None)
    affine = coefficients[:2].T
    translation = coefficients[2]
    full_design = np.column_stack((nominal.reshape(-1, 2), np.ones(nominal.size // 2)))
    fitted = (full_design @ coefficients).reshape(observed_mm.shape)
    residual = observed_mm - fitted
    return nominal, affine, translation, fitted, residual


def affine_statistics(
    observed: np.ndarray,
    fitted: np.ndarray,
    affine: np.ndarray,
    translation: np.ndarray,
) -> dict[str, float]:
    finite = np.isfinite(observed).all(axis=2)
    residual = observed[finite] - fitted[finite]
    residual_magnitude = np.linalg.norm(residual, axis=1)
    u, _, vt = np.linalg.svd(affine)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    l_vector = affine[:, 0]
    z_vector = affine[:, 1]
    scale_l = float(np.linalg.norm(l_vector))
    scale_z = float(np.linalg.norm(z_vector))
    included_angle = float(
        np.degrees(
            np.arccos(
                np.clip(
                    np.dot(l_vector, z_vector) / (scale_l * scale_z),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    centered = observed[finite] - np.mean(observed[finite], axis=0)
    denominator = float(np.sum(centered**2))
    r_squared = 1.0 - float(np.sum(residual**2)) / denominator if denominator else float("nan")
    return {
        "translation_l_mm": float(translation[0]),
        "translation_z_mm": float(translation[1]),
        "rotation_degrees": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
        "shrinkage_l_percent": 100.0 * (1.0 - scale_l),
        "shrinkage_z_percent": 100.0 * (1.0 - scale_z),
        "included_angle_degrees": included_angle,
        "shear_degrees": included_angle - 90.0,
        "r_squared": r_squared,
        "residual_rms_mm": float(np.sqrt(np.mean(residual_magnitude**2))),
        "residual_max_mm": float(np.max(residual_magnitude)),
    }


def draw_grid(
    axis: plt.Axes,
    grid: np.ndarray,
    color: str,
    linestyle: str,
    label: str,
    width: float,
) -> None:
    for column in range(grid.shape[1]):
        values = grid[:, column]
        finite = np.isfinite(values).all(axis=1)
        axis.plot(
            values[finite, 0],
            values[finite, 1],
            color=color,
            linestyle=linestyle,
            linewidth=width,
            alpha=0.92,
            label=label if column == 0 else None,
            zorder=3,
        )
    for row in range(grid.shape[0]):
        values = grid[row]
        finite = np.isfinite(values).all(axis=1)
        axis.plot(
            values[finite, 0],
            values[finite, 1],
            color=color,
            linestyle=linestyle,
            linewidth=width,
            alpha=0.92,
            zorder=3,
        )


def show_ct(axis: plt.Axes, projection: np.ndarray, alpha: float) -> None:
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


def save_figure(data: GeometryData) -> tuple[Path, Path]:
    observed = np.asarray(data.observed_grid_vox, dtype=float) * VOXEL_MM
    pitch_l = data.nominal_pitch_l_vox * VOXEL_MM
    pitch_z = data.nominal_pitch_z_vox * VOXEL_MM
    _, affine, translation, fitted, residual = fit_affine(observed, pitch_l, pitch_z)
    stats = affine_statistics(observed, fitted, affine, translation)
    residual_magnitude = np.linalg.norm(residual, axis=2)
    finite = np.isfinite(observed).all(axis=2)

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

    left_layout = layout[:, 0].subgridspec(2, 1, height_ratios=(1.35, 0.65), hspace=0.12)
    axis_a = fig.add_subplot(left_layout[0, 0])
    nominal_cell = np.asarray(((0.0, 0.0), (pitch_l, 0.0), (pitch_l, pitch_z), (0.0, pitch_z)))
    affine_cell = nominal_cell @ affine.T
    axis_a.add_patch(
        Polygon(
            nominal_cell,
            closed=True,
            fill=False,
            edgecolor="#555555",
            linewidth=1.6,
            linestyle="--",
            label="Nominal cell",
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
        f"Rotation = {stats['rotation_degrees']:+.2f}°\n"
        f"l shrinkage = {stats['shrinkage_l_percent']:.1f}%\n"
        f"z shrinkage = {stats['shrinkage_z_percent']:.1f}%\n"
        f"Axis angle = {stats['included_angle_degrees']:.2f}°\n"
        f"Shear deviation = {stats['shear_degrees']:+.2f}°\n"
        f"Affine R² = {stats['r_squared']:.5f}",
        transform=info_axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#777777", "alpha": 0.94},
    )

    axis_b = fig.add_subplot(layout[0, 1])
    show_ct(axis_b, data.projection, alpha=0.76)
    draw_grid(axis_b, fitted, "#1676B8", "--", "Global affine grid", 1.15)
    draw_grid(axis_b, observed, "#E66101", "-", "Observed CT lattice", 1.15)
    axis_b.scatter(fitted[..., 0][finite], fitted[..., 1][finite], s=12, facecolor="white", edgecolor="#1676B8", linewidth=0.7, zorder=4)
    axis_b.scatter(observed[..., 0][finite], observed[..., 1][finite], s=11, color="#E66101", edgecolor="white", linewidth=0.35, zorder=5)
    axis_b.legend(frameon=True, fontsize=8, loc="lower left", facecolor="white", framealpha=0.90)
    axis_b.set_title("(b) One global affine grid versus the observed CT lattice", loc="left", fontsize=9, fontweight="semibold")

    axis_c = fig.add_subplot(layout[1, 1])
    show_ct(axis_c, data.projection, alpha=0.55)
    axis_c.quiver(
        fitted[..., 0][finite],
        fitted[..., 1][finite],
        residual[..., 0][finite] * RESIDUAL_DISPLAY_SCALE,
        residual[..., 1][finite] * RESIDUAL_DISPLAY_SCALE,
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
        fitted[..., 0][finite],
        fitted[..., 1][finite],
        residual[..., 0][finite] * RESIDUAL_DISPLAY_SCALE,
        residual[..., 1][finite] * RESIDUAL_DISPLAY_SCALE,
        residual_magnitude[finite],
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
        fitted[..., 0][finite],
        fitted[..., 1][finite],
        c=residual_magnitude[finite],
        cmap="viridis",
        s=22,
        edgecolors="black",
        linewidths=0.45,
        zorder=6,
    )
    axis_c.set_title("(c) Non-affine residual warp after global affine removal", loc="left", fontsize=9, fontweight="semibold")
    color_axis = fig.add_axes((0.940, 0.165, 0.014, 0.270))
    colorbar = fig.colorbar(arrows, cax=color_axis)
    colorbar.set_label("True residual magnitude (mm)", fontsize=8, labelpad=3)
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    fig.suptitle(f"{data.name} macro-deformation decomposition", fontsize=13, fontweight="semibold", y=0.975)
    footer = (
        "Observed CT landmark = global placement/rotation/shrinkage/shear + non-affine bending and pitch variation. "
        "Panel (c) arrows are magnified 6×; all coordinates and color values are true millimetres."
    )
    if data.scope_note:
        footer += f" {data.scope_note}"
    fig.text(0.5, 0.035, footer, ha="center", va="center", fontsize=8, wrap=True)

    stem = OUT / f"{data.stem}_macro_deformation_visual_map_A4_landscape"
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def save_panel_b_half_size(
    data: GeometryData,
    pdf_pages: PdfPages,
    *,
    include_legend: bool = True,
) -> Path:
    """Save panel (b) alone on a consistent half-A4-width canvas."""

    observed = np.asarray(data.observed_grid_vox, dtype=float) * VOXEL_MM
    pitch_l = data.nominal_pitch_l_vox * VOXEL_MM
    pitch_z = data.nominal_pitch_z_vox * VOXEL_MM
    _, _, _, fitted, _ = fit_affine(observed, pitch_l, pitch_z)
    finite = np.isfinite(observed).all(axis=2)

    tighten_transverse = data.stem in {
        "gyroid_skeleton",
        "gyroid_sheet",
        "diamond_skeleton",
    }
    z_limits: tuple[float, float] | None = None
    figure_width = 5.845  # Half of A4 landscape width.
    if tighten_transverse:
        z_values = np.concatenate(
            (
                observed[..., 1][finite],
                fitted[..., 1][finite],
            )
        )
        z_padding = 0.5 * pitch_z
        z_limits = (
            float(np.min(z_values) - z_padding),
            float(np.max(z_values) + z_padding),
        )

        # Preserve true physical aspect ratio and remove the corresponding
        # unused page margin rather than stretching the CT image vertically.
        left_inches = 0.672
        right_inches = 0.175
        bottom_inches = 0.55
        top_inches = 0.45
        axis_width_inches = figure_width - left_inches - right_inches
        x_span_mm = data.projection.shape[0] * VOXEL_MM
        z_span_mm = z_limits[1] - z_limits[0]
        axis_height_inches = axis_width_inches * z_span_mm / x_span_mm
        figure_height = bottom_inches + axis_height_inches + top_inches
        fig = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
        axis = fig.add_axes(
            (
                left_inches / figure_width,
                bottom_inches / figure_height,
                axis_width_inches / figure_width,
                axis_height_inches / figure_height,
            )
        )
    else:
        # The Octet panel already uses its transverse extent efficiently.
        fig = plt.figure(figsize=(figure_width, 2.75), facecolor="white")
        axis = fig.add_axes((0.115, 0.205, 0.855, 0.690))
    show_ct(axis, data.projection, alpha=0.76)
    draw_grid(axis, fitted, "#1676B8", "--", "Global affine grid", 1.05)
    draw_grid(axis, observed, "#E66101", "-", "Observed CT lattice", 1.05)
    axis.scatter(
        fitted[..., 0][finite],
        fitted[..., 1][finite],
        s=10,
        facecolor="white",
        edgecolor="#1676B8",
        linewidth=0.65,
        zorder=4,
    )
    axis.scatter(
        observed[..., 0][finite],
        observed[..., 1][finite],
        s=9,
        color="#E66101",
        edgecolor="white",
        linewidth=0.30,
        zorder=5,
    )
    if z_limits is not None:
        # Keep half a nominal cell of CT context beyond the observed/affine
        # lattice while excluding unrelated transverse scan extent.
        axis.set_ylim(*z_limits)
    if include_legend:
        axis.legend(
            frameon=True,
            fontsize=8,
            loc="lower left",
            facecolor="white",
            framealpha=0.90,
            borderpad=0.35,
            handlelength=2.4,
            labelspacing=0.25,
        )
    axis.set_title(
        f"(b) {data.name}: affine grid versus observed CT lattice",
        loc="left",
        fontsize=9,
        fontweight="semibold",
        pad=4,
    )
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=2)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=2)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)

    output_root = PANEL_B_OUT if include_legend else PANEL_B_NO_LEGEND_OUT
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = "" if include_legend else "_no_legend"
    png = output_root / f"{data.stem}_macro_deformation_panel_b_horizontal_half_size{suffix}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    pdf_pages.savefig(fig, dpi=300, facecolor="white")
    plt.close(fig)
    return png


def load_octet() -> GeometryData:
    root = GEOMETRIES / "final_analysis_octet_22x4"
    summary = read_json(root / "final_octet_summary.json")
    with np.load(root / "final_octet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["anchor_grid_zx"], dtype=float)
    projection = source.segmented_projection(
        dataset_root("004-octettruss2") / "4-mini_vol_crop.tif",
        49,
        float(summary["threshold_raw"]),
        "octet",
    )
    return GeometryData("Octet truss", "octet_truss", grid, projection, 65.5, 65.5)


def load_gyroid_skeleton() -> GeometryData:
    root = GEOMETRIES / "final_analysis_gyroid_skeleton_smooth_displacement"
    summary = read_json(root / "final_summary.json")
    nodes = read_csv(root / "smooth_displacement_field_nodes.csv")
    grid = np.full((16, 5, 2), np.nan, dtype=float)
    for item in nodes:
        grid[int(item["row"]), int(item["column"])] = (
            float(item["l_center_scanner_voxel"]),
            float(item["z_center_scanner_voxel"]),
        )
    projection = source.segmented_projection(
        source.skeleton_protocol.CT_ROOT / "5-mini_vol_crop.tif",
        62,
        float(summary["fixed_raw_threshold"]),
        "fixed",
    )
    return GeometryData(
        "Gyroid skeleton",
        "gyroid_skeleton",
        grid,
        projection,
        scope_note="Outer columns are included as geometric context in this lattice-level visualization.",
    )


def load_gyroid_sheet() -> GeometryData:
    root = GEOMETRIES / "final_analysis_gyroid_sheet_23x4"
    summary = read_json(root / "final_gyroid_sheet_summary.json")
    with np.load(root / "final_gyroid_sheet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
    projection = source.segmented_projection(
        dataset_root("007-tpms_gyroid_sheet0") / "7-mini_vol_crop.tif",
        52,
        float(summary["fixed_raw_threshold"]),
        "sheet",
    )
    return GeometryData(
        "Gyroid sheet",
        "gyroid_sheet",
        grid,
        projection,
        scope_note="The visible 20 × 4 landmark lattice is shown; its final two rows are context-only in cell statistics.",
    )


def load_diamond_skeleton() -> GeometryData:
    root = GEOMETRIES / "final_analysis_diamond_skeleton_17x4"
    summary = read_json(root / "final_diamond_skeleton_summary.json")
    with np.load(root / "final_diamond_skeleton_pointmaps_and_field.npz") as saved:
        full_grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
    # Only these two columns and rows 2-16 are supported by recognizable CT
    # cells.  Inferred outer nodes are intentionally excluded from the fit.
    grid = full_grid[2:17, :2]
    projection = source.segmented_projection(
        dataset_root("006-tpms_diamond_skel") / "6-mini_vol_crop.tif",
        52,
        float(summary["fixed_raw_threshold"]),
        "sheet",
    )
    return GeometryData(
        "Diamond skeleton",
        "diamond_skeleton",
        grid,
        projection,
        scope_note="Affine and residual fits use only the 30 recognizable cells (rows 2–16, columns 0–1).",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    datasets = [loader() for loader in (load_octet, load_gyroid_skeleton, load_gyroid_sheet, load_diamond_skeleton)]
    for data in datasets:
        for output in save_figure(data):
            print(f"Saved {output}")
    PANEL_B_OUT.mkdir(parents=True, exist_ok=True)
    combined_pdf = PANEL_B_OUT / "four_geometry_macro_deformation_panel_b_half_size.pdf"
    with PdfPages(combined_pdf) as pdf_pages:
        for data in datasets:
            print(f"Saved {save_panel_b_half_size(data, pdf_pages)}")
    print(f"Saved {combined_pdf}")
    PANEL_B_NO_LEGEND_OUT.mkdir(parents=True, exist_ok=True)
    no_legend_pdf = PANEL_B_NO_LEGEND_OUT / "four_geometry_macro_deformation_panel_b_half_size_no_legend.pdf"
    with PdfPages(no_legend_pdf) as pdf_pages:
        for data in datasets:
            print(f"Saved {save_panel_b_half_size(data, pdf_pages, include_legend=False)}")
    print(f"Saved {no_legend_pdf}")


if __name__ == "__main__":
    main()
