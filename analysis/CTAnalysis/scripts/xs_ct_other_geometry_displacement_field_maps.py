"""Create matched full-print displacement-field maps for four CT geometries."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib import colors
from matplotlib.cm import ScalarMappable


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_allcell_protocol as skeleton_protocol  # noqa: E402
import xs_ct_gyroid_final_smooth_field_analysis as skeleton_final  # noqa: E402
import xs_ct_gyroid_sheet_final_analysis as sheet_core  # noqa: E402
import xs_ct_octet_unitcell_surface_deviation as octet_core  # noqa: E402


STANDARD = HERE / "standardized_ct_analysis"
GEOMETRIES = STANDARD / "geometries"
OUT = STANDARD / "Figures" / "displacement_field_maps"
VOXEL_MM = 0.046
ARROW_DISPLAY_SCALE = 30.0
ARROW_REFERENCE_MM = 0.020
# The compact figures are displayed at half the physical page size.  Keep their
# arrows at half the former 110x display magnification so the vectors do not
# visually dominate the CT projection.
COMPACT_ARROW_DISPLAY_SCALE = 55.0


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def segmented_projection(path: Path, y_stop: int, threshold: float, method: str) -> np.ndarray:
    raw = tifffile.imread(path).astype(np.float32)[:, :y_stop, :]
    if method == "fixed":
        mask = skeleton_protocol.fixed_threshold_mask(raw)
    elif method == "octet":
        mask = octet_core.mask_at_threshold(raw, threshold)
    else:
        mask = sheet_core.segment(raw, threshold)
    return np.mean(mask, axis=1)


def draw_component_panel(
    fig: plt.Figure,
    axis: plt.Axes,
    z_mm: np.ndarray,
    l_mm: np.ndarray,
    values_mm: np.ndarray,
    limit_mm: float,
    letter: str,
    component: str,
    locked: bool,
) -> None:
    artist = axis.scatter(
        z_mm,
        l_mm,
        c=values_mm,
        s=64,
        cmap="coolwarm",
        vmin=-limit_mm,
        vmax=limit_mm,
        edgecolors="black",
        linewidths=0.32,
    )
    for column in range(z_mm.shape[1]):
        axis.plot(z_mm[:, column], l_mm[:, column], color="#777777", lw=0.55, alpha=0.45, zorder=0)
    for row in range(z_mm.shape[0]):
        axis.plot(z_mm[row], l_mm[row], color="#777777", lw=0.55, alpha=0.45, zorder=0)
    title = f"({letter}) Signed Δ{component}"
    axis.set_title(title, loc="left", fontsize=9, fontweight="semibold", pad=5)
    if locked:
        axis.text(
            0.5,
            0.02,
            "locked at zero",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            color="0.25",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.9},
            zorder=5,
        )
    axis.set(xlabel="Transverse z (mm)", ylabel="Longitudinal l (mm)")
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(labelsize=8)
    colorbar = fig.colorbar(artist, ax=axis, fraction=0.065, pad=0.04)
    colorbar.set_label(f"Δ{component} (mm)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)


def save_field_figure(
    *,
    geometry: str,
    projection: np.ndarray,
    grid_vox: np.ndarray,
    field_vox: np.ndarray,
    rho_policy: str,
    stem: str,
) -> tuple[Path, Path]:
    field_mm = np.asarray(field_vox, dtype=float) * VOXEL_MM
    z_mm = np.asarray(grid_vox[:, :, 1], dtype=float) * VOXEL_MM
    l_mm = np.asarray(grid_vox[:, :, 0], dtype=float) * VOXEL_MM
    dl_mm = field_mm[:, :, 0]
    drho_mm = field_mm[:, :, 1]
    dz_mm = field_mm[:, :, 2]
    magnitude_3d_mm = np.linalg.norm(field_mm, axis=2)
    rho_locked = bool(np.allclose(drho_mm, 0.0, atol=1e-12))
    component_limit = max(
        0.001,
        float(np.max(np.abs(dl_mm))),
        float(np.max(np.abs(drho_mm))),
        float(np.max(np.abs(dz_mm))),
    )
    extent = (
        -0.5 * VOXEL_MM,
        (projection.shape[1] - 0.5) * VOXEL_MM,
        -0.5 * VOXEL_MM,
        (projection.shape[0] - 0.5) * VOXEL_MM,
    )
    upper = max(0.02, float(np.percentile(projection, 99.7)))

    # Same A4 portrait dimensions as the finalized Schwarz-P field page.
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    layout = fig.add_gridspec(
        3,
        2,
        left=0.095,
        right=0.94,
        bottom=0.09,
        top=0.91,
        width_ratios=(2.75, 1.0),
        height_ratios=(1.0, 1.0, 1.0),
        wspace=0.42,
        hspace=0.30,
    )

    axis = fig.add_subplot(layout[:, 0])
    axis.imshow(
        projection,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
    )
    arrows = axis.quiver(
        z_mm,
        l_mm,
        dz_mm * ARROW_DISPLAY_SCALE,
        dl_mm * ARROW_DISPLAY_SCALE,
        magnitude_3d_mm,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        cmap="viridis",
        width=0.0065,
        headwidth=4.2,
        headlength=5.2,
        headaxislength=4.4,
        edgecolors="black",
        linewidths=0.25,
        zorder=4,
    )
    axis.scatter(
        z_mm,
        l_mm,
        c=magnitude_3d_mm,
        cmap="viridis",
        s=20,
        edgecolors="black",
        linewidths=0.35,
        zorder=5,
    )
    axis.quiverkey(
        arrows,
        0.08,
        1.025,
        ARROW_REFERENCE_MM * ARROW_DISPLAY_SCALE,
        f"{ARROW_REFERENCE_MM:.3f} mm displacement (arrows displayed {ARROW_DISPLAY_SCALE:.0f}×)",
        labelpos="E",
        coordinates="axes",
        fontproperties={"size": 8},
    )
    axis.set(xlabel="Transverse z (mm)", ylabel="Longitudinal l (mm)")
    axis.tick_params(labelsize=8)
    axis.set_title(
        "(a) Smooth displacement field over the full CT print",
        loc="left",
        fontsize=9,
        fontweight="semibold",
        pad=5,
    )
    colorbar = fig.colorbar(arrows, ax=axis, fraction=0.032, pad=0.02)
    colorbar.set_label("True 3-D displacement magnitude (mm)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)

    draw_component_panel(fig, fig.add_subplot(layout[0, 1]), z_mm, l_mm, dl_mm, component_limit, "b", "l", False)
    draw_component_panel(fig, fig.add_subplot(layout[1, 1]), z_mm, l_mm, drho_mm, component_limit, "c", "ρ", rho_locked)
    draw_component_panel(fig, fig.add_subplot(layout[2, 1]), z_mm, l_mm, dz_mm, component_limit, "d", "z", False)

    fig.suptitle(
        f"{geometry}: full-print smooth local displacement field",
        fontsize=13,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.035,
        (
            f"Vectors are the finalized smooth field at the {grid_vox.shape[0]} × {grid_vox.shape[1]} retained lattice nodes. "
            f"Arrow direction shows (Δz, Δl); arrow length is enlarged {ARROW_DISPLAY_SCALE:.0f}×. "
            f"Color reports the true 3-D magnitude. Rho policy: {rho_policy}."
        ),
        ha="center",
        va="center",
        fontsize=8,
        wrap=True,
    )
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def save_compact_ct_field_figure(
    *,
    projection: np.ndarray,
    grid_vox: np.ndarray,
    field_vox: np.ndarray,
    stem: str,
) -> tuple[Path, Path]:
    """Render a matched half-A4-width horizontal CT/vector overlay."""

    field_mm = np.asarray(field_vox, dtype=float) * VOXEL_MM
    l_mm = np.asarray(grid_vox[:, :, 0], dtype=float) * VOXEL_MM
    z_mm = np.asarray(grid_vox[:, :, 1], dtype=float) * VOXEL_MM
    dl_mm = field_mm[:, :, 0]
    dz_mm = field_mm[:, :, 2]
    magnitude_mm = np.hypot(dl_mm, dz_mm)
    norm = colors.Normalize(vmin=0.0, vmax=max(0.001, float(np.nanmax(magnitude_mm))))
    cmap = plt.get_cmap("viridis")

    fig = plt.figure(figsize=(4.135, 2.40), facecolor="white")
    axis = fig.add_axes((0.140, 0.205, 0.700, 0.755))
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

    axis.quiver(
        l_mm,
        z_mm,
        dl_mm * COMPACT_ARROW_DISPLAY_SCALE,
        dz_mm * COMPACT_ARROW_DISPLAY_SCALE,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0140,
        headwidth=3.4,
        headlength=4.2,
        headaxislength=3.7,
        zorder=4,
    )
    axis.quiver(
        l_mm,
        z_mm,
        dl_mm * COMPACT_ARROW_DISPLAY_SCALE,
        dz_mm * COMPACT_ARROW_DISPLAY_SCALE,
        magnitude_mm,
        cmap=cmap,
        norm=norm,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.0073,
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
        s=4.5,
        edgecolors="black",
        linewidths=0.30,
        zorder=6,
    )

    axis.set_xlim(-0.5 * VOXEL_MM, (projection.shape[0] - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (projection.shape[1] - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=2)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=2)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    color_axis = fig.add_axes((0.875, 0.285, 0.025, 0.550))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis)
    colorbar.ax.set_title("$|d_{lz}|$\n(mm)", fontsize=8, pad=3)
    colorbar.ax.tick_params(labelsize=8, width=0.8, length=2.5)

    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def octet() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_octet_22x4"
    summary = read_json(root / "final_octet_summary.json")
    with np.load(root / "final_octet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["anchor_grid_zx"], dtype=float)
        field = np.asarray(saved["field_vox"], dtype=float)
    projection = segmented_projection(Path(summary["dataset"]) / "4-mini_vol_crop.tif", 49, float(summary["threshold_raw"]), "octet")
    full = save_field_figure(
        geometry="Octet truss",
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        rho_policy="rho residual displacement was locked at zero",
        stem="octet_truss_full_print_smooth_displacement_field_overlay_A4",
    )
    compact = save_compact_ct_field_figure(
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        stem="octet_truss_ct_scan_displacement_field_horizontal_half_A4_width",
    )
    return (*full, *compact)


def gyroid_skeleton() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_gyroid_skeleton_smooth_displacement"
    summary = read_json(root / "final_summary.json")
    nodes = read_csv(root / "smooth_displacement_field_nodes.csv")
    grid = np.zeros((16, 5, 2), dtype=float)
    for item in nodes:
        grid[int(item["row"]), int(item["column"])] = (
            float(item["l_center_scanner_voxel"]),
            float(item["z_center_scanner_voxel"]),
        )
    with np.load(root / "halo_refit_triangle_validation" / "halo_refit_pointmaps_and_field.npz") as saved:
        field = np.asarray(saved["halo_refit_field_vox"], dtype=float)
    projection = segmented_projection(
        skeleton_protocol.CT_ROOT / "5-mini_vol_crop.tif",
        62,
        float(summary["fixed_raw_threshold"]),
        "fixed",
    )
    full = save_field_figure(
        geometry="Gyroid skeleton",
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        rho_policy="rho residual displacement was independently fitted",
        stem="gyroid_skeleton_full_print_smooth_displacement_field_overlay_A4",
    )
    compact = save_compact_ct_field_figure(
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        stem="gyroid_skeleton_ct_scan_displacement_field_horizontal_half_A4_width",
    )
    return (*full, *compact)


def gyroid_sheet() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_gyroid_sheet_23x4"
    summary = read_json(root / "final_gyroid_sheet_summary.json")
    with np.load(root / "final_gyroid_sheet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field = np.asarray(saved["smooth_field_vox"], dtype=float)
    projection = segmented_projection(Path(summary["dataset"]) / "7-mini_vol_crop.tif", 52, float(summary["fixed_raw_threshold"]), "sheet")
    full = save_field_figure(
        geometry="Gyroid sheet",
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        rho_policy="rho residual displacement was locked at zero",
        stem="gyroid_sheet_full_print_smooth_displacement_field_overlay_A4",
    )
    compact = save_compact_ct_field_figure(
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        stem="gyroid_sheet_ct_scan_displacement_field_horizontal_half_A4_width",
    )
    return (*full, *compact)


def diamond_skeleton() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_diamond_skeleton_17x4"
    summary = read_json(root / "final_diamond_skeleton_summary.json")
    with np.load(root / "final_diamond_skeleton_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        field = np.asarray(saved["smooth_field_vox"], dtype=float)
    projection = segmented_projection(Path(summary["dataset"]) / "6-mini_vol_crop.tif", 52, float(summary["fixed_raw_threshold"]), "sheet")
    full = save_field_figure(
        geometry="Diamond skeleton",
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        rho_policy="rho residual displacement was independently fitted; many outer nodes are inferred from sparse support",
        stem="diamond_skeleton_full_print_smooth_displacement_field_overlay_A4",
    )
    compact = save_compact_ct_field_figure(
        projection=projection,
        grid_vox=grid,
        field_vox=field,
        stem="diamond_skeleton_ct_scan_displacement_field_horizontal_half_A4_width",
    )
    return (*full, *compact)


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
    outputs = [octet(), gyroid_skeleton(), gyroid_sheet(), diamond_skeleton()]
    for geometry_outputs in outputs:
        for output in geometry_outputs:
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
