"""Create publication figure proposals that establish registration confidence.

Schwarz-P cell r11/c02 is used as the worked example because it exercises the
manually anchored curvilinear lattice, the user-confirmed half-cone ownership
phase, neighbor-aware extraction, local 3-D registration, and directional
surface-deviation reporting in one auditable case.
"""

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
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_best_cell_visuals as visual  # noqa: E402
import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402
import xs_ct_schwarzp_final_analysis as schwarz  # noqa: E402


ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = HERE / "standardized_ct_analysis" / "Figures" / "registration_confidence_proposals_schwarzp"
CELL = "cell_r11_c02"
ROW = 11
COLUMN = 2
VOXEL_UM = 46.0
VOXEL_MM = VOXEL_UM / 1000.0
Y_STOP = 59
CT_COLOR = "#00A8C6"
TARGET_COLOR = "#D946C5"
CONTEXT_COLOR = "#777777"


def configure() -> None:
    core.VISIBLE_ROWS = 21
    core.REPORT_ROWS = 21
    core.COLUMNS = 4
    core.Y_STOP = Y_STOP
    core.VOXEL_UM = VOXEL_UM
    core.OWNERSHIP_PHASE_L_VOX = schwarz.OWNERSHIP_PHASE_L_VOX


def sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def sample_indices(length: int, maximum: int) -> np.ndarray:
    if length <= maximum:
        return np.arange(length)
    return np.linspace(0, length - 1, maximum, dtype=int)


def panel_label(axis, letter: str, title: str) -> None:
    axis.set_title(f"({letter}) {title}", loc="left", fontsize=9, fontweight="semibold", pad=5)


def load_data() -> dict:
    configure()
    summary = json.loads((ROOT / "final_schwarzp_summary.json").read_text(encoding="utf-8"))
    maps = np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz")
    distances = np.load(ROOT / "final_schwarzp_surface_deviation_distributions_rows01_20_um.npz")
    with (ROOT / "final_schwarzp_cell_surface_deviation_rows01_20.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))
    selected = next(row for row in rows if row["cell_id"] == CELL)

    actual_vox = np.asarray(maps["actual_points"][maps["actual_labels"] == CELL], dtype=float)
    target_vox = np.asarray(
        maps["target_overlap_points"][maps["target_overlap_labels"] == CELL], dtype=float
    )
    neighbor_ids = [
        f"cell_r{r:02d}_c{c:02d}"
        for r in range(ROW - 1, ROW + 2)
        for c in range(COLUMN - 1, COLUMN + 2)
        if (r, c) != (ROW, COLUMN)
    ]
    context_vox = np.asarray(
        maps["actual_points"][np.isin(maps["actual_labels"], neighbor_ids)], dtype=float
    )
    low, high = np.min(target_vox, axis=0), np.max(target_vox, axis=0)
    pad = 0.22 * (high - low)
    context_vox = context_vox[
        np.all((context_vox >= low - pad) & (context_vox <= high + pad), axis=1)
    ]

    origin_vox = np.mean(target_vox, axis=0)
    actual = (actual_vox - origin_vox) * VOXEL_UM
    target = (target_vox - origin_vox) * VOXEL_UM
    context = (context_vox - origin_vox) * VOXEL_UM
    basis = visual.local_cell_basis(np.asarray(maps["lattice_grid_zx"], dtype=float), ROW, COLUMN)
    local_actual = actual @ basis
    local_target = target @ basis
    local_context = context @ basis

    return {
        "summary": summary,
        "maps": maps,
        "distances": distances,
        "rows": rows,
        "selected": selected,
        "grid": np.asarray(maps["lattice_grid_zx"], dtype=float),
        "actual_vox": actual_vox,
        "target_vox": target_vox,
        "actual": actual,
        "target": target,
        "context": context,
        "local_actual": local_actual,
        "local_target": local_target,
        "local_context": local_context,
    }


def metric_line(selected: dict[str, str]) -> str:
    return (
        f"{CELL}: CT→target {float(selected['ct_to_target_mean_um']):.1f} µm  |  "
        f"target→CT {float(selected['target_to_ct_mean_um']):.1f} µm  |  "
        f"bidirectional {float(selected['bidirectional_mean_um']):.1f} µm  |  "
        f"geometric R² {float(selected['symmetric_geometric_r2']):.3f}"
    )


def save(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def proposal_traceability(data: dict) -> tuple[Path, Path]:
    summary, grid = data["summary"], data["grid"]
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)

    ll, zz = np.indices(occupancy.shape)
    queries = np.column_stack(
        (ll.ravel(), np.full(ll.size, 0.5 * (Y_STOP - 1)), zz.ravel())
    )
    inside, labels = core.label_actual(queries, grid)
    owner = np.zeros(ll.size, dtype=bool)
    owner[np.flatnonzero(inside)] = labels == CELL
    owner = owner.reshape(occupancy.shape)

    fig = plt.figure(figsize=(11.69, 8.27))
    layout = fig.add_gridspec(
        2, 2, left=0.065, right=0.975, bottom=0.145, top=0.875,
        wspace=0.24, hspace=0.30, width_ratios=(1.65, 1.0),
    )

    ax = fig.add_subplot(layout[0, 0])
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))
    ax.imshow(occupancy, origin="lower", aspect="auto", cmap="gray_r", vmin=0, vmax=upper)
    ax.contour(np.arange(occupancy.shape[1]), np.arange(occupancy.shape[0]), owner,
               levels=(0.5,), colors=("#ffb000",), linewidths=2.3)
    ax.scatter(grid[:, :, 1], grid[:, :, 0], s=8, facecolors="none",
               edgecolors="#4d6a80", linewidths=0.45, alpha=0.72)
    ax.scatter(grid[ROW, COLUMN, 1], grid[ROW, COLUMN, 0], s=62, marker="x",
               color="#e65100", linewidths=2.0)
    ax.annotate(
        CELL,
        (grid[ROW, COLUMN, 1], grid[ROW, COLUMN, 0]),
        xytext=(18, -22), textcoords="offset points", color="#b33b00",
        fontsize=8, fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": "#b33b00", "lw": 1.0},
    )
    ax.set(xlabel="Scanner transverse z (voxel)", ylabel="Scanner longitudinal l (voxel)")
    panel_label(ax, "a", "Whole-CT location of the representative ownership cell")

    ax = fig.add_subplot(layout[1, 0])
    colors = {10: "#ef8a17", 11: CT_COLOR, 12: "#39a844"}
    center = grid[ROW, COLUMN]
    maps = data["maps"]
    for row in (10, 11, 12):
        cell = f"cell_r{row:02d}_c{COLUMN:02d}"
        points = np.asarray(maps["actual_points"][maps["actual_labels"] == cell], dtype=float)
        points = sample(points, 17000)
        ax.scatter(
            (points[:, 2] - center[1]) * VOXEL_UM,
            (points[:, 0] - center[0]) * VOXEL_UM,
            s=1.5, color=colors[row], alpha=0.58, edgecolors="none",
            rasterized=True, label=f"r{row:02d}",
        )
    for boundary_row, color in ((10, "#ef8a17"), (11, "#39a844")):
        boundary = (
            0.5 * (grid[boundary_row, COLUMN, 0] + grid[boundary_row + 1, COLUMN, 0])
            + schwarz.OWNERSHIP_PHASE_L_VOX
            - center[0]
        ) * VOXEL_UM
        ax.axhline(boundary, color=color, lw=2.0)
    ax.set(
        xlabel="Transverse z relative to r11c02 (µm)",
        ylabel="Longitudinal l relative to r11c02 (µm)",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.16)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=8,
              handletextpad=0.25, columnspacing=0.7)
    panel_label(ax, "b", "Neighbor ownership: every shared face bisects a hollow cone")

    ax = fig.add_subplot(layout[:, 1], projection="3d")
    actual = sample(data["actual"], 6200)
    target = sample(data["target"], 6200)
    context = sample(data["context"], 3600)
    ax.scatter(context[:, 2], context[:, 0], context[:, 1], s=0.7,
               color=CONTEXT_COLOR, alpha=0.08, depthshade=False)
    ax.scatter(target[:, 2], target[:, 0], target[:, 1], s=1.0,
               color=TARGET_COLOR, alpha=0.33, depthshade=False, label="fitted target")
    ax.scatter(actual[:, 2], actual[:, 0], actual[:, 1], s=1.0,
               color=CT_COLOR, alpha=0.53, depthshade=False, label="owned CT")
    combined = np.vstack((actual, target))
    radius = 0.55 * float(np.max(np.ptp(combined, axis=0)))
    center_um = np.mean(combined, axis=0)
    ax.set_xlim(center_um[2] - radius, center_um[2] + radius)
    ax.set_ylim(center_um[0] - radius, center_um[0] + radius)
    ax.set_zlim(center_um[1] - radius, center_um[1] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-54)
    ax.set(xlabel="z (µm)", ylabel="l (µm)", zlabel="ρ (µm)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    panel_label(ax, "c", "Owned CT and fitted target in one physical frame")

    fig.suptitle("Proposal A — From global CT to one auditable registered unit cell",
                 fontsize=13, fontweight="semibold", y=0.97)
    fig.text(
        0.5, 0.025,
        metric_line(data["selected"]) + "\n"
        f"One global threshold ({float(summary['fixed_raw_threshold']):.1f}); one global ownership phase "
        f"(+{schwarz.OWNERSHIP_PHASE_L_VOX:.1f} voxels); no cell-specific threshold or boundary trimming.",
        ha="center", va="bottom", fontsize=8,
    )
    return save(fig, "proposal_A_global_to_local_traceability_A4")


def proposal_traceability_half_a4(data: dict) -> tuple[Path, Path]:
    """Compact Proposal A for a horizontal half of an A4 page."""

    summary, grid = data["summary"], data["grid"]
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)

    ll, zz = np.indices(occupancy.shape)
    queries = np.column_stack(
        (ll.ravel(), np.full(ll.size, 0.5 * (Y_STOP - 1)), zz.ravel())
    )
    inside, labels = core.label_actual(queries, grid)
    owner = np.zeros(ll.size, dtype=bool)
    owner[np.flatnonzero(inside)] = labels == CELL
    owner = owner.reshape(occupancy.shape)

    # Full A4 width by half A4 height (210 x 148.5 mm).
    fig = plt.figure(figsize=(8.27, 5.845), facecolor="white")
    layout = fig.add_gridspec(
        1,
        3,
        left=0.065,
        right=0.985,
        bottom=0.18,
        top=0.83,
        width_ratios=(1.0, 1.08, 1.18),
        wspace=0.30,
    )

    # (a) Whole-CT locator.
    ax = fig.add_subplot(layout[0, 0])
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))
    ax.imshow(
        occupancy,
        origin="lower",
        aspect="auto",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        extent=(
            0.0,
            (occupancy.shape[1] - 1) * VOXEL_UM,
            0.0,
            (occupancy.shape[0] - 1) * VOXEL_UM,
        ),
    )
    ax.contour(
        np.arange(occupancy.shape[1]) * VOXEL_UM,
        np.arange(occupancy.shape[0]) * VOXEL_UM,
        owner,
        levels=(0.5,),
        colors=("#ffb000",),
        linewidths=2.0,
    )
    ax.scatter(
        grid[:, :, 1] * VOXEL_UM,
        grid[:, :, 0] * VOXEL_UM,
        s=7,
        facecolors="none",
        edgecolors="#4d6a80",
        linewidths=0.4,
        alpha=0.68,
    )
    ax.scatter(
        grid[ROW, COLUMN, 1] * VOXEL_UM,
        grid[ROW, COLUMN, 0] * VOXEL_UM,
        s=52,
        marker="x",
        color="#e65100",
        linewidths=1.8,
    )
    ax.annotate(
        "selected cell",
        (grid[ROW, COLUMN, 1] * VOXEL_UM, grid[ROW, COLUMN, 0] * VOXEL_UM),
        xytext=(9, -19),
        textcoords="offset points",
        color="#b33b00",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#b33b00", "lw": 0.9},
    )
    ax.set(xlabel="Transverse z (µm)", ylabel="Longitudinal l (µm)")
    panel_label(ax, "a", "Whole-CT location")

    # (b) Gap-free ownership shared with the two longitudinal neighbors.
    ax = fig.add_subplot(layout[0, 1])
    colors = {10: "#ef8a17", 11: CT_COLOR, 12: "#39a844"}
    center = grid[ROW, COLUMN]
    maps = data["maps"]
    for row in (10, 11, 12):
        cell = f"cell_r{row:02d}_c{COLUMN:02d}"
        points = np.asarray(
            maps["actual_points"][maps["actual_labels"] == cell], dtype=float
        )
        points = sample(points, 15000)
        ax.scatter(
            (points[:, 2] - center[1]) * VOXEL_UM,
            (points[:, 0] - center[0]) * VOXEL_UM,
            s=1.35,
            color=colors[row],
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
            label=f"r{row:02d}",
        )
    for boundary_row, color in ((10, "#ef8a17"), (11, "#39a844")):
        boundary = (
            0.5
            * (
                grid[boundary_row, COLUMN, 0]
                + grid[boundary_row + 1, COLUMN, 0]
            )
            + schwarz.OWNERSHIP_PHASE_L_VOX
            - center[0]
        ) * VOXEL_UM
        ax.axhline(boundary, color=color, lw=1.8)
    ax.set(xlabel="Transverse z (µm)", ylabel="Longitudinal l (µm)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.14)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=8,
        handletextpad=0.2,
        columnspacing=0.55,
    )
    panel_label(ax, "b", "Gap-free ownership")

    # (c) Final local CT/target overlay.
    ax = fig.add_subplot(layout[0, 2], projection="3d")
    actual = sample(data["actual"], 6200)
    target = sample(data["target"], 6200)
    context = sample(data["context"], 3000)
    ax.scatter(
        context[:, 2],
        context[:, 0],
        context[:, 1],
        s=0.7,
        color=CONTEXT_COLOR,
        alpha=0.08,
        depthshade=False,
    )
    ax.scatter(
        target[:, 2],
        target[:, 0],
        target[:, 1],
        s=1.1,
        color=TARGET_COLOR,
        alpha=0.40,
        depthshade=False,
        label="target",
    )
    ax.scatter(
        actual[:, 2],
        actual[:, 0],
        actual[:, 1],
        s=1.1,
        color=CT_COLOR,
        alpha=0.60,
        depthshade=False,
        label="CT",
    )
    combined = np.vstack((actual, target))
    radius = 0.55 * float(np.max(np.ptp(combined, axis=0)))
    center_um = np.mean(combined, axis=0)
    ax.set_xlim(center_um[2] - radius, center_um[2] + radius)
    ax.set_ylim(center_um[0] - radius, center_um[0] + radius)
    ax.set_zlim(center_um[1] - radius, center_um[1] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-54)
    ax.set(xlabel="z (µm)", ylabel="l (µm)", zlabel="ρ (µm)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    panel_label(ax, "c", "Registered CT/target")

    selected = data["selected"]
    fig.suptitle(
        "Global-to-local registration traceability",
        fontsize=10,
        fontweight="semibold",
        y=0.945,
    )
    fig.text(
        0.5,
        0.055,
        (
            f"CT-target {float(selected['ct_to_target_mean_um']):.1f} µm  |  "
            f"target-CT {float(selected['target_to_ct_mean_um']):.1f} µm  |  "
            f"bidirectional {float(selected['bidirectional_mean_um']):.1f} µm  |  "
            f"geometric R² {float(selected['symmetric_geometric_r2']):.3f}"
        ),
        ha="center",
        va="center",
        fontsize=8,
    )
    return save(fig, "proposal_A_global_to_local_traceability_half_A4_landscape")


def full_print_distortion_overlay(data: dict) -> tuple[Path, Path]:
    """Overlay the saved smooth displacement field on the full Schwarz-P CT.

    The arrows show the longitudinal/transverse components in the displayed
    l-z plane. Their colors retain the true in-plane magnitude. This saved
    lattice field does not estimate a through-thickness (rho) component.
    """

    summary, grid = data["summary"], data["grid"]
    field = np.asarray(data["maps"]["smooth_field_vox"], dtype=float) * VOXEL_MM
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)

    z_mm = grid[:, :, 1] * VOXEL_MM
    l_mm = grid[:, :, 0] * VOXEL_MM
    dz_mm = field[:, :, 2]
    dl_mm = field[:, :, 0]
    magnitude_mm = np.hypot(dl_mm, dz_mm)
    arrow_display_scale = 30.0
    extent = (
        0.0,
        (occupancy.shape[1] - 1) * VOXEL_MM,
        0.0,
        (occupancy.shape[0] - 1) * VOXEL_MM,
    )
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))

    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    layout = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.94,
        bottom=0.09,
        top=0.91,
        width_ratios=(2.75, 1.0),
        height_ratios=(1.0, 1.0),
        wspace=0.42,
        hspace=0.28,
    )

    # Main evidence panel: the vector field remains spatially registered to
    # the segmented CT projection rather than being shown in isolation.
    ax = fig.add_subplot(layout[:, 0])
    ax.imshow(
        occupancy,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
    )
    arrows = ax.quiver(
        z_mm,
        l_mm,
        dz_mm * arrow_display_scale,
        dl_mm * arrow_display_scale,
        magnitude_mm,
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
    ax.scatter(
        z_mm,
        l_mm,
        c=magnitude_mm,
        cmap="viridis",
        s=20,
        edgecolors="black",
        linewidths=0.35,
        zorder=5,
    )
    ax.quiverkey(
        arrows,
        0.08,
        1.025,
        0.020 * arrow_display_scale,
        "0.020 mm displacement (arrows displayed 30×)",
        labelpos="E",
        coordinates="axes",
        fontproperties={"size": 8},
    )
    ax.set(
        xlabel="Transverse z (mm)",
        ylabel="Longitudinal l (mm)",
    )
    ax.tick_params(labelsize=8)
    panel_label(ax, "a", "Smooth displacement field over the full CT print")
    colorbar = fig.colorbar(arrows, ax=ax, fraction=0.032, pad=0.02)
    colorbar.set_label("True in-plane magnitude (mm)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)

    # Signed component maps make the direction of each physical correction
    # legible without separating the field from its full-print location.
    ax = fig.add_subplot(layout[0, 1])
    component_limit = max(
        0.001,
        float(np.nanmax(np.abs(dl_mm))),
        float(np.nanmax(np.abs(dz_mm))),
    )
    longitudinal = ax.scatter(
        z_mm,
        l_mm,
        c=dl_mm,
        s=72,
        cmap="coolwarm",
        vmin=-component_limit,
        vmax=component_limit,
        edgecolors="black",
        linewidths=0.35,
    )
    for column in range(grid.shape[1]):
        ax.plot(z_mm[:, column], l_mm[:, column], color="#777777", lw=0.6, alpha=0.45, zorder=0)
    for row in range(grid.shape[0]):
        ax.plot(z_mm[row], l_mm[row], color="#777777", lw=0.6, alpha=0.45, zorder=0)
    ax.set(
        xlabel="Transverse z (mm)",
        ylabel="Longitudinal l (mm)",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)
    panel_label(ax, "b", "Signed Δl")
    colorbar = fig.colorbar(longitudinal, ax=ax, fraction=0.065, pad=0.04)
    colorbar.set_label("Δl (mm)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)

    ax = fig.add_subplot(layout[1, 1])
    transverse = ax.scatter(
        z_mm,
        l_mm,
        c=dz_mm,
        s=72,
        cmap="coolwarm",
        vmin=-component_limit,
        vmax=component_limit,
        edgecolors="black",
        linewidths=0.35,
    )
    for column in range(grid.shape[1]):
        ax.plot(z_mm[:, column], l_mm[:, column], color="#777777", lw=0.6, alpha=0.45, zorder=0)
    for row in range(grid.shape[0]):
        ax.plot(z_mm[row], l_mm[row], color="#777777", lw=0.6, alpha=0.45, zorder=0)
    ax.set(
        xlabel="Transverse z (mm)",
        ylabel="Longitudinal l (mm)",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)
    panel_label(ax, "c", "Signed Δz")
    colorbar = fig.colorbar(transverse, ax=ax, fraction=0.065, pad=0.04)
    colorbar.set_label("Δz (mm)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Schwarz-P full-print smooth local displacement field",
        fontsize=13,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.035,
        (
            "Vectors are the saved neighbor-smoothed residual displacement field at the 21 × 4 lattice nodes. "
            "Arrow direction shows (Δz, Δl); arrow length is enlarged 30× for visibility. "
            "Colors and all axes report true physical values. This lattice field estimates in-plane distortion only; Δρ is not inferred."
        ),
        ha="center",
        va="center",
        fontsize=8,
        wrap=True,
    )
    return save(fig, "schwarzp_full_print_smooth_displacement_field_overlay_A4")


def local_distortion_vectors(
    actual: np.ndarray,
    target: np.ndarray,
    bins: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Robustly bin mutual CT/target surface displacements in the l-z plane."""

    actual_tree = cKDTree(actual)
    target_tree = cKDTree(target)
    distances, target_to_actual = actual_tree.query(target, workers=-1)
    _, actual_to_target = target_tree.query(actual, workers=-1)
    target_indices = np.arange(len(target))
    mutual = actual_to_target[target_to_actual] == target_indices
    if np.count_nonzero(mutual) < 100:
        # Mutual correspondence can be sparse when the two samplings differ
        # strongly. Retain the closest 70% as the documented robust fallback.
        mutual = distances <= np.quantile(distances, 0.70)
    else:
        robust_limit = np.quantile(distances[mutual], 0.90)
        mutual &= distances <= robust_limit

    source = target[mutual]
    displacement = actual[target_to_actual[mutual]] - source
    transverse = source[:, 2]
    longitudinal = source[:, 0]
    z_edges = np.linspace(np.min(transverse), np.max(transverse), bins + 1)
    l_edges = np.linspace(np.min(longitudinal), np.max(longitudinal), bins + 1)

    centers_z, centers_l, vectors_z, vectors_l, magnitudes = [], [], [], [], []
    for zi in range(bins):
        for li in range(bins):
            keep = (
                (transverse >= z_edges[zi])
                & (
                    (transverse < z_edges[zi + 1])
                    if zi < bins - 1
                    else (transverse <= z_edges[zi + 1])
                )
                & (longitudinal >= l_edges[li])
                & (
                    (longitudinal < l_edges[li + 1])
                    if li < bins - 1
                    else (longitudinal <= l_edges[li + 1])
                )
            )
            if np.count_nonzero(keep) < 8:
                continue
            centers_z.append(float(np.median(source[keep, 2])))
            centers_l.append(float(np.median(source[keep, 0])))
            median_vector = np.median(displacement[keep], axis=0)
            vectors_z.append(float(median_vector[2]))
            vectors_l.append(float(median_vector[0]))
            magnitudes.append(float(np.linalg.norm(median_vector)))
    return tuple(
        np.asarray(values, dtype=float)
        for values in (centers_z, centers_l, vectors_z, vectors_l, magnitudes)
    )


def proposal_traceability_with_distortion_a4(data: dict) -> tuple[Path, Path]:
    """Full-page traceability figure with physical units and local distortion."""

    summary, grid = data["summary"], data["grid"]
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)
    ll, zz = np.indices(occupancy.shape)
    queries = np.column_stack(
        (ll.ravel(), np.full(ll.size, 0.5 * (Y_STOP - 1)), zz.ravel())
    )
    inside, labels = core.label_actual(queries, grid)
    owner = np.zeros(ll.size, dtype=bool)
    owner[np.flatnonzero(inside)] = labels == CELL
    owner = owner.reshape(occupancy.shape)

    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    layout = fig.add_gridspec(
        2,
        2,
        left=0.06,
        right=0.97,
        bottom=0.15,
        top=0.88,
        width_ratios=(0.82, 1.18),
        height_ratios=(0.72, 1.28),
        wspace=0.22,
        hspace=0.30,
    )

    # (a) Smaller whole-CT locator, now entirely in physical units.
    ax = fig.add_subplot(layout[0, 0])
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))
    extent = (
        0.0,
        (occupancy.shape[1] - 1) * VOXEL_UM,
        0.0,
        (occupancy.shape[0] - 1) * VOXEL_UM,
    )
    ax.imshow(
        occupancy,
        origin="lower",
        aspect="auto",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        extent=extent,
    )
    ax.contour(
        np.arange(occupancy.shape[1]) * VOXEL_UM,
        np.arange(occupancy.shape[0]) * VOXEL_UM,
        owner,
        levels=(0.5,),
        colors=("#ffb000",),
        linewidths=2.2,
    )
    ax.scatter(
        grid[:, :, 1] * VOXEL_UM,
        grid[:, :, 0] * VOXEL_UM,
        s=8,
        facecolors="none",
        edgecolors="#4d6a80",
        linewidths=0.45,
        alpha=0.70,
    )
    selected_z = grid[ROW, COLUMN, 1] * VOXEL_UM
    selected_l = grid[ROW, COLUMN, 0] * VOXEL_UM
    ax.scatter(
        selected_z,
        selected_l,
        s=60,
        marker="x",
        color="#e65100",
        linewidths=2.0,
    )
    ax.annotate(
        "selected cell",
        (selected_z, selected_l),
        xytext=(12, -18),
        textcoords="offset points",
        color="#b33b00",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#b33b00", "lw": 0.9},
    )
    ax.set(xlabel="Transverse z (\u00b5m)", ylabel="Longitudinal l (\u00b5m)")
    panel_label(ax, "a", "Whole-CT location")

    # (b) Enlarged gap-free ownership audit.
    ax = fig.add_subplot(layout[1, 0])
    colors = {10: "#ef8a17", 11: CT_COLOR, 12: "#39a844"}
    center = grid[ROW, COLUMN]
    maps = data["maps"]
    for row in (10, 11, 12):
        cell = f"cell_r{row:02d}_c{COLUMN:02d}"
        points = np.asarray(
            maps["actual_points"][maps["actual_labels"] == cell], dtype=float
        )
        points = sample(points, 17000)
        ax.scatter(
            (points[:, 2] - center[1]) * VOXEL_UM,
            (points[:, 0] - center[0]) * VOXEL_UM,
            s=1.5,
            color=colors[row],
            alpha=0.60,
            edgecolors="none",
            rasterized=True,
            label=f"r{row:02d}",
        )
    for boundary_row, color in ((10, "#ef8a17"), (11, "#39a844")):
        boundary = (
            0.5
            * (
                grid[boundary_row, COLUMN, 0]
                + grid[boundary_row + 1, COLUMN, 0]
            )
            + schwarz.OWNERSHIP_PHASE_L_VOX
            - center[0]
        ) * VOXEL_UM
        ax.axhline(boundary, color=color, lw=2.0)
    ax.set(xlabel="Transverse z (\u00b5m)", ylabel="Longitudinal l (\u00b5m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=8,
        handletextpad=0.25,
        columnspacing=0.7,
    )
    panel_label(ax, "b", "Gap-free neighboring-cell ownership")

    # (c) Registered local surfaces in one physical frame.
    ax = fig.add_subplot(layout[0, 1], projection="3d")
    actual = sample(data["actual"], 7000)
    target = sample(data["target"], 7000)
    context = sample(data["context"], 3200)
    ax.scatter(
        context[:, 2], context[:, 0], context[:, 1], s=0.8,
        color=CONTEXT_COLOR, alpha=0.08, depthshade=False,
    )
    ax.scatter(
        target[:, 2], target[:, 0], target[:, 1], s=1.1,
        color=TARGET_COLOR, alpha=0.38, depthshade=False, label="target",
    )
    ax.scatter(
        actual[:, 2], actual[:, 0], actual[:, 1], s=1.1,
        color=CT_COLOR, alpha=0.60, depthshade=False, label="CT",
    )
    combined = np.vstack((actual, target))
    radius = 0.55 * float(np.max(np.ptp(combined, axis=0)))
    center_um = np.mean(combined, axis=0)
    ax.set_xlim(center_um[2] - radius, center_um[2] + radius)
    ax.set_ylim(center_um[0] - radius, center_um[0] + radius)
    ax.set_zlim(center_um[1] - radius, center_um[1] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-54)
    ax.set(xlabel="z (\u00b5m)", ylabel="l (\u00b5m)", zlabel="\u03c1 (\u00b5m)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    panel_label(ax, "c", "Registered CT and target")

    # (d) Robust residual-displacement field after registration.
    ax = fig.add_subplot(layout[1, 1])
    centers_z, centers_l, vectors_z, vectors_l, magnitudes = local_distortion_vectors(
        data["actual"], data["target"]
    )
    arrow_display_scale = 20.0
    target_background = sample(data["target"], 4500)
    actual_background = sample(data["actual"], 4500)
    ax.scatter(
        target_background[:, 2], target_background[:, 0], s=1.0,
        color=TARGET_COLOR, alpha=0.12, edgecolors="none", rasterized=True,
        label="target surface",
    )
    ax.scatter(
        actual_background[:, 2], actual_background[:, 0], s=1.0,
        color=CT_COLOR, alpha=0.12, edgecolors="none", rasterized=True,
        label="CT surface",
    )
    arrows = ax.quiver(
        centers_z,
        centers_l,
        vectors_z * arrow_display_scale,
        vectors_l * arrow_display_scale,
        magnitudes,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        cmap="viridis",
        width=0.008,
        headwidth=3.8,
        headlength=4.8,
    )
    ax.scatter(
        centers_z,
        centers_l,
        c=magnitudes,
        cmap="viridis",
        s=12,
        edgecolors="black",
        linewidths=0.25,
        zorder=4,
    )
    colorbar = fig.colorbar(arrows, ax=ax, fraction=0.045, pad=0.025)
    colorbar.set_label("3-D displacement magnitude (\u00b5m)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    ax.set(xlabel="Transverse z (\u00b5m)", ylabel="Longitudinal l (\u00b5m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    panel_label(ax, "d", "Local distortion after registration")

    selected = data["selected"]
    fig.suptitle(
        "From global CT extraction to local registered distortion",
        fontsize=13,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.055,
        (
            f"CT-target {float(selected['ct_to_target_mean_um']):.1f} \u00b5m  |  "
            f"target-CT {float(selected['target_to_ct_mean_um']):.1f} \u00b5m  |  "
            f"bidirectional {float(selected['bidirectional_mean_um']):.1f} \u00b5m  |  "
            f"R\u00b2 {float(selected['symmetric_geometric_r2']):.3f}  |  "
            f"global ownership phase +{schwarz.OWNERSHIP_PHASE_L_VOX * VOXEL_UM:.0f} \u00b5m"
        ),
        ha="center",
        va="center",
        fontsize=8,
    )
    fig.text(
        0.5,
        0.025,
        "Local distortion uses median mutual nearest-surface displacement per spatial bin; arrows show l-z direction at 20x display scale, while color reports the true 3-D magnitude.",
        ha="center",
        va="center",
        fontsize=8,
    )
    return save(
        fig,
        "proposal_A_global_to_local_traceability_with_local_distortion_A4",
    )


def proposal_traceability_two_panel(
    data: dict, *, ownership_panel: Path | None = None
) -> tuple[Path, Path] | Path:
    """Large two-panel ownership audit selected from Proposal A.

    Panel (a) establishes where the worked cell and its two longitudinal
    neighbors occur in the whole CT. Panel (b) audits the gap-free half-open
    ownership rule. It deliberately does not claim CT-to-target alignment.
    """

    summary, grid = data["summary"], data["grid"]
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)
    with (ROOT / "manual_visible_lattice.csv").open(newline="", encoding="utf-8") as stream:
        lattice_records = list(csv.DictReader(stream))

    row_colors = {10: "#ef8a17", 11: CT_COLOR, 12: "#39a844"}
    row_names = {row: f"cell_r{row:02d}_c{COLUMN:02d}" for row in row_colors}

    fig = plt.figure(figsize=(11.69, 8.27))
    outer = fig.add_gridspec(
        1,
        2,
        left=0.055,
        right=0.975,
        bottom=0.125,
        top=0.90,
        width_ratios=(1.0, 3.45),
        wspace=0.20,
    )

    # (a) Whole-part traceability with the same manual midpoint boxes used in
    # the saved manual-visible-lattice verification. Row 0 is retained only as
    # context; intended row 21 was not recoverable from the cropped CT.
    ax_a = fig.add_subplot(outer[0, 0])
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))
    ax_a.imshow(
        occupancy,
        origin="lower",
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
        extent=(
            -0.5 * VOXEL_MM,
            (occupancy.shape[1] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (occupancy.shape[0] - 0.5) * VOXEL_MM,
        ),
    )
    analysis_edge = "#357a9b"
    excluded_edge = "#d1495b"
    unobserved_edge = "#6b7280"
    for item in lattice_records:
        row = int(item["row"])
        column = int(item["column"])
        x0 = float(item["x_start_initial"]) * VOXEL_MM
        x1 = float(item["x_stop_initial"]) * VOXEL_MM
        z0 = float(item["z_start_initial"]) * VOXEL_MM
        z1 = float(item["z_stop_initial"]) * VOXEL_MM
        if row == 0:
            patch = Rectangle(
                (x0, z0),
                x1 - x0,
                z1 - z0,
                facecolor=excluded_edge,
                edgecolor=excluded_edge,
                alpha=0.24,
                hatch="////",
                linewidth=1.1,
            )
        else:
            patch = Rectangle(
                (x0, z0),
                x1 - x0,
                z1 - z0,
                fill=False,
                edgecolor=analysis_edge,
                linewidth=0.7,
                alpha=0.88,
            )
        ax_a.add_patch(patch)
        if column == COLUMN and row in row_colors:
            ax_a.add_patch(
                Rectangle(
                    (x0, z0),
                    x1 - x0,
                    z1 - z0,
                    fill=False,
                    edgecolor=row_colors[row],
                    linewidth=2.4 if row == ROW else 1.7,
                    linestyle="-" if row == ROW else "--",
                    zorder=4,
                )
            )

    # Show the four intended but unrecovered cells as schematic extrapolated
    # boxes at the remaining high-l edge. They are explicitly not CT-derived
    # cell locations and are never included in statistics.
    last_row = sorted(
        (item for item in lattice_records if int(item["row"]) == 20),
        key=lambda item: int(item["column"]),
    )
    first_row = [item for item in lattice_records if int(item["row"]) == 0]
    unobserved_start = max(float(item["z_stop_initial"]) for item in last_row) * VOXEL_MM
    unobserved_stop = (float(occupancy.shape[0]) - 0.5) * VOXEL_MM
    if unobserved_stop > unobserved_start:
        for item in last_row:
            x0 = float(item["x_start_initial"]) * VOXEL_MM
            x1 = float(item["x_stop_initial"]) * VOXEL_MM
            ax_a.add_patch(
                Rectangle(
                    (x0, unobserved_start),
                    x1 - x0,
                    unobserved_stop - unobserved_start,
                    facecolor=unobserved_edge,
                    edgecolor=unobserved_edge,
                    alpha=0.18,
                    hatch="xx",
                    linestyle="--",
                    linewidth=1.1,
                )
            )
    ax_a.scatter(
        grid[:, :, 1] * VOXEL_MM,
        grid[:, :, 0] * VOXEL_MM,
        s=9,
        facecolors="none",
        edgecolors="#4d6a80",
        linewidths=0.45,
        alpha=0.62,
    )
    ax_a.scatter(
        grid[ROW, COLUMN, 1] * VOXEL_MM,
        grid[ROW, COLUMN, 0] * VOXEL_MM,
        s=78,
        marker="x",
        color="#b33b00",
        linewidths=2.2,
        zorder=5,
    )
    ax_a.annotate(
        "selected cell r11c02",
        (grid[ROW, COLUMN, 1] * VOXEL_MM, grid[ROW, COLUMN, 0] * VOXEL_MM),
        xytext=(24, -28),
        textcoords="offset points",
        color="#8f2d00",
        fontsize=9,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": "#8f2d00", "lw": 1.2},
    )
    ax_a.text(
        0.5 * (occupancy.shape[1] - 1) * VOXEL_MM,
        0.5 * max(float(item["z_stop_initial"]) for item in first_row) * VOXEL_MM,
        "excluded partial row r00\n(4 context cells)",
        color="#8f2435",
        fontsize=8,
        fontweight="semibold",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": excluded_edge, "alpha": 0.90},
        zorder=6,
    )
    if unobserved_stop > unobserved_start:
        ax_a.text(
            0.5 * (occupancy.shape[1] - 1) * VOXEL_MM,
            0.5 * (unobserved_start + unobserved_stop),
            "excluded intended row 21\nunobserved (4 cells)",
            color="#4b5563",
            fontsize=8,
            fontweight="semibold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": unobserved_edge, "alpha": 0.90},
            zorder=6,
        )
    ax_a.text(
        0.035,
        0.50,
        "rows r01-r20 analyzed (80 cells)",
        transform=ax_a.transAxes,
        rotation=90,
        color="#174f6b",
        fontsize=8,
        fontweight="semibold",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": analysis_edge, "alpha": 0.82},
    )
    ax_a.set(
        xlabel="Scanner transverse z (mm)",
        ylabel="Scanner longitudinal l (mm)",
    )
    panel_label(
        ax_a,
        "a",
        "Manual lattice divisions and\nanalysis inclusion (equal physical scale)",
    )

    # (b) Rotate the projected ownership view so the three rows fill the page.
    right_layout = outer[0, 1].subgridspec(2, 1, height_ratios=(1.12, 1.0), hspace=0.43)
    ax_b = fig.add_subplot(right_layout[0])
    center = grid[ROW, COLUMN]
    maps = data["maps"]
    row_points: dict[int, np.ndarray] = {}
    for row in (10, 11, 12):
        cell = row_names[row]
        points = np.asarray(maps["actual_points"][maps["actual_labels"] == cell], dtype=float)
        points = sample(points, 22000)
        row_points[row] = np.column_stack(
            ((points[:, 0] - center[0]) * VOXEL_MM,
             (points[:, 2] - center[1]) * VOXEL_MM)
        )

    def boundary_um(boundary_row: int) -> float:
        return float(
            (
                0.5 * (grid[boundary_row, COLUMN, 0] + grid[boundary_row + 1, COLUMN, 0])
                + schwarz.OWNERSHIP_PHASE_L_VOX
                - center[0]
            )
            * VOXEL_MM
        )

    boundaries = {row: boundary_um(row) for row in (9, 10, 11, 12)}
    for row, left_bound, right_bound in (
        (10, boundaries[9], boundaries[10]),
        (11, boundaries[10], boundaries[11]),
        (12, boundaries[11], boundaries[12]),
    ):
        ax_b.axvspan(left_bound, right_bound, color=row_colors[row], alpha=0.07, lw=0)
        points = row_points[row]
        ax_b.scatter(
            points[:, 0],
            points[:, 1],
            s=1.25,
            color=row_colors[row],
            alpha=0.56,
            edgecolors="none",
            rasterized=True,
            label=f"r{row:02d}",
        )
        ax_b.text(
            0.5 * (left_bound + right_bound),
            np.nanpercentile(points[:, 1], 98),
            f"r{row:02d} owner",
            color=row_colors[row],
            fontsize=8,
            fontweight="semibold",
            ha="center",
            va="top",
        )
    for boundary_row in (10, 11):
        x_boundary = boundaries[boundary_row]
        ax_b.axvline(x_boundary, color="#222222", lw=2.1, zorder=4)
        ax_b.annotate(
            f"shared face r{boundary_row:02d}|r{boundary_row + 1:02d}",
            (x_boundary, 0.0),
            xytext=(0, -36 if boundary_row == 10 else 36),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="semibold",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#444444", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.0},
        )
        ax_b.add_patch(
            Ellipse(
                (x_boundary, 0.0),
                width=0.500,
                height=0.900,
                fill=False,
                edgecolor="#6a3d9a",
                linewidth=1.6,
                linestyle="--",
                zorder=5,
            )
        )
    all_projected = np.vstack(list(row_points.values()))
    ax_b.set_xlim(boundaries[9] - 0.120, boundaries[12] + 0.120)
    z_limit = 1.05 * float(np.nanmax(np.abs(all_projected[:, 1])))
    ax_b.set_ylim(-z_limit, z_limit)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set(
        xlabel="Longitudinal l relative to r11c02 (mm)",
        ylabel="Transverse z relative to r11c02 (mm)",
    )
    ax_b.grid(alpha=0.15)
    ax_b.legend(frameon=False, ncol=3, loc="lower center")
    panel_label(ax_b, "b", "Gap-free neighbor ownership; shared faces bisect the repeated hollow feature")

    if ownership_panel is not None:
        ax_b.get_legend().remove()
        ax_b.set_title("Gap-free neighbor ownership", loc="left", pad=4)
        ax_b.set_xlabel("Longitudinal l relative to the selected cell (mm)")
        fig.canvas.draw()
        bounds = ax_b.get_tightbbox(fig.canvas.get_renderer())
        bounds = bounds.transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
        fig.savefig(ownership_panel, dpi=300, bbox_inches=bounds, facecolor="white")
        plt.close(fig)
        return ownership_panel

    # Magnified audits of the two shared faces. The ellipse marks the same
    # central hollow-feature neighborhood circled in the main projection.
    zoom_grid = right_layout[1].subgridspec(1, 2, wspace=0.22)
    for index, boundary_row in enumerate((10, 11)):
        zoom = fig.add_subplot(zoom_grid[index])
        left_row, right_row = boundary_row, boundary_row + 1
        x_boundary = boundaries[boundary_row]
        zoom.axvspan(x_boundary - 0.560, x_boundary, color=row_colors[left_row], alpha=0.08)
        zoom.axvspan(x_boundary, x_boundary + 0.560, color=row_colors[right_row], alpha=0.08)
        for row in (left_row, right_row):
            points = row_points[row]
            keep = (
                (np.abs(points[:, 0] - x_boundary) <= 0.560)
                & (np.abs(points[:, 1]) <= 0.900)
            )
            zoom.scatter(
                points[keep, 0],
                points[keep, 1],
                s=2.0,
                color=row_colors[row],
                alpha=0.66,
                edgecolors="none",
                rasterized=True,
            )
        zoom.axvline(x_boundary, color="#222222", lw=2.0)
        zoom.add_patch(
            Ellipse(
                (x_boundary, 0.0),
                width=0.500,
                height=0.900,
                fill=False,
                edgecolor="#6a3d9a",
                linewidth=1.6,
                linestyle="--",
            )
        )
        zoom.text(
            x_boundary - 0.280,
            0.760,
            f"r{left_row:02d} half",
            color=row_colors[left_row],
            ha="center",
            fontsize=8,
            fontweight="semibold",
        )
        zoom.text(
            x_boundary + 0.280,
            0.760,
            f"r{right_row:02d} half",
            color=row_colors[right_row],
            ha="center",
            fontsize=8,
            fontweight="semibold",
        )
        zoom.set_xlim(x_boundary - 0.560, x_boundary + 0.560)
        zoom.set_ylim(-0.900, 0.900)
        zoom.set_aspect("equal", adjustable="box")
        zoom.grid(alpha=0.14)
        zoom.set_xlabel("l (mm)")
        if index == 0:
            zoom.set_ylabel("z (mm)")
        else:
            zoom.set_yticklabels([])
        zoom.set_title(
            f"shared face r{left_row:02d}|r{right_row:02d}\n"
            "one half assigned to each neighbor",
            fontsize=8,
            fontweight="semibold",
        )

    fig.suptitle(
        "Schwarz-P unit-cell extraction traceability and neighbor-consistent ownership",
        fontsize=13,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.022,
        "Panel (a): 80 analyzed cells (blue grid), four partial edge cells retained only as context "
        "(red hatch), and four intended but unobserved cells (gray hatch) excluded from statistics.  "
        "Panel (b): half-open ownership assigns every segmented CT surface point to exactly one cell: "
        "no gaps and no duplicated boundary material.  "
        f"One global threshold ({float(summary['fixed_raw_threshold']):.1f}) and one global "
        f"longitudinal ownership phase (+{schwarz.OWNERSHIP_PHASE_L_VOX * VOXEL_MM:.3f} mm) are used; "
        "no cell-specific threshold or boundary trimming.",
        ha="center",
        va="bottom",
        fontsize=8,
        wrap=True,
    )
    return save(fig, "proposal_A_revised_two_panel_extraction_traceability_A4")


def overlay_panel(axis, actual: np.ndarray, target: np.ndarray, context: np.ndarray,
                  horizontal: int, vertical: int, xlabel: str, ylabel: str) -> None:
    axis.scatter(context[:, horizontal], context[:, vertical], s=0.8,
                 color=CONTEXT_COLOR, alpha=0.07, edgecolors="none", rasterized=True)
    axis.scatter(target[:, horizontal], target[:, vertical], s=1.4,
                 color=TARGET_COLOR, alpha=0.27, edgecolors="none", rasterized=True)
    axis.scatter(actual[:, horizontal], actual[:, vertical], s=1.4,
                 color=CT_COLOR, alpha=0.38, edgecolors="none", rasterized=True)
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.16)


def proposal_multiview(data: dict) -> tuple[Path, Path]:
    a = sample(data["local_actual"], 11000)
    t = sample(data["local_target"], 11000)
    c = sample(data["local_context"], 7000)
    fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.145, top=0.84,
                        wspace=0.28, hspace=0.36)
    projections = (
        (2, 0, "Transverse z (µm)", "Longitudinal l (µm)", "Through-thickness projection"),
        (1, 0, "Thickness ρ (µm)", "Longitudinal l (µm)", "Transverse projection"),
        (2, 1, "Transverse z (µm)", "Thickness ρ (µm)", "Longitudinal projection"),
    )
    for index, (h, v, xlabel, ylabel, title) in enumerate(projections):
        overlay_panel(axes[0, index], a, t, c, h, v, xlabel, ylabel)
        panel_label(axes[0, index], chr(ord("a") + index), title)

    half_width = 2.0 * VOXEL_UM
    slab_specs = (
        (1, 2, 0, "Transverse z (µm)", "Longitudinal l (µm)", "ρ-centered thin slab"),
        (2, 1, 0, "Thickness ρ (µm)", "Longitudinal l (µm)", "z-centered thin slab"),
        (0, 2, 1, "Transverse z (µm)", "Thickness ρ (µm)", "l-centered thin slab"),
    )
    target_center = np.median(t, axis=0)
    for index, (normal, h, v, xlabel, ylabel, title) in enumerate(slab_specs):
        keep_a = np.abs(a[:, normal] - target_center[normal]) <= half_width
        keep_t = np.abs(t[:, normal] - target_center[normal]) <= half_width
        keep_c = np.abs(c[:, normal] - target_center[normal]) <= half_width
        overlay_panel(axes[1, index], a[keep_a], t[keep_t], c[keep_c], h, v, xlabel, ylabel)
        panel_label(axes[1, index], chr(ord("d") + index), f"{title} (±{half_width:.0f} µm)")

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=CT_COLOR, label="owned CT", markersize=4),
        plt.Line2D([], [], marker="o", linestyle="", color=TARGET_COLOR, label="fitted target", markersize=4),
        plt.Line2D([], [], marker="o", linestyle="", color=CONTEXT_COLOR, alpha=0.4,
                   label="neighbor CT context", markersize=4),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.91), fontsize=8)
    fig.suptitle("Proposal B — Registration agreement in projections and matched cross-sections",
                 fontsize=13, fontweight="semibold", y=0.975)
    fig.text(0.5, 0.03, metric_line(data["selected"]), ha="center", va="bottom", fontsize=8)
    return save(fig, "proposal_B_multiview_and_cross_sections_A4")


def style_error_3d(axis, reference: np.ndarray) -> None:
    radius = 0.55 * float(np.max(np.ptp(reference, axis=0)))
    center = np.mean(reference, axis=0)
    axis.set_xlim(center[2] - radius, center[2] + radius)
    axis.set_ylim(center[0] - radius, center[0] + radius)
    axis.set_zlim(center[1] - radius, center[1] + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=24, azim=-54)
    axis.set(xlabel="z (µm)", ylabel="l (µm)", zlabel="ρ (µm)")
    axis.tick_params(labelsize=8)


def proposal_quantitative(data: dict) -> tuple[Path, Path]:
    distances = data["distances"]
    unsigned_ct = np.asarray(distances[f"{CELL}_ct_to_target_um"], dtype=float)
    unsigned_target = np.asarray(distances[f"{CELL}_target_to_ct_um"], dtype=float)
    signed_ct = np.asarray(distances[f"{CELL}_signed_ct_to_target_um"], dtype=float)
    signed_target = np.asarray(distances[f"{CELL}_signed_target_to_ct_um"], dtype=float)
    ids = sample_indices(len(data["actual"]), 8500)
    points = data["actual"][ids]
    context = sample(data["context"], 3000)

    fig = plt.figure(figsize=(11.69, 8.27))
    grid_spec = fig.add_gridspec(
        2, 6, left=0.055, right=0.965, bottom=0.15, top=0.89,
        wspace=1.10, hspace=0.36, height_ratios=(1.18, 0.82),
    )
    ax_a = fig.add_subplot(grid_spec[0, :3], projection="3d")
    ax_b = fig.add_subplot(grid_spec[0, 3:], projection="3d")
    ax_c = fig.add_subplot(grid_spec[1, :2])
    ax_d = fig.add_subplot(grid_spec[1, 2:4])
    ax_e = fig.add_subplot(grid_spec[1, 4:])

    for axis in (ax_a, ax_b):
        axis.scatter(context[:, 2], context[:, 0], context[:, 1], s=0.6,
                     color=CONTEXT_COLOR, alpha=0.06, depthshade=False)
    upper = float(np.percentile(unsigned_ct, 95))
    artist = ax_a.scatter(points[:, 2], points[:, 0], points[:, 1], s=1.6,
                          c=unsigned_ct[ids], cmap="turbo", vmin=0, vmax=upper,
                          alpha=0.74, depthshade=False)
    style_error_3d(ax_a, data["actual"])
    panel_label(ax_a, "a", "Unsigned CT→target distance")
    cb = fig.colorbar(artist, ax=ax_a, shrink=0.60, pad=0.075)
    cb.set_label("Unsigned SD (µm)", fontsize=8)
    cb.ax.tick_params(labelsize=8)

    signed_bound = float(np.percentile(np.abs(signed_ct), 97.5))
    artist = ax_b.scatter(points[:, 2], points[:, 0], points[:, 1], s=1.6,
                          c=signed_ct[ids], cmap="coolwarm", vmin=-signed_bound,
                          vmax=signed_bound, alpha=0.74, depthshade=False)
    style_error_3d(ax_b, data["actual"])
    panel_label(ax_b, "b", "Signed CT→target distance")
    cb = fig.colorbar(artist, ax=ax_b, shrink=0.60, pad=0.075)
    cb.set_label("Signed SD (µm)", fontsize=8)
    cb.ax.tick_params(labelsize=8)

    high = float(np.percentile(np.concatenate((unsigned_ct, unsigned_target)), 99.0))
    bins = np.linspace(0, high, 38)
    ax_c.hist(unsigned_ct, bins=bins, histtype="step", lw=1.7, color=CT_COLOR,
              label=f"CT→target (mean {np.mean(unsigned_ct):.1f})")
    ax_c.hist(unsigned_target, bins=bins, histtype="step", lw=1.7, color=TARGET_COLOR,
              label=f"target→CT (mean {np.mean(unsigned_target):.1f})")
    ax_c.set(xlabel="Unsigned SD (µm)", ylabel="Surface-point count")
    ax_c.legend(frameon=False, fontsize=8)
    ax_c.grid(axis="y", alpha=0.16)
    panel_label(ax_c, "c", "Directional unsigned distributions")

    signed_limit = float(np.percentile(np.abs(np.concatenate((signed_ct, signed_target))), 99.0))
    signed_bins = np.linspace(-signed_limit, signed_limit, 44)
    ax_d.hist(signed_ct, bins=signed_bins, histtype="step", lw=1.7, color=CT_COLOR,
              label=f"CT→target (mean {np.mean(signed_ct):.1f})")
    ax_d.hist(signed_target, bins=signed_bins, histtype="step", lw=1.7, color=TARGET_COLOR,
              label=f"target→CT (mean {np.mean(signed_target):.1f})")
    ax_d.axvline(0, color="#333333", lw=0.8, ls="--")
    ax_d.set(xlabel="Signed SD (µm)", ylabel="Surface-point count")
    ax_d.legend(frameon=False, fontsize=8)
    ax_d.grid(axis="y", alpha=0.16)
    panel_label(ax_d, "d", "Directional signed distributions")

    heat = np.full((20, 4), np.nan)
    for record in data["rows"]:
        row = int(record["row"])
        column = int(record["column"])
        if 1 <= row <= 20:
            heat[row - 1, column] = float(record["bidirectional_mean_um"])
    im = ax_e.imshow(heat, origin="lower", aspect="auto", cmap="viridis")
    ax_e.scatter(COLUMN, ROW - 1, s=72, marker="*", facecolor="#ffcc00",
                 edgecolor="black", linewidth=0.7, label=CELL)
    ax_e.set_xticks(range(4), [f"c{i}" for i in range(4)])
    ax_e.set_yticks([0, 4, 9, 14, 19], ["r01", "r05", "r10", "r15", "r20"])
    ax_e.set(xlabel="Transverse column", ylabel="Longitudinal row")
    ax_e.legend(frameon=False, fontsize=8, loc="upper left")
    cb = fig.colorbar(im, ax=ax_e, shrink=0.88, pad=0.02)
    cb.set_label("Cell bidirectional SD (µm)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    panel_label(ax_e, "e", "Population consistency across 80 cells")

    fig.suptitle("Proposal C — Spatial, directional, and population-level registration evidence",
                 fontsize=13, fontweight="semibold", y=0.975)
    fig.text(
        0.5, 0.025,
        metric_line(data["selected"]) + "  |  Histograms show raw surface-point counts.",
        ha="center", va="bottom", fontsize=8,
    )
    return save(fig, "proposal_C_quantitative_registration_evidence_A4")


def contact_sheet(paths: list[Path]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    titles = (
        "A. Global-to-local traceability",
        "B. Multi-view and cross-sections",
        "C. Quantitative evidence",
    )
    for axis, path, title in zip(axes, paths, titles):
        axis.imshow(plt.imread(path))
        axis.axis("off")
        axis.set_title(title, fontsize=10, fontweight="semibold")
    fig.suptitle("Schwarz-P registration-confidence figure proposals", fontsize=14, fontweight="semibold")
    destination = OUT / "registration_confidence_proposals_contact_sheet.png"
    fig.savefig(destination, dpi=220, facecolor="white")
    plt.close(fig)
    return destination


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
    data = load_data()
    if "--full-print-distortion-only" in sys.argv:
        field_overlay = full_print_distortion_overlay(data)
        print(f"Saved {field_overlay[0]}\nSaved {field_overlay[1]}")
        return
    if "--distortion-a4-only" in sys.argv:
        updated = proposal_traceability_with_distortion_a4(data)
        print(f"Saved {updated[0]}\nSaved {updated[1]}")
        return
    if "--half-a4-only" in sys.argv:
        compact = proposal_traceability_half_a4(data)
        print(f"Saved {compact[0]}\nSaved {compact[1]}")
        return
    revised = proposal_traceability_two_panel(data)
    if "--revised-only" in sys.argv:
        print(f"Saved {revised[0]}\nSaved {revised[1]}")
        return
    outputs = [
        proposal_traceability(data),
        proposal_multiview(data),
        proposal_quantitative(data),
    ]
    contact = contact_sheet([pair[0] for pair in outputs])
    (OUT / "README.md").write_text(
        "# Schwarz-P registration-confidence figure proposals\n\n"
        "All proposals use the finalized cell_r11_c02 fit after the +5-voxel global "
        "ownership-phase correction. No registration or SD value is altered for presentation.\n\n"
        "- Selected revised figure: proposal_A_revised_two_panel_extraction_traceability_A4; "
        "an enlarged whole-CT locator plus a neighbor-ownership audit with two shared-face magnifications.\n"
        "- Proposal A traces the selected cell from the whole CT through gap-free ownership to the local overlay.\n"
        "- Proposal B shows all three orthographic projections and matched thin-slab cross-sections.\n"
        "- Proposal C combines spatial error maps, raw-count directional distributions, and the 80-cell population map.\n"
        f"- Contact sheet: {contact.name}\n",
        encoding="utf-8",
    )
    for png, pdf in outputs:
        print(f"Saved {png}\nSaved {pdf}")
    print(f"Saved {revised[0]}\nSaved {revised[1]}")
    print(f"Saved {contact}")


if __name__ == "__main__":
    main()
