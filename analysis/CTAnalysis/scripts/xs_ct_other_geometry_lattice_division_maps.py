"""Create matched A4 lattice-division maps for four standardized CT analyses."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from reproduction_paths import dataset_root

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_allcell_protocol as skeleton_protocol  # noqa: E402
import xs_ct_gyroid_final_smooth_field_analysis as skeleton_final  # noqa: E402
import xs_ct_gyroid_sheet_final_analysis as sheet_core  # noqa: E402
import xs_ct_octet_unitcell_surface_deviation as octet_core  # noqa: E402


STANDARD = HERE / "standardized_ct_analysis"
GEOMETRIES = STANDARD / "geometries"
OUT = STANDARD / "Figures" / "lattice_division_maps"
VOXEL_MM = 0.046
ANALYSIS_COLOR = "#357a9b"
CONTEXT_COLOR = "#d97706"
EXCLUDED_COLOR = "#d1495b"
CENTER_COLOR = "#18384b"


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


def dual_grid_corners(grid: np.ndarray) -> np.ndarray:
    """Create a gap-free curvilinear corner grid from landmark centers."""

    rows, columns, _ = grid.shape
    padded = np.empty((rows + 2, columns + 2, 2), dtype=float)
    padded[1:-1, 1:-1] = grid
    padded[0, 1:-1] = 2.0 * grid[0] - grid[1]
    padded[-1, 1:-1] = 2.0 * grid[-1] - grid[-2]
    padded[:, 0] = 2.0 * padded[:, 1] - padded[:, 2]
    padded[:, -1] = 2.0 * padded[:, -2] - padded[:, -3]
    return 0.25 * (
        padded[:-1, :-1]
        + padded[1:, :-1]
        + padded[:-1, 1:]
        + padded[1:, 1:]
    )


def polygon_from_corners(corners: np.ndarray, row: int, column: int) -> np.ndarray:
    # Stored coordinate order is scanner (longitudinal l, transverse z).
    lc = np.asarray(
        (
            corners[row, column],
            corners[row, column + 1],
            corners[row + 1, column + 1],
            corners[row + 1, column],
        )
    )
    return lc[:, [1, 0]] * VOXEL_MM


def common_figure(
    *,
    geometry: str,
    projection: np.ndarray,
    cells: list[dict[str, object]],
    centers: np.ndarray,
    scope_lines: list[str],
    analyzed_count: int,
    context_count: int,
    excluded_count: int,
    stem: str,
    context_markers: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Render one identically sized A4-landscape lattice audit."""

    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    layout = fig.add_gridspec(
        1,
        2,
        left=0.075,
        right=0.955,
        bottom=0.11,
        top=0.89,
        width_ratios=(1.55, 1.0),
        wspace=0.18,
    )
    axis = fig.add_subplot(layout[0, 0])
    upper = max(0.02, float(np.percentile(projection, 99.7)))
    axis.imshow(
        projection,
        origin="lower",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
        aspect="equal",
        extent=(
            -0.5 * VOXEL_MM,
            (projection.shape[1] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (projection.shape[0] - 0.5) * VOXEL_MM,
        ),
    )

    styles = {
        "analyzed": dict(fill=False, edgecolor=ANALYSIS_COLOR, linewidth=0.9, alpha=0.92),
        "context": dict(facecolor=CONTEXT_COLOR, edgecolor=CONTEXT_COLOR, linewidth=0.9, alpha=0.15, hatch="////"),
        "excluded": dict(facecolor=EXCLUDED_COLOR, edgecolor=EXCLUDED_COLOR, linewidth=0.9, alpha=0.13, hatch="xxxx"),
    }
    for cell in cells:
        polygon = np.asarray(cell["polygon_mm"], dtype=float)
        axis.add_patch(Polygon(polygon, closed=True, **styles[str(cell["status"])]))

    axis.scatter(
        centers[:, :, 1] * VOXEL_MM,
        centers[:, :, 0] * VOXEL_MM,
        s=9,
        facecolors="none",
        edgecolors=CENTER_COLOR,
        linewidths=0.45,
        alpha=0.67,
        zorder=5,
    )
    if context_markers is not None and len(context_markers):
        axis.scatter(
            context_markers[:, 1] * VOXEL_MM,
            context_markers[:, 0] * VOXEL_MM,
            s=58,
            marker="x",
            color=CONTEXT_COLOR,
            linewidths=1.8,
            zorder=6,
        )
    axis.set(
        xlabel="Scanner transverse z (mm)",
        ylabel="Scanner longitudinal l (mm)",
    )
    axis.set_title(
        "(a) CT projection with finalized unit-cell divisions",
        loc="left",
        fontweight="semibold",
    )
    axis.tick_params(labelsize=8)

    info = fig.add_subplot(layout[0, 1])
    info.axis("off")
    info.text(0.0, 0.96, "Analysis scope", fontsize=11, fontweight="semibold", va="top")
    info.text(
        0.0,
        0.87,
        "\n".join(scope_lines),
        fontsize=9,
        va="top",
        linespacing=1.55,
        wrap=True,
    )
    handles = [
        Patch(facecolor="none", edgecolor=ANALYSIS_COLOR, linewidth=1.2, label=f"Analyzed cells (n={analyzed_count})"),
    ]
    if context_count:
        has_context_boxes = any(str(cell["status"]) == "context" for cell in cells)
        if has_context_boxes:
            handles.append(Patch(facecolor=CONTEXT_COLOR, edgecolor=CONTEXT_COLOR, alpha=0.22, hatch="////", label=f"Context-only cells/regions (n={context_count})"))
        else:
            handles.append(Line2D([], [], marker="x", linestyle="", color=CONTEXT_COLOR, markersize=7, markeredgewidth=1.6, label=f"Partial context anchors (n={context_count})"))
    if excluded_count:
        has_excluded_boxes = any(str(cell["status"]) == "excluded" for cell in cells)
        if has_excluded_boxes:
            handles.append(Patch(facecolor=EXCLUDED_COLOR, edgecolor=EXCLUDED_COLOR, alpha=0.20, hatch="xxxx", label=f"Excluded/inferred cells (n={excluded_count})"))
        else:
            handles.append(Line2D([], [], linestyle="--", color=EXCLUDED_COLOR, linewidth=1.4, label=f"Unrecovered design cells, not drawn (n={excluded_count})"))
    info.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.02, 0.48), frameon=False, fontsize=9)
    info.text(
        0.0,
        0.22,
        "Interpretation\n"
        "Boxes show extraction ownership, not material presence. "
        "A context or excluded box may contain partial CT material, but it does not contribute to the reported cell statistics.",
        fontsize=8,
        va="top",
        linespacing=1.45,
        wrap=True,
    )

    fig.suptitle(
        f"{geometry}: unit-cell lattice divisions and analysis inclusion",
        fontsize=13,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.035,
        "All coordinates are physical millimetres using a 0.046 mm isotropic CT voxel. Cell boundaries are the retained finalized ownership divisions.",
        ha="center",
        va="center",
        fontsize=8,
    )
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def compact_horizontal_figure(
    *,
    projection: np.ndarray,
    cells: list[dict[str, object]],
    stem: str,
) -> tuple[Path, Path]:
    """Render a text-free horizontal map at half the width of portrait A4.

    Coordinate axes are retained at 8 pt.  Stored polygons use (z, l), so
    both the projection and polygons are transposed to put longitudinal l on
    the horizontal axis without distorting physical scale.
    """

    width_in = 8.27 * 0.50
    # Use one identical canvas for every geometry.  The axes retain equal
    # physical scaling and are centered inside this common frame, so narrower
    # structures receive whitespace rather than geometric distortion.
    height_in = 2.40

    fig = plt.figure(figsize=(width_in, height_in), facecolor="white")
    axis = fig.add_axes((0.140, 0.205, 0.835, 0.755))
    upper = max(0.02, float(np.percentile(projection, 99.7)))
    axis.imshow(
        projection.T,
        origin="lower",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
        aspect="equal",
        extent=(
            -0.5 * VOXEL_MM,
            (projection.shape[0] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (projection.shape[1] - 0.5) * VOXEL_MM,
        ),
    )

    styles = {
        "analyzed": dict(fill=False, edgecolor="#062536", linewidth=1.55, alpha=1.0),
        "context": dict(
            facecolor="#8B5CF6",
            edgecolor="#4C1D95",
            linewidth=1.65,
            alpha=0.27,
            hatch="////",
        ),
        "excluded": dict(
            facecolor="#6B7280",
            edgecolor="#16181C",
            linewidth=1.65,
            alpha=0.24,
            hatch="xx",
        ),
    }
    for cell in cells:
        polygon_zl = np.asarray(cell["polygon_mm"], dtype=float)
        polygon_lz = polygon_zl[:, [1, 0]]
        axis.add_patch(
            Polygon(
                polygon_lz,
                closed=True,
                **styles[str(cell["status"])],
            )
        )

    axis.set_xlim(-0.5 * VOXEL_MM, (projection.shape[0] - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (projection.shape[1] - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=2)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=2)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)

    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def octet_map() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_octet_22x4"
    summary = read_json(root / "final_octet_summary.json")
    with np.load(root / "final_octet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["anchor_grid_zx"], dtype=float)
        z_edges = np.asarray(saved["z_edges"], dtype=float)
        outer = np.asarray(saved["outer_stop_x"], dtype=float)
    anchors = read_csv(root / "recovered_manual_left_corner_anchors.csv")
    projection = segmented_projection(dataset_root("004-octettruss2") / "4-mini_vol_crop.tif", 49, float(summary["threshold_raw"]), "octet")
    cells: list[dict[str, object]] = []
    for row in range(16):
        for column in range(3):
            x0 = grid[row, column, 1]
            x1 = grid[row, column + 1, 1] if column < 2 else outer[row]
            polygon = np.asarray(((x0, z_edges[row]), (x1, z_edges[row]), (x1, z_edges[row + 1]), (x0, z_edges[row + 1]))) * VOXEL_MM
            cells.append({"status": "analyzed", "polygon_mm": polygon})
    # The 49th manual click is a partial anchor, not a complete cell box.
    partial = [item for item in anchors if int(item["observed_row"]) >= 16]
    partial_center = np.asarray(
        [[float(item["anchor_scanner_z"]), float(item["anchor_scanner_x"])] for item in partial],
        dtype=float,
    )
    full = common_figure(
        geometry="Octet truss",
        projection=projection,
        cells=cells,
        centers=grid,
        scope_lines=[
            "Intended design: 22 rows × 4 columns.",
            "Observed complete lattice: 16 rows × 3 columns.",
            "The 48 complete observed cells are analyzed.",
            "One additional partial anchor is context only; unrecovered design cells are not synthesized.",
        ],
        analyzed_count=48,
        context_count=1,
        excluded_count=39,
        stem="octet_truss_lattice_division_map_A4",
        context_markers=partial_center,
    )
    compact = compact_horizontal_figure(
        projection=projection,
        cells=cells,
        stem="octet_truss_lattice_division_map_horizontal_half_A4_width",
    )
    return (*full, *compact)


def skeleton_map() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_gyroid_skeleton_smooth_displacement"
    summary = read_json(root / "final_summary.json")
    records, _ = skeleton_final.load_source_rows()
    nodes = read_csv(root / "smooth_displacement_field_nodes.csv")
    grid = np.zeros((16, 5, 2), dtype=float)
    for item in nodes:
        grid[int(item["row"]), int(item["column"])] = (
            float(item["l_center_scanner_voxel"]),
            float(item["z_center_scanner_voxel"]),
        )
    projection = segmented_projection(
        skeleton_protocol.CT_ROOT / "5-mini_vol_crop.tif",
        62,
        float(summary["fixed_raw_threshold"]),
        "fixed",
    )
    cells = []
    for item in records:
        row, column = int(item["row"]), int(item["column"])
        l0, l1 = float(item["z_start_scanner_approx_l"]), float(item["z_stop_scanner_approx_l"])
        z0, z1 = float(item["x_start_scanner_approx_z"]), float(item["x_stop_scanner_approx_z"])
        polygon = np.asarray(((z0, l0), (z1, l0), (z1, l1), (z0, l1))) * VOXEL_MM
        cells.append({"status": "analyzed" if column in (1, 2, 3) else "context", "polygon_mm": polygon})
    full = common_figure(
        geometry="Gyroid skeleton",
        projection=projection,
        cells=cells,
        centers=grid,
        scope_lines=[
            "Intended design: 17 rows × 5 columns.",
            "Retained visible lattice: 16 rows × 5 columns.",
            "Central columns c1–c3 provide 48 analyzed cells.",
            "Outer columns c0 and c4 provide 32 halo/boundary-context cells but are excluded from final statistics.",
        ],
        analyzed_count=48,
        context_count=32,
        excluded_count=0,
        stem="gyroid_skeleton_lattice_division_map_A4",
    )
    compact = compact_horizontal_figure(
        projection=projection,
        cells=cells,
        stem="gyroid_skeleton_lattice_division_map_horizontal_half_A4_width",
    )
    return (*full, *compact)


def sheet_map() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_gyroid_sheet_23x4"
    summary = read_json(root / "final_gyroid_sheet_summary.json")
    with np.load(root / "final_gyroid_sheet_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
    corners = dual_grid_corners(grid)
    projection = segmented_projection(dataset_root("007-tpms_gyroid_sheet0") / "7-mini_vol_crop.tif", 52, float(summary["fixed_raw_threshold"]), "sheet")
    cells = []
    for row in range(20):
        for column in range(4):
            cells.append({
                "status": "analyzed" if row < 18 else "context",
                "polygon_mm": polygon_from_corners(corners, row, column),
            })
    full = common_figure(
        geometry="Gyroid sheet",
        projection=projection,
        cells=cells,
        centers=grid,
        scope_lines=[
            "Intended design: 23 rows × 4 columns.",
            "Visible CT lattice: 20 rows × 4 columns.",
            "Rows r00–r17 provide 72 manually supported analyzed cells.",
            "Rows r18–r19 provide eight low-confidence context cells; three intended rows lie outside the recovered crop.",
        ],
        analyzed_count=72,
        context_count=8,
        excluded_count=12,
        stem="gyroid_sheet_lattice_division_map_A4",
    )
    compact = compact_horizontal_figure(
        projection=projection,
        cells=cells,
        stem="gyroid_sheet_lattice_division_map_horizontal_half_A4_width",
    )
    return (*full, *compact)


def diamond_map() -> tuple[Path, ...]:
    root = GEOMETRIES / "final_analysis_diamond_skeleton_17x4"
    summary = read_json(root / "final_diamond_skeleton_summary.json")
    records = read_csv(root / "manual_lattice_17x4.csv")
    with np.load(root / "final_diamond_skeleton_pointmaps_and_field.npz") as saved:
        grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
        supported = set(map(str, saved["supported_cell_ids"]))
    projection = segmented_projection(dataset_root("006-tpms_diamond_skel") / "6-mini_vol_crop.tif", 52, float(summary["fixed_raw_threshold"]), "sheet")
    cells = []
    for item in records:
        polygon = np.asarray(
            (
                (float(item["x_start_initial"]), float(item["z_start_initial"])),
                (float(item["x_stop_initial"]), float(item["z_start_initial"])),
                (float(item["x_stop_initial"]), float(item["z_stop_initial"])),
                (float(item["x_start_initial"]), float(item["z_stop_initial"])),
            )
        ) * VOXEL_MM
        cells.append({"status": "analyzed" if item["cell_id"] in supported else "excluded", "polygon_mm": polygon})
    full = common_figure(
        geometry="Diamond skeleton",
        projection=projection,
        cells=cells,
        centers=grid,
        scope_lines=[
            "Intended design: 17 rows × 4 columns.",
            "Thirty manually recognizable cells are analyzed (rows r02–r16, columns c0–c1).",
            "The remaining 38 inferred or unrecognizable cells are retained only to define neighborhood geometry and are excluded from statistics.",
        ],
        analyzed_count=30,
        context_count=0,
        excluded_count=38,
        stem="diamond_skeleton_lattice_division_map_A4",
    )
    compact = compact_horizontal_figure(
        projection=projection,
        cells=cells,
        stem="diamond_skeleton_lattice_division_map_horizontal_half_A4_width",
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
    outputs = [octet_map(), skeleton_map(), sheet_map(), diamond_map()]
    for geometry_outputs in outputs:
        for output in geometry_outputs:
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
