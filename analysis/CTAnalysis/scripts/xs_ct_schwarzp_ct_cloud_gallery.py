"""Render finalized Schwarz-P extracted CT cells as comparable cyan clouds.

The gallery uses the same cyan, isometric camera, equal 3-D aspect, and white
background as the five-geometry hybrid A4 figure.  It does not change cell
ownership, registration, segmentation, or surface-deviation values.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pyvista as pv


HERE = Path(__file__).resolve().parent.parent
ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = HERE / "standardized_ct_analysis" / "Figures" / "schwarzp_extracted_ct_clouds"
MAPS = ROOT / "final_schwarzp_pointmaps_and_field.npz"
TRIANGLE_CSV = ROOT / "final_schwarzp_triangle_mesh_surface_deviation_rows01_20.csv"
POINT_CSV = ROOT / "final_schwarzp_cell_surface_deviation_rows01_20.csv"

VOXEL_UM = 46.0
CT_COLOR = "#00A8C6"
CURRENT_CELL = "cell_r11_c02"
TARGET_REFERENCE_ROW = 11
TARGET_REFERENCE_COLUMN = 2
FIXED_RADIUS_UM = 1650.0
TARGET_CAMERA_RENDER_SIZE = (720, 560)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def local_cell_basis(grid: np.ndarray, row: int, column: int) -> np.ndarray:
    """Orthonormal scanner-to-local basis with columns l, rho, and z."""

    if row == 0:
        dl = grid[1, column] - grid[0, column]
    elif row == len(grid) - 1:
        dl = grid[-1, column] - grid[-2, column]
    else:
        dl = 0.5 * (grid[row + 1, column] - grid[row - 1, column])
    if column == 0:
        dz = grid[row, 1] - grid[row, 0]
    elif column == grid.shape[1] - 1:
        dz = grid[row, -1] - grid[row, -2]
    else:
        dz = 0.5 * (grid[row, column + 1] - grid[row, column - 1])
    l_axis = np.asarray((dl[0], 0.0, dl[1]), dtype=float)
    z_axis = np.asarray((dz[0], 0.0, dz[1]), dtype=float)
    l_axis /= np.linalg.norm(l_axis)
    z_axis -= np.dot(z_axis, l_axis) * l_axis
    z_axis /= np.linalg.norm(z_axis)
    rho_axis = np.asarray((0.0, 1.0, 0.0))
    return np.column_stack((l_axis, rho_axis, z_axis))


def rank01(values: np.ndarray, higher_is_better: bool = False) -> np.ndarray:
    """Return 0 for the best value and 1 for the worst value."""

    values = np.asarray(values, dtype=float)
    order = np.argsort(-values if higher_is_better else values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(values))
    return ranks


def metrics() -> list[dict[str, object]]:
    triangle = {row["cell_id"]: row for row in read_csv(TRIANGLE_CSV)}
    point = {row["cell_id"]: row for row in read_csv(POINT_CSV)}
    rows: list[dict[str, object]] = []
    for cell_id, tri in triangle.items():
        row = int(tri["row"])
        column = int(tri["column"])
        pt = point[cell_id]
        rows.append(
            {
                "cell_id": cell_id,
                "row": row,
                "column": column,
                "bidirectional_um": float(tri["overlap_bidirectional_mean_um"]),
                "ct_to_target_um": float(tri["overlap_ct_to_target_mean_um"]),
                "target_to_ct_um": float(tri["overlap_target_to_ct_mean_um"]),
                "full_target_to_ct_um": float(tri["full_thickness_target_to_ct_mean_um"]),
                "coverage_92": float(tri["full_target_coverage_92um"]),
                "ct_vertices": int(tri["ct_vertices"]),
                "geometric_r2": float(pt["symmetric_geometric_r2"]),
                "diagnostic_status": pt["diagnostic_status"],
                "diagnostic_reasons": pt["diagnostic_reasons"],
            }
        )
    rows.sort(key=lambda item: (int(item["row"]), int(item["column"])))

    bidirectional = np.asarray([item["bidirectional_um"] for item in rows])
    full = np.asarray([item["full_target_to_ct_um"] for item in rows])
    coverage = np.asarray([item["coverage_92"] for item in rows])
    r2 = np.asarray([item["geometric_r2"] for item in rows])
    vertices = np.asarray([item["ct_vertices"] for item in rows], dtype=float)
    vertex_typicality = np.abs(np.log(np.maximum(vertices, 1.0) / np.median(vertices)))
    penalty = (
        0.40 * rank01(bidirectional)
        + 0.25 * rank01(full)
        + 0.15 * rank01(coverage, higher_is_better=True)
        + 0.15 * rank01(r2, higher_is_better=True)
        + 0.05 * rank01(vertex_typicality)
    )
    quality = 100.0 * (1.0 - penalty)
    order = np.argsort(-quality, kind="stable")
    quality_rank = np.empty(len(rows), dtype=int)
    quality_rank[order] = np.arange(1, len(rows) + 1)
    for index, item in enumerate(rows):
        item["representative_quality_score"] = float(quality[index])
        item["representative_quality_rank"] = int(quality_rank[index])
        item["interior_typical_candidate"] = bool(
            item["diagnostic_status"] == "typical"
            and 2 <= int(item["row"]) <= 19
            and int(item["column"]) in (1, 2)
        )
    return rows


def sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def local_clouds(rows: list[dict[str, object]]) -> dict[str, np.ndarray]:
    saved = np.load(MAPS)
    points = np.asarray(saved["actual_points"], dtype=float)
    labels = np.asarray(saved["actual_labels"])
    grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
    rho_center = 0.5 * (float(np.min(points[:, 1])) + float(np.max(points[:, 1])))
    result: dict[str, np.ndarray] = {}
    for item in rows:
        row, column = int(item["row"]), int(item["column"])
        cell_id = str(item["cell_id"])
        owned = points[labels == cell_id]
        origin = np.asarray((grid[row, column, 0], rho_center, grid[row, column, 1]))
        result[cell_id] = ((owned - origin) * VOXEL_UM) @ local_cell_basis(grid, row, column)
    return result


def plot_cloud(
    axis,
    cloud: np.ndarray,
    item: dict[str, object],
    *,
    maximum_points: int,
    detailed_title: bool,
    target_panel_orientation: bool = False,
) -> None:
    shown = sample(cloud, maximum_points)
    # ``cloud`` is stored in the locally straightened (l, rho, z) basis.
    # The Schwarz-P target in the five-geometry A4 panel is displayed as
    # (x, y, z) = (transverse z, thickness rho, longitudinal l).  Use that
    # exact axis convention for the representative-cell comparison sheet.
    if target_panel_orientation:
        display = shown[:, [2, 1, 0]]
        elevation, azimuth = 35.264, 45.0
    else:
        display = shown[:, [2, 0, 1]]
        elevation, azimuth = 24.0, -56.0
    axis.scatter(
        display[:, 0],
        display[:, 1],
        display[:, 2],
        s=0.9 if detailed_title else 0.62,
        c=CT_COLOR,
        alpha=0.66,
        edgecolors="none",
        depthshade=False,
        rasterized=True,
    )
    radius = FIXED_RADIUS_UM
    axis.set_xlim(-radius, radius)
    axis.set_ylim(-radius, radius)
    axis.set_zlim(-radius, radius)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_axis_off()
    compact = str(item["cell_id"]).replace("cell_", "")
    current = str(item["cell_id"]) == CURRENT_CELL
    status = str(item["diagnostic_status"])
    color = "#005f73" if current else ("#b45309" if status != "typical" else "#222222")
    if detailed_title:
        label = (
            f"{compact}   score {float(item['representative_quality_score']):.1f}\n"
            f"bi {float(item['bidirectional_um']):.1f} µm   "
            f"full T→CT {float(item['full_target_to_ct_um']):.1f} µm"
        )
        if current:
            label += "   CURRENT"
    else:
        label = (
            f"{compact}{' • current' if current else ''}\n"
            f"bi {float(item['bidirectional_um']):.0f}  full {float(item['full_target_to_ct_um']):.0f} µm"
        )
        if status != "typical":
            label += "  • review"
    axis.set_title(label, fontsize=8, color=color, fontweight="semibold" if current else "normal", pad=0)


def cloud_title(item: dict[str, object]) -> tuple[str, str, str]:
    """Return the detailed candidate title and its display styling."""

    compact = str(item["cell_id"]).replace("cell_", "")
    current = str(item["cell_id"]) == CURRENT_CELL
    status = str(item["diagnostic_status"])
    color = "#005f73" if current else ("#b45309" if status != "typical" else "#222222")
    label = (
        f"{compact}   score {float(item['representative_quality_score']):.1f}\n"
        f"bi {float(item['bidirectional_um']):.1f} µm   "
        f"full T→CT {float(item['full_target_to_ct_um']):.1f} µm"
    )
    if current:
        label += "   CURRENT"
    return label, color, "semibold" if current else "normal"


def render_like_a4_target(
    cloud: np.ndarray,
    maximum_points: int,
    target_reference_basis: np.ndarray,
) -> np.ndarray:
    """Render a local (l, rho, z) CT cloud with the A4 target's exact camera.

    The A4 Schwarz-P target is passed to PyVista as (z, rho, l), viewed with
    ``view_isometric()``, parallel projection, and a centered cubic bound.  By
    using that renderer directly here, the on-page orientation also matches;
    reproducing only its view angles in Matplotlib can introduce a 90-degree
    screen-roll difference.
    """

    shown = sample(cloud, maximum_points)
    # ``shown`` has already been straightened into local (l, rho, z). Put it
    # back into the scanner-frame orientation of the exact r11_c02 target used
    # by the five-geometry A4 figure. This retains a common orientation across
    # all 12 candidates while reproducing the target's oblique/side-on pose.
    scanner_reference = shown @ target_reference_basis.T
    display = scanner_reference[:, [2, 1, 0]]  # A4 x=z, y=rho, z=l
    radius = FIXED_RADIUS_UM
    bounds = (-radius, radius, -radius, radius, -radius, radius)
    corners = np.asarray(
        [
            [x, y, z]
            for x in (-radius, radius)
            for y in (-radius, radius)
            for z in (-radius, radius)
        ],
        dtype=float,
    )
    plotter = pv.Plotter(off_screen=True, window_size=TARGET_CAMERA_RENDER_SIZE)
    plotter.set_background("white")
    plotter.add_points(
        display,
        color=CT_COLOR,
        opacity=0.70,
        point_size=2.7,
        render_points_as_spheres=False,
    )
    plotter.add_points(corners, opacity=0.0, point_size=1)
    plotter.view_isometric()
    plotter.camera.parallel_projection = True
    plotter.reset_camera(bounds=bounds)
    plotter.camera.zoom(1.15)
    image = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    return image


def candidate_rows(rows: list[dict[str, object]], count: int = 12) -> list[dict[str, object]]:
    candidates = [item for item in rows if bool(item["interior_typical_candidate"])]
    candidates.sort(key=lambda item: int(item["representative_quality_rank"]))
    selected = candidates[:count]
    if not any(item["cell_id"] == CURRENT_CELL for item in selected):
        current = next(item for item in rows if item["cell_id"] == CURRENT_CELL)
        selected[-1] = current
        selected.sort(key=lambda item: int(item["representative_quality_rank"]))
    return selected


def save_candidate_figure(
    rows: list[dict[str, object]],
    clouds: dict[str, np.ndarray],
    target_reference_basis: np.ndarray,
) -> tuple[Path, Path]:
    selected = candidate_rows(rows)
    figure = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    layout = figure.add_gridspec(
        3, 4, left=0.025, right=0.975, bottom=0.095, top=0.895,
        wspace=0.01, hspace=0.10,
    )
    for index, item in enumerate(selected):
        axis = figure.add_subplot(layout[index // 4, index % 4])
        panel = render_like_a4_target(
            clouds[str(item["cell_id"])],
            maximum_points=6500,
            target_reference_basis=target_reference_basis,
        )
        axis.imshow(panel)
        axis.set_axis_off()
        label, color, weight = cloud_title(item)
        axis.set_title(label, fontsize=8, color=color, fontweight=weight, pad=0)
    figure.suptitle(
        "Schwarz-P candidate representative cells — segmented CT surface clouds",
        fontsize=12,
        fontweight="semibold",
        y=0.965,
    )
    figure.text(
        0.5,
        0.040,
        "Cyan: finalized owned CT surface points, all placed in the scanner-frame pose of the A4 target cell r11_c02; fixed camera and 3-D scale.\n"
        "Candidates are typical interior cells ranked by low triangle-mesh SD, full-target completeness, geometric R², and typical CT support; ranking is a review aid, not an exclusion rule.",
        ha="center",
        va="center",
        fontsize=8,
        linespacing=1.25,
    )
    stem = OUT / "schwarzp_representative_ct_cloud_candidates_A4"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    figure.savefig(png, dpi=300, facecolor="white")
    figure.savefig(pdf, dpi=300, facecolor="white")
    plt.close(figure)
    return png, pdf


def save_all_gallery(
    rows: list[dict[str, object]], clouds: dict[str, np.ndarray]
) -> tuple[Path, list[Path]]:
    pdf_path = OUT / "schwarzp_all_80_extracted_ct_clouds_A4.pdf"
    pngs: list[Path] = []
    with PdfPages(pdf_path) as pdf:
        for page, start_row in enumerate((1, 6, 11, 16), start=1):
            page_rows = [
                item for item in rows if start_row <= int(item["row"]) <= start_row + 4
            ]
            figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            layout = figure.add_gridspec(
                5, 4, left=0.018, right=0.982, bottom=0.055, top=0.925,
                wspace=0.005, hspace=0.055,
            )
            for index, item in enumerate(page_rows):
                axis = figure.add_subplot(layout[index // 4, index % 4], projection="3d")
                plot_cloud(axis, clouds[str(item["cell_id"])], item, maximum_points=4200, detailed_title=False)
            figure.suptitle(
                f"Schwarz-P extracted CT clouds — rows {start_row:02d}–{start_row + 4:02d}",
                fontsize=11,
                fontweight="semibold",
                y=0.975,
            )
            figure.text(
                0.5,
                0.023,
                "Columns c00–c03 run left to right. Cyan clouds share one camera and fixed scale. "
                "Orange titles flag diagnostic-review cells; all remain in statistics.",
                ha="center",
                va="center",
                fontsize=8,
            )
            png = OUT / f"schwarzp_all_80_extracted_ct_clouds_A4_page_{page:02d}.png"
            figure.savefig(png, dpi=300, facecolor="white")
            pdf.savefig(figure, dpi=300, facecolor="white")
            pngs.append(png)
            plt.close(figure)
    return pdf_path, pngs


def save_ranking(rows: list[dict[str, object]]) -> Path:
    path = OUT / "schwarzp_representative_ct_cloud_ranking.csv"
    ordered = sorted(rows, key=lambda item: int(item["representative_quality_rank"]))
    fieldnames = list(ordered[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)
    return path


def save_readme(
    candidates: list[dict[str, object]], pdf: Path, candidate_png: Path, ranking: Path
) -> Path:
    path = OUT / "README.md"
    lines = [
        "# Schwarz-P extracted CT cloud gallery",
        "",
        "All clouds use finalized owned CT points. No segmentation, ownership, registration, or SD value is recomputed.",
        "",
        f"- All 80 cells: `{pdf.name}` and four page PNG files.",
        f"- Candidate overview: `{candidate_png.name}`.",
        f"- Review-aid ranking: `{ranking.name}`.",
        "",
        "## Top interior typical candidates",
        "",
        "| Rank | Cell | Quality score | Bidirectional SD (µm) | Full target→CT (µm) |",
        "|---:|---|---:|---:|---:|",
    ]
    for item in candidates:
        lines.append(
            f"| {int(item['representative_quality_rank'])} | {item['cell_id']} | "
            f"{float(item['representative_quality_score']):.1f} | "
            f"{float(item['bidirectional_um']):.1f} | "
            f"{float(item['full_target_to_ct_um']):.1f} |"
        )
    lines.extend(
        [
            "",
        "The quality score combines percentile ranks of triangle-mesh bidirectional SD, full-target target→CT, 92-µm full-target coverage, and geometric R². Typical CT vertex support is retained only as a small completeness sanity check. The score is only a visual-review aid.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
        }
    )
    rows = metrics()
    clouds = local_clouds(rows)
    saved = np.load(MAPS)
    grid = np.asarray(saved["lattice_grid_zx"], dtype=float)
    target_reference_basis = local_cell_basis(
        grid, TARGET_REFERENCE_ROW, TARGET_REFERENCE_COLUMN
    )
    ranking = save_ranking(rows)
    candidate_png, candidate_pdf = save_candidate_figure(
        rows, clouds, target_reference_basis
    )
    all_pdf, page_pngs = save_all_gallery(rows, clouds)
    candidates = candidate_rows(rows)
    readme = save_readme(candidates, all_pdf, candidate_png, ranking)
    print(f"Saved {candidate_png}")
    print(f"Saved {candidate_pdf}")
    print(f"Saved {all_pdf}")
    for path in page_pngs:
        print(f"Saved {path}")
    print(f"Saved {ranking}")
    print(f"Saved {readme}")


if __name__ == "__main__":
    main()
