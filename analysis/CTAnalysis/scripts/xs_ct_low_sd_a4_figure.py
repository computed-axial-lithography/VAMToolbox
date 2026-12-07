"""Create an A4 composite of low-SD CT/target unit-cell overlays.

The point coordinates are read from the existing representative-cell Plotly
viewers, so this script does not repeat or alter any registration.  It only
standardizes the view, colors, typography, and page layout.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


TEST_DIR = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = TEST_DIR / "standardized_ct_analysis"
GEOMETRY_DIR = ANALYSIS_DIR / "geometries"
FIGURE_DIR = ANALYSIS_DIR / "Figures"

GEOMETRIES = (
    ("Octet truss", "final_analysis_octet_22x4"),
    ("Gyroid skeleton", "final_analysis_gyroid_skeleton_smooth_displacement"),
    ("Gyroid sheet", "final_analysis_gyroid_sheet_23x4"),
    ("Schwarz-P", "final_analysis_schwarzp_22x4"),
    ("Diamond skeleton", "final_analysis_diamond_skeleton_17x4"),
)

CT_COLOR = "#00A8C6"
TARGET_COLOR = "#D946C5"
CONTEXT_COLOR = "#333333"
CONTEXT_OPACITY = 0.50
# Near-side orthographic view used in the user's Schwarz-P comparison: mostly
# along negative thickness rho, with small transverse and longitudinal offsets
# so the two surfaces remain visually separable.
EXPLORER_CAMERA_EYE = np.asarray((0.20, -2.00, 0.35), dtype=float)
CAMERA_EYE_BY_GEOMETRY = {
    # The manually inspected Schwarz-P view looks through the opposite rho
    # face. Diamond is rendered separately with its original A4 camera.
    "Schwarz-P": np.asarray((0.20, 2.00, 0.35), dtype=float),
}
RENDER_SIZE = (660, 460)
# User-selected manual orientation from the side-by-side point-cloud explorer.
# Angles are extrinsic rotations about physical (l, rho, z), applied in that
# order. In the viewer coordinates these are display axes (Z, Y, X).
MANUAL_TARGET_ROTATIONS_DEG = {"Schwarz-P": (-3.0, 0.0, 0.0)}


def _low_sd_selection(geometry_folder: Path) -> dict[str, str]:
    visual_folder = geometry_folder / "representative_cell_alignment_visuals"
    manifest = visual_folder / "representative_cell_selection.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    selected = next((row for row in rows if row["role"].startswith("low_sd")), None)
    if selected is None:
        raise RuntimeError(f"No low-SD representative is listed in {manifest}")

    # Prefer the folder beside the current manifest.  This remains valid if the
    # consolidated analysis tree is moved to another machine or directory.
    local_folder = visual_folder / Path(selected["folder"]).name
    source_folder = local_folder if local_folder.is_dir() else Path(selected["folder"])
    selected["source_folder"] = str(source_folder)
    return selected


def _viewer_payload(viewer: Path) -> dict:
    text = viewer.read_text(encoding="utf-8")
    marker = "const d="
    start = text.find(marker)
    end = text.find(";function trace", start)
    if start < 0 or end < 0:
        raise RuntimeError(f"Could not locate embedded point data in {viewer}")
    return json.loads(text[start + len(marker) : end])


def _sample(points: np.ndarray, maximum: int) -> np.ndarray:
    """Deterministically thin display points without changing their envelope."""
    if len(points) <= maximum:
        return points
    indices = np.linspace(0, len(points) - 1, maximum, dtype=int)
    return points[indices]


def _rotate_target_l_rho_z(
    points: np.ndarray, angles_deg: tuple[float, float, float]
) -> np.ndarray:
    """Apply the explorer's l, rho, z rotation convention about the centroid."""

    l_angle, rho_angle, z_angle = np.deg2rad(angles_deg)
    # Viewer/display coordinates are x=transverse z, y=thickness rho,
    # z=longitudinal l. Therefore physical l/rho/z rotations correspond to
    # conventional rotations about display Z/Y/X, respectively.
    cl, sl = np.cos(l_angle), np.sin(l_angle)
    cr, sr = np.cos(rho_angle), np.sin(rho_angle)
    cz, sz = np.cos(z_angle), np.sin(z_angle)
    rotate_l = np.asarray(((cl, -sl, 0.0), (sl, cl, 0.0), (0.0, 0.0, 1.0)))
    rotate_rho = np.asarray(((cr, 0.0, sr), (0.0, 1.0, 0.0), (-sr, 0.0, cr)))
    rotate_z = np.asarray(((1.0, 0.0, 0.0), (0.0, cz, -sz), (0.0, sz, cz)))
    center = np.mean(points, axis=0)
    return (points - center) @ (rotate_z @ rotate_rho @ rotate_l).T + center


def _set_equal_limits(ax, reference: np.ndarray) -> None:
    lower = np.nanmin(reference, axis=0)
    upper = np.nanmax(reference, axis=0)
    center = 0.5 * (lower + upper)
    half_width = 0.54 * float(np.max(upper - lower))
    if not np.isfinite(half_width) or half_width <= 0:
        half_width = 1.0
    ax.set_xlim(center[0] - half_width, center[0] + half_width)
    ax.set_ylim(center[1] - half_width, center[1] + half_width)
    ax.set_zlim(center[2] - half_width, center[2] + half_width)
    ax.set_box_aspect((1, 1, 1))


def _render_with_explorer_camera(
    ct: np.ndarray,
    target: np.ndarray,
    context: np.ndarray | None,
    mode: str,
    camera_eye: np.ndarray = EXPLORER_CAMERA_EYE,
) -> np.ndarray:
    """Render point clouds with the exact camera convention used by the explorer."""

    reference = np.vstack((ct, target))
    lower, upper = np.min(reference, axis=0), np.max(reference, axis=0)
    center = 0.5 * (lower + upper)
    half_width = 0.54 * float(np.max(upper - lower))
    bounds = tuple(
        value
        for axis_center in center
        for value in (axis_center - half_width, axis_center + half_width)
    )
    corners = np.asarray(
        [
            [bounds[i], bounds[j], bounds[k]]
            for i in (0, 1)
            for j in (2, 3)
            for k in (4, 5)
        ]
    )
    plotter = pv.Plotter(off_screen=True, window_size=RENDER_SIZE)
    plotter.set_background("white")
    if mode == "overlay" and context is not None and len(context):
        plotter.add_points(
            context,
            color=CONTEXT_COLOR,
            opacity=CONTEXT_OPACITY,
            point_size=2.2,
            render_points_as_spheres=False,
        )
    if mode in ("ct", "overlay"):
        plotter.add_points(
            ct,
            color=CT_COLOR,
            opacity=0.96 if mode == "ct" else 0.74,
            point_size=3.2 if mode == "ct" else 2.8,
            render_points_as_spheres=False,
        )
    if mode in ("target", "overlay"):
        plotter.add_points(
            target,
            color=TARGET_COLOR,
            opacity=0.94 if mode == "target" else 0.68,
            point_size=3.2 if mode == "target" else 2.8,
            render_points_as_spheres=False,
        )
    plotter.add_points(corners, opacity=0.0, point_size=1)
    direction = camera_eye / np.linalg.norm(camera_eye)
    plotter.camera.position = center + direction * half_width * 4.0
    plotter.camera.focal_point = center
    plotter.camera.up = (0.0, 0.0, 1.0)
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = half_width * 1.06
    image = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    return image


def _render_with_original_a4_camera(
    ct: np.ndarray,
    target: np.ndarray,
    context: np.ndarray | None,
    mode: str,
) -> np.ndarray:
    """Reproduce the original Diamond A4 view (elev=24, azim=-56)."""

    panel_figure = plt.figure(figsize=(6.6, 4.6), dpi=100, facecolor="white")
    axis = panel_figure.add_axes((0.0, 0.0, 1.0, 1.0), projection="3d")
    if mode == "overlay" and context is not None and len(context):
        axis.scatter(
            *context.T,
            s=1.6,
            c=CONTEXT_COLOR,
            alpha=CONTEXT_OPACITY,
            edgecolors="none",
            depthshade=False,
        )
    if mode in ("ct", "overlay"):
        axis.scatter(
            *ct.T,
            s=2.0,
            c=CT_COLOR,
            alpha=0.96 if mode == "ct" else 0.74,
            edgecolors="none",
            depthshade=False,
        )
    if mode in ("target", "overlay"):
        axis.scatter(
            *target.T,
            s=2.0,
            c=TARGET_COLOR,
            alpha=0.94 if mode == "target" else 0.68,
            edgecolors="none",
            depthshade=False,
        )
    _set_equal_limits(axis, np.vstack((ct, target)))
    axis.view_init(elev=24, azim=-56)
    axis.set_axis_off()
    panel_figure.canvas.draw()
    image = np.asarray(panel_figure.canvas.buffer_rgba())[..., :3].copy()
    plt.close(panel_figure)
    return image


def create_figure() -> tuple[Path, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Exact ISO A4 portrait dimensions.  Every text element created below is
    # 8 pt or larger; the point clouds are rasterized in the PDF for portability.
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
    figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    grid = figure.add_gridspec(
        5,
        3,
        left=0.025,
        right=0.975,
        bottom=0.065,
        top=0.905,
        wspace=0.005,
        hspace=0.035,
    )

    loaded: list[tuple[str, dict[str, str], dict]] = []
    for geometry_name, folder_name in GEOMETRIES:
        selection = _low_sd_selection(GEOMETRY_DIR / folder_name)
        viewer = (
            Path(selection["source_folder"])
            / "05_representative_cell_alignment_interactive_3d.html"
        )
        loaded.append((geometry_name, selection, _viewer_payload(viewer)))

    for row, (geometry_name, selection, payload) in enumerate(loaded):
        ct = np.asarray(payload["ct"], dtype=float)
        target = np.asarray(payload["target"], dtype=float)
        if geometry_name in MANUAL_TARGET_ROTATIONS_DEG:
            target = _rotate_target_l_rho_z(
                target, MANUAL_TARGET_ROTATIONS_DEG[geometry_name]
            )
        context = np.asarray(payload.get("context", []), dtype=float)
        reference = np.vstack((ct, target))
        shown_ct = _sample(ct, 4200)
        shown_target = _sample(target, 4200)
        shown_context = (
            _sample(context, 1800)
            if context.ndim == 2 and context.shape[1] == 3 and len(context)
            else None
        )

        camera_eye = CAMERA_EYE_BY_GEOMETRY.get(
            geometry_name, EXPLORER_CAMERA_EYE
        )
        if geometry_name == "Diamond skeleton":
            panels = [
                _render_with_original_a4_camera(
                    shown_ct, shown_target, shown_context, mode
                )
                for mode in ("ct", "target", "overlay")
            ]
        else:
            panels = [
                _render_with_explorer_camera(
                    shown_ct, shown_target, shown_context, mode, camera_eye
                )
                for mode in ("ct", "target", "overlay")
            ]
        axes = [figure.add_subplot(grid[row, column]) for column in range(3)]
        for axis, panel in zip(axes, panels):
            axis.imshow(panel)
            axis.set_axis_off()

        letter = chr(ord("a") + row)
        cell_label = selection["cell_id"].replace("cell_", "cell ")
        axes[0].set_title(
            f"({letter}) {geometry_name} — {cell_label}",
            fontsize=8,
            fontweight="semibold",
            loc="left",
            pad=-5,
        )

    column_centers = (1 / 6, 1 / 2, 5 / 6)
    for center, heading, color in zip(
        column_centers,
        ("Segmented CT", "Fitted ideal target", "CT/target overlay"),
        (CT_COLOR, TARGET_COLOR, "#222222"),
    ):
        figure.text(
            center,
            0.922,
            heading,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="semibold",
            color=color,
        )

    figure.suptitle(
        "Low-SD representative unit-cell alignment across five geometries",
        fontsize=12,
        fontweight="semibold",
        y=0.972,
    )
    figure.text(
        0.5,
        0.032,
        "Cyan: segmented CT   |   Magenta: fitted ideal target   |   Gray: neighboring CT context\n"
        "Schwarz-P: opposite-rho view and -3 deg target rotation.   Diamond: original 24 deg elevation / -56 deg azimuth.",
        ha="center",
        va="center",
        fontsize=8,
        linespacing=1.25,
    )

    stem = FIGURE_DIR / "five_geometry_low_sd_ct_target_and_overlay_A4"
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, dpi=300, facecolor="white")
    plt.close(figure)
    return png_path, pdf_path


if __name__ == "__main__":
    png, pdf = create_figure()
    print(f"Saved {png}")
    print(f"Saved {pdf}")
