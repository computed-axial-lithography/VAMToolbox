"""Create the final hybrid five-geometry low-SD A4 alignment figure.

Four geometries retain the clear finalized point-cloud rendering.  Schwarz-P
uses its native marching-cubes CT mesh and exact connected target mesh, because
that topology is easier to read as a surface.  No registration or SD values are
recomputed by this visualization script.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


HERE = Path(__file__).resolve().parent.parent
ANALYSIS = HERE / "standardized_ct_analysis"
GEOMETRY_ROOT = ANALYSIS / "geometries"
FIGURES = ANALYSIS / "Figures"

GEOMETRIES = (
    ("Octet truss", "final_analysis_octet_22x4"),
    ("Gyroid skeleton", "final_analysis_gyroid_skeleton_smooth_displacement"),
    ("Gyroid sheet", "final_analysis_gyroid_sheet_23x4"),
    ("Schwarz-P", "final_analysis_schwarzp_22x4"),
    ("Diamond skeleton", "final_analysis_diamond_skeleton_17x4"),
)

CT_COLOR = "#00A8C6"
TARGET_COLOR = "#D946C5"
CONTEXT_COLOR = "#777777"
RENDER_SIZE = (760, 500)


def low_sd_selection(folder: Path) -> tuple[dict[str, str], Path]:
    root = folder / "representative_cell_alignment_visuals"
    with (root / "representative_cell_selection.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        records = list(csv.DictReader(stream))
    selected = next(record for record in records if record["role"].startswith("low_sd"))
    local = root / Path(selected["folder"]).name
    return selected, local if local.is_dir() else Path(selected["folder"])


def point_payload(viewer: Path) -> dict:
    text = viewer.read_text(encoding="utf-8")
    start = text.find("const d=")
    end = text.find(";function trace", start)
    if start < 0 or end < 0:
        raise RuntimeError(f"Could not parse point viewer {viewer}")
    return json.loads(text[start + len("const d=") : end])


def mesh_payload(viewer: Path) -> dict:
    text = viewer.read_text(encoding="utf-8")
    start = text.find("const d=")
    end = text.find(",plot=document", start)
    if start < 0 or end < 0:
        raise RuntimeError(f"Could not parse native mesh viewer {viewer}")
    return json.loads(text[start + len("const d=") : end])


def sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def set_equal_limits(axis, reference: np.ndarray) -> None:
    lower, upper = np.nanmin(reference, axis=0), np.nanmax(reference, axis=0)
    center = 0.5 * (lower + upper)
    half = 0.54 * float(np.max(upper - lower))
    axis.set_xlim(center[0] - half, center[0] + half)
    axis.set_ylim(center[1] - half, center[1] + half)
    axis.set_zlim(center[2] - half, center[2] + half)
    axis.set_box_aspect((1, 1, 1))


def polydata(item: dict) -> pv.PolyData:
    vertices = np.asarray(item["v"], dtype=float)
    triangles = np.asarray(item["f"], dtype=np.int64)
    faces = np.column_stack(
        (np.full(len(triangles), 3, dtype=np.int64), triangles)
    ).ravel()
    return pv.PolyData(vertices, faces).clean(tolerance=0.0).triangulate()


def combined_bounds(first: pv.PolyData, second: pv.PolyData) -> tuple[float, ...]:
    a, b = first.bounds, second.bounds
    return (
        min(a[0], b[0]), max(a[1], b[1]),
        min(a[2], b[2]), max(a[3], b[3]),
        min(a[4], b[4]), max(a[5], b[5]),
    )


def render_native_mesh(
    ct: pv.PolyData,
    target: pv.PolyData,
    mode: str,
    bounds: tuple[float, ...],
) -> np.ndarray:
    plotter = pv.Plotter(off_screen=True, window_size=RENDER_SIZE)
    plotter.set_background("white")
    if mode in ("ct", "overlay"):
        plotter.add_mesh(
            ct,
            color=CT_COLOR,
            opacity=0.98 if mode == "ct" else 0.76,
            smooth_shading=True,
            ambient=0.31,
            diffuse=0.72,
            specular=0.11,
            specular_power=15,
        )
    if mode in ("target", "overlay"):
        plotter.add_mesh(
            target,
            color=TARGET_COLOR,
            opacity=0.94 if mode == "target" else 0.31,
            smooth_shading=True,
            ambient=0.33,
            diffuse=0.69,
            specular=0.10,
            specular_power=14,
        )
    corners = np.asarray(
        [[bounds[i], bounds[j], bounds[k]] for i in (0, 1) for j in (2, 3) for k in (4, 5)],
        dtype=float,
    )
    plotter.add_points(corners, opacity=0.0, point_size=1)
    plotter.view_isometric()
    plotter.camera.parallel_projection = True
    plotter.reset_camera(bounds=bounds)
    plotter.camera.zoom(1.15)
    image = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    return image


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    layout = figure.add_gridspec(
        5, 3, left=0.025, right=0.975, bottom=0.068, top=0.905,
        wspace=0.006, hspace=0.04,
    )
    manifest: list[dict[str, object]] = []

    for row, (geometry, folder_name) in enumerate(GEOMETRIES):
        selected, source = low_sd_selection(GEOMETRY_ROOT / folder_name)
        axes = []
        if geometry == "Schwarz-P":
            payload = mesh_payload(source / "06_low_sd_ct_target_mesh_interactive_3d.html")
            ct_mesh, target_mesh = polydata(payload["ct"]), polydata(payload["target"])
            bounds = combined_bounds(ct_mesh, target_mesh)
            images = [
                render_native_mesh(ct_mesh, target_mesh, mode, bounds)
                for mode in ("ct", "target", "overlay")
            ]
            for column, panel in enumerate(images):
                axis = figure.add_subplot(layout[row, column])
                axis.imshow(panel)
                axis.axis("off")
                axes.append(axis)
            rendering = "native triangle mesh"
        else:
            payload = point_payload(source / "05_representative_cell_alignment_interactive_3d.html")
            ct = np.asarray(payload["ct"], dtype=float)
            target = np.asarray(payload["target"], dtype=float)
            context = np.asarray(payload.get("context", []), dtype=float)
            reference = np.vstack((ct, target))
            ct_show, target_show = sample(ct, 4200), sample(target, 4200)
            context_show = (
                sample(context, 1800)
                if context.ndim == 2 and context.shape[1] == 3 and len(context)
                else None
            )
            axes = [figure.add_subplot(layout[row, column], projection="3d") for column in range(3)]
            axes[0].scatter(
                *ct_show.T, s=0.9, c=CT_COLOR, alpha=0.66,
                edgecolors="none", depthshade=False, rasterized=True,
            )
            axes[1].scatter(
                *target_show.T, s=0.9, c=TARGET_COLOR, alpha=0.58,
                edgecolors="none", depthshade=False, rasterized=True,
            )
            if context_show is not None:
                axes[2].scatter(
                    *context_show.T, s=0.6, c=CONTEXT_COLOR, alpha=0.11,
                    edgecolors="none", depthshade=False, rasterized=True,
                )
            axes[2].scatter(
                *target_show.T, s=0.8, c=TARGET_COLOR, alpha=0.36,
                edgecolors="none", depthshade=False, rasterized=True,
            )
            axes[2].scatter(
                *ct_show.T, s=0.8, c=CT_COLOR, alpha=0.54,
                edgecolors="none", depthshade=False, rasterized=True,
            )
            for axis in axes:
                set_equal_limits(axis, reference)
                axis.view_init(elev=24, azim=-56)
                axis.set_axis_off()
            rendering = "registered surface points"

        letter = chr(ord("a") + row)
        cell = selected["cell_id"].replace("cell_", "cell ")
        axes[0].set_title(
            f"({letter}) {geometry} — {cell}", loc="left", pad=0,
            fontsize=8, fontweight="semibold",
        )
        manifest.append(
            {
                "geometry": geometry,
                "cell_id": selected["cell_id"],
                "rendering": rendering,
                "source_folder": str(source),
                "registration_or_metrics_changed": False,
            }
        )

    for center, heading, color in zip(
        (1 / 6, 1 / 2, 5 / 6),
        ("Segmented CT", "Fitted ideal target", "CT/target overlay"),
        (CT_COLOR, TARGET_COLOR, "#222222"),
    ):
        figure.text(
            center, 0.922, heading, ha="center", va="center", fontsize=9,
            fontweight="semibold", color=color,
        )
    figure.suptitle(
        "Low-SD representative unit-cell alignment across five geometries",
        fontsize=12, fontweight="semibold", y=0.972,
    )
    figure.text(
        0.5, 0.033,
        "Cyan: segmented CT   |   Magenta: fitted ideal target   |   Gray: neighboring CT context\n"
        "Point surfaces are used except for Schwarz-P, shown as its native connected triangle mesh; quantitative SD is unchanged.",
        ha="center", va="center", fontsize=8, linespacing=1.25,
    )

    stem = FIGURES / "five_geometry_low_sd_hybrid_ct_target_and_overlay_A4"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    figure.savefig(png, dpi=300, facecolor="white")
    figure.savefig(pdf, dpi=300, facecolor="white")
    plt.close(figure)

    with stem.with_name(stem.name + "_manifest").with_suffix(".csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
