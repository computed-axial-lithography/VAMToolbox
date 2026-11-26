"""Create a compact half-A4 landscape version of the five-geometry CT figure.

The page is arranged as five geometry columns by three data rows so all 15
panels remain legible at a minimum text size of 8 pt.  It reuses the exact
point selections, target rotation, colors, and per-geometry camera conventions
from ``xs_ct_low_sd_a4_figure.py``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from xs_ct_low_sd_a4_figure import (
    CAMERA_EYE_BY_GEOMETRY,
    CT_COLOR,
    EXPLORER_CAMERA_EYE,
    FIGURE_DIR,
    GEOMETRIES,
    MANUAL_TARGET_ROTATIONS_DEG,
    TARGET_COLOR,
    _low_sd_selection,
    _render_with_explorer_camera,
    _render_with_original_a4_camera,
    _rotate_target_l_rho_z,
    _sample,
    _viewer_payload,
)


def create_half_a4_figure(stem: Path | None = None) -> tuple[Path, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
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

    # Full A4 width and half its height: 210 x 148.5 mm (A5 landscape).
    figure = plt.figure(figsize=(8.27, 5.845), facecolor="white")
    grid = figure.add_gridspec(
        3,
        5,
        left=0.075,
        right=0.988,
        bottom=0.105,
        top=0.865,
        wspace=0.015,
        hspace=0.015,
    )

    for column, (geometry_name, folder_name) in enumerate(GEOMETRIES):
        selection = _low_sd_selection(
            FIGURE_DIR.parent / "geometries" / folder_name
        )
        viewer = (
            Path(selection["source_folder"])
            / "05_representative_cell_alignment_interactive_3d.html"
        )
        payload = _viewer_payload(viewer)
        ct = np.asarray(payload["ct"], dtype=float)
        target = np.asarray(payload["target"], dtype=float)
        if geometry_name in MANUAL_TARGET_ROTATIONS_DEG:
            target = _rotate_target_l_rho_z(
                target, MANUAL_TARGET_ROTATIONS_DEG[geometry_name]
            )
        context = np.asarray(payload.get("context", []), dtype=float)
        shown_ct = _sample(ct, 4200)
        shown_target = _sample(target, 4200)
        shown_context = (
            _sample(context, 1800)
            if context.ndim == 2 and context.shape[1] == 3 and len(context)
            else None
        )

        if geometry_name == "Diamond skeleton":
            panels = [
                _render_with_original_a4_camera(
                    shown_ct, shown_target, shown_context, mode
                )
                for mode in ("ct", "target", "overlay")
            ]
        else:
            camera_eye = CAMERA_EYE_BY_GEOMETRY.get(
                geometry_name, EXPLORER_CAMERA_EYE
            )
            panels = [
                _render_with_explorer_camera(
                    shown_ct, shown_target, shown_context, mode, camera_eye
                )
                for mode in ("ct", "target", "overlay")
            ]

        for row, panel in enumerate(panels):
            axis = figure.add_subplot(grid[row, column])
            axis.imshow(panel)
            axis.set_axis_off()
            if row == 0:
                axis.set_title(
                    geometry_name,
                    fontsize=8,
                    fontweight="semibold",
                    pad=1,
                )

    row_centers = (0.737, 0.491, 0.245)
    for center, label, color in zip(
        row_centers,
        ("Segmented CT", "Ideal target", "CT/target overlay"),
        (CT_COLOR, TARGET_COLOR, "#222222"),
    ):
        figure.text(
            0.032,
            center,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="semibold",
            color=color,
        )

    figure.suptitle(
        "Representative CT-to-target unit-cell alignment",
        fontsize=10,
        fontweight="semibold",
        y=0.955,
    )
    figure.text(
        0.5,
        0.040,
        "Cyan: segmented CT   |   Magenta: fitted ideal target   |   Gray: neighboring CT context",
        ha="center",
        va="center",
        fontsize=8,
    )

    if stem is None:
        stem = FIGURE_DIR / "five_geometry_low_sd_ct_target_and_overlay_half_A4_landscape"
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, dpi=300, facecolor="white")
    plt.close(figure)
    return png_path, pdf_path


if __name__ == "__main__":
    png, pdf = create_half_a4_figure()
    print(f"Saved {png}")
    print(f"Saved {pdf}")
