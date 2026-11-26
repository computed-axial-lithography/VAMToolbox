"""Audit the lower-longitudinal hollow of Schwarz-P cell r11/c02.

The figure distinguishes a real segmented-volume feature from a marching-cubes
or cell-ownership artefact.  It uses the exact threshold and lattice ownership
stored by the standardized Schwarz-P analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402
import xs_ct_schwarzp_final_analysis as schwarz  # noqa: E402


ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = (
    ROOT
    / "representative_cell_alignment_visuals"
    / "low_sd_typical_cell_r11_c02"
)
CELL = "cell_r11_c02"
ROWS = (10, 11, 12)
COLUMN = 2
Y_STOP = 59
VOXEL_UM = 46.0


def sample(points: np.ndarray, maximum: int = 20000) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def ownership_raster(
    grid: np.ndarray, l_values: np.ndarray, z_values: np.ndarray
) -> np.ndarray:
    zz, ll = np.meshgrid(z_values, l_values)
    query = np.column_stack(
        (ll.ravel(), np.full(ll.size, 0.5 * (Y_STOP - 1)), zz.ravel())
    )
    inside, labels = core.label_actual(query, grid)
    row_map = np.full(ll.size, -1, dtype=int)
    for row in ROWS:
        row_map[inside & (labels == f"cell_r{row:02d}_c{COLUMN:02d}")] = row
    return row_map.reshape(ll.shape)


def main() -> None:
    core.VISIBLE_ROWS = 21
    core.REPORT_ROWS = 21
    core.COLUMNS = 4
    core.Y_STOP = Y_STOP
    core.OWNERSHIP_PHASE_L_VOX = schwarz.OWNERSHIP_PHASE_L_VOX

    summary = json.loads((ROOT / "final_schwarzp_summary.json").read_text())
    arrays = np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz")
    grid = np.asarray(arrays["lattice_grid_zx"], dtype=float)
    actual = np.asarray(arrays["actual_points"], dtype=float)
    actual_labels = arrays["actual_labels"].astype(str)
    target = np.asarray(arrays["target_overlap_points"], dtype=float)
    target_labels = arrays["target_overlap_labels"].astype(str)

    # Recreate the exact standardized segmentation before surface extraction.
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))

    centers = grid[list(ROWS), COLUMN]
    l_min = int(np.floor(np.min(centers[:, 0]) - 0.58 * np.median(np.diff(centers[:, 0]))))
    l_max = int(np.ceil(np.max(centers[:, 0]) + 0.58 * np.median(np.diff(centers[:, 0]))))
    z_pitch = float(np.median(np.diff(np.median(grid[:, :, 1], axis=0))))
    z_min = int(np.floor(np.min(centers[:, 1]) - 0.58 * abs(z_pitch)))
    z_max = int(np.ceil(np.max(centers[:, 1]) + 0.58 * abs(z_pitch)))
    l_min, l_max = max(0, l_min), min(segmented.shape[0] - 1, l_max)
    z_min, z_max = max(0, z_min), min(segmented.shape[2] - 1, z_max)

    # A through-thickness maximum projection contains a pixel only when the
    # segmented print exists at any retained rho slice.  Thus a hollow here is
    # present in the thresholded CT itself, not introduced by meshing.
    mip = np.any(segmented[l_min : l_max + 1, :, z_min : z_max + 1], axis=1)
    l_values = np.arange(l_min, l_max + 1, dtype=float)
    z_values = np.arange(z_min, z_max + 1, dtype=float)
    owner = ownership_raster(grid, l_values, z_values)

    colors = {10: "#ef8a17", 11: "#00a8c6", 12: "#39a844"}
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.1), constrained_layout=True)

    extent_um = (
        (z_min - grid[11, COLUMN, 1]) * VOXEL_UM,
        (z_max - grid[11, COLUMN, 1]) * VOXEL_UM,
        (l_min - grid[11, COLUMN, 0]) * VOXEL_UM,
        (l_max - grid[11, COLUMN, 0]) * VOXEL_UM,
    )
    ax = axes[0, 0]
    ax.imshow(mip, origin="lower", cmap="gray_r", interpolation="nearest", extent=extent_um, aspect="equal")
    # Exact transitions of the label_actual ownership raster.
    owner_edges = np.ma.masked_where(owner < 0, owner)
    ax.contour(
        (z_values - grid[11, COLUMN, 1]) * VOXEL_UM,
        (l_values - grid[11, COLUMN, 0]) * VOXEL_UM,
        owner_edges,
        levels=(10.5, 11.5),
        colors=("#ef8a17", "#39a844"),
        linewidths=2.4,
    )
    for row in ROWS:
        ax.plot(
            (grid[row, COLUMN, 1] - grid[11, COLUMN, 1]) * VOXEL_UM,
            (grid[row, COLUMN, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
            marker="x", ms=8, mew=2, color=colors[row],
        )
        ax.text(
            (grid[row, COLUMN, 1] - grid[11, COLUMN, 1]) * VOXEL_UM + 45,
            (grid[row, COLUMN, 0] - grid[11, COLUMN, 0]) * VOXEL_UM + 45,
            f"r{row:02d}c02", color=colors[row], weight="bold", fontsize=9,
        )
    ax.set_title("A. Raw thresholded CT projection + exact ownership boundaries")

    ax = axes[0, 1]
    for row in ROWS:
        points = sample(actual[actual_labels == f"cell_r{row:02d}_c{COLUMN:02d}"])
        ax.scatter(
            (points[:, 2] - grid[11, COLUMN, 1]) * VOXEL_UM,
            (points[:, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
            s=2.0, alpha=0.58, color=colors[row], edgecolors="none", label=f"CT r{row:02d}c02",
        )
    ax.set_title("B. The same CT surface points colored by owning row")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    ax = axes[1, 0]
    ct_cell = sample(actual[actual_labels == CELL])
    target_cell = sample(target[target_labels == CELL])
    ax.scatter(
        (target_cell[:, 2] - grid[11, COLUMN, 1]) * VOXEL_UM,
        (target_cell[:, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
        s=2.4, alpha=0.42, color="#d946c5", edgecolors="none", label="fitted target r11c02",
    )
    ax.scatter(
        (ct_cell[:, 2] - grid[11, COLUMN, 1]) * VOXEL_UM,
        (ct_cell[:, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
        s=2.1, alpha=0.62, color=colors[11], edgecolors="none", label="CT r11c02",
    )
    ax.contour(
        (z_values - grid[11, COLUMN, 1]) * VOXEL_UM,
        (l_values - grid[11, COLUMN, 0]) * VOXEL_UM,
        owner_edges,
        levels=(10.5, 11.5),
        colors=("#ef8a17", "#39a844"),
        linewidths=2.0,
    )
    ax.set_title("C. Cell r11c02 CT/target overlay at both longitudinal boundaries")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    ax = axes[1, 1]
    # Zoom the questioned negative-longitudinal (bottom) boundary while also
    # showing the adjacent row's CT and target ownership.
    for row, marker in ((10, "o"), (11, ".")):
        ct_row = sample(actual[actual_labels == f"cell_r{row:02d}_c{COLUMN:02d}"])
        tg_row = sample(target[target_labels == f"cell_r{row:02d}_c{COLUMN:02d}"])
        ax.scatter(
            (tg_row[:, 2] - grid[11, COLUMN, 1]) * VOXEL_UM,
            (tg_row[:, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
            s=2.1, alpha=0.25, color="#d946c5", edgecolors="none",
        )
        ax.scatter(
            (ct_row[:, 2] - grid[11, COLUMN, 1]) * VOXEL_UM,
            (ct_row[:, 0] - grid[11, COLUMN, 0]) * VOXEL_UM,
            s=2.2, alpha=0.56, color=colors[row], edgecolors="none",
            label=f"CT r{row:02d}c02",
        )
    lower_boundary_um = (
        0.5 * (grid[10, COLUMN, 0] + grid[11, COLUMN, 0])
        + schwarz.OWNERSHIP_PHASE_L_VOX
        - grid[11, COLUMN, 0]
    ) * VOXEL_UM
    ax.axhline(lower_boundary_um, color="#222222", lw=1.5, ls="--", label="phase-corrected r10/r11 face")
    ax.set_ylim(lower_boundary_um - 950, lower_boundary_um + 950)
    ax.set_title("D. Questioned bottom feature, including adjacent row r10")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    for ax in axes.ravel():
        ax.set_xlabel("Transverse z relative to r11c02 center (um)")
        ax.set_ylabel("Longitudinal l relative to r11c02 center (um)")
        ax.grid(alpha=0.18)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "Schwarz-P r11c02 bottom-hollow ownership audit\n"
        f"fixed threshold {float(summary['fixed_raw_threshold']):.3f}; retained rho slices 0-{Y_STOP - 1}",
        fontsize=13,
    )
    destination = OUT / "07_bottom_hollow_ownership_audit.png"
    fig.savefig(destination, dpi=260, facecolor="white")
    plt.close(fig)

    # Quantify the void seen near the negative-l face.  The seed is expressed
    # relative to the manually picked r11/c02 landmark so it remains tied to
    # this specific physical feature if absolute crop coordinates move.
    seed_l = int(round(grid[11, COLUMN, 0] - 14.0))
    seed_z = int(round(grid[11, COLUMN, 1]))
    void_labels, _ = ndimage.label(~np.any(segmented, axis=1))
    void_id = int(void_labels[seed_l, seed_z])
    void_coordinates = np.argwhere(void_labels == void_id)
    lower_boundary_l = 0.5 * (
        grid[10, COLUMN, 0] + grid[11, COLUMN, 0]
    ) + schwarz.OWNERSHIP_PHASE_L_VOX
    persistence = []
    for candidate_threshold in (
        30000.0,
        float(summary["fixed_raw_threshold"]) - 2500.0,
        float(summary["fixed_raw_threshold"]),
    ):
        candidate = core.segment(raw[:, :Y_STOP, :], candidate_threshold)
        labels_candidate, _ = ndimage.label(~np.any(candidate, axis=1))
        candidate_id = int(labels_candidate[seed_l, seed_z])
        persistence.append(
            {
                "threshold": candidate_threshold,
                "seed_remains_void": candidate_id > 0,
                "connected_void_projection_pixels": (
                    int(np.count_nonzero(labels_candidate == candidate_id))
                    if candidate_id > 0
                    else 0
                ),
            }
        )

    report = {
        "cell": CELL,
        "threshold": float(summary["fixed_raw_threshold"]),
        "retained_rho_slices": [0, Y_STOP - 1],
        "neighbor_rows_shown": list(ROWS),
        "questioned_void_seed_l_z_voxel": [seed_l, seed_z],
        "questioned_void_l_z_bounds_voxel": [
            void_coordinates.min(axis=0).tolist(),
            void_coordinates.max(axis=0).tolist(),
        ],
        "r10_r11_boundary_l_voxel": float(lower_boundary_l),
        "global_ownership_phase_l_voxel": schwarz.OWNERSHIP_PHASE_L_VOX,
        "minimum_void_distance_inside_r11_from_boundary_voxel": float(
            np.min(void_coordinates[:, 0]) - lower_boundary_l
        ),
        "threshold_persistence": persistence,
        "interpretation": (
            "The maximum projection is computed directly from the thresholded CT voxel mask. "
            "Any hollow visible in panel A therefore predates marching cubes. Panels B-D reveal "
            "whether the apparent feature is split across the r10/r11 ownership boundary."
        ),
        "figure": str(destination),
    }
    (OUT / "07_bottom_hollow_ownership_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    readme_path = OUT / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    entry = "- 07_bottom_hollow_ownership_audit.png and .json: raw-voxel and neighbor-ownership verification\n"
    if entry not in readme:
        readme_path.write_text(readme.rstrip() + "\n" + entry, encoding="utf-8")
    summary.setdefault("outputs", {})[
        "schwarzp_low_sd_bottom_hollow_ownership_audit"
    ] = str(destination)
    (ROOT / "final_schwarzp_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
