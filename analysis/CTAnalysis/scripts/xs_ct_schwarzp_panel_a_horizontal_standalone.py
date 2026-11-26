"""Create a clean horizontal A4 version of the Schwarz-P lattice panel.

The output intentionally contains no title, axes, legend, labels, or point
markers.  It retains only the full CT projection and the manual unit-cell
ownership boxes, including the partial and unobserved edge-cell encoding.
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
from matplotlib.patches import Rectangle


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
    HERE
    / "standardized_ct_analysis"
    / "Figures"
    / "registration_confidence_proposals_schwarzp"
)
VOXEL_MM = 0.046
Y_STOP = 59


def main(*, si_panel: Path | None = None, selected_cell: tuple[int, int] = (11, 2)) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "final_schwarzp_summary.json").read_text(encoding="utf-8"))
    raw = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    segmented = core.segment(raw[:, :Y_STOP, :], float(summary["fixed_raw_threshold"]))
    occupancy = np.mean(segmented, axis=1)

    with (ROOT / "manual_visible_lattice.csv").open(newline="", encoding="utf-8") as stream:
        lattice_records = list(csv.DictReader(stream))

    # Match the source proposal's A4 landscape page exactly.  Transposing the
    # l-z projection makes longitudinal l horizontal and transverse z vertical.
    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    axis = fig.add_axes((0.018, 0.025, 0.964, 0.950))
    upper = max(0.02, float(np.percentile(occupancy, 99.7)))
    axis.imshow(
        occupancy.T,
        origin="lower",
        aspect="equal",
        cmap="gray_r",
        vmin=0,
        vmax=upper,
        interpolation="nearest",
        extent=(
            -0.5 * VOXEL_MM,
            (occupancy.shape[0] - 0.5) * VOXEL_MM,
            -0.5 * VOXEL_MM,
            (occupancy.shape[1] - 0.5) * VOXEL_MM,
        ),
    )

    analyzed_edge = "#062536"
    excluded_edge = "#68121F"
    unobserved_edge = "#16181C"

    for item in lattice_records:
        row = int(item["row"])
        l0 = float(item["z_start_initial"]) * VOXEL_MM
        l1 = float(item["z_stop_initial"]) * VOXEL_MM
        z0 = float(item["x_start_initial"]) * VOXEL_MM
        z1 = float(item["x_stop_initial"]) * VOXEL_MM
        if row == 0:
            patch = Rectangle(
                (l0, z0),
                l1 - l0,
                z1 - z0,
                facecolor="#D1495B",
                edgecolor=excluded_edge,
                alpha=0.32,
                hatch="////",
                linewidth=2.15,
            )
        else:
            patch = Rectangle(
                (l0, z0),
                l1 - l0,
                z1 - z0,
                fill=False,
                edgecolor=analyzed_edge,
                linewidth=2.05,
                alpha=1.0,
            )
        axis.add_patch(patch)
        column = int(item["column"])
        row_offset = row - selected_cell[0]
        if si_panel is not None and column == selected_cell[1] and abs(row_offset) <= 1:
            color = {-1: "#ef8a17", 0: "#009db5", 1: "#39a844"}[row_offset]
            axis.add_patch(
                Rectangle((l0, z0), l1-l0, z1-z0, fill=False,
                          edgecolor=color, linewidth=1.55,
                          linestyle="-" if row_offset == 0 else "--", zorder=4)
            )
            if row_offset == 0:
                axis.plot(0.5*(l0+l1), 0.5*(z0+z1), marker="x",
                          color="#a53915", markersize=6, zorder=5)

    # Preserve the source panel's four schematic, intended-but-unobserved
    # high-l cells.  They remain visually distinct from CT-derived boxes.
    last_row = sorted(
        (item for item in lattice_records if int(item["row"]) == 20),
        key=lambda item: int(item["column"]),
    )
    unobserved_start = max(float(item["z_stop_initial"]) for item in last_row) * VOXEL_MM
    unobserved_stop = (float(occupancy.shape[0]) - 0.5) * VOXEL_MM
    if unobserved_stop > unobserved_start:
        for item in last_row:
            z0 = float(item["x_start_initial"]) * VOXEL_MM
            z1 = float(item["x_stop_initial"]) * VOXEL_MM
            axis.add_patch(
                Rectangle(
                    (unobserved_start, z0),
                    unobserved_stop - unobserved_start,
                    z1 - z0,
                    facecolor="#6B7280",
                    edgecolor=unobserved_edge,
                    alpha=0.25,
                    hatch="xx",
                    linestyle="--",
                    linewidth=2.15,
                )
            )

    axis.set_xlim(-0.5 * VOXEL_MM, (occupancy.shape[0] - 0.5) * VOXEL_MM)
    axis.set_ylim(-0.5 * VOXEL_MM, (occupancy.shape[1] - 0.5) * VOXEL_MM)
    axis.set_aspect("equal", adjustable="box")
    if si_panel is not None:
        fig.set_size_inches(8.0, 3.0, forward=True)
        axis.set_position((0.075, 0.205, 0.91, 0.76))
        axis.set_xlabel("Longitudinal l (mm)", fontsize=8)
        axis.set_ylabel("Transverse z (mm)", fontsize=8)
        axis.tick_params(labelsize=8)
        fig.savefig(si_panel, dpi=300, bbox_inches="tight", pad_inches=0.04,
                    facecolor="white")
        plt.close(fig)
        return
    axis.set_axis_off()

    stem = OUT / "proposal_A_panel_a_horizontal_no_text_A4"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")

    # A compact, publication-ready variant spanning exactly the 8.27-inch
    # width of portrait A4.  Coordinate text is the only text retained.
    fig.set_size_inches(8.27, 3.00, forward=True)
    axis.set_position((0.080, 0.225, 0.905, 0.730))
    axis.set_axis_on()
    axis.set_xlabel("Longitudinal l (mm)", fontsize=8, labelpad=3)
    axis.set_ylabel("Transverse z (mm)", fontsize=8, labelpad=3)
    axis.tick_params(axis="both", which="major", labelsize=8, width=0.8, length=3)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    coordinate_stem = OUT / "proposal_A_panel_a_horizontal_coordinates_A4_width"
    fig.savefig(coordinate_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(coordinate_stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {coordinate_stem.with_suffix('.png')}")
    print(f"Saved {coordinate_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
