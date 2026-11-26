"""Create a static isometric audit montage from the final gyroid-sheet maps."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_sheet_23x4"
MAPS = ROOT / "final_gyroid_sheet_pointmaps_and_field.npz"
RESULTS = ROOT / "final_gyroid_sheet_cell_surface_deviation.csv"
OUTPUT = ROOT / "final_gyroid_sheet_flagged_fit_validation_montage.png"
VOXEL_UM = 46.0


def sample(points: np.ndarray, maximum: int = 1500) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def equal_axes(axis, points: np.ndarray) -> None:
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    center = 0.5 * (low + high)
    radius = 0.53 * float(np.max(high - low))
    axis.set_xlim(center[2] - radius, center[2] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[0] - radius, center[0] + radius)


def main() -> None:
    data = np.load(MAPS)
    with RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["cell_id"]: row for row in rows}
    flagged = [row for row in rows if row["diagnostic_status"] != "typical"]
    typical = min(
        (row for row in rows if row["diagnostic_status"] == "typical"),
        key=lambda row: abs(float(row["bidirectional_mean_um"]) - 121.0),
    )
    selected = flagged + [typical]
    actual_points, actual_labels = data["actual_points"], data["actual_labels"]
    target_points, target_labels = data["target_overlap_points"], data["target_overlap_labels"]

    panel_rows = int(np.ceil(len(selected) / 3))
    fig = plt.figure(figsize=(16, 4.8 * panel_rows), constrained_layout=True)
    for index, record in enumerate(selected):
        key = record["cell_id"]
        axis = fig.add_subplot(panel_rows, 3, index + 1, projection="3d")
        actual = sample(actual_points[actual_labels == key])
        target = sample(target_points[target_labels == key])
        combined = np.vstack((actual, target))
        axis.scatter(actual[:, 2], actual[:, 1], actual[:, 0], s=1.1, c="#00cbe6", alpha=0.42, depthshade=False, label="CT")
        axis.scatter(target[:, 2], target[:, 1], target[:, 0], s=1.1, c="#ed42e6", alpha=0.42, depthshade=False, label="target")
        equal_axes(axis, combined)
        axis.view_init(elev=24, azim=-52)
        axis.set_title(
            f"{key} | {record['diagnostic_status']}\n"
            f"CT-T {float(record['ct_to_target_mean_um']):.0f}, "
            f"T-CT {float(record['target_to_ct_mean_um']):.0f}, "
            f"bi {float(record['bidirectional_mean_um']):.0f} um; "
            f"R2={float(record['symmetric_geometric_r2']):.3f}",
            fontsize=9,
        )
        axis.set(xlabel="z", ylabel="rho", zlabel="l")
        axis.tick_params(labelsize=6)
        if index == 0:
            axis.legend(loc="upper left", fontsize=7)
    fig.suptitle(
        "Gyroid-sheet isometric fit audit: all diagnostic flags plus one representative typical cell\n"
        "Cyan=CT surface, magenta=overlap-region target; SD magnitude is not an exclusion gate",
        fontsize=15,
    )
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    summary_path = ROOT / "final_gyroid_sheet_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("outputs", {})["validation_montage"] = str(OUTPUT)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
