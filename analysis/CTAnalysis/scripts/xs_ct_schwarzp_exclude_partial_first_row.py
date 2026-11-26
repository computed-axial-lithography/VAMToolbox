"""Recalculate Schwarz-P reporting after excluding the half-cell first row.

Row 0 remains in the lattice, smooth-field fit, ownership map, and neighbor
halos.  Only final statistics, diagnostic labels, and distributions exclude it.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile

import xs_ct_gyroid_sheet_final_analysis as core
import xs_ct_schwarzp_final_analysis as analysis


OUT = analysis.OUT
FIRST_REPORTED_ROW = 1
LAST_REPORTED_ROW = 20


def read_csv(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def point_arrays() -> dict[str, dict[str, np.ndarray]]:
    source = np.load(OUT / "final_schwarzp_surface_deviation_distributions_um.npz")
    names = (
        "ct_to_target_um", "target_to_ct_um", "signed_ct_to_target_um",
        "signed_target_to_ct_um", "full_target_to_ct_um", "signed_full_target_to_ct_um",
    )
    result = {}
    for row in range(FIRST_REPORTED_ROW, LAST_REPORTED_ROW + 1):
        for column in range(4):
            key = core.cid(row, column)
            result[key] = {name: source[f"{key}_{name}"] for name in names}
    return result


def plot_point_distributions(arrays: dict[str, dict[str, np.ndarray]]) -> Path:
    datasets = (
        ("Unsigned CT to target", "ct_to_target_um", "#00a9c7", False),
        ("Unsigned target to CT", "target_to_ct_um", "#d94ea8", False),
        ("Signed CT to target", "signed_ct_to_target_um", "#2070d6", True),
        ("Signed target to CT", "signed_target_to_ct_um", "#a834ad", True),
        ("Full target to CT", "full_target_to_ct_um", "#e69f00", False),
    )
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    for axis, (title, name, color, signed) in zip(axes.ravel(), datasets):
        values = np.concatenate([item[name] for item in arrays.values()])
        if signed:
            bound = float(np.percentile(np.abs(values), 99.5)); bins = np.linspace(-bound, bound, 85)
            axis.axvline(0.0, color="black", lw=0.8)
        else:
            bound = float(np.percentile(values, 99.5)); bins = np.linspace(0.0, bound, 85)
        axis.hist(values, bins=bins, color=color, alpha=0.82)
        axis.axvline(np.mean(values), color="#202020", ls="--", label=f"mean {np.mean(values):.1f} um")
        axis.set(title=title, xlabel="Surface deviation (um)", ylabel="Raw surface-point count")
        axis.legend(frameon=False, fontsize=8)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Schwarz-P surface deviations: complete rows 1-20 (80 cells)", fontsize=15)
    path = OUT / "final_schwarzp_surface_deviation_distributions_rows01_20.png"
    fig.savefig(path, dpi=220); plt.close(fig)
    return path


def diagnostic_overview(rows: list[dict[str, object]]) -> Path:
    grid, _ = analysis.load_lattice()
    ct = tifffile.imread(analysis.CT_ROOT / "2-mini_vol_crop.tif")
    projection = np.percentile(ct[:, :61, :], 95, axis=1)
    low, high = np.percentile(projection, (1.0, 99.7))
    row_map = {str(item["cell_id"]): item for item in rows}
    colors = {"typical": "#37e36d", "review": "#ffd43b", "high-priority review": "#ff5b5b"}
    fig, axis = plt.subplots(figsize=(9, 15), constrained_layout=True)
    axis.imshow(projection, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
    for row in range(21):
        axis.plot(grid[row, :, 1], grid[row, :, 0], color="#e040fb", lw=0.8, alpha=0.8)
    for column in range(4):
        axis.plot(grid[:, column, 1], grid[:, column, 0], color="#e040fb", lw=0.8, alpha=0.8)
    for row in range(21):
        for column in range(4):
            key = core.cid(row, column)
            if row == 0:
                color, marker = "#ff9f1c", "x"
            else:
                color, marker = colors[str(row_map[key]["diagnostic_status"])], "o"
            axis.scatter(grid[row, column, 1], grid[row, column, 0], s=58, marker=marker, color=color,
                         edgecolors="black" if marker == "o" else None, linewidths=0.6)
            axis.text(grid[row, column, 1], grid[row, column, 0], f"{row:02d},{column}", fontsize=5.2,
                      ha="left", va="bottom", bbox={"facecolor":"white", "alpha":0.72, "pad":0.25, "edgecolor":"none"})
    axis.set(
        title="Final Schwarz-P diagnostic overview: complete rows 1-20\n"
              "Green=typical, yellow=review, red=high-priority review; orange x=partial context-only row",
        xlabel="scanner X voxel (transverse z)", ylabel="scanner Z voxel (longitudinal l)",
    )
    path = OUT / "final_schwarzp_cell_diagnostic_overview_rows01_20.png"
    fig.savefig(path, dpi=230, bbox_inches="tight"); plt.close(fig)
    return path


def mesh_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_um": float(np.mean(values)), "std_um": float(np.std(values, ddof=1)),
        "median_um": float(np.median(values)), "p95_um": float(np.percentile(values, 95)),
        "p99_um": float(np.percentile(values, 99)), "maximum_um": float(np.max(values)),
    }


def recalculate_mesh(summary: dict[str, object]) -> tuple[dict[str, object], Path, Path]:
    source_rows = read_csv(OUT / "final_schwarzp_triangle_mesh_surface_deviation_per_cell.csv")
    rows = [item for item in source_rows if int(item["row"]) >= FIRST_REPORTED_ROW]
    csv_path = OUT / "final_schwarzp_triangle_mesh_surface_deviation_rows01_20.csv"
    write_csv(csv_path, rows)
    source = np.load(OUT / "final_schwarzp_triangle_mesh_distance_distributions_um.npz")
    directions = ("ct_to_target", "target_to_ct", "full_target_to_ct")
    pooled = {
        direction: np.concatenate([
            source[f"{core.cid(row, column)}_{direction}"]
            for row in range(FIRST_REPORTED_ROW, LAST_REPORTED_ROW + 1)
            for column in range(4)
        ]) for direction in directions
    }
    filtered_path = OUT / "final_schwarzp_triangle_mesh_distance_distributions_rows01_20_um.npz"
    np.savez_compressed(filtered_path, **{
        f"{core.cid(row, column)}_{direction}": source[f"{core.cid(row, column)}_{direction}"]
        for row in range(FIRST_REPORTED_ROW, LAST_REPORTED_ROW + 1)
        for column in range(4) for direction in directions
    })
    result = {
        "equal_cell": {
            "overlap_ct_to_target_mean_um": float(np.mean([float(r["overlap_ct_to_target_mean_um"]) for r in rows])),
            "overlap_ct_to_target_cell_to_cell_std_um": float(np.std([float(r["overlap_ct_to_target_mean_um"]) for r in rows], ddof=1)),
            "overlap_target_to_ct_mean_um": float(np.mean([float(r["overlap_target_to_ct_mean_um"]) for r in rows])),
            "overlap_target_to_ct_cell_to_cell_std_um": float(np.std([float(r["overlap_target_to_ct_mean_um"]) for r in rows], ddof=1)),
            "overlap_bidirectional_mean_um": float(np.mean([float(r["overlap_bidirectional_mean_um"]) for r in rows])),
            "overlap_bidirectional_cell_to_cell_std_um": float(np.std([float(r["overlap_bidirectional_mean_um"]) for r in rows], ddof=1)),
            "full_thickness_target_to_ct_mean_um": float(np.mean([float(r["full_thickness_target_to_ct_mean_um"]) for r in rows])),
            "full_thickness_target_to_ct_cell_to_cell_std_um": float(np.std([float(r["full_thickness_target_to_ct_mean_um"]) for r in rows], ddof=1)),
        },
        "pooled": {direction: mesh_stats(values) for direction, values in pooled.items()},
        "candidate_triangle_check": summary["triangle_mesh_surface_deviation"]["candidate_triangle_check"],
        "reported_rows": [FIRST_REPORTED_ROW, LAST_REPORTED_ROW],
        "cells_reported": 80,
    }
    upper = float(np.percentile(np.concatenate(list(pooled.values())), 99.5))
    bins = np.arange(0, math.ceil(upper / 23.0) * 23.0 + 23.0, 23.0)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for axis, direction, title, color in zip(
        axes, directions,
        ("Overlap CT to target", "Overlap target to CT", "Full-thickness target to CT"),
        ("#00a9c7", "#d94ea8", "#e69f00"),
    ):
        values = pooled[direction]
        axis.hist(values, bins=bins, color=color, alpha=0.78)
        axis.axvline(np.mean(values), color="black", label=f"mean {np.mean(values):.1f} um")
        axis.set(title=title, xlabel="Unsigned triangle-surface SD (um)", ylabel="Raw surface-vertex count")
        axis.legend(frameon=False)
    fig.suptitle("Schwarz-P triangle-surface deviations: complete rows 1-20", fontsize=15)
    figure = OUT / "final_schwarzp_triangle_mesh_distributions_rows01_20.png"
    fig.savefig(figure, dpi=220); plt.close(fig)
    return result, csv_path, figure


def main() -> None:
    core.COLUMNS = 4
    all_rows = read_csv(OUT / "final_schwarzp_cell_surface_deviation.csv")
    rows = [item for item in all_rows if int(item["row"]) >= FIRST_REPORTED_ROW]
    core.classify_diagnostics(rows)
    cell_csv = OUT / "final_schwarzp_cell_surface_deviation_rows01_20.csv"
    write_csv(cell_csv, rows)
    arrays = point_arrays()
    filtered_npz = OUT / "final_schwarzp_surface_deviation_distributions_rows01_20_um.npz"
    np.savez_compressed(filtered_npz, **{
        f"{key}_{name}": values for key, item in arrays.items() for name, values in item.items()
    })
    distribution = plot_point_distributions(arrays)
    overview = diagnostic_overview(rows)
    summary_path = OUT / "final_schwarzp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    mesh, mesh_csv, mesh_figure = recalculate_mesh(summary)
    summary.update({
        "manual_reporting_grid_l_rho_z": [20, 1, 4],
        "cells_reported": 80,
        "reported_row_indices_in_manual_lattice": [1, 20],
        "partial_context_only_row_indices": [0],
        "partial_context_only_cells": 4,
        "low_confidence_context_cells": 4,
        "surface_deviation": core.pooled_summary(rows, arrays),
        "triangle_mesh_surface_deviation": mesh,
        "diagnostic_status_counts": {
            status: sum(str(item["diagnostic_status"]) == status for item in rows)
            for status in ("typical", "review", "high-priority review")
        },
        "diagnostic_policy": "relative review labels recalculated on 80 complete cells; partial row 0 is context only and excluded independently of SD",
        "manual_landmark_policy": "84 manual landmarks anchor the 21x4 lattice; partial row 0 informs row-1 ownership/halos but only rows 1-20 are reported",
    })
    summary["outputs"].update({
        "cell_csv": str(cell_csv), "distribution_figure": str(distribution),
        "diagnostic_overview": str(overview), "filtered_point_distributions_npz": str(filtered_npz),
        "triangle_mesh_cell_csv": str(mesh_csv), "triangle_mesh_distribution_figure": str(mesh_figure),
    })
    procedure = analysis.write_procedure(summary)
    summary["outputs"]["procedure_docx"] = str(procedure)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "cells_reported": 80, "status_counts": summary["diagnostic_status_counts"],
        "point_equal_cell": summary["surface_deviation"]["equal_cell"],
        "triangle_equal_cell": mesh["equal_cell"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
