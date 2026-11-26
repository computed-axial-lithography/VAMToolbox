"""Summarize mean symmetric geometric R2 for the five standardized CT fits."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import xs_ct_octet_final_sparse_anchor_analysis as octet_analysis


HERE = Path(__file__).resolve().parent.parent
ROOT = HERE / "standardized_ct_analysis"
GEOMETRY_ROOT = ROOT / "geometries"
SUMMARY_ROOT = ROOT / "five_geometry_summaries"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def neighbor_ids(cell_id: str, rows: int, columns: int) -> list[str]:
    parts = cell_id.split("_")
    row, column = int(parts[1][1:]), int(parts[2][1:])
    return [
        f"cell_r{rr:02d}_c{cc:02d}"
        for rr in range(max(0, row - 1), min(rows, row + 2))
        for cc in range(max(0, column - 1), min(columns, column + 2))
    ]


def symmetric_r2(
    actual: np.ndarray,
    target: np.ndarray,
    actual_halo: np.ndarray,
    target_halo: np.ndarray,
) -> float:
    """Use the geometric R2 definition already used by the fit pipeline."""

    actual_residual = cKDTree(target_halo).query(actual, workers=-1)[0]
    target_residual = cKDTree(actual_halo).query(target, workers=-1)[0]
    denominator = np.sum((actual - np.mean(actual, axis=0)) ** 2) + np.sum(
        (target - np.mean(target, axis=0)) ** 2
    )
    return float(
        1.0
        - (np.sum(actual_residual**2) + np.sum(target_residual**2))
        / max(float(denominator), 1e-12)
    )


def ct_to_target_r2(actual: np.ndarray, target_halo: np.ndarray) -> float:
    """Directional geometric R2 using only CT-to-target residuals."""

    residual = cKDTree(target_halo).query(actual, workers=-1)[0]
    denominator = float(np.sum((actual - np.mean(actual, axis=0)) ** 2))
    return float(1.0 - np.sum(residual**2) / max(denominator, 1e-12))


def directional_values(
    actual: np.ndarray,
    actual_labels: np.ndarray,
    target: np.ndarray,
    target_labels: np.ndarray,
    cell_ids: list[str],
    rows: int,
    columns: int,
) -> list[float]:
    """Calculate one halo-aware directional CT-to-target R2 per cell."""

    actual_labels = actual_labels.astype(str)
    target_labels = target_labels.astype(str)
    values = []
    for cell_id in cell_ids:
        actual_cell = actual[actual_labels == cell_id]
        target_halo = target[
            np.isin(target_labels, neighbor_ids(cell_id, rows, columns))
        ]
        if not len(actual_cell) or not len(target_halo):
            raise RuntimeError(
                f"Missing CT or target-halo points for directional R2: {cell_id}"
            )
        values.append(ct_to_target_r2(actual_cell, target_halo))
    return values


def selected_rows(path: Path) -> list[dict[str, str]]:
    rows = read_rows(path)
    if rows and "included_in_statistics" in rows[0]:
        rows = [
            row
            for row in rows
            if row["included_in_statistics"].strip().lower()
            not in {"false", "0", "no"}
        ]
    return rows


def saved_directional_r2(
    pointmap_path: Path,
    metric_path: Path,
    *,
    actual_key: str,
    actual_label_key: str,
    target_key: str,
    target_label_key: str,
    rows: int,
    columns: int,
) -> list[float]:
    metric_rows = selected_rows(metric_path)
    with np.load(pointmap_path) as maps:
        return directional_values(
            np.asarray(maps[actual_key], dtype=float),
            maps[actual_label_key],
            np.asarray(maps[target_key], dtype=float),
            maps[target_label_key],
            [row["cell_id"] for row in metric_rows],
            rows,
            columns,
        )


def octet_r2() -> tuple[list[float], list[float]]:
    root = GEOMETRY_ROOT / "final_analysis_octet_22x4"
    maps = np.load(root / "final_octet_pointmaps_and_field.npz")
    actual = maps["actual_points"]
    actual_labels = octet_analysis.label_actual(
        actual,
        maps["anchor_grid_zx"],
        maps["z_edges"],
        maps["outer_stop_x"],
    ).astype(str)
    target_full = maps["target_full_points"]
    overlap = (target_full[:, 1] >= 0) & (
        target_full[:, 1] < octet_analysis.OVERLAP_Y_STOP
    )
    target = maps["target_overlap_points"]
    target_labels = maps["target_labels"][overlap].astype(str)

    metric_rows = read_rows(root / "final_octet_cell_surface_deviation.csv")
    values: dict[str, float] = {}
    directional: dict[str, float] = {}
    for row in metric_rows:
        cell_id = row["cell_id"]
        hood = neighbor_ids(cell_id, 16, 3)
        actual_keep = actual_labels == cell_id
        target_keep = target_labels == cell_id
        actual_halo_keep = np.isin(actual_labels, hood)
        target_halo_keep = np.isin(target_labels, hood)
        values[cell_id] = symmetric_r2(
            actual[actual_keep],
            target[target_keep],
            actual[actual_halo_keep],
            target[target_halo_keep],
        )
        directional[cell_id] = ct_to_target_r2(
            actual[actual_keep],
            target[target_halo_keep],
        )

    # These values were independently saved in the representative-cell audit.
    expected = {
        "cell_r15_c00": 0.97950799,
        "cell_r09_c01": 0.96772198,
        "cell_r05_c02": 0.93414750,
    }
    for cell_id, reference in expected.items():
        if not np.isclose(values[cell_id], reference, atol=5e-8):
            raise RuntimeError(
                f"Octet R2 reconstruction failed for {cell_id}: "
                f"{values[cell_id]:.8f} versus {reference:.8f}"
            )
    return (
        [values[row["cell_id"]] for row in metric_rows],
        [directional[row["cell_id"]] for row in metric_rows],
    )


def stored_r2(path: Path) -> list[float]:
    rows = selected_rows(path)
    return [float(row["symmetric_geometric_r2"]) for row in rows]


def summarize() -> Path:
    octet_symmetric, octet_directional = octet_r2()
    skeleton_root = GEOMETRY_ROOT / "final_analysis_gyroid_skeleton_smooth_displacement"
    sheet_root = GEOMETRY_ROOT / "final_analysis_gyroid_sheet_23x4"
    schwarz_root = GEOMETRY_ROOT / "final_analysis_schwarzp_22x4"
    diamond_root = GEOMETRY_ROOT / "final_analysis_diamond_skeleton_17x4"
    data = [
        ("Octet truss", octet_symmetric, octet_directional),
        (
            "Gyroid skeleton",
            stored_r2(
                skeleton_root / "final_cell_surface_deviation.csv"
            ),
            saved_directional_r2(
                skeleton_root / "final_analysis_pointmaps_and_field.npz",
                skeleton_root / "final_cell_surface_deviation.csv",
                actual_key="actual_points_vox",
                actual_label_key="actual_labels",
                target_key="target_post_field_vox",
                target_label_key="target_labels",
                rows=16,
                columns=5,
            ),
        ),
        (
            "Gyroid sheet",
            stored_r2(
                sheet_root / "final_gyroid_sheet_cell_surface_deviation.csv"
            ),
            saved_directional_r2(
                sheet_root / "final_gyroid_sheet_pointmaps_and_field.npz",
                sheet_root / "final_gyroid_sheet_cell_surface_deviation.csv",
                actual_key="actual_points",
                actual_label_key="actual_labels",
                target_key="target_overlap_points",
                target_label_key="target_overlap_labels",
                rows=20,
                columns=4,
            ),
        ),
        (
            "Schwarz-P",
            stored_r2(
                schwarz_root / "final_schwarzp_cell_surface_deviation_rows01_20.csv"
            ),
            saved_directional_r2(
                schwarz_root / "final_schwarzp_pointmaps_and_field.npz",
                schwarz_root / "final_schwarzp_cell_surface_deviation_rows01_20.csv",
                actual_key="actual_points",
                actual_label_key="actual_labels",
                target_key="target_overlap_points",
                target_label_key="target_overlap_labels",
                rows=21,
                columns=4,
            ),
        ),
        (
            "Diamond skeleton",
            stored_r2(
                diamond_root / "final_diamond_skeleton_cell_surface_deviation.csv"
            ),
            saved_directional_r2(
                diamond_root / "final_diamond_skeleton_pointmaps_and_field.npz",
                diamond_root / "final_diamond_skeleton_cell_surface_deviation.csv",
                actual_key="actual_points",
                actual_label_key="actual_labels",
                target_key="target_overlap_points",
                target_label_key="target_overlap_labels",
                rows=17,
                columns=4,
            ),
        ),
    ]

    records = []
    for geometry, raw_symmetric, raw_directional in data:
        values = np.asarray(raw_symmetric, dtype=float)
        directional = np.asarray(raw_directional, dtype=float)
        if len(values) != len(directional):
            raise RuntimeError(
                f"R2 sample-count mismatch for {geometry}: "
                f"symmetric={len(values)}, directional={len(directional)}"
            )
        records.append(
            {
                "geometry": geometry,
                "analyzed_cells": len(values),
                "mean_ct_to_target_geometric_r2": float(np.mean(directional)),
                "cell_to_cell_std_ct_to_target_r2": float(
                    np.std(directional, ddof=1)
                ),
                "minimum_ct_to_target_r2": float(np.min(directional)),
                "maximum_ct_to_target_r2": float(np.max(directional)),
                "mean_symmetric_geometric_r2": float(np.mean(values)),
                "cell_to_cell_std_r2": float(np.std(values, ddof=1)),
                "minimum_r2": float(np.min(values)),
                "maximum_r2": float(np.max(values)),
                "ct_to_target_definition": (
                    "1 - CT-to-target nearest-surface SSE / CT "
                    "surface-position SST"
                ),
                "symmetric_definition": (
                    "1 - bidirectional nearest-surface SSE / pooled "
                    "CT-and-target surface-position SST"
                ),
            }
        )

    destination = SUMMARY_ROOT / "five_geometry_mean_symmetric_geometric_r2.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for record in records:
        print(
            f"{record['geometry']}: n={record['analyzed_cells']}, "
            f"CT-to-target mean={record['mean_ct_to_target_geometric_r2']:.6f}, "
            f"SD={record['cell_to_cell_std_ct_to_target_r2']:.6f}; "
            f"symmetric mean={record['mean_symmetric_geometric_r2']:.6f}, "
            f"SD={record['cell_to_cell_std_r2']:.6f}"
        )
    print(f"Saved {destination}")
    return destination


if __name__ == "__main__":
    summarize()
