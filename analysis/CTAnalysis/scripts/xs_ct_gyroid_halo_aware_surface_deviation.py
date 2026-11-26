"""Compare strict-owner and one-ring halo surface deviations for gyroid cells.

Every query point remains owned and reported by exactly one central cell.  Its
nearest-neighbor reference search is expanded to the 3x3 row/column
neighborhood, including columns 0 and 4 as reference-only support.  This
separates gap-free reporting ownership from geometric correspondence.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import xs_ct_gyroid_allcell_protocol as protocol
import xs_ct_gyroid_final_smooth_field_analysis as final
import xs_ct_gyroid_signed_ct_to_target_distribution as signed_helpers
import xs_ct_octet_unitcell_surface_deviation as core


ROOT = final.OUTPUT_ROOT
VOXEL_UM = final.VOXEL_UM
BIN_WIDTH_UM = VOXEL_UM / 2.0
BANDS_VOX = (2.0, 5.0, 10.0)


def distribution(values: np.ndarray) -> dict[str, float | int]:
    return {
        "points": int(len(values)),
        "mean_um": float(np.mean(values)),
        "std_um": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median_um": float(np.median(values)),
        "p95_um": float(np.percentile(values, 95)),
        "p99_um": float(np.percentile(values, 99)),
        "maximum_um": float(np.max(values)),
    }


def recover_rigid(source: np.ndarray, destination: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ids = np.linspace(0, len(source) - 1, min(80000, len(source)), dtype=int)
    x = source[ids]
    y = destination[ids]
    xc = np.mean(x, axis=0)
    yc = np.mean(y, axis=0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = yc - xc @ rotation.T
    rms = float(
        np.sqrt(np.mean(np.sum((source @ rotation.T + translation - destination) ** 2, axis=1)))
    )
    return rotation, translation, rms


def load_cuts(source_by_id: dict[str, dict[str, str]]) -> None:
    with (ROOT / "corrected_thickness_cut_selection.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for record in csv.DictReader(stream):
            source_by_id[record["cell_id"]]["cut_voxels"] = record[
                "corrected_material_onset_cut_voxels"
            ]


def apply_outer_boundaries(z_edges: dict[int, np.ndarray]) -> None:
    with (ROOT / "outer_context_boundary_decisions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for decision in csv.DictReader(stream):
            row = int(decision["row"])
            edge = 1 if decision["edge"] == "c00|c01" else 4
            z_edges[row][edge] = int(decision["new_position_scanner_z_voxel"])


def reconstruct_all_point_maps(return_details: bool = False) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    tuple[int, int, int],
    int,
    int,
    dict[str, dict[str, str]],
    float,
]:
    maps = np.load(ROOT / "final_analysis_pointmaps_and_field.npz")
    _, source_by_id = final.load_source_rows()
    load_cuts(source_by_id)
    l_edges, mapping_z_edges = final.build_edges(source_by_id)
    l0, l1 = int(l_edges[0]), int(l_edges[-1])
    z0 = min(int(edges[0]) for edges in mapping_z_edges.values())
    z1 = max(int(edges[-1]) for edges in mapping_z_edges.values())
    shape = (l1 - l0, final.Y_STOP, z1 - z0)

    summary = json.loads((ROOT / "final_summary.json").read_text(encoding="utf-8"))
    phase = np.asarray(summary["continuous_target"]["global_phase_l_rho_z_vox"], dtype=int)
    _, target_path = core.resolve_input_paths(protocol.CT_ROOT)
    ideal_target = np.load(target_path).astype(bool)
    target_full = final.continuous_target(ideal_target, shape)
    target_phased = np.roll(
        np.roll(target_full, int(phase[0]), axis=0), int(phase[2]), axis=2
    )
    target_raw, target_normals = core.surface_points(target_phased, 1.0)
    target_positive = target_raw + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    normal_sample = np.linspace(
        0, len(target_raw) - 1, min(30000, len(target_raw)), dtype=int
    )
    plus = ndimage.map_coordinates(
        target_phased.astype(float),
        (target_positive[normal_sample] + 0.75 * target_normals[normal_sample]).T,
        order=1,
        mode="nearest",
    )
    minus = ndimage.map_coordinates(
        target_phased.astype(float),
        (target_positive[normal_sample] - 0.75 * target_normals[normal_sample]).T,
        order=1,
        mode="nearest",
    )
    if float(np.mean(minus - plus)) < 0:
        target_normals *= -1.0
    target_labels = final.uniform_target_labels(target_raw, shape)
    target_keep = final.retained_by_cut(target_raw, target_labels, shape, source_by_id)
    target_raw = target_raw[target_keep]
    target_normals = target_normals[target_keep]
    target_labels = target_labels[target_keep]
    target_gridded = final.map_uniform_target_to_gapfree_grid(
        target_raw, shape, l_edges, mapping_z_edges
    )

    central_target = np.asarray(
        [final.analysis_id(label) for label in target_labels], dtype=bool
    )
    saved_base = np.asarray(maps["target_pre_field_vox"], dtype=float)
    saved_target_labels = np.asarray(maps["target_labels"]).astype(str)
    if not np.array_equal(target_labels[central_target], saved_target_labels):
        raise RuntimeError("Reconstructed central target labels do not match saved labels")
    rotation, translation, rigid_rms = recover_rigid(
        target_gridded[central_target], saved_base
    )
    if rigid_rms > 1e-5:
        raise RuntimeError(f"Saved rigid target reconstruction RMS is {rigid_rms:.6g} vox")
    field = np.asarray(maps["displacement_field_vox"], dtype=float)
    row_coordinate, column_coordinate = final.target_lattice_coordinates(target_raw, shape)
    def complete_target_mapping(points: np.ndarray) -> np.ndarray:
        gridded = final.map_uniform_target_to_gapfree_grid(
            points, shape, l_edges, mapping_z_edges
        )
        rows, columns = final.target_lattice_coordinates(points, shape)
        return (
            gridded @ rotation.T
            + translation
            + final.interpolate_field(field, rows, columns)
        )

    target_final = complete_target_mapping(target_raw)
    target_check = target_final[central_target]
    saved_final = np.asarray(maps["target_post_field_vox"], dtype=float)
    target_rms = float(
        np.sqrt(np.mean(np.sum((target_check - saved_final) ** 2, axis=1)))
    )
    if target_rms > 1e-5:
        raise RuntimeError(f"Saved final target reconstruction RMS is {target_rms:.6g} vox")

    epsilon = 0.25
    jacobian = np.empty((len(target_raw), 3, 3), dtype=float)
    for axis in range(3):
        delta = np.zeros(3, dtype=float)
        delta[axis] = epsilon
        jacobian[:, :, axis] = (
            complete_target_mapping(target_raw + delta)
            - complete_target_mapping(target_raw - delta)
        ) / (2.0 * epsilon)
    target_normals = np.linalg.solve(
        np.swapaxes(jacobian, 1, 2), target_normals[..., None]
    )[..., 0]
    target_normals /= np.maximum(
        np.linalg.norm(target_normals, axis=1, keepdims=True), 1e-12
    )

    ct, _ = core.load_inputs(protocol.CT_ROOT)
    segmented = protocol.fixed_threshold_mask(ct)
    roi = segmented[l0:l1, : final.Y_STOP, z0:z1]
    actual, actual_normals = core.surface_points(roi, 1.0)
    actual_positive = actual + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    normal_sample = np.linspace(
        0, len(actual) - 1, min(30000, len(actual)), dtype=int
    )
    plus = ndimage.map_coordinates(
        roi.astype(float),
        (actual_positive[normal_sample] + 0.75 * actual_normals[normal_sample]).T,
        order=1,
        mode="nearest",
    )
    minus = ndimage.map_coordinates(
        roi.astype(float),
        (actual_positive[normal_sample] - 0.75 * actual_normals[normal_sample]).T,
        order=1,
        mode="nearest",
    )
    if float(np.mean(minus - plus)) < 0:
        actual_normals *= -1.0
    actual_absolute = actual_positive + np.asarray((l0, 0, z0), dtype=float)
    ownership_z_edges = {row: edges.copy() for row, edges in mapping_z_edges.items()}
    apply_outer_boundaries(ownership_z_edges)
    actual_labels = final.owner_labels(actual_absolute, l_edges, ownership_z_edges)
    actual_keep = final.retained_by_cut(actual, actual_labels, shape, source_by_id)
    actual = actual[actual_keep]
    actual_normals = actual_normals[actual_keep]
    actual_labels = actual_labels[actual_keep]

    central_actual = np.asarray(
        [final.analysis_id(label) for label in actual_labels], dtype=bool
    )
    saved_actual = np.asarray(maps["actual_points_vox"], dtype=float)
    saved_actual_labels = np.asarray(maps["actual_labels"]).astype(str)
    if (
        not np.array_equal(actual_labels[central_actual], saved_actual_labels)
        or len(saved_actual) != np.count_nonzero(central_actual)
        or float(np.max(np.abs(actual[central_actual] - saved_actual))) > 1e-8
    ):
        raise RuntimeError("Reconstructed central CT map does not match saved points")

    actual_by_id = {
        f"cell_r{row:02d}_c{column:02d}": actual[
            actual_labels == f"cell_r{row:02d}_c{column:02d}"
        ]
        for row in range(final.ROWS)
        for column in range(final.COLUMNS)
    }
    target_by_id = {
        f"cell_r{row:02d}_c{column:02d}": target_final[
            target_labels == f"cell_r{row:02d}_c{column:02d}"
        ]
        for row in range(final.ROWS)
        for column in range(final.COLUMNS)
    }
    actual_normals_by_id = {
        f"cell_r{row:02d}_c{column:02d}": actual_normals[
            actual_labels == f"cell_r{row:02d}_c{column:02d}"
        ]
        for row in range(final.ROWS)
        for column in range(final.COLUMNS)
    }
    target_normals_by_id = {
        f"cell_r{row:02d}_c{column:02d}": target_normals[
            target_labels == f"cell_r{row:02d}_c{column:02d}"
        ]
        for row in range(final.ROWS)
        for column in range(final.COLUMNS)
    }
    result = (
        actual_by_id,
        target_by_id,
        actual_normals_by_id,
        target_normals_by_id,
        shape,
        l0,
        z0,
        source_by_id,
        target_rms,
    )
    if not return_details:
        return result
    details = {
        "actual_points": actual,
        "actual_labels": actual_labels,
        "actual_normals": actual_normals,
        "target_raw_points": target_raw,
        "target_base_points": target_gridded @ rotation.T + translation,
        "target_final_points": target_final,
        "target_labels": target_labels,
        "target_normals": target_normals,
        "row_coordinate": row_coordinate,
        "column_coordinate": column_coordinate,
        "old_displacement_field": field,
        "rotation": rotation,
        "translation": translation,
        "target_mask": target_phased,
        "ct_mask": roi,
        "l_edges": l_edges,
        "mapping_z_edges": mapping_z_edges,
        "ownership_z_edges": ownership_z_edges,
    }
    return (*result, details)


def neighbor_ids(row: int, column: int) -> list[str]:
    return [
        f"cell_r{rr:02d}_c{cc:02d}"
        for rr in range(max(0, row - 1), min(final.ROWS, row + 2))
        for cc in range(max(0, column - 1), min(final.COLUMNS, column + 2))
    ]


def boundary_distance_vox(
    points: np.ndarray,
    result: dict[str, str],
    shape: tuple[int, int, int],
    l0: int,
    z0: int,
) -> np.ndarray:
    positive = points + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    l_absolute = positive[:, 0] + l0
    z_absolute = positive[:, 2] + z0
    return np.minimum.reduce(
        (
            np.abs(l_absolute - int(result["l_start_scanner_voxel"])),
            np.abs(l_absolute - int(result["l_stop_scanner_voxel"])),
            np.abs(z_absolute - int(result["z_start_scanner_voxel"])),
            np.abs(z_absolute - int(result["z_stop_scanner_voxel"])),
        )
    )


def main() -> None:
    (
        actual_by_id,
        target_by_id,
        actual_normals_by_id,
        target_normals_by_id,
        shape,
        l0,
        z0,
        _,
        reconstruction_rms,
    ) = reconstruct_all_point_maps()
    with (ROOT / "final_cell_surface_deviation.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        old_results = {record["cell_id"]: record for record in csv.DictReader(stream)}

    rows: list[dict[str, object]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    band_records: list[dict[str, object]] = []
    for row in range(final.ROWS):
        for column in final.ANALYSIS_COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            actual = actual_by_id[cell_id]
            target = target_by_id[cell_id]
            neighbors = neighbor_ids(row, column)
            target_halo = np.vstack([target_by_id[key] for key in neighbors if len(target_by_id[key])])
            actual_halo = np.vstack([actual_by_id[key] for key in neighbors if len(actual_by_id[key])])
            target_normal_halo = np.vstack(
                [target_normals_by_id[key] for key in neighbors if len(target_by_id[key])]
            )
            actual_normal_halo = np.vstack(
                [actual_normals_by_id[key] for key in neighbors if len(actual_by_id[key])]
            )

            strict_ctt = cKDTree(target).query(actual, workers=-1)[0] * VOXEL_UM
            halo_ctt_vox, halo_ctt_nearest = cKDTree(target_halo).query(actual, workers=-1)
            halo_ctt = halo_ctt_vox * VOXEL_UM
            strict_ttc = cKDTree(actual).query(target, workers=-1)[0] * VOXEL_UM
            halo_ttc_vox, halo_ttc_nearest = cKDTree(actual_halo).query(target, workers=-1)
            halo_ttc = halo_ttc_vox * VOXEL_UM
            ctt_projection = np.einsum(
                "ij,ij->i",
                actual - target_halo[halo_ctt_nearest],
                target_normal_halo[halo_ctt_nearest],
            )
            signed_halo_ctt = halo_ctt * np.where(ctt_projection >= 0.0, 1.0, -1.0)
            ttc_projection = np.einsum(
                "ij,ij->i",
                target - actual_halo[halo_ttc_nearest],
                actual_normal_halo[halo_ttc_nearest],
            )
            signed_halo_ttc = halo_ttc * np.where(ttc_projection >= 0.0, 1.0, -1.0)
            strict_bi = np.concatenate((strict_ctt, strict_ttc))
            halo_bi = np.concatenate((halo_ctt, halo_ttc))
            arrays[cell_id] = {
                "strict_ct_to_target": strict_ctt,
                "halo_ct_to_target": halo_ctt,
                "strict_target_to_ct": strict_ttc,
                "halo_target_to_ct": halo_ttc,
                "strict_bidirectional": strict_bi,
                "halo_bidirectional": halo_bi,
                "signed_halo_ct_to_target": signed_halo_ctt,
                "signed_halo_target_to_ct": signed_halo_ttc,
            }
            strict_ctt_stats, halo_ctt_stats = distribution(strict_ctt), distribution(halo_ctt)
            strict_ttc_stats, halo_ttc_stats = distribution(strict_ttc), distribution(halo_ttc)
            strict_bi_stats, halo_bi_stats = distribution(strict_bi), distribution(halo_bi)
            signed_ctt_stats = signed_helpers.signed_stats(signed_halo_ctt)
            signed_ttc_stats = signed_helpers.signed_stats(signed_halo_ttc)
            strict_bi_mean = 0.5 * (strict_ctt_stats["mean_um"] + strict_ttc_stats["mean_um"])
            halo_bi_mean = 0.5 * (halo_ctt_stats["mean_um"] + halo_ttc_stats["mean_um"])
            existing = old_results[cell_id]
            strict_validation = max(
                abs(strict_ctt_stats["mean_um"] - float(existing["ct_to_target_mean_um"])),
                abs(strict_ttc_stats["mean_um"] - float(existing["target_to_ct_mean_um"])),
            )
            rows.append(
                {
                    "cell_id": cell_id,
                    "row": row,
                    "column": column,
                    "reference_cells": ";".join(neighbors),
                    "strict_ct_to_target_mean_um": strict_ctt_stats["mean_um"],
                    "halo_ct_to_target_mean_um": halo_ctt_stats["mean_um"],
                    "ct_to_target_reduction_um": strict_ctt_stats["mean_um"] - halo_ctt_stats["mean_um"],
                    "strict_target_to_ct_mean_um": strict_ttc_stats["mean_um"],
                    "halo_target_to_ct_mean_um": halo_ttc_stats["mean_um"],
                    "target_to_ct_reduction_um": strict_ttc_stats["mean_um"] - halo_ttc_stats["mean_um"],
                    "strict_bidirectional_mean_um": strict_bi_mean,
                    "halo_bidirectional_mean_um": halo_bi_mean,
                    "bidirectional_reduction_um": strict_bi_mean - halo_bi_mean,
                    "strict_ct_to_target_std_um": strict_ctt_stats["std_um"],
                    "halo_ct_to_target_std_um": halo_ctt_stats["std_um"],
                    "strict_target_to_ct_std_um": strict_ttc_stats["std_um"],
                    "halo_target_to_ct_std_um": halo_ttc_stats["std_um"],
                    "strict_bidirectional_std_um": strict_bi_stats["std_um"],
                    "halo_bidirectional_std_um": halo_bi_stats["std_um"],
                    "strict_ct_to_target_p95_um": strict_ctt_stats["p95_um"],
                    "halo_ct_to_target_p95_um": halo_ctt_stats["p95_um"],
                    "strict_target_to_ct_p95_um": strict_ttc_stats["p95_um"],
                    "halo_target_to_ct_p95_um": halo_ttc_stats["p95_um"],
                    "strict_bidirectional_p95_um": strict_bi_stats["p95_um"],
                    "halo_bidirectional_p95_um": halo_bi_stats["p95_um"],
                    "halo_signed_ct_to_target_mean_um": signed_ctt_stats["signed_mean_um"],
                    "halo_signed_ct_to_target_std_um": signed_ctt_stats["signed_std_um"],
                    "halo_signed_ct_to_target_median_um": signed_ctt_stats["signed_median_um"],
                    "halo_signed_ct_to_target_p05_um": signed_ctt_stats["signed_p05_um"],
                    "halo_signed_ct_to_target_p95_um": signed_ctt_stats["signed_p95_um"],
                    "halo_signed_ct_to_target_outside_points": signed_ctt_stats["outside_positive_points"],
                    "halo_signed_target_to_ct_mean_um": signed_ttc_stats["signed_mean_um"],
                    "halo_signed_target_to_ct_std_um": signed_ttc_stats["signed_std_um"],
                    "halo_signed_target_to_ct_median_um": signed_ttc_stats["signed_median_um"],
                    "halo_signed_target_to_ct_p05_um": signed_ttc_stats["signed_p05_um"],
                    "halo_signed_target_to_ct_p95_um": signed_ttc_stats["signed_p95_um"],
                    "halo_signed_target_to_ct_outside_points": signed_ttc_stats["outside_positive_points"],
                    "strict_reproduction_error_um": strict_validation,
                }
            )

            for direction, query, strict_values, halo_values in (
                ("ct_to_target", actual, strict_ctt, halo_ctt),
                ("target_to_ct", target, strict_ttc, halo_ttc),
            ):
                distances_to_face = boundary_distance_vox(
                    query, existing, shape, l0, z0
                )
                lower = 0.0
                for upper in (*BANDS_VOX, float("inf")):
                    chosen = (distances_to_face >= lower) & (distances_to_face < upper)
                    label = f"{lower:g}-{upper:g}" if np.isfinite(upper) else f">={lower:g}"
                    band_records.append(
                        {
                            "cell_id": cell_id,
                            "direction": direction,
                            "boundary_distance_band_vox": label,
                            "points": int(np.count_nonzero(chosen)),
                            "strict_mean_um": float(np.mean(strict_values[chosen])) if np.any(chosen) else float("nan"),
                            "halo_mean_um": float(np.mean(halo_values[chosen])) if np.any(chosen) else float("nan"),
                            "mean_reduction_um": float(np.mean(strict_values[chosen] - halo_values[chosen])) if np.any(chosen) else float("nan"),
                        }
                    )
                    lower = upper

    csv_path = ROOT / "halo_aware_surface_deviation_per_cell.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    band_csv = ROOT / "halo_aware_boundary_band_sensitivity.csv"
    with band_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(band_records[0]))
        writer.writeheader()
        writer.writerows(band_records)

    pooled = {
        key: np.concatenate([arrays[cell_id][key] for cell_id in sorted(arrays)])
        for key in next(iter(arrays.values()))
    }
    summary: dict[str, object] = {
        "method": "query ownership remains strict; references are searched in a 3x3 one-ring cell halo",
        "reported_query_cells": "columns 1-3",
        "reference_support_cells": "columns 0-4 as available in each one-ring halo",
        "target_reconstruction_rms_vox": reconstruction_rms,
        "maximum_strict_metric_reproduction_error_um": float(max(row["strict_reproduction_error_um"] for row in rows)),
        "pooled_point_weighted": {},
        "equal_cell_weighted_means": {},
    }
    for direction in ("ct_to_target", "target_to_ct"):
        strict_stats = distribution(pooled[f"strict_{direction}"])
        halo_stats = distribution(pooled[f"halo_{direction}"])
        summary["pooled_point_weighted"][direction] = {
            "strict": strict_stats,
            "halo": halo_stats,
            "mean_reduction_um": strict_stats["mean_um"] - halo_stats["mean_um"],
            "p95_reduction_um": strict_stats["p95_um"] - halo_stats["p95_um"],
        }
    summary["pooled_point_weighted"]["bidirectional"] = {
        "strict_equal_direction_mean_um": 0.5
        * (
            summary["pooled_point_weighted"]["ct_to_target"]["strict"]["mean_um"]
            + summary["pooled_point_weighted"]["target_to_ct"]["strict"]["mean_um"]
        ),
        "halo_equal_direction_mean_um": 0.5
        * (
            summary["pooled_point_weighted"]["ct_to_target"]["halo"]["mean_um"]
            + summary["pooled_point_weighted"]["target_to_ct"]["halo"]["mean_um"]
        ),
    }
    summary["pooled_point_weighted"]["bidirectional"]["mean_reduction_um"] = (
        summary["pooled_point_weighted"]["bidirectional"]["strict_equal_direction_mean_um"]
        - summary["pooled_point_weighted"]["bidirectional"]["halo_equal_direction_mean_um"]
    )
    for direction in ("ct_to_target", "target_to_ct", "bidirectional"):
        strict = np.asarray([float(row[f"strict_{direction}_mean_um"]) for row in rows])
        halo = np.asarray([float(row[f"halo_{direction}_mean_um"]) for row in rows])
        summary["equal_cell_weighted_means"][direction] = {
            "strict_mean_um": float(np.mean(strict)),
            "halo_mean_um": float(np.mean(halo)),
            "mean_reduction_um": float(np.mean(strict - halo)),
            "cells_improved": int(np.count_nonzero(halo < strict - 1e-9)),
        }
    summary["halo_signed_distributions"] = {
        "ct_to_target": signed_helpers.signed_stats(
            pooled["signed_halo_ct_to_target"]
        ),
        "target_to_ct": signed_helpers.signed_stats(
            pooled["signed_halo_target_to_ct"]
        ),
        "ct_to_target_sign": "positive=CT outside fitted target; negative=CT inside target",
        "target_to_ct_sign": "positive=target outside segmented CT; negative=target inside CT",
    }
    summary_path = ROOT / "halo_aware_surface_deviation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    max_value = max(float(np.max(values)) for values in pooled.values())
    bins = np.arange(
        0.0,
        math.ceil(max_value / BIN_WIDTH_UM) * BIN_WIDTH_UM + BIN_WIDTH_UM,
        BIN_WIDTH_UM,
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    names = {
        "ct_to_target": "CT→target",
        "target_to_ct": "Target→CT",
        "bidirectional": "Bidirectional combined",
    }
    colors = {
        "ct_to_target": "#00a9c7",
        "target_to_ct": "#d94ea8",
        "bidirectional": "#7556c9",
    }
    for axis, direction in zip(axes.flat[:3], names):
        strict = pooled[f"strict_{direction}"]
        halo = pooled[f"halo_{direction}"]
        if direction == "bidirectional":
            strict_mean = summary["pooled_point_weighted"]["bidirectional"]["strict_equal_direction_mean_um"]
            halo_mean = summary["pooled_point_weighted"]["bidirectional"]["halo_equal_direction_mean_um"]
        else:
            strict_mean = float(np.mean(strict))
            halo_mean = float(np.mean(halo))
        axis.hist(strict, bins=bins, histtype="step", lw=2, color="#555555", label=f"strict owner, mean {strict_mean:.1f} µm")
        axis.hist(halo, bins=bins, histtype="stepfilled", alpha=0.55, color=colors[direction], label=f"3×3 halo, mean {halo_mean:.1f} µm")
        axis.set_yscale("log")
        axis.set_xlabel("Nearest-surface distance (µm)")
        axis.set_ylabel("Raw point count per 23-µm bin")
        axis.set_title(names[direction])
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)

    axis = axes.flat[3]
    band_labels = ("0-2", "2-5", "5-10", ">=10")
    x = np.arange(len(band_labels), dtype=float)
    width = 0.36
    for offset, direction, color, label in (
        (-width / 2, "ct_to_target", "#00a9c7", "CT→target"),
        (width / 2, "target_to_ct", "#d94ea8", "Target→CT"),
    ):
        reductions = []
        for band in band_labels:
            selected = [
                record
                for record in band_records
                if record["direction"] == direction
                and record["boundary_distance_band_vox"] == band
                and np.isfinite(float(record["mean_reduction_um"]))
            ]
            total_points = sum(int(record["points"]) for record in selected)
            reductions.append(
                sum(float(record["mean_reduction_um"]) * int(record["points"]) for record in selected)
                / max(1, total_points)
            )
        axis.bar(x + offset, reductions, width, color=color, alpha=0.75, label=label)
    axis.set_xticks(x, band_labels)
    axis.set_xlabel("Distance from query point to nearest l/z ownership face (voxels)")
    axis.set_ylabel("Strict minus halo mean distance (µm)")
    axis.set_title("Where halo correspondence reduces SD")
    axis.axhline(0, color="black", lw=1)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    figure.suptitle(
        "Gyroid skeleton: strict-owner versus 3×3 halo-aware correspondence\n"
        "Query ownership is unchanged; only the reference search is expanded",
        fontsize=15,
    )
    png_path = ROOT / "halo_aware_surface_deviation_comparison.png"
    figure.savefig(png_path, dpi=220)
    plt.close(figure)

    centers = 0.5 * (bins[:-1] + bins[1:])
    payload = []
    for cell_id in sorted(arrays):
        histograms = {
            key: np.histogram(values, bins=bins)[0].astype(int).tolist()
            for key, values in arrays[cell_id].items()
        }
        row = next(record for record in rows if record["cell_id"] == cell_id)
        payload.append({"id": cell_id, "histograms": histograms, "metrics": row})
    html_path = ROOT / "halo_aware_surface_deviation_per_cell_interactive.html"
    html_path.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Halo-aware SD comparison</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:10px 14px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Strict-owner versus 3×3 halo correspondence</b><select id='cell'></select><span id='stats'></span></header><div id='plot'></div><script>const cells={json.dumps(payload, separators=(',', ':'))};const x={json.dumps(np.round(centers, 6).tolist(), separators=(',', ':'))};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=c.id;picker.appendChild(o)}});const defs=[['ct_to_target','CT→target','#00a9c7'],['target_to_ct','Target→CT','#d94ea8'],['bidirectional','Bidirectional','#7556c9']];function render(){{const c=cells[+picker.value],m=c.metrics,traces=[];defs.forEach(d=>{{traces.push({{type:'scatter',mode:'lines',name:`${{d[1]}} strict`,x:x,y:c.histograms['strict_'+d[0]],line:{{color:'#999',width:1.4,dash:'dot'}},opacity:.75}});traces.push({{type:'scatter',mode:'lines',name:`${{d[1]}} halo`,x:x,y:c.histograms['halo_'+d[0]],line:{{color:d[2],width:2}},fill:'tozeroy',opacity:.55}})}});document.getElementById('stats').textContent=`bi ${{(+m.strict_bidirectional_mean_um).toFixed(1)}}→${{(+m.halo_bidirectional_mean_um).toFixed(1)}} µm | reduction ${{(+m.bidirectional_reduction_um).toFixed(1)}} µm`;Plotly.react('plot',traces,{{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#eee'}},margin:{{l:75,r:25,t:25,b:65}},xaxis:{{title:'Nearest-surface distance (µm)',range:[0,{float(bins[-1])}]}},yaxis:{{title:'Raw point count per 23-µm bin',type:'log'}},legend:{{orientation:'h',y:1.07}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )

    halo_figure, halo_axes = plt.subplots(
        2, 2, figsize=(14, 9.5), constrained_layout=True
    )
    for axis, direction in zip(halo_axes.flat[:3], names):
        values = pooled[f"halo_{direction}"]
        if direction == "bidirectional":
            mean_value = summary["pooled_point_weighted"]["bidirectional"][
                "halo_equal_direction_mean_um"
            ]
        else:
            mean_value = float(np.mean(values))
        stats = distribution(values)
        axis.hist(
            values,
            bins=bins,
            color=colors[direction],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.25,
        )
        axis.axvline(mean_value, color="#202020", lw=2, label=f"mean {mean_value:.1f} µm")
        axis.axvline(stats["median_um"], color="#f0a000", lw=2, ls="--", label=f"median {stats['median_um']:.1f} µm")
        axis.axvline(stats["p95_um"], color="#c52b2f", lw=2, ls=":", label=f"p95 {stats['p95_um']:.1f} µm")
        axis.set_yscale("log")
        axis.set_xlabel("Nearest-surface distance (µm)")
        axis.set_ylabel("Raw point count per 23-µm bin")
        axis.set_title(f"Halo-aware {names[direction]}")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    axis = halo_axes.flat[3]
    cell_distributions = [
        np.asarray([float(record[f"halo_{direction}_mean_um"]) for record in rows])
        for direction in ("ct_to_target", "target_to_ct", "bidirectional")
    ]
    violins = axis.violinplot(
        cell_distributions, showmeans=False, showmedians=True, showextrema=True
    )
    for body, color in zip(violins["bodies"], colors.values()):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.55)
    rng = np.random.default_rng(29)
    for index, (values, color) in enumerate(
        zip(cell_distributions, colors.values()), start=1
    ):
        axis.scatter(
            index + rng.uniform(-0.075, 0.075, len(values)),
            values,
            s=15,
            color=color,
            alpha=0.6,
        )
    axis.set_xticks((1, 2, 3), ("CT→target", "Target→CT", "Bidirectional"))
    axis.set_ylabel("Per-cell mean surface deviation (µm)")
    axis.set_title("Distribution of the 48 halo-aware cell means")
    axis.grid(axis="y", alpha=0.25)
    halo_figure.suptitle(
        "Gyroid skeleton: 3×3 halo-aware surface-deviation distributions\n"
        "Query points remain owned by one cell; references may come from its one-ring neighbors",
        fontsize=15,
    )
    halo_png = ROOT / "halo_aware_surface_deviation_distributions.png"
    halo_figure.savefig(halo_png, dpi=220)
    plt.close(halo_figure)

    signed_ctt = pooled["signed_halo_ct_to_target"]
    signed_ttc = pooled["signed_halo_target_to_ct"]
    signed_limit = math.ceil(
        max(float(np.max(np.abs(signed_ctt))), float(np.max(np.abs(signed_ttc))))
        / BIN_WIDTH_UM
    ) * BIN_WIDTH_UM
    signed_bins = np.arange(
        -signed_limit,
        signed_limit + BIN_WIDTH_UM,
        BIN_WIDTH_UM,
    )
    signed_centers = 0.5 * (signed_bins[:-1] + signed_bins[1:])
    signed_figure, signed_axes = plt.subplots(
        2, 2, figsize=(14, 9.5), constrained_layout=True
    )
    for axis, values, title, negative_color, positive_color in (
        (
            signed_axes[0, 0],
            signed_ctt,
            "Signed halo CT→target",
            "#337ab7",
            "#d65f5f",
        ),
        (
            signed_axes[0, 1],
            signed_ttc,
            "Signed halo target→CT",
            "#7b6fd0",
            "#e18a34",
        ),
    ):
        counts, _ = np.histogram(values, bins=signed_bins)
        stats = signed_helpers.signed_stats(values)
        bar_colors = np.where(signed_centers < 0, negative_color, positive_color)
        axis.bar(
            signed_centers,
            counts,
            width=BIN_WIDTH_UM * 0.94,
            color=bar_colors,
            alpha=0.75,
        )
        axis.axvline(0, color="black", lw=1.4)
        axis.axvline(stats["signed_mean_um"], color="#202020", lw=2, label=f"mean {stats['signed_mean_um']:.1f} µm")
        axis.axvline(stats["signed_median_um"], color="#009688", lw=2, ls="--", label=f"median {stats['signed_median_um']:.1f} µm")
        axis.set_yscale("log")
        axis.set_xlabel("Signed nearest-surface distance (µm)")
        axis.set_ylabel("Raw point count per 23-µm bin")
        axis.set_title(title)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)

    for axis, field, title in (
        (
            signed_axes[1, 0],
            "halo_signed_ct_to_target_mean_um",
            "Per-cell signed CT→target mean (µm)",
        ),
        (
            signed_axes[1, 1],
            "halo_signed_target_to_ct_mean_um",
            "Per-cell signed target→CT mean (µm)",
        ),
    ):
        grid = np.full((final.ROWS, len(final.ANALYSIS_COLUMNS)), np.nan)
        for record in rows:
            ci = final.ANALYSIS_COLUMNS.index(int(record["column"]))
            grid[int(record["row"]), ci] = float(record[field])
        maximum = max(1.0, float(np.nanmax(np.abs(grid))))
        image = axis.imshow(
            grid, cmap="coolwarm", vmin=-maximum, vmax=maximum, aspect="auto"
        )
        axis.set_xticks(range(3), ("col 1", "col 2", "col 3"))
        axis.set_yticks(
            range(final.ROWS), [f"r{row:02d}" for row in range(final.ROWS)]
        )
        axis.set_title(title)
        signed_figure.colorbar(image, ax=axis, label="µm")
    signed_figure.suptitle(
        "Gyroid skeleton: signed 3×3 halo-aware distributions\n"
        "CT→target: positive CT outside target; target→CT: positive target outside CT",
        fontsize=15,
    )
    signed_png = ROOT / "halo_aware_signed_surface_deviation_distributions.png"
    signed_figure.savefig(signed_png, dpi=220)
    plt.close(signed_figure)

    signed_payload = []
    for cell_id in sorted(arrays):
        ctt_counts, _ = np.histogram(
            arrays[cell_id]["signed_halo_ct_to_target"], bins=signed_bins
        )
        ttc_counts, _ = np.histogram(
            arrays[cell_id]["signed_halo_target_to_ct"], bins=signed_bins
        )
        record = next(record for record in rows if record["cell_id"] == cell_id)
        signed_payload.append(
            {
                "id": cell_id,
                "ctt": ctt_counts.astype(int).tolist(),
                "ttc": ttc_counts.astype(int).tolist(),
                "metrics": record,
            }
        )
    signed_html = ROOT / "halo_aware_signed_distributions_per_cell_interactive.html"
    signed_html.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Signed halo-aware distributions</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:10px 14px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Signed 3×3 halo-aware distributions</b><select id='cell'></select><span id='stats'></span></header><div id='plot'></div><script>const cells={json.dumps(signed_payload, separators=(',', ':'))};const x={json.dumps(np.round(signed_centers, 6).tolist(), separators=(',', ':'))};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=c.id;picker.appendChild(o)}});function render(){{const c=cells[+picker.value],m=c.metrics;document.getElementById('stats').textContent=`CT→T signed mean ${{(+m.halo_signed_ct_to_target_mean_um).toFixed(1)}} µm | T→CT signed mean ${{(+m.halo_signed_target_to_ct_mean_um).toFixed(1)}} µm`;const traces=[{{type:'scatter',mode:'lines',name:'signed CT→target',x:x,y:c.ctt,line:{{color:'#d65f5f',width:2}},fill:'tozeroy',opacity:.58}},{{type:'scatter',mode:'lines',name:'signed target→CT',x:x,y:c.ttc,line:{{color:'#e18a34',width:2}},fill:'tozeroy',opacity:.52}}];Plotly.react('plot',traces,{{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#eee'}},margin:{{l:75,r:25,t:25,b:65}},xaxis:{{title:'Signed nearest-surface distance (µm)',range:[{-signed_limit},{signed_limit}],zeroline:true,zerolinecolor:'#fff'}},yaxis:{{title:'Raw point count per 23-µm bin',type:'log'}},legend:{{orientation:'h',y:1.06}},shapes:[{{type:'line',x0:0,x1:0,y0:0,y1:1,yref:'paper',line:{{color:'#fff',width:1}}}}]}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )

    print(f"saved {png_path}")
    print(f"saved {html_path}")
    print(f"saved {halo_png}")
    print(f"saved {signed_png}")
    print(f"saved {signed_html}")
    print(f"saved {csv_path}")
    for direction in ("ct_to_target", "target_to_ct", "bidirectional"):
        values = summary["equal_cell_weighted_means"][direction]
        print(
            f"{direction}: {values['strict_mean_um']:.1f} -> {values['halo_mean_um']:.1f} um "
            f"(reduction {values['mean_reduction_um']:.1f}; cells improved {values['cells_improved']}/48)"
        )


if __name__ == "__main__":
    main()
