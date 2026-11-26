"""Final gyroid-skeleton fit with a smooth, continuous local displacement field.

The analysis is deliberately limited to the reliably printed central columns
1--3 of the manually annotated 16 x 5 lattice.  Columns 0 and 4 are retained as
context.  The ideal target is tiled continuously, globally anisotropically
resampled to the CT lattice, assigned one gyroid symmetry and one periodic
phase, and rigidly registered once.  A bounded two-dimensional displacement
field (with l, rho, and z components) is then estimated at cell-centre control
nodes and smoothly interpolated across cell boundaries.

Both pre-field and post-field distances are retained.  The post-field residual
is a shape/correspondence residual and must not be confused with the total
manufacturing deviation; the fitted field itself is the estimated local warp.
"""

from __future__ import annotations

import csv
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from reproduction_paths import SEEDS
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import xs_ct_gyroid_allcell_protocol as protocol
import xs_ct_octet_unitcell_surface_deviation as core
from xs_ct_gyroid_cell_r06_c03_refine import register, rotation_matrix, subsample, symmetric_r2


TEST_ROOT = Path(__file__).parent.parent
SOURCE_ROOT = TEST_ROOT / "ct_gyroid_skeleton_manual_16x5_protocol"
GAPFREE_ROOT = SOURCE_ROOT / "symmetry90_gapfree_boundary_protocol"
SOURCE_RESULTS = GAPFREE_ROOT / "allcell_symmetry90_gapfree_results.csv"
OUTPUT_ROOT = TEST_ROOT / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_skeleton_smooth_displacement"

ROWS = 16
COLUMNS = 5
ANALYSIS_COLUMNS = (1, 2, 3)
CONTEXT_COLUMNS = (0, 4)
VOXEL_UM = 46.0
Y_STOP = 62
COMMON_GLOBAL_CUT = 18
ROTATION_K = 3
MAX_GLOBAL_POINTS = 32000
MAX_CELL_POINTS = 4500
MAX_PLOT_POINTS = 1700
MAX_CONTEXT_POINTS = 1000

# Smooth-field safeguards.  Three voxels is deliberately small relative to a
# roughly 50--56 voxel cell pitch but large enough to test the visible local
# offsets.  Candidate smoothing radii are screened, not assumed.
FIELD_MAX_MAGNITUDE_VOX = 3.0
FIELD_ITERATIONS = 4
FIELD_DAMPING = 0.65
SMOOTHING_SIGMAS = (0.0, 0.75, 1.25, 2.0)
ROBUST_CORRESPONDENCE_QUANTILE = 0.72
ROBUST_DISTANCE_CAP_VOX = 5.0
THICKNESS_ONSET_SEARCH_MAX = 14
THICKNESS_PROFILE_SIGMA = 0.8
THICKNESS_MIN_MATERIAL_FRACTION = 0.025
OUTER_BOUNDARY_SEARCH_OFFSETS = tuple(range(-6, 7))
OUTER_BOUNDARY_BAND_VOX = 10.0
OUTER_BOUNDARY_MIN_IMPROVEMENT_UM = 1.0
OUTER_BOUNDARY_MAX_CENTRAL_WORSENING_UM = 0.0


def evenly_spaced_indices(length: int, maximum: int) -> np.ndarray:
    if length <= maximum:
        return np.arange(length)
    return np.linspace(0, length - 1, maximum, dtype=int)


def small_rotation_starts() -> list[tuple[str, np.ndarray]]:
    # Copied from xs_ct_gyroid_sequential_ownership_boundary_phase_test.py.
    return [
        ("identity", np.eye(3)),
        ("tilt_l_-8", rotation_matrix(0, -8.0)),
        ("tilt_l_+8", rotation_matrix(0, 8.0)),
        ("tilt_z_-8", rotation_matrix(2, -8.0)),
        ("tilt_z_+8", rotation_matrix(2, 8.0)),
    ]


def load_source_rows() -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    if SOURCE_RESULTS.exists():
        with SOURCE_RESULTS.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    else:
        # The exploratory source folder is intentionally removed after final
        # consolidation. Reconstruct the same gap-free 16x5 boundary records
        # from the retained final cell table and saved field-node centers.
        final_root = SEEDS / OUTPUT_ROOT.name
        with (final_root / "final_cell_surface_deviation.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            central = list(csv.DictReader(stream))
        with (final_root / "smooth_displacement_field_nodes.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            nodes = list(csv.DictReader(stream))
        with (final_root / "outer_context_boundary_decisions.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            decisions = list(csv.DictReader(stream))
        with (final_root / "previous_sd_selected_cuts.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            old_cuts = {
                row["cell_id"]: row["old_sd_selected_cut_voxels"]
                for row in csv.DictReader(stream)
            }
        central_by_id = {record["cell_id"]: record for record in central}
        node_by_id = {
            f"cell_r{int(record['row']):02d}_c{int(record['column']):02d}": record
            for record in nodes
        }
        old_interface = {
            (int(record["row"]), record["edge"]): int(
                record["old_position_scanner_z_voxel"]
            )
            for record in decisions
        }
        rows = []
        for row in range(ROWS):
            c1 = central_by_id[f"cell_r{row:02d}_c01"]
            c2 = central_by_id[f"cell_r{row:02d}_c02"]
            c3 = central_by_id[f"cell_r{row:02d}_c03"]
            edge1 = int(c1["z_start_scanner_voxel"])
            edge4 = int(c3["z_stop_scanner_voxel"])
            center0 = float(node_by_id[f"cell_r{row:02d}_c00"]["z_center_scanner_voxel"])
            center4 = float(node_by_id[f"cell_r{row:02d}_c04"]["z_center_scanner_voxel"])
            # The node centers and final cell table encode refined ownership
            # faces. Target mapping, however, used the pre-refinement outer
            # interfaces; restore those two exact old positions here.
            z_edges = (
                int(round(2.0 * center0 - edge1)),
                old_interface[(row, "c00|c01")],
                int(c1["z_stop_scanner_voxel"]),
                int(c2["z_stop_scanner_voxel"]),
                old_interface[(row, "c04|c03")],
                int(round(2.0 * center4 - edge4)),
            )
            for column in range(COLUMNS):
                key = f"cell_r{row:02d}_c{column:02d}"
                rows.append(
                    {
                        "cell_id": key,
                        "row": str(row),
                        "column": str(column),
                        "z_start_scanner_approx_l": c1["l_start_scanner_voxel"],
                        "z_stop_scanner_approx_l": c1["l_stop_scanner_voxel"],
                        "x_start_scanner_approx_z": str(z_edges[column]),
                        "x_stop_scanner_approx_z": str(z_edges[column + 1]),
                        "cut_voxels": old_cuts[key],
                    }
                )
    if len(rows) != ROWS * COLUMNS:
        raise RuntimeError(f"Expected {ROWS*COLUMNS} source cells, found {len(rows)}")
    return rows, {row["cell_id"]: row for row in rows}


def build_edges(rows_by_id: dict[str, dict[str, str]]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    l_edges = np.asarray(
        [int(rows_by_id["cell_r00_c00"]["z_start_scanner_approx_l"])]
        + [int(rows_by_id[f"cell_r{row:02d}_c00"]["z_stop_scanner_approx_l"]) for row in range(ROWS)],
        dtype=int,
    )
    z_edges: dict[int, np.ndarray] = {}
    for row in range(ROWS):
        cells = [rows_by_id[f"cell_r{row:02d}_c{column:02d}"] for column in range(COLUMNS)]
        z_edges[row] = np.asarray(
            [int(cells[0]["x_start_scanner_approx_z"])]
            + [int(cell["x_stop_scanner_approx_z"]) for cell in cells],
            dtype=int,
        )
    if np.any(np.diff(l_edges) <= 0):
        raise RuntimeError("Longitudinal boundaries are not strictly increasing")
    return l_edges, z_edges


def material_onset_cut(profile: np.ndarray) -> tuple[int, int, float, float]:
    """Return the smallest stable material-supported beginning-side cut.

    The cut is intentionally one voxel before the detected onset so the first
    real surface layer is retained.  No surface-deviation term is used.
    """
    smooth = ndimage.gaussian_filter1d(
        profile.astype(float), sigma=THICKNESS_PROFILE_SIGMA, mode="nearest"
    )
    material_level = float(np.percentile(smooth[5:48], 65))
    threshold = max(THICKNESS_MIN_MATERIAL_FRACTION, 0.25 * material_level)
    onset = 0
    found = False
    for y in range(0, THICKNESS_ONSET_SEARCH_MAX + 1):
        window = smooth[y : y + 4]
        if (
            len(window) == 4
            and np.count_nonzero(window >= threshold) >= 3
            and float(np.mean(window)) >= threshold
        ):
            onset = y
            found = True
            break
    if not found:
        onset = THICKNESS_ONSET_SEARCH_MAX
    return max(0, onset - 1), onset, threshold, material_level


def select_thickness_cuts(
    segmented: np.ndarray,
    rows_by_id: dict[str, dict[str, str]],
    l_edges: np.ndarray,
    z_edges: dict[int, np.ndarray],
) -> list[dict[str, object]]:
    records = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            source = rows_by_id[cell_id]
            profile = np.mean(
                segmented[
                    l_edges[row] : l_edges[row + 1],
                    :Y_STOP,
                    z_edges[row][column] : z_edges[row][column + 1],
                ],
                axis=(0, 2),
            )
            new_cut, onset, threshold, material_level = material_onset_cut(profile)
            old_cut = int(source["cut_voxels"])
            source["old_sd_selected_cut_voxels"] = old_cut
            source["cut_voxels"] = new_cut
            source["material_onset_voxel"] = onset
            source["onset_threshold"] = threshold
            records.append(
                {
                    "cell_id": cell_id,
                    "row": row,
                    "column": column,
                    "old_sd_selected_cut_voxels": old_cut,
                    "corrected_material_onset_cut_voxels": new_cut,
                    "first_stable_material_voxel": onset,
                    "segmented_fraction_threshold": threshold,
                    "reference_material_fraction": material_level,
                    "additional_layers_preserved": old_cut - new_cut,
                    "selection_uses_surface_deviation": False,
                }
            )
    return records


def owner_labels(
    absolute_voxels: np.ndarray,
    l_edges: np.ndarray,
    z_edges: dict[int, np.ndarray],
) -> np.ndarray:
    labels = np.full(len(absolute_voxels), "outside", dtype="<U16")
    row_index = np.searchsorted(l_edges, absolute_voxels[:, 0], side="right") - 1
    for row in range(ROWS):
        row_ids = np.flatnonzero(row_index == row)
        if not len(row_ids):
            continue
        col_index = np.searchsorted(
            z_edges[row], absolute_voxels[row_ids, 2], side="right"
        ) - 1
        for column in range(COLUMNS):
            chosen = row_ids[col_index == column]
            labels[chosen] = f"cell_r{row:02d}_c{column:02d}"
    return labels


def continuous_target(ideal_target: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    oriented = np.rot90(ideal_target, k=ROTATION_K, axes=(0, 2))
    tiled = np.tile(oriented, (ROWS, 1, COLUMNS))
    return core._resize_mask(tiled, shape) >= 0.5


def target_lattice_coordinates(points_centered: np.ndarray, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    positive = points_centered + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    row_coordinate = np.clip(positive[:, 0] * ROWS / shape[0] - 0.5, 0.0, ROWS - 1.0)
    column_coordinate = np.clip(positive[:, 2] * COLUMNS / shape[2] - 0.5, 0.0, COLUMNS - 1.0)
    return row_coordinate, column_coordinate


def map_uniform_target_to_gapfree_grid(
    points_centered: np.ndarray,
    shape: tuple[int, int, int],
    l_edges: np.ndarray,
    z_edges: dict[int, np.ndarray],
) -> np.ndarray:
    """Map the regular tiled target continuously onto the optimized CT grid.

    Longitudinal cell pitches and the row-dependent transverse drift come from
    the gap-free ownership boundaries.  Transverse vertex positions are
    averaged at shared row faces and bilinearly interpolated, so this mapping
    itself introduces no cracks between target cells.
    """
    positive = points_centered + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    u = np.clip(positive[:, 0] * ROWS / shape[0], 0.0, ROWS - 1e-8)
    v = np.clip(positive[:, 2] * COLUMNS / shape[2], 0.0, COLUMNS - 1e-8)
    r0 = np.floor(u).astype(int); c0 = np.floor(v).astype(int)
    r1 = np.clip(r0 + 1, 0, ROWS); c1 = np.clip(c0 + 1, 0, COLUMNS)
    fr = u - r0; fc = v - c0

    vertex_z = np.zeros((ROWS + 1, COLUMNS + 1), dtype=float)
    vertex_z[0] = z_edges[0]
    vertex_z[-1] = z_edges[ROWS - 1]
    for edge in range(1, ROWS):
        vertex_z[edge] = 0.5 * (z_edges[edge - 1] + z_edges[edge])

    mapped_l_absolute = l_edges[r0] * (1.0 - fr) + l_edges[r1] * fr
    mapped_z_absolute = (
        vertex_z[r0, c0] * (1.0-fr) * (1.0-fc)
        + vertex_z[r1, c0] * fr * (1.0-fc)
        + vertex_z[r0, c1] * (1.0-fr) * fc
        + vertex_z[r1, c1] * fr * fc
    )
    mapped_positive = positive.copy()
    mapped_positive[:, 0] = mapped_l_absolute - l_edges[0]
    mapped_positive[:, 2] = mapped_z_absolute - min(int(values[0]) for values in z_edges.values())
    return mapped_positive - (np.asarray(shape, dtype=float) - 1.0) / 2.0


def uniform_target_labels(points_centered: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    positive = points_centered + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    rows = np.clip(np.floor(positive[:, 0] * ROWS / shape[0]).astype(int), 0, ROWS - 1)
    columns = np.clip(np.floor(positive[:, 2] * COLUMNS / shape[2]).astype(int), 0, COLUMNS - 1)
    return np.asarray([f"cell_r{row:02d}_c{column:02d}" for row, column in zip(rows, columns)])


def retained_by_cut(
    points_centered: np.ndarray,
    labels: np.ndarray,
    shape: tuple[int, int, int],
    source_by_id: dict[str, dict[str, str]],
) -> np.ndarray:
    y_positive = points_centered[:, 1] + (shape[1] - 1.0) / 2.0
    cuts = np.asarray(
        [int(source_by_id[label]["cut_voxels"]) if label in source_by_id else Y_STOP for label in labels]
    )
    return (y_positive >= cuts) & (y_positive < Y_STOP)


def analysis_id(cell_id: str) -> bool:
    return cell_id != "outside" and int(cell_id[-2:]) in ANALYSIS_COLUMNS


def cell_point_maps(points: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for row in range(ROWS):
        for column in ANALYSIS_COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            result[cell_id] = points[labels == cell_id]
    return result


def directional_arrays(actual: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(actual) < 3 or len(target) < 3:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    forward = cKDTree(target).query(actual, workers=-1)[0]
    reverse = cKDTree(actual).query(target, workers=-1)[0]
    return forward, reverse


def distribution(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return {key: float("nan") for key in ("mean", "std", "median", "p95", "maximum")}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(np.max(values)),
    }


def cell_metrics(actual: np.ndarray, target: np.ndarray) -> dict[str, float]:
    forward, reverse = directional_arrays(actual, target)
    if not len(forward) or not len(reverse):
        return {"ct_to_target_mean_um": float("nan"), "target_to_ct_mean_um": float("nan"), "bidirectional_mean_um": float("nan")}
    f_um, r_um = forward * VOXEL_UM, reverse * VOXEL_UM
    combined = np.concatenate((f_um, r_um))
    f_stats, r_stats, b_stats = distribution(f_um), distribution(r_um), distribution(combined)
    center = (np.sum(actual, axis=0) + np.sum(target, axis=0)) / (len(actual) + len(target))
    sst = float(np.sum((actual - center) ** 2) + np.sum((target - center) ** 2))
    r2 = 1.0 - float(np.sum(forward**2) + np.sum(reverse**2)) / max(sst, 1e-12)
    return {
        "ct_to_target_mean_um": f_stats["mean"],
        "ct_to_target_std_um": f_stats["std"],
        "ct_to_target_median_um": f_stats["median"],
        "ct_to_target_p95_um": f_stats["p95"],
        "target_to_ct_mean_um": r_stats["mean"],
        "target_to_ct_std_um": r_stats["std"],
        "target_to_ct_median_um": r_stats["median"],
        "target_to_ct_p95_um": r_stats["p95"],
        "bidirectional_mean_um": 0.5 * (f_stats["mean"] + r_stats["mean"]),
        "bidirectional_std_um": b_stats["std"],
        "bidirectional_median_um": b_stats["median"],
        "bidirectional_p95_um": b_stats["p95"],
        "ct_surface_within_92um": float(np.mean(f_um <= 92.0)),
        "target_surface_within_92um": float(np.mean(r_um <= 92.0)),
        "symmetric_geometric_r2": r2,
        "ct_points": int(len(actual)),
        "target_points": int(len(target)),
    }


def refine_outer_boundaries(
    actual_points: np.ndarray,
    actual_absolute: np.ndarray,
    target_cut_coordinates: np.ndarray,
    target_points: np.ndarray,
    target_absolute: np.ndarray,
    target_labels: np.ndarray,
    shape: tuple[int, int, int],
    source_by_id: dict[str, dict[str, str]],
    l_edges: np.ndarray,
    z_edges: dict[int, np.ndarray],
) -> tuple[dict[int, np.ndarray], list[dict[str, object]], list[dict[str, object]]]:
    """Use outer cells only as local evidence at the 0|1 and 3|4 faces.

    Missing interiors of damaged columns 0/4 never enter the objective.  The
    central cell's complete metric is a guardrail: an outer-assisted move is
    forbidden if it worsens that central cell at all.  Both cells' boundary
    bands must also improve.
    """
    refined = {row: values.copy() for row, values in z_edges.items()}
    target_keep = retained_by_cut(target_cut_coordinates, target_labels, shape, source_by_id)
    retained_target = target_points[target_keep]
    retained_target_absolute = target_absolute[target_keep]
    retained_target_labels = target_labels[target_keep]
    history: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []

    for row in range(ROWS):
        for edge, outer_column, central_column in ((1, 0, 1), (4, 4, 3)):
            original = int(refined[row][edge])
            outer_id = f"cell_r{row:02d}_c{outer_column:02d}"
            central_id = f"cell_r{row:02d}_c{central_column:02d}"
            candidates = []
            for offset in OUTER_BOUNDARY_SEARCH_OFFSETS:
                position = original + offset
                trial_edges = {key: values.copy() for key, values in refined.items()}
                trial_edges[row][edge] = position
                if np.min(np.diff(trial_edges[row])) < 35:
                    continue
                labels = owner_labels(actual_absolute, l_edges, trial_edges)
                keep = retained_by_cut(actual_points, labels, shape, source_by_id)
                ap, aa, al = actual_points[keep], actual_absolute[keep], labels[keep]

                pair_metrics = []
                for cell_id in (outer_id, central_id):
                    actual_band = ap[(al == cell_id) & (np.abs(aa[:, 2] - position) <= OUTER_BOUNDARY_BAND_VOX)]
                    target_band = retained_target[
                        (retained_target_labels == cell_id)
                        & (np.abs(retained_target_absolute[:, 2] - position) <= OUTER_BOUNDARY_BAND_VOX)
                    ]
                    pair_metrics.append(cell_metrics(actual_band, target_band))
                outer_band = float(pair_metrics[0]["bidirectional_mean_um"])
                central_band = float(pair_metrics[1]["bidirectional_mean_um"])
                boundary_objective = float(np.nanmean((outer_band, central_band)))
                central_actual = ap[al == central_id]
                central_target = retained_target[retained_target_labels == central_id]
                central_full = cell_metrics(central_actual, central_target)["bidirectional_mean_um"]
                candidates.append((offset, position, boundary_objective, central_full, outer_band, central_band))

            baseline = next(candidate for candidate in candidates if candidate[0] == 0)
            eligible = [
                candidate for candidate in candidates
                if candidate[2] <= baseline[2] - OUTER_BOUNDARY_MIN_IMPROVEMENT_UM
                and candidate[3] <= baseline[3] + OUTER_BOUNDARY_MAX_CENTRAL_WORSENING_UM
                and candidate[4] <= baseline[4]
                and candidate[5] <= baseline[5]
            ]
            selected = min(eligible, key=lambda item: item[2]) if eligible else baseline
            refined[row][edge] = selected[1]
            decisions.append({
                "row": row, "edge": f"c{outer_column:02d}|c{central_column:02d}",
                "outer_context_cell": outer_id, "reported_central_cell": central_id,
                "old_position_scanner_z_voxel": original,
                "new_position_scanner_z_voxel": selected[1], "shift_voxels": selected[0],
                "boundary_band_objective_before_um": baseline[2],
                "boundary_band_objective_after_um": selected[2],
                "outer_band_before_um": baseline[4], "outer_band_after_um": selected[4],
                "central_band_before_um": baseline[5], "central_band_after_um": selected[5],
                "central_full_bidirectional_before_um": baseline[3],
                "central_full_bidirectional_after_um": selected[3],
            })
            for candidate in candidates:
                history.append({
                    "row": row, "edge": f"c{outer_column:02d}|c{central_column:02d}",
                    "candidate_position_scanner_z_voxel": candidate[1], "shift_voxels": candidate[0],
                    "boundary_band_bidirectional_um": candidate[2],
                    "outer_band_bidirectional_um": candidate[4],
                    "central_band_bidirectional_um": candidate[5],
                    "central_full_bidirectional_um": candidate[3],
                    "selected": candidate[1] == selected[1],
                })
            print(
                f"outer boundary r{row:02d} c{outer_column}|c{central_column}: "
                f"{original}->{selected[1]}, band bi {baseline[2]:.1f}->{selected[2]:.1f} um",
                flush=True,
            )
    return refined, history, decisions


def interpolate_field(field: np.ndarray, row_coordinate: np.ndarray, column_coordinate: np.ndarray) -> np.ndarray:
    r0 = np.floor(row_coordinate).astype(int)
    c0 = np.floor(column_coordinate).astype(int)
    r1 = np.clip(r0 + 1, 0, ROWS - 1)
    c1 = np.clip(c0 + 1, 0, COLUMNS - 1)
    fr = (row_coordinate - r0)[:, None]
    fc = (column_coordinate - c0)[:, None]
    return (
        field[r0, c0] * (1.0 - fr) * (1.0 - fc)
        + field[r1, c0] * fr * (1.0 - fc)
        + field[r0, c1] * (1.0 - fr) * fc
        + field[r1, c1] * fr * fc
    )


def robust_cell_residual(actual: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, int]:
    if len(actual) < 30 or len(target) < 30:
        return np.zeros(3), 0.0, 0
    ai = evenly_spaced_indices(len(actual), MAX_CELL_POINTS)
    ti = evenly_spaced_indices(len(target), MAX_CELL_POINTS)
    a, t = actual[ai], target[ti]

    tree_a = cKDTree(a)
    distances_t, nearest_a = tree_a.query(t, workers=-1)
    limit_t = min(ROBUST_DISTANCE_CAP_VOX, float(np.quantile(distances_t, ROBUST_CORRESPONDENCE_QUANTILE)))
    keep_t = distances_t <= limit_t
    vectors_t = a[nearest_a[keep_t]] - t[keep_t]

    tree_t = cKDTree(t)
    distances_a, nearest_t = tree_t.query(a, workers=-1)
    limit_a = min(ROBUST_DISTANCE_CAP_VOX, float(np.quantile(distances_a, ROBUST_CORRESPONDENCE_QUANTILE)))
    keep_a = distances_a <= limit_a
    vectors_a = a[keep_a] - t[nearest_t[keep_a]]
    vectors = np.vstack((vectors_t, vectors_a))
    if len(vectors) < 30:
        return np.zeros(3), 0.0, int(len(vectors))
    median = np.median(vectors, axis=0)
    radial = np.linalg.norm(vectors - median, axis=1)
    mad = float(np.median(radial))
    keep = radial <= max(0.75, 2.5 * mad)
    estimate = np.median(vectors[keep], axis=0)
    confidence = min(1.0, len(vectors[keep]) / 800.0) / (1.0 + mad)
    return estimate, confidence, int(np.count_nonzero(keep))


def smooth_observations(observations: np.ndarray, weights: np.ndarray, sigma: float) -> np.ndarray:
    weighted = np.zeros_like(observations)
    for axis in range(3):
        if sigma == 0.0:
            numerator = observations[:, :, axis] * weights
            denominator = weights.copy()
        else:
            numerator = ndimage.gaussian_filter(observations[:, :, axis] * weights, sigma=sigma, mode="nearest")
            denominator = ndimage.gaussian_filter(weights, sigma=sigma, mode="nearest")
        weighted[:, :, axis] = numerator / np.maximum(denominator, 1e-6)

    # The broken edge columns may inform continuity but cannot pull the central
    # fit strongly.  Extend the nearest reliable column smoothly into them.
    weighted[:, 0] = weighted[:, 1]
    weighted[:, 4] = weighted[:, 3]
    return weighted


def clamp_field(field: np.ndarray) -> np.ndarray:
    magnitudes = np.linalg.norm(field, axis=2)
    factors = np.minimum(1.0, FIELD_MAX_MAGNITUDE_VOX / np.maximum(magnitudes, 1e-12))
    return field * factors[:, :, None]


def field_roughness(field: np.ndarray) -> float:
    differences = np.concatenate(
        (np.diff(field, axis=0).reshape(-1, 3), np.diff(field, axis=1).reshape(-1, 3)), axis=0
    )
    return float(np.sqrt(np.mean(np.sum(differences**2, axis=1))))


def evaluate_maps(actual_by_id: dict[str, np.ndarray], target_by_id: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {cell_id: cell_metrics(actual_by_id[cell_id], target_by_id[cell_id]) for cell_id in sorted(actual_by_id)}


def mean_metric(metrics: dict[str, dict[str, float]], field: str = "bidirectional_mean_um") -> float:
    values = np.asarray([row[field] for row in metrics.values()], dtype=float)
    return float(np.nanmean(values))


def fit_smooth_field(
    actual_by_id: dict[str, np.ndarray],
    base_target: np.ndarray,
    target_labels: np.ndarray,
    row_coordinate: np.ndarray,
    column_coordinate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]], dict[str, dict[str, float]]]:
    baseline_by_id = cell_point_maps(base_target, target_labels)
    baseline_metrics = evaluate_maps(actual_by_id, baseline_by_id)
    baseline_values = np.asarray([baseline_metrics[key]["bidirectional_mean_um"] for key in sorted(baseline_metrics)])
    trials = []

    for sigma in SMOOTHING_SIGMAS:
        field = np.zeros((ROWS, COLUMNS, 3), dtype=float)
        history = []
        for iteration in range(FIELD_ITERATIONS):
            current = base_target + interpolate_field(field, row_coordinate, column_coordinate)
            current_by_id = cell_point_maps(current, target_labels)
            observations = np.zeros_like(field)
            weights = np.zeros((ROWS, COLUMNS), dtype=float)
            correspondence_count = 0
            for row in range(ROWS):
                for column in ANALYSIS_COLUMNS:
                    cell_id = f"cell_r{row:02d}_c{column:02d}"
                    residual, confidence, count = robust_cell_residual(actual_by_id[cell_id], current_by_id[cell_id])
                    observations[row, column] = residual
                    weights[row, column] = confidence
                    correspondence_count += count
            increment = smooth_observations(observations, weights, sigma)
            field = clamp_field(field + FIELD_DAMPING * increment)
            current = base_target + interpolate_field(field, row_coordinate, column_coordinate)
            metrics = evaluate_maps(actual_by_id, cell_point_maps(current, target_labels))
            history.append(
                {
                    "sigma_cells": sigma,
                    "iteration": iteration + 1,
                    "mean_bidirectional_um": mean_metric(metrics),
                    "field_rms_vox": float(np.sqrt(np.mean(np.sum(field[:, 1:4] ** 2, axis=2)))),
                    "field_max_vox": float(np.max(np.linalg.norm(field[:, 1:4], axis=2))),
                    "field_roughness_vox": field_roughness(field),
                    "robust_correspondences": correspondence_count,
                }
            )
        deformed = base_target + interpolate_field(field, row_coordinate, column_coordinate)
        metrics = evaluate_maps(actual_by_id, cell_point_maps(deformed, target_labels))
        values = np.asarray([metrics[key]["bidirectional_mean_um"] for key in sorted(metrics)])
        worsening = values - baseline_values
        roughness_um = field_roughness(field) * VOXEL_UM
        # Favor lower residual, but penalize a field that sacrifices multiple
        # cells or changes abruptly between neighboring control nodes.
        score = (
            float(np.mean(values))
            + 2.0 * max(0.0, float(np.percentile(worsening, 90)) - 0.5 * VOXEL_UM)
            + 0.08 * roughness_um
        )
        trials.append((score, sigma, field, deformed, history, metrics))
        print(
            f"field sigma={sigma:.2f}: bi={np.mean(values):.1f} um, "
            f"p90 worsening={np.percentile(worsening,90):+.1f} um, rough={roughness_um:.1f} um",
            flush=True,
        )

    # sigma=0 is retained as a diagnostic, but the final result must be
    # neighbor-smoothed because the requested model is a coherent local field,
    # not 48 unrelated translations joined only by interpolation.
    smooth_trials = [item for item in trials if item[1] > 0.0]
    score, sigma, field, deformed, history, metrics = min(smooth_trials, key=lambda item: item[0])
    screen = [
        {
            "sigma_cells": item[1],
            "selection_score": item[0],
            "mean_bidirectional_um": mean_metric(item[5]),
            "field_rms_um": float(np.sqrt(np.mean(np.sum(item[2][:, 1:4] ** 2, axis=2)))) * VOXEL_UM,
            "field_max_um": float(np.max(np.linalg.norm(item[2][:, 1:4], axis=2))) * VOXEL_UM,
            "selected": item[1] == sigma,
        }
        for item in trials
    ]
    print(f"selected smooth-field sigma={sigma:.2f} cells, score={score:.1f}", flush=True)
    return field, deformed, screen, metrics


def classify(metrics: dict[str, float], material_ratio: float) -> tuple[str, str]:
    q = protocol.QC
    reasons: list[str] = []
    if not q["material_ratio_min"] <= material_ratio <= q["material_ratio_max"]:
        reasons.append("material_ratio_outside_0.70_to_3.00")
    if metrics["symmetric_geometric_r2"] < q["symmetric_geometric_r2_min"]:
        reasons.append("r2_below_0.88")
    if metrics["target_to_ct_mean_um"] > q["target_to_ct_mean_um_max"]:
        reasons.append("target_to_ct_above_145um")
    if metrics["ct_to_target_mean_um"] > q["ct_to_target_mean_um_max"]:
        reasons.append("ct_to_target_above_270um")
    if metrics["bidirectional_mean_um"] > q["bidirectional_mean_um_max"]:
        reasons.append("bidirectional_above_185um")
    if metrics["target_surface_within_92um"] < q["target_surface_within_92um_min"]:
        reasons.append("target_coverage_below_0.45")
    if metrics["ct_surface_within_92um"] < q["ct_surface_within_92um_min"]:
        reasons.append("ct_coverage_below_0.20")
    if not reasons:
        return "accepted", ""
    severe = {"r2_below_0.88"}
    return ("rejected" if severe.intersection(reasons) or len(reasons) >= 4 else "review"), ";".join(reasons)


def save_field_csv(field: np.ndarray, l_edges: np.ndarray, z_edges: dict[int, np.ndarray]) -> Path:
    destination = OUTPUT_ROOT / "smooth_displacement_field_nodes.csv"
    rows = []
    for row in range(ROWS):
        l_center = 0.5 * (l_edges[row] + l_edges[row + 1])
        for column in range(COLUMNS):
            z_center = 0.5 * (z_edges[row][column] + z_edges[row][column + 1])
            d = field[row, column]
            rows.append(
                {
                    "row": row,
                    "column": column,
                    "l_center_scanner_voxel": l_center,
                    "z_center_scanner_voxel": z_center,
                    "d_l_vox": d[0], "d_rho_vox": d[1], "d_z_vox": d[2],
                    "d_l_um": d[0] * VOXEL_UM, "d_rho_um": d[1] * VOXEL_UM, "d_z_um": d[2] * VOXEL_UM,
                    "magnitude_um": float(np.linalg.norm(d)) * VOXEL_UM,
                    "analysis_column": column in ANALYSIS_COLUMNS,
                }
            )
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return destination


def save_figures(result_rows: list[dict[str, object]], field: np.ndarray) -> tuple[Path, Path]:
    shape = (ROWS, len(ANALYSIS_COLUMNS))
    baseline = np.full(shape, np.nan); final = np.full(shape, np.nan)
    statuses = np.zeros(shape)
    status_number = {"rejected": 0, "review": 1, "accepted": 2}
    for item in result_rows:
        r, c = int(item["row"]), int(item["column"]) - 1
        baseline[r, c] = float(item["baseline_bidirectional_mean_um"])
        final[r, c] = float(item["bidirectional_mean_um"])
        statuses[r, c] = status_number[str(item["status"])]

    figure, axes = plt.subplots(1, 4, figsize=(18, 9), constrained_layout=True)
    panels = ((baseline, "Before smooth field (um)"), (final, "After smooth field (um)"), (baseline-final, "Improvement (um)"))
    for axis, (values, title) in zip(axes[:3], panels):
        image = axis.imshow(values, aspect="auto", cmap="magma" if "Improvement" not in title else "coolwarm")
        for r in range(ROWS):
            for c in range(3):
                axis.text(c, r, f"{values[r,c]:.0f}", ha="center", va="center", color="white", fontsize=7)
        axis.set_title(title); axis.set_xticks(range(3), ANALYSIS_COLUMNS); axis.set_xlabel("column z"); axis.set_ylabel("row l")
        figure.colorbar(image, ax=axis, shrink=0.65)
    from matplotlib.colors import ListedColormap
    axes[3].imshow(statuses, aspect="auto", cmap=ListedColormap(["#bd3b32", "#d99a2b", "#2e9d57"]), vmin=0, vmax=2)
    letters = {0: "X", 1: "R", 2: "A"}
    for r in range(ROWS):
        for c in range(3):
            axes[3].text(c, r, letters[int(statuses[r,c])], ha="center", va="center", color="white")
    axes[3].set_title("Final QC"); axes[3].set_xticks(range(3), ANALYSIS_COLUMNS); axes[3].set_xlabel("column z"); axes[3].set_ylabel("row l")
    figure.suptitle("Gyroid skeleton final central-column analysis")
    overview = OUTPUT_ROOT / "final_analysis_overview.png"
    figure.savefig(overview, dpi=230, bbox_inches="tight"); plt.close(figure)

    fig, axes = plt.subplots(1, 4, figsize=(19, 7), constrained_layout=True)
    names = ((0, "d_l"), (1, "d_rho"), (2, "d_z"))
    extent = [0.5, 3.5, ROWS-0.5, -0.5]
    for axis, (component, name) in zip(axes[:3], names):
        values = field[:, 1:4, component] * VOXEL_UM
        vmax = max(1.0, float(np.max(np.abs(values))))
        im = axis.imshow(values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax, extent=extent)
        axis.set_title(f"{name} (um)"); axis.set_xlabel("column z"); axis.set_ylabel("row l")
        fig.colorbar(im, ax=axis, shrink=0.7)
    magnitudes = np.linalg.norm(field[:, 1:4], axis=2) * VOXEL_UM
    im = axes[3].imshow(magnitudes, aspect="auto", cmap="viridis", extent=extent)
    axes[3].quiver(
        np.tile(np.arange(1,4), (ROWS,1)), np.tile(np.arange(ROWS)[:,None], (1,3)),
        field[:,1:4,2], -field[:,1:4,0], color="white", angles="xy", scale_units="xy", scale=1.0, width=.006,
    )
    axes[3].set_title("Field magnitude + in-plane vector"); axes[3].set_xlabel("column z"); axes[3].set_ylabel("row l")
    fig.colorbar(im, ax=axes[3], shrink=0.7)
    field_png = OUTPUT_ROOT / "smooth_displacement_field.png"
    fig.savefig(field_png, dpi=230, bbox_inches="tight"); plt.close(fig)
    return overview, field_png


def javascript_points(points: np.ndarray, maximum: int) -> list[list[float]]:
    selected = points[evenly_spaced_indices(len(points), maximum)]
    return selected[:, [2, 1, 0]].round(2).tolist()


def save_interactive(
    rows_by_id: dict[str, dict[str, str]],
    actual_by_id: dict[str, np.ndarray],
    base_by_id: dict[str, np.ndarray],
    final_by_id: dict[str, np.ndarray],
    all_actual: np.ndarray,
    all_actual_labels: np.ndarray,
    result_rows: list[dict[str, object]],
    excluded_thickness_actual: np.ndarray | None = None,
    excluded_thickness_labels: np.ndarray | None = None,
) -> tuple[Path, Path]:
    result_by_id = {str(row["cell_id"]): row for row in result_rows}
    payload = []
    for row in range(ROWS):
        for column in ANALYSIS_COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            source = rows_by_id[cell_id]
            low_l, high_l = int(source["z_start_scanner_approx_l"]), int(source["z_stop_scanner_approx_l"])
            low_z, high_z = int(source["x_start_scanner_approx_z"]), int(source["x_stop_scanner_approx_z"])
            # Context consists of neighboring owned CT points, not synthetic geometry.
            context_ids = [cell_id]
            for rr in range(max(0,row-1), min(ROWS,row+2)):
                for cc in range(max(0,column-1), min(COLUMNS,column+2)):
                    if rr != row or cc != column:
                        context_ids.append(f"cell_r{rr:02d}_c{cc:02d}")
            context = all_actual[np.isin(all_actual_labels, context_ids)]
            center = np.asarray(((low_l+high_l)/2, (int(source["cut_voxels"])+Y_STOP)/2, (low_z+high_z)/2), dtype=float)
            # all point sets are local to the global ROI.  A common cell-centred
            # display shift is only for visualization and does not affect metrics.
            roi_origin = np.asarray((int(rows_by_id["cell_r00_c00"]["z_start_scanner_approx_l"]), 0, min(int(v["x_start_scanner_approx_z"]) for v in rows_by_id.values())), dtype=float)
            display_center = center - roi_origin
            result = result_by_id[cell_id]
            payload.append({
                "id": cell_id, "status": result["status"], "reasons": result["qc_reasons"],
                "before": float(result["baseline_bidirectional_mean_um"]), "after": float(result["bidirectional_mean_um"]),
                "ctt": float(result["ct_to_target_mean_um"]), "ttc": float(result["target_to_ct_mean_um"]),
                "r2": float(result["symmetric_geometric_r2"]),
                "cut": int(result["cut_voxels"]), "oldcut": int(result["old_sd_selected_cut_voxels"]),
                "ct": javascript_points(actual_by_id[cell_id]-display_center, MAX_PLOT_POINTS),
                "base": javascript_points(base_by_id[cell_id]-display_center, MAX_PLOT_POINTS),
                "final": javascript_points(final_by_id[cell_id]-display_center, MAX_PLOT_POINTS),
                "context": javascript_points(context-display_center, MAX_CONTEXT_POINTS),
            })
    data = json.dumps(payload, separators=(",", ":"))
    html = f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Final gyroid smooth-field fits</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Final gyroid · columns 1–3 · smooth continuous field</b><select id='cell'></select><label><input id='context' type='checkbox' checked> gray uncut raw CT (cell + neighbors)</label><label><input id='base' type='checkbox'> orange pre-field target</label><span id='stats'></span></header><div id='plot'></div><script>const cells={data};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`${{c.id}} (${{c.status}})`;picker.appendChild(o)}});function tr(p,n,c,s,o){{return{{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}function render(){{const c=cells[+picker.value],t=[];if(document.getElementById('context').checked)t.push(tr(c.context,'uncut raw CT context','#a6a6a6',1.5,.30));t.push(tr(c.ct,'retained owned CT','#00ccec',2,.52));if(document.getElementById('base').checked)t.push(tr(c.base,'pre-field target','#ff8c24',1.8,.34));t.push(tr(c.final,'smooth-field target','#ef4fff',2,.52));document.getElementById('stats').textContent=`${{c.status}} | cut ${{c.oldcut}}→${{c.cut}} vox | bi ${{c.before.toFixed(1)}}→${{c.after.toFixed(1)}} µm | CT→T ${{c.ctt.toFixed(1)}} | T→CT ${{c.ttc.toFixed(1)}} | R² ${{c.r2.toFixed(3)}}`;Plotly.react('plot',t,{{margin:{{l:0,r:0,t:0,b:0}},paper_bgcolor:'#11151a',font:{{color:'#eee'}},scene:{{aspectmode:'data',dragmode:'orbit',xaxis:{{title:'z / transverse (µm)'}},yaxis:{{title:'rho / thickness (µm)'}},zaxis:{{title:'l / longitudinal (µm)'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;document.getElementById('context').onchange=render;document.getElementById('base').onchange=render;render();</script></body></html>"""
    per_cell = OUTPUT_ROOT / "final_analysis_per_cell_interactive_3d.html"
    per_cell.write_text(html, encoding="utf-8")

    central_ids = [f"cell_r{r:02d}_c{c:02d}" for r in range(ROWS) for c in ANALYSIS_COLUMNS]
    actual = np.vstack([actual_by_id[cell_id] for cell_id in central_ids])
    base = np.vstack([base_by_id[cell_id] for cell_id in central_ids])
    final = np.vstack([final_by_id[cell_id] for cell_id in central_ids])
    context_ids = [f"cell_r{r:02d}_c{c:02d}" for r in range(ROWS) for c in range(COLUMNS)]
    uncut_context = all_actual[np.isin(all_actual_labels, context_ids)]
    if excluded_thickness_actual is None or excluded_thickness_labels is None:
        excluded_context = np.empty((0, 3), dtype=float)
    else:
        excluded_context = excluded_thickness_actual[
            np.isin(excluded_thickness_labels, context_ids)
        ]
    g = json.dumps(javascript_points(uncut_context, 14000), separators=(",", ":"))
    h = json.dumps(javascript_points(excluded_context, 10000), separators=(",", ":"))
    a = json.dumps(javascript_points(actual, 10000), separators=(",", ":")); b = json.dumps(javascript_points(base, 10000), separators=(",", ":")); f = json.dumps(javascript_points(final, 10000), separators=(",", ":"))
    neighborhood = OUTPUT_ROOT / "final_analysis_full_central_columns_interactive_3d.html"
    neighborhood.write_text(f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body,#plot{{height:100%;margin:0;background:#111;color:#eee}}#info{{position:fixed;z-index:3;left:8px;top:8px;padding:8px 10px;background:#20262ddd;font:14px Arial;border-radius:4px}}</style></head><body><div id='info'>Gray: CT slices 0–{Y_STOP-1} · Yellow: excluded slices {Y_STOP}–62 · Cyan: retained CT columns 1–3 · Orange/Magenta: target</div><div id='plot'></div><script>const g={g},h={h},a={a},b={b},f={f};function t(p,n,c,o,s=1.5){{return{{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}Plotly.newPlot('plot',[t(g,'CT rho 0–{Y_STOP-1}','#a6a6a6',.16,1.25),t(h,'excluded CT rho {Y_STOP}–62','#e0b52f',.28,1.55),t(a,'retained central CT','#00ccec',.40,1.6),t(b,'pre-field target','#ff8c24',.20,1.45),t(f,'smooth-field target','#ef4fff',.38,1.6)],{{paper_bgcolor:'#111',font:{{color:'#eee'}},margin:{{l:0,r:0,t:0,b:0}},legend:{{x:.01,y:.90}},scene:{{aspectmode:'data',xaxis:{{title:'z / transverse'}},yaxis:{{title:'rho / thickness'}},zaxis:{{title:'l / longitudinal'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}});</script></body></html>""", encoding="utf-8")
    return per_cell, neighborhood


def write_openxml_docx(summary: dict[str, object]) -> Path:
    """Write a dependency-free Word document using the OpenXML container."""
    aggregate = summary["aggregate"]
    sections = [
        ("Final gyroid-skeleton unit-cell analysis", "Smooth neighbor-constrained displacement-field registration for CT columns 1–3."),
        ("1. Input data and axes", "Inputs are 5-mini_vol_crop.tif and target_unitcell.npy. Scanner (Z,Y,X) maps approximately to physical (l,rho,z): longitudinal, thickness, and transverse. Voxel length is 46 µm."),
        ("2. Segmentation", f"The full CT uses one calibration-derived raw threshold of {protocol.FIXED_RAW_THRESHOLD:.1f}. No per-cell threshold optimization is performed."),
        ("3. Population", "The manual lattice has 16 rows by 5 columns. Columns 1, 2, and 3 (48 cells) are reported. Broken columns 0 and 4 remain boundary/context support only."),
        ("4. Gap-free extraction and outer-neighbor evidence", f"The manually picked unit-cell centers establish the 16-by-5 lattice and the approximate location of every cell. Initial shared boundaries are placed between neighboring manual centers, then refined by jointly evaluating the surface deviation of the cells on both sides. The resulting optimized half-open ownership boxes are reused here: every CT surface point has exactly one owner, and adjacent cells share one face without gaps, overlaps, omitted points, or duplicated points. Columns 0 and 4 are treated as nuisance neighbors: only evidence within {OUTER_BOUNDARY_BAND_VOX:.0f} voxels of the c0|c1 and c3|c4 faces is used to re-screen those boundaries. Their damaged interiors never enter the boundary objective or final statistics."),
        ("5. Thickness truncation", f"Thickness truncation is handled separately at the two rho sides. (1) Beginning side: a local segmented-material profile is evaluated independently for every unit cell. The first stable material layer is detected and one preceding safety voxel is retained; surface deviation is not used. The user supplies the maximum allowed onset-search depth, currently voxels 0–{THICKNESS_ONSET_SEARCH_MAX}; within that user-specified range, the individual cut is detected automatically rather than manually entered. The resulting beginning-side cuts for the 48 reported central cells currently range from 0 to 12 voxels. (2) Opposite/tape side: one global cutoff is supplied by the user and shared by every cell. The current analysis retains slices 0–{Y_STOP-1} and excludes slice {Y_STOP}–62 as presumed tape/substrate. The separate viewers that omit slice 61 or slices 60–61 are display-only comparisons and do not change the reported analysis."),
        ("6. Continuous target and grid mapping", "The 65-cubed ideal cell receives the established 90-degree gyroid symmetry, is tiled 16 by 1 by 5, and is globally resampled. A continuous bilinear mapping places it on the optimized, locally varying cell boundary grid; this accounts for varying pitch without cracking neighboring target cells."),
        ("7. Phase and rigid registration", "One periodic phase is fitted along l and z while rho is locked. One robust rigid rotation and translation is then shared by the full central-column target."),
        ("8. Smooth displacement field", f"A three-component field (d_l,d_rho,d_z) is estimated at cell-centre controls. Bidirectional correspondences are robustly trimmed, smoothing radii {SMOOTHING_SIGMAS} cells are screened, and sigma=0 is diagnostic only. Bilinear interpolation makes displacement continuous at cell boundaries. Magnitude is capped at {FIELD_MAX_MAGNITUDE_VOX:.1f} voxels ({FIELD_MAX_MAGNITUDE_VOX*VOXEL_UM:.0f} µm)."),
        ("9. Selection safeguard", "The selected field minimizes mean bidirectional residual while penalizing abrupt neighbor changes and cells worsened by more than half a CT voxel. Pre-field values remain beside post-field results."),
        ("10. Surface-deviation definitions", "CT-to-target is the nearest-target distance for each CT surface point. Target-to-CT is the nearest-CT distance for each target point and is sensitive to missing features. Bidirectional SD is half the two directional means. Mean, standard deviation, median, and 95th percentile are reported."),
        ("11. R-squared and coverage", "Symmetric geometric R-squared uses squared residuals in both directions normalized by the combined coordinate sum of squares about the shared centroid. Coverage is the fraction within 92 µm, two CT voxels."),
        ("12. QC", "Gates are target-to-CT mean at most 145 µm, CT-to-target mean at most 270 µm, bidirectional mean at most 185 µm, target coverage at least 0.45, CT coverage at least 0.20, R-squared at least 0.88, and material ratio 0.70–3.00. The evidence-based cut itself is not a QC failure."),
        ("13. Interpretation", "The pre-field result contains coherent warp plus local surface error. Field magnitude is the estimated coherent local warp. Post-field SD is only the remaining shape/correspondence residual and must not be quoted alone as total manufacturing error."),
        ("Aggregate result", f"Analyzed {summary['cells_analyzed']} cells. Pre-field bidirectional mean: {aggregate['baseline_bidirectional_mean_um']:.1f} µm. Post-field CT-to-target: {aggregate['ct_to_target_mean_um']:.1f} µm; target-to-CT: {aggregate['target_to_ct_mean_um']:.1f} µm; bidirectional: {aggregate['bidirectional_mean_um']:.1f} µm. Mean improvement: {aggregate['mean_bidirectional_improvement_um']:.1f} µm. Field RMS/max: {summary['smooth_field']['rms_magnitude_um']:.1f}/{summary['smooth_field']['maximum_magnitude_um']:.1f} µm."),
        ("Output files", "See final_cell_surface_deviation.csv, corrected_thickness_cut_selection.csv, outer_context_boundary_screen.csv, outer_context_boundary_decisions.csv, smooth_displacement_field_nodes.csv, smooth_field_parameter_screen.csv, final_analysis_overview.png, smooth_displacement_field.png, final_analysis_per_cell_interactive_3d.html, final_analysis_full_central_columns_interactive_3d.html, and final_summary.json in this folder."),
    ]
    paragraphs = []
    for heading, body in sections:
        paragraphs.append(
            f"<w:p><w:r><w:rPr><w:b/><w:sz w:val='28'/></w:rPr><w:t>{escape(heading)}</w:t></w:r></w:p>"
        )
        paragraphs.append(f"<w:p><w:r><w:t>{escape(body)}</w:t></w:r></w:p>")
    document_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body>""" + "".join(paragraphs) + "<w:sectPr><w:pgSz w:w='12240' w:h='15840'/><w:pgMar w:top='1080' w:right='1080' w:bottom='1080' w:left='1080'/></w:sectPr></w:body></w:document>"
    content_types = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>"""
    rels = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>"""
    destination = OUTPUT_ROOT / "final_analysis_complete_procedure.docx"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document_xml)
    return destination


def write_docx(
    summary: dict[str, object],
    result_rows: list[dict[str, object]],
    overview: Path,
    field_png: Path,
) -> Path:
    try:
        from docx import Document
        from docx.shared import Inches, Pt
    except ModuleNotFoundError:
        return write_openxml_docx(summary)

    document = Document()
    styles = document.styles
    styles["Normal"].font.name = "Arial"; styles["Normal"].font.size = Pt(10)
    document.add_heading("Final gyroid-skeleton unit-cell analysis", 0)
    document.add_paragraph("Smooth neighbor-constrained displacement-field registration for CT columns 1–3")
    document.add_paragraph(
        "This document records the complete computational procedure and its safeguards. "
        "It distinguishes physical deformation absorbed by the fitted field from the residual surface mismatch remaining after that field."
    )

    steps = [
        ("1. Input data and coordinate system", "The raw CT is 5-mini_vol_crop.tif and the ideal reference is target_unitcell.npy. Scanner array axes (Z,Y,X) are interpreted as physical (l,rho,z): longitudinal, thickness, and transverse. The CT voxel length is 46 µm."),
        ("2. Segmentation", f"The complete CT is segmented with one fixed raw intensity threshold, {protocol.FIXED_RAW_THRESHOLD:.1f}. The threshold is inherited from the calibration cell and is not screened separately for individual cells."),
        ("3. Manual lattice and analysis population", "The manually annotated print lattice contains 16 rows by 5 columns. Columns 1, 2, and 3 (48 cells) form the reported analysis population. Broken edge columns 0 and 4 remain available for visual context and boundary support but are not included in summary statistics."),
        ("4. Gap-free ownership boundaries", f"The manually picked unit-cell centers establish the 16-by-5 lattice and the approximate location of every cell. Initial shared boundaries are placed between neighboring manual centers, then refined by jointly evaluating the surface deviation of the cells on both sides. The resulting optimized half-open ownership boxes are reused here: every CT surface point has exactly one owner, and adjacent cells share one face without gaps, overlaps, omitted points, or duplicated points. Columns 0 and 4 are nuisance neighbors: only surface evidence within {OUTER_BOUNDARY_BAND_VOX:.0f} voxels of the c0|c1 and c3|c4 faces re-screens those interfaces. Their damaged interiors do not enter the objective or final statistics."),
        ("5. Thickness truncation", f"Thickness truncation is handled separately at the two rho sides. (1) Beginning side: a local segmented-material profile is evaluated independently for every unit cell. The first stable material layer is detected and one preceding safety voxel is retained; surface deviation is not used. The user supplies the maximum allowed onset-search depth, currently voxels 0–{THICKNESS_ONSET_SEARCH_MAX}; within that user-specified range, the individual cut is detected automatically rather than manually entered. The resulting beginning-side cuts for the 48 reported central cells currently range from 0 to 12 voxels. (2) Opposite/tape side: one global cutoff is supplied by the user and shared by every cell. The current analysis retains slices 0–{Y_STOP-1} and excludes slice {Y_STOP}–62 as presumed tape/substrate. The separate viewers that omit slice 61 or slices 60–61 are display-only comparisons and do not change the reported analysis."),
        ("6. Continuous ideal target", "The 65×65×65 ideal unit cell is assigned the established gyroid 90° symmetry (array rotation k=3), tiled continuously as 16×1×5, and resized once to the complete detected CT lattice. A continuous bilinear grid mapping then follows the optimized locally varying pitches and transverse drift without creating cracks. This produces a coherent neighborhood transform rather than independent per-cell shrinkage."),
        ("7. Periodic phase and rigid fit", f"A single periodic phase is estimated along l and z with rho locked. A robust five-start rigid ICP then supplies one shared rotation and translation. A common conservative {COMMON_GLOBAL_CUT}-voxel thickness cut is used only to stabilize this global initialization."),
        ("8. Smooth local displacement field", f"A vector field with components (d_l,d_rho,d_z) is estimated at the 16×5 cell-centre lattice. Target-to-CT and CT-to-target nearest-point residual vectors are robustly trimmed at quantile {ROBUST_CORRESPONDENCE_QUANTILE:.2f} and {ROBUST_DISTANCE_CAP_VOX:.1f} voxels. Gaussian smoothing radii {SMOOTHING_SIGMAS} cells are screened. The field is bilinearly interpolated, making displacement continuous across every cell boundary, and its magnitude is capped at {FIELD_MAX_MAGNITUDE_VOX:.1f} voxels ({FIELD_MAX_MAGNITUDE_VOX*VOXEL_UM:.0f} µm)."),
        ("9. Model selection safeguard", "The selected smoothness minimizes mean bidirectional residual with penalties for abrupt neighbor-to-neighbor field changes and for sacrificing cells by more than half a CT voxel. Pre-field metrics remain in the output beside post-field metrics."),
        ("10. Surface-deviation definitions", "CT→target SD is the nearest-target distance for every retained CT surface point. Target→CT SD is the nearest-CT distance for every retained target surface point and is sensitive to missing printed features. Bidirectional SD is one half of the two directional means. Standard deviation, median, and 95th percentile are also reported for each directional distance distribution."),
        ("11. Geometric R² and coverage", "Symmetric geometric R² is 1 minus the sum of squared distances in both directions divided by the combined coordinate sum of squares around the shared centroid. Coverage reports the fraction of each directional surface within 92 µm (two CT voxels)."),
        ("12. Quality control", "The inherited calibration gates are: target→CT mean ≤145 µm, CT→target mean ≤270 µm, bidirectional mean ≤185 µm, target coverage ≥0.45, CT coverage ≥0.20, R² ≥0.88, and material ratio 0.70–3.00. The evidence-based cut is not itself a QC failure. R² failure or four or more metric flags causes rejection."),
        ("13. Interpretation", "The pre-field result includes global shrinkage, warping, and local surface mismatch. The fitted displacement field estimates coherent local warping. The post-field SD is the remaining local shape/correspondence residual after that warp is accounted for; it must not be reported alone as total manufacturing error."),
    ]
    for heading, text in steps:
        document.add_heading(heading, level=1); document.add_paragraph(text)

    document.add_heading("Selected fit and aggregate results", level=1)
    table = document.add_table(rows=1, cols=2); table.style = "Table Grid"
    table.rows[0].cells[0].text = "Quantity"; table.rows[0].cells[1].text = "Value"
    aggregate = summary["aggregate"]
    for label, value in (
        ("Cells analyzed", summary["cells_analyzed"]),
        ("Selected smoothing sigma", f"{summary['smooth_field']['selected_sigma_cells']:.2f} cells"),
        ("Mean pre-field bidirectional SD", f"{aggregate['baseline_bidirectional_mean_um']:.1f} µm"),
        ("Mean post-field CT→target SD", f"{aggregate['ct_to_target_mean_um']:.1f} µm"),
        ("Mean post-field target→CT SD", f"{aggregate['target_to_ct_mean_um']:.1f} µm"),
        ("Mean post-field bidirectional SD", f"{aggregate['bidirectional_mean_um']:.1f} µm"),
        ("Mean improvement", f"{aggregate['mean_bidirectional_improvement_um']:.1f} µm"),
        ("Field RMS magnitude", f"{summary['smooth_field']['rms_magnitude_um']:.1f} µm"),
        ("Field maximum magnitude", f"{summary['smooth_field']['maximum_magnitude_um']:.1f} µm"),
        ("Accepted / review / rejected", f"{summary['status_counts'].get('accepted',0)} / {summary['status_counts'].get('review',0)} / {summary['status_counts'].get('rejected',0)}"),
    ):
        cells = table.add_row().cells; cells[0].text = str(label); cells[1].text = str(value)

    document.add_heading("Result maps", level=1)
    document.add_picture(str(overview), width=Inches(7.0))
    document.add_paragraph("Per-cell bidirectional residual before and after the field, improvement, and final QC.")
    document.add_picture(str(field_png), width=Inches(7.0))
    document.add_paragraph("The fitted vector field. Arrow directions show the in-plane (z,l) component; component maps include thickness displacement.")

    document.add_heading("Output files", level=1)
    for filename, purpose in (
        ("final_cell_surface_deviation.csv", "all per-cell distributions, QC, and pre/post metrics"),
        ("corrected_thickness_cut_selection.csv", "old versus image-evidence cuts and preserved layers"),
        ("smooth_displacement_field_nodes.csv", "the three-component field at every lattice node"),
        ("smooth_field_parameter_screen.csv", "regularization candidates and selection"),
        ("outer_context_boundary_screen.csv", "all nuisance-neighbor boundary trials"),
        ("outer_context_boundary_decisions.csv", "selected c0|c1 and c3|c4 faces"),
        ("final_analysis_per_cell_interactive_3d.html", "interactive cell-by-cell CT/target/context verification"),
        ("final_analysis_full_central_columns_interactive_3d.html", "interactive full central-column view"),
        ("final_summary.json", "machine-readable provenance and aggregate results"),
    ):
        document.add_paragraph(f"{filename}: {purpose}", style="List Bullet")

    destination = OUTPUT_ROOT / "final_analysis_complete_procedure.docx"
    document.save(destination)
    return destination


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source_rows, source_by_id = load_source_rows()
    l_edges, z_edges = build_edges(source_by_id)
    ct, ideal_target = core.load_inputs(protocol.CT_ROOT)
    segmented = protocol.fixed_threshold_mask(ct)
    cut_selection_rows = select_thickness_cuts(
        segmented, source_by_id, l_edges, z_edges
    )

    l0, l1 = int(l_edges[0]), int(l_edges[-1])
    z0 = min(int(edges[0]) for edges in z_edges.values())
    z1 = max(int(edges[-1]) for edges in z_edges.values())
    shape = (l1-l0, Y_STOP, z1-z0)
    roi = segmented[l0:l1, :Y_STOP, z0:z1]
    measured_for_phase = roi.copy(); measured_for_phase[:, :COMMON_GLOBAL_CUT, :] = False

    target_full = continuous_target(ideal_target, shape)
    target_for_phase = target_full.copy(); target_for_phase[:, :COMMON_GLOBAL_CUT, :] = False
    target_shifted, phase = core.translated_target_for_mask(
        target_for_phase, measured_for_phase, max_shift=32, locked_axes=(1,), periodic_axes=(0,2)
    )
    print(f"global periodic phase l/rho/z={phase.tolist()}", flush=True)

    actual_global, _ = core.surface_points(measured_for_phase, 1.0)
    target_global_raw, target_normals = core.surface_points(target_shifted, 1.0)
    target_global_gridded = map_uniform_target_to_gapfree_grid(
        target_global_raw, shape, l_edges, z_edges
    )

    # The broken outer columns remain context and boundary support, but they do
    # not pull the common rigid transform away from reliable columns 1--3.
    origin = np.asarray((l0, 0, z0), dtype=float)
    actual_global_absolute = actual_global + (np.asarray(shape)-1.0)/2.0 + origin
    actual_global_labels = owner_labels(actual_global_absolute, l_edges, z_edges)
    target_global_labels = uniform_target_labels(target_global_raw, shape)
    actual_central = actual_global[np.asarray([analysis_id(label) for label in actual_global_labels])]
    target_central = target_global_gridded[np.asarray([analysis_id(label) for label in target_global_labels])]
    normals_central = target_normals[np.asarray([analysis_id(label) for label in target_global_labels])]
    actual_ids = evenly_spaced_indices(len(actual_central), MAX_GLOBAL_POINTS)
    target_ids = evenly_spaced_indices(len(target_central), MAX_GLOBAL_POINTS)
    fits = []
    for label, rotation in small_rotation_starts():
        fit = register(
            actual_central[actual_ids], target_central[target_ids], normals_central[target_ids], rotation, iterations=36
        )
        fits.append({**fit, "start": label})
    global_fit = min(fits, key=lambda item: float(item["bidirectional_mean_um"]))
    rotation = np.asarray(global_fit["rotation"]); translation = np.asarray(global_fit["translation"])
    print(f"global rigid start={global_fit['start']}, bi={global_fit['bidirectional_mean_um']*VOXEL_UM:.1f} um", flush=True)

    # Re-surface the uncut masks.  Thickness removal is applied per cell below,
    # so no artificial common cut surface enters the reported distributions.
    actual_all, _ = core.surface_points(roi, 1.0)
    target_phased = np.roll(
        np.roll(target_full, int(phase[0]), axis=0), int(phase[2]), axis=2
    )
    target_raw, _ = core.surface_points(target_phased, 1.0)
    target_gridded = map_uniform_target_to_gapfree_grid(target_raw, shape, l_edges, z_edges)
    target_base = target_gridded @ rotation.T + translation
    actual_absolute = actual_all + (np.asarray(shape)-1.0)/2.0 + origin
    target_labels_all = uniform_target_labels(target_raw, shape)
    target_absolute = target_base + (np.asarray(shape)-1.0)/2.0 + origin

    # Revisit only the two interfaces adjacent to the damaged outer columns.
    # Outer-cell interiors are excluded from the score; their local boundary
    # bands are used as nuisance evidence to assign shared material fairly.
    z_edges, outer_boundary_history, outer_boundary_decisions = refine_outer_boundaries(
        actual_all, actual_absolute, target_raw, target_base, target_absolute,
        target_labels_all, shape, source_by_id, l_edges, z_edges,
    )
    actual_labels_all = owner_labels(actual_absolute, l_edges, z_edges)

    actual_keep = retained_by_cut(actual_all, actual_labels_all, shape, source_by_id)
    target_keep = retained_by_cut(target_raw, target_labels_all, shape, source_by_id)
    actual_all_retained = actual_all[actual_keep]
    actual_labels_retained = actual_labels_all[actual_keep]
    target_raw_retained = target_raw[target_keep]
    target_base_retained = target_base[target_keep]
    target_labels_retained = target_labels_all[target_keep]

    central_actual_keep = np.asarray([analysis_id(label) for label in actual_labels_retained])
    central_target_keep = np.asarray([analysis_id(label) for label in target_labels_retained])
    actual = actual_all_retained[central_actual_keep]
    actual_labels = actual_labels_retained[central_actual_keep]
    target_raw_central = target_raw_retained[central_target_keep]
    target_base_central = target_base_retained[central_target_keep]
    target_labels = target_labels_retained[central_target_keep]
    row_coordinate, column_coordinate = target_lattice_coordinates(target_raw_central, shape)

    actual_by_id = cell_point_maps(actual, actual_labels)
    base_by_id = cell_point_maps(target_base_central, target_labels)
    baseline_metrics = evaluate_maps(actual_by_id, base_by_id)
    field, deformed, screen_rows, final_metrics = fit_smooth_field(
        actual_by_id, target_base_central, target_labels, row_coordinate, column_coordinate
    )
    final_by_id = cell_point_maps(deformed, target_labels)

    result_rows = []
    for row in range(ROWS):
        for column in ANALYSIS_COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            source = source_by_id[cell_id]
            before, after = baseline_metrics[cell_id], final_metrics[cell_id]
            cut = int(source["cut_voxels"])
            ct_cell = roi[
                l_edges[row]-l0 : l_edges[row+1]-l0,
                cut:Y_STOP,
                z_edges[row][column]-z0 : z_edges[row][column+1]-z0,
            ]
            target_l0 = int(round(row * shape[0] / ROWS)); target_l1 = int(round((row+1) * shape[0] / ROWS))
            target_z0 = int(round(column * shape[2] / COLUMNS)); target_z1 = int(round((column+1) * shape[2] / COLUMNS))
            target_cell = target_phased[target_l0:target_l1, cut:Y_STOP, target_z0:target_z1]
            ct_fraction = float(np.mean(ct_cell)); target_fraction = float(np.mean(target_cell))
            material_ratio = ct_fraction / max(target_fraction, 1e-12)
            status, reasons = classify(after, material_ratio)
            item: dict[str, object] = {
                "cell_id": cell_id, "row": row, "column": column, "status": status, "qc_reasons": reasons,
                "l_start_scanner_voxel": int(l_edges[row]), "l_stop_scanner_voxel": int(l_edges[row+1]),
                "z_start_scanner_voxel": int(z_edges[row][column]), "z_stop_scanner_voxel": int(z_edges[row][column+1]),
                "old_sd_selected_cut_voxels": int(source["old_sd_selected_cut_voxels"]),
                "cut_voxels": cut, "first_stable_material_voxel": int(source["material_onset_voxel"]),
                "additional_thickness_layers_preserved": int(source["old_sd_selected_cut_voxels"])-cut,
                "ct_material_fraction": ct_fraction, "target_material_fraction": target_fraction,
                "material_ratio": material_ratio,
                "baseline_ct_to_target_mean_um": before["ct_to_target_mean_um"],
                "baseline_target_to_ct_mean_um": before["target_to_ct_mean_um"],
                "baseline_bidirectional_mean_um": before["bidirectional_mean_um"],
                "bidirectional_improvement_um": before["bidirectional_mean_um"]-after["bidirectional_mean_um"],
            }
            item.update(after)
            result_rows.append(item)

    results_csv = OUTPUT_ROOT / "final_cell_surface_deviation.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0])); writer.writeheader(); writer.writerows(result_rows)
    screen_csv = OUTPUT_ROOT / "smooth_field_parameter_screen.csv"
    with screen_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(screen_rows[0])); writer.writeheader(); writer.writerows(screen_rows)
    cut_selection_csv = OUTPUT_ROOT / "corrected_thickness_cut_selection.csv"
    with cut_selection_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cut_selection_rows[0])); writer.writeheader(); writer.writerows(cut_selection_rows)
    outer_screen_csv = OUTPUT_ROOT / "outer_context_boundary_screen.csv"
    with outer_screen_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outer_boundary_history[0])); writer.writeheader(); writer.writerows(outer_boundary_history)
    outer_decisions_csv = OUTPUT_ROOT / "outer_context_boundary_decisions.csv"
    with outer_decisions_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outer_boundary_decisions[0])); writer.writeheader(); writer.writerows(outer_boundary_decisions)
    field_csv = save_field_csv(field, l_edges, z_edges)
    np.savez_compressed(
        OUTPUT_ROOT / "final_analysis_pointmaps_and_field.npz",
        actual_points_vox=actual, target_pre_field_vox=target_base_central,
        target_post_field_vox=deformed, target_labels=target_labels, actual_labels=actual_labels,
        displacement_field_vox=field,
    )
    overview, field_png = save_figures(result_rows, field)
    per_cell_html, full_html = save_interactive(
        source_by_id, actual_by_id, base_by_id, final_by_id,
        actual_all_retained, actual_labels_retained, result_rows,
    )

    status_counts = Counter(str(row["status"]) for row in result_rows)
    selected_screen = next(row for row in screen_rows if row["selected"])
    aggregate = {
        "baseline_ct_to_target_mean_um": float(np.mean([row["baseline_ct_to_target_mean_um"] for row in result_rows])),
        "baseline_target_to_ct_mean_um": float(np.mean([row["baseline_target_to_ct_mean_um"] for row in result_rows])),
        "baseline_bidirectional_mean_um": float(np.mean([row["baseline_bidirectional_mean_um"] for row in result_rows])),
        "ct_to_target_mean_um": float(np.mean([row["ct_to_target_mean_um"] for row in result_rows])),
        "target_to_ct_mean_um": float(np.mean([row["target_to_ct_mean_um"] for row in result_rows])),
        "bidirectional_mean_um": float(np.mean([row["bidirectional_mean_um"] for row in result_rows])),
        "mean_bidirectional_improvement_um": float(np.mean([row["bidirectional_improvement_um"] for row in result_rows])),
        "between_cell_std_bidirectional_um": float(np.std([row["bidirectional_mean_um"] for row in result_rows], ddof=1)),
    }
    target_shape = np.asarray(ideal_target.shape, dtype=float)
    tiled_shape = target_shape * np.asarray((ROWS, 1, COLUMNS))
    global_scale = np.asarray(shape, dtype=float) / tiled_shape
    field_magnitudes = np.linalg.norm(field[:,1:4], axis=2) * VOXEL_UM
    summary: dict[str, object] = {
        "dataset": protocol.CT_ROOT.name,
        "output_folder": str(OUTPUT_ROOT),
        "cells_analyzed": len(result_rows), "rows": ROWS, "analysis_columns": list(ANALYSIS_COLUMNS),
        "context_columns": list(CONTEXT_COLUMNS), "fixed_raw_threshold": protocol.FIXED_RAW_THRESHOLD,
        "voxel_um": VOXEL_UM,
        "thickness_cut_selection": {
            "method": "smallest stable segmented-material onset; one voxel of safety retained; no SD term",
            "retained_upper_side_scanner_rho_slices": [0, Y_STOP-1],
            "excluded_presumed_tape_scanner_rho_slices": [Y_STOP, int(ct.shape[1])-1],
            "profile_smoothing_sigma_vox": THICKNESS_PROFILE_SIGMA,
            "minimum_segmented_fraction": THICKNESS_MIN_MATERIAL_FRACTION,
            "maximum_onset_search_voxel": THICKNESS_ONSET_SEARCH_MAX,
            "minimum_selected_cut_voxels": int(min(int(row["corrected_material_onset_cut_voxels"]) for row in cut_selection_rows if int(row["column"]) in ANALYSIS_COLUMNS)),
            "maximum_selected_cut_voxels": int(max(int(row["corrected_material_onset_cut_voxels"]) for row in cut_selection_rows if int(row["column"]) in ANALYSIS_COLUMNS)),
            "mean_additional_layers_preserved": float(np.mean([int(row["additional_layers_preserved"]) for row in cut_selection_rows if int(row["column"]) in ANALYSIS_COLUMNS])),
        },
        "continuous_target": {
            "unit_cell_shape": ideal_target.shape, "rotation_k": ROTATION_K, "global_phase_l_rho_z_vox": phase.tolist(),
            "neighborhood_shape_vox": list(shape), "global_anisotropic_scale_l_rho_z": global_scale.tolist(),
            "global_shrinkage_percent_l_rho_z": ((1.0-global_scale)*100.0).tolist(),
            "global_rigid_start": global_fit["start"], "global_rigid_bidirectional_um_on_subsample": float(global_fit["bidirectional_mean_um"]*VOXEL_UM),
        },
        "smooth_field": {
            "selected_sigma_cells": float(selected_screen["sigma_cells"]), "candidate_sigmas_cells": list(SMOOTHING_SIGMAS),
            "iterations": FIELD_ITERATIONS, "maximum_allowed_magnitude_um": FIELD_MAX_MAGNITUDE_VOX*VOXEL_UM,
            "rms_magnitude_um": float(np.sqrt(np.mean(field_magnitudes**2))),
            "maximum_magnitude_um": float(np.max(field_magnitudes)),
            "continuity": "bilinear interpolation of smoothed cell-centre vectors; no displacement jumps at cell faces",
        },
        "outer_context_boundary_refinement": {
            "outer_columns_used": list(CONTEXT_COLUMNS),
            "reported_statistics_include_outer_columns": False,
            "evidence": f"only CT/target surface within {OUTER_BOUNDARY_BAND_VOX:.0f} voxels of shared c0|c1 and c3|c4 faces",
            "search_offsets_voxels": list(OUTER_BOUNDARY_SEARCH_OFFSETS),
            "interfaces_screened": len(outer_boundary_decisions),
            "interfaces_moved": int(sum(int(row["shift_voxels"]) != 0 for row in outer_boundary_decisions)),
            "central_cell_worsening_cap_um": OUTER_BOUNDARY_MAX_CENTRAL_WORSENING_UM,
        },
        "aggregate": aggregate, "status_counts": dict(status_counts),
        "interpretation": {
            "baseline": "continuous target after global anisotropic scale, periodic phase, and shared rigid registration",
            "post_field": "residual local shape mismatch after coherent warp is absorbed",
            "warning": "Do not report post-field SD alone as total manufacturing error; report the displacement field with it.",
        },
        "outputs": {
            "cell_metrics_csv": str(results_csv), "corrected_cut_selection_csv": str(cut_selection_csv), "field_nodes_csv": str(field_csv), "parameter_screen_csv": str(screen_csv),
            "outer_boundary_screen_csv": str(outer_screen_csv), "outer_boundary_decisions_csv": str(outer_decisions_csv),
            "overview_png": str(overview), "field_png": str(field_png), "per_cell_interactive_3d": str(per_cell_html),
            "full_central_columns_interactive_3d": str(full_html),
        },
    }
    summary_path = OUTPUT_ROOT / "final_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    document = write_docx(summary, result_rows, overview, field_png)
    summary["outputs"]["procedure_docx"] = str(document)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme = OUTPUT_ROOT / "README.md"
    readme.write_text(
        "# Final gyroid-skeleton smooth-field analysis\n\n"
        "This folder contains the final 16-row, columns 1–3 analysis. Open "
        "`final_analysis_per_cell_interactive_3d.html` for cell-by-cell verification "
        "and `final_analysis_complete_procedure.docx` for the complete method.\n\n"
        "Important: the post-field SD is a residual after coherent local warping is fitted. "
        "Use it together with `smooth_displacement_field_nodes.csv` and the pre-field SD.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
