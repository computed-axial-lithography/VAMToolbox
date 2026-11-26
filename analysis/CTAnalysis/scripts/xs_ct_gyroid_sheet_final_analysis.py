"""Revised final analysis for the manually annotated gyroid-sheet CT.

The intended design is 23 x 1 x 4.  The CT crop visibly contains 20 x 1 x 4,
of which 18 x 1 x 4 rows were manually landmarked.  The last two visible rows
are used only as low-confidence neighborhood context.  All 72 manually
supported cells are reported; surface-deviation magnitude is never an
accept/reject gate.

Key safeguards are a single global threshold, gap-free nearest-lattice
ownership, a global symmetry/periodic-phase screen, bounded smooth local
displacement with held-out validation, one-ring halo distances, separate
overlap and full-nominal-thickness target-to-CT metrics, and explicit signed
and unsigned directional distributions.
"""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from reproduction_paths import SEEDS, dataset_root, target_path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import filters, measure, morphology


HERE = Path(__file__).parent.parent
GEOMETRY_LABEL = "gyroid-sheet"
OUT = HERE / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_sheet_23x4"
CT_ROOT = dataset_root("007-tpms_gyroid_sheet0")
CT_PATH = CT_ROOT / "7-mini_vol_crop.tif"
TARGET_PATH = target_path(CT_ROOT.name, "target_unitcell.npy")
LATTICE_CSV = OUT / "initial_visible_lattice_20x4.csv"

REPORT_ROWS = 18
VISIBLE_ROWS = 20
COLUMNS = 4
INTENDED_ROWS = 23
VOXEL_UM = 46.0
Y_STOP = 52
SURFACE_Y_MARGIN = 1.25
THRESHOLD_OFFSETS = (-2500, -1250, 0, 1250, 2500)
FIELD_SIGMAS = (0.65, 0.95, 1.30, 1.70)
FIELD_ITERATIONS = 4
FIELD_DAMPING = 0.58
FIELD_MAX_VOX = 3.0
FEATURE_CORRELATION_TOLERANCE = 0.005
FIT_POINTS_PER_CELL = 3200
METRIC_POINTS_PER_CELL = 6500
MAX_ACTUAL_POINTS_PER_CELL_FOR_FIT = 1800
REPORT_CELL_IDS: set[str] | None = None
FIT_CELL_IDS: set[str] | None = None
# A manually picked landmark need not coincide with the geometric center of
# the chosen periodic ownership cell. This phase moves all longitudinal
# ownership faces coherently while preserving the measured lattice pitch.
# It is zero by default and overridden only by geometry-specific adapters.
OWNERSHIP_PHASE_L_VOX = 0.0


def cid(row: int, column: int) -> str:
    return f"cell_r{row:02d}_c{column:02d}"


def report_ids() -> list[str]:
    if REPORT_CELL_IDS is not None:
        return sorted(REPORT_CELL_IDS)
    return [cid(row, column) for row in range(REPORT_ROWS) for column in range(COLUMNS)]


def fit_ids() -> set[str]:
    if FIT_CELL_IDS is not None:
        return FIT_CELL_IDS
    return {cid(row, column) for row in range(VISIBLE_ROWS) for column in range(COLUMNS)}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    fieldnames.extend(
        name for row in rows for name in row
        if name not in fieldnames
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evenly_sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def split_mask(points: np.ndarray) -> np.ndarray:
    q = np.floor((points + 1000.0) * 2.0).astype(np.int64)
    return np.mod(q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791, 5) == 0


def load_lattice() -> tuple[np.ndarray, np.ndarray]:
    with LATTICE_CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != VISIBLE_ROWS * COLUMNS:
        raise RuntimeError(f"Expected {VISIBLE_ROWS*COLUMNS} lattice records, found {len(rows)}")
    grid = np.zeros((VISIBLE_ROWS, COLUMNS, 2), dtype=float)  # scanner z, x
    manual = np.zeros((VISIBLE_ROWS, COLUMNS), dtype=bool)
    for record in rows:
        row, column = int(record["row"]), int(record["column"])
        grid[row, column] = (
            float(record["landmark_z_voxel"]),
            float(record["landmark_x_voxel"]),
        )
        manual[row, column] = record["source"] == "manual_smoothed"
    return grid, manual


def segment(ct: np.ndarray, threshold: float) -> np.ndarray:
    smooth = ndimage.gaussian_filter(ct.astype(np.float32), 0.8)
    mask = smooth >= threshold
    mask = morphology.binary_closing(mask, morphology.ball(1))
    mask = morphology.remove_small_objects(mask, min_size=18)
    return np.asarray(mask, dtype=bool)


def global_otsu(ct: np.ndarray, grid: np.ndarray) -> float:
    row_mid = np.median(grid[:, :, 0], axis=1)
    left = np.median(grid[:, 0, 1] - 0.55 * (grid[:, 1, 1] - grid[:, 0, 1]))
    right = np.median(grid[:, -1, 1] + 0.55 * (grid[:, -1, 1] - grid[:, -2, 1]))
    z0 = max(0, int(row_mid[0] - 0.6 * np.median(np.diff(row_mid))))
    z1 = min(ct.shape[0], int(row_mid[-1] + 0.6 * np.median(np.diff(row_mid))))
    x0, x1 = max(0, int(left)), min(ct.shape[2], int(right))
    smooth = ndimage.gaussian_filter(ct[z0:z1, :Y_STOP, x0:x1].astype(np.float32), 0.8)
    lo, hi = np.percentile(smooth, (0.5, 99.5))
    values = smooth[(smooth >= lo) & (smooth <= hi)]
    return float(filters.threshold_otsu(values))


def surface_vertices_normals(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, _, normals, _ = measure.marching_cubes(
        padded, level=0.5, gradient_direction="descent", allow_degenerate=False
    )
    vertices -= 1.0
    keep = (vertices[:, 1] > SURFACE_Y_MARGIN) & (
        vertices[:, 1] < mask.shape[1] - 1.0 - SURFACE_Y_MARGIN
    )
    return vertices[keep], normals[keep]


def cell_outer_limits(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    left = grid[:, 0, 1] - 0.5 * (grid[:, 1, 1] - grid[:, 0, 1])
    right = grid[:, -1, 1] + 0.5 * (grid[:, -1, 1] - grid[:, -2, 1])
    row_mid = np.median(grid[:, :, 0], axis=1)
    first = max(0.0, row_mid[0] - 0.5 * (row_mid[1] - row_mid[0]))
    last = row_mid[-1] + 0.5 * (row_mid[-1] - row_mid[-2])
    return left, right, first, last


def label_actual(points: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, right, first, last = cell_outer_limits(grid)
    row_mid = np.median(grid[:, :, 0], axis=1)
    ownership_l = points[:, 0] - OWNERSHIP_PHASE_L_VOX
    left_at_z = np.interp(ownership_l, row_mid, left, left=left[0], right=left[-1])
    right_at_z = np.interp(ownership_l, row_mid, right, left=right[0], right=right[-1])
    inside = (
        (ownership_l >= first)
        & (ownership_l < last)
        & (points[:, 2] >= left_at_z)
        & (points[:, 2] < right_at_z)
    )
    kept = points[inside]
    row_pitch = max(1.0, float(np.median(np.diff(row_mid))))
    col_pitch = max(1.0, float(np.median(np.diff(grid[:, :, 1], axis=1))))
    nodes = np.column_stack((grid[:, :, 0].ravel() / row_pitch, grid[:, :, 1].ravel() / col_pitch))
    query = np.column_stack(
        ((kept[:, 0] - OWNERSHIP_PHASE_L_VOX) / row_pitch, kept[:, 2] / col_pitch)
    )
    indices = cKDTree(nodes).query(query, workers=-1)[1]
    rr, cc = np.unravel_index(indices, (VISIBLE_ROWS, COLUMNS))
    labels = np.asarray([cid(int(r), int(c)) for r, c in zip(rr, cc)], dtype="<U16")
    return inside, labels


def point_maps(points: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    return {
        cid(row, column): points[labels == cid(row, column)]
        for row in range(VISIBLE_ROWS)
        for column in range(COLUMNS)
    }


def normal_maps(normals: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    return {
        cid(row, column): normals[labels == cid(row, column)]
        for row in range(VISIBLE_ROWS)
        for column in range(COLUMNS)
    }


def periodic_cell_mesh(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tiled = np.tile(mask.astype(np.uint8), (3, 3, 3))
    vertices, faces, _, _ = measure.marching_cubes(tiled, level=0.5, allow_degenerate=False)
    shape = np.asarray(mask.shape, dtype=float)
    face_centers = np.mean(vertices[faces], axis=1)
    keep_faces = np.all((face_centers >= shape) & (face_centers < 2.0 * shape), axis=1)
    faces = faces[keep_faces]
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[used] = np.arange(len(used))
    faces = remap[faces]
    vertices = vertices[used]
    center = shape + (shape - 1.0) / 2.0
    vertices -= center
    normals = np.zeros_like(vertices)
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return vertices, faces, normals


def orientations() -> list[tuple[str, np.ndarray]]:
    """Return feature-axis-consistent gyroid-sheet symmetry candidates.

    The ideal projection has two dominant holes separated along ideal l, and
    the manually observed CT pair is also separated along scanner l. Rotations
    of 90/270 degrees exchange l and transverse z and are therefore physically
    inadmissible even if dense nearest-surface scoring happens to prefer them.
    """
    result = []
    # Scanner axes are already identified, so axis exchanges remain forbidden.
    # All sign combinations are nevertheless required: rho=-1 together with
    # z=-1 is the previously omitted proper 180-degree rotation about l.
    for l_sign in (1.0, -1.0):
        for rho_sign in (1.0, -1.0):
            for z_sign in (1.0, -1.0):
                transform = np.diag((l_sign, rho_sign, z_sign))
                result.append(
                    (
                        f"sign_l{int(l_sign):+d}_rho{int(rho_sign):+d}_z{int(z_sign):+d}",
                        transform,
                    )
                )
    return result


def local_pitches(grid: np.ndarray, row: int, column: int) -> tuple[float, float]:
    row_mid = np.median(grid[:, :, 0], axis=1)
    if row == 0:
        lpitch = row_mid[1] - row_mid[0]
    elif row == VISIBLE_ROWS - 1:
        lpitch = row_mid[-1] - row_mid[-2]
    else:
        lpitch = 0.5 * (row_mid[row + 1] - row_mid[row - 1])
    x = grid[row, :, 1]
    if column == 0:
        zpitch = x[1] - x[0]
    elif column == COLUMNS - 1:
        zpitch = x[-1] - x[-2]
    else:
        zpitch = 0.5 * (x[column + 1] - x[column - 1])
    return float(lpitch), float(zpitch)


def local_inplane_jacobian(
    grid: np.ndarray,
    row: int,
    column: int,
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    """Map ideal in-plane axes onto the local, curved CT lattice tangents.

    The previous implementation used only two scalar pitches and therefore
    kept every cell parallel to scanner Z/X.  Here the full derivatives of the
    manually supported lattice supply local rotation, shear, and anisotropic
    pitch while remaining continuous and neighbor-consistent.
    """
    if row == 0:
        row_tangent = grid[1, column] - grid[0, column]
    elif row == VISIBLE_ROWS - 1:
        row_tangent = grid[-1, column] - grid[-2, column]
    else:
        row_tangent = 0.5 * (grid[row + 1, column] - grid[row - 1, column])
    if column == 0:
        column_tangent = grid[row, 1] - grid[row, 0]
    elif column == COLUMNS - 1:
        column_tangent = grid[row, -1] - grid[row, -2]
    else:
        column_tangent = 0.5 * (grid[row, column + 1] - grid[row, column - 1])
    return np.asarray(
        (
            (row_tangent[0] / target_shape[0], 0.0, column_tangent[0] / target_shape[2]),
            (0.0, 1.0, 0.0),
            (row_tangent[1] / target_shape[0], 0.0, column_tangent[1] / target_shape[2]),
        ),
        dtype=float,
    )


def build_target(
    local: np.ndarray,
    local_normals: np.ndarray,
    grid: np.ndarray,
    target_shape: tuple[int, int, int],
    orientation: np.ndarray,
    maximum_per_cell: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.linspace(0, len(local) - 1, min(maximum_per_cell, len(local)), dtype=int)
    local_points = local[ids]
    local_n = local_normals[ids]
    oriented = local_points @ orientation.T
    oriented_normals = local_n @ orientation.T
    points, normals, labels, rcoords, ccoords = [], [], [], [], []
    for row in range(VISIBLE_ROWS):
        for column in range(COLUMNS):
            jacobian = local_inplane_jacobian(grid, row, column, target_shape)
            mapped = oriented @ jacobian.T
            mapped[:, 0] += grid[row, column, 0]
            mapped[:, 1] += (target_shape[1] - 1.0) / 2.0
            mapped[:, 2] += grid[row, column, 1]
            transformed_n = oriented_normals @ np.linalg.inv(jacobian)
            transformed_n /= np.maximum(np.linalg.norm(transformed_n, axis=1, keepdims=True), 1e-12)
            points.append(mapped)
            normals.append(transformed_n)
            labels.append(np.full(len(mapped), cid(row, column), dtype="<U16"))
            rcoords.append(row + np.clip(oriented[:, 0] / target_shape[0], -0.5, 0.5))
            ccoords.append(column + np.clip(oriented[:, 2] / target_shape[2], -0.5, 0.5))
    return (
        np.vstack(points),
        np.vstack(normals),
        np.concatenate(labels),
        np.concatenate(rcoords),
        np.concatenate(ccoords),
    )


def overlap_mask(points: np.ndarray) -> np.ndarray:
    return (points[:, 1] > SURFACE_Y_MARGIN) & (points[:, 1] < Y_STOP - 1.0 - SURFACE_Y_MARGIN)


def robust_global_score(actual: np.ndarray, target: np.ndarray, maximum: int = 22000) -> tuple[float, float, float]:
    a = evenly_sample(actual, maximum)
    t = evenly_sample(target, maximum)
    ctt = cKDTree(t).query(a, workers=-1)[0]
    ttc = cKDTree(a).query(t, workers=-1)[0]
    ctt_mean = float(np.mean(ctt[ctt <= np.quantile(ctt, 0.88)]))
    ttc_mean = float(np.mean(ttc[ttc <= np.quantile(ttc, 0.88)]))
    return 0.5 * (ctt_mean + ttc_mean), ctt_mean, ttc_mean


def projected_density_correlation(actual: np.ndarray, target: np.ndarray) -> float:
    """Correlation of through-thickness feature topology in one ownership box."""
    if len(actual) < 100 or len(target) < 100:
        return float("nan")
    low = np.quantile(actual[:, (0, 2)], 0.005, axis=0)
    high = np.quantile(actual[:, (0, 2)], 0.995, axis=0)
    ranges = ((low[0], high[0]), (low[1], high[1]))
    ha = np.histogram2d(actual[:, 0], actual[:, 2], bins=(42, 42), range=ranges)[0]
    ht = np.histogram2d(target[:, 0], target[:, 2], bins=(42, 42), range=ranges)[0]
    ha = ndimage.gaussian_filter(np.log1p(ha), 1.2).ravel()
    ht = ndimage.gaussian_filter(np.log1p(ht), 1.2).ravel()
    if np.std(ha) == 0.0 or np.std(ht) == 0.0:
        return float("nan")
    return float(np.corrcoef(ha, ht)[0, 1])


def volumetric_density_correlation(actual: np.ndarray, target: np.ndarray) -> float:
    """Smoothed 3-D feature correlation, sensitive to the thickness-axis sign."""
    if len(actual) < 150 or len(target) < 150:
        return float("nan")
    low = np.quantile(actual, 0.01, axis=0)
    high = np.quantile(actual, 0.99, axis=0)
    ranges = tuple((float(lo), float(hi)) for lo, hi in zip(low, high))
    ha = np.histogramdd(actual, bins=(18, 14, 18), range=ranges)[0]
    ht = np.histogramdd(target, bins=(18, 14, 18), range=ranges)[0]
    ha = ndimage.gaussian_filter(np.log1p(ha), 1.0).ravel()
    ht = ndimage.gaussian_filter(np.log1p(ht), 1.0).ravel()
    if np.std(ha) == 0.0 or np.std(ht) == 0.0:
        return float("nan")
    return float(np.corrcoef(ha, ht)[0, 1])


def feature_projection_score(
    actual: dict[str, np.ndarray], target_points: np.ndarray, grid: np.ndarray
) -> float:
    """Median feature-map correlation after assigning transformed target ownership."""
    keep = overlap_mask(target_points)
    target_points = target_points[keep]
    inside, target_labels = label_actual(target_points, grid)
    target = point_maps(target_points[inside], target_labels)
    correlations = []
    keys = report_ids()
    stride = max(1, len(keys) // 24)
    for key in keys[::stride]:
            a, t = actual[key], target[key]
            projection = projected_density_correlation(a, t)
            volume = volumetric_density_correlation(a, t)
            if np.isfinite(projection) and np.isfinite(volume):
                correlations.append(0.35 * projection + 0.65 * volume)
    return float(np.median(correlations)) if correlations else -1.0


def screen_orientation_phase(
    actual: np.ndarray,
    local: np.ndarray,
    local_normals: np.ndarray,
    grid: np.ndarray,
    target_shape: tuple[int, int, int],
) -> tuple[str, np.ndarray, np.ndarray, list[dict[str, object]]]:
    row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
    coarse_l = np.linspace(-0.42 * row_pitch, 0.42 * row_pitch, 9)
    # The clicks locate a longitudinal-hole branch; they do not introduce an
    # unknown transverse phase. Locking z also prevents unsupported edge gaps.
    coarse_z = (0.0,)
    actual_inside, actual_labels = label_actual(actual, grid)
    actual_map = point_maps(actual[actual_inside], actual_labels)
    records, candidates = [], []
    for name, orientation in orientations():
        base, _, _, _, _ = build_target(local, local_normals, grid, target_shape, orientation, 1200)
        for dl in coarse_l:
            for dz in coarse_z:
                shifted = base + np.asarray((dl, 0.0, dz))
                overlap = shifted[overlap_mask(shifted)]
                score, ctt, ttc = robust_global_score(actual, overlap, 15000)
                feature_score = feature_projection_score(actual_map, shifted, grid)
                candidates.append((-feature_score, score, name, orientation, np.asarray((dl, 0.0, dz))))
                records.append(
                    {
                        "stage": "coarse",
                        "orientation": name,
                        "phase_l_vox": dl,
                        "phase_rho_vox": 0.0,
                        "phase_z_vox": dz,
                        "trimmed_ct_to_target_vox": ctt,
                        "trimmed_target_to_ct_vox": ttc,
                        "trimmed_bidirectional_vox": score,
                        "median_feature_projection_correlation": feature_score,
                        "selected": False,
                    }
                )
        print(f"phase/orientation screen completed {name}", flush=True)
    best_feature = min(item[0] for item in candidates)
    feature_tied = [
        item for item in candidates
        if item[0] <= best_feature + FEATURE_CORRELATION_TOLERANCE
    ]
    coarse_best = min(feature_tied, key=lambda item: item[1])
    _, _, best_name, best_orientation, best_shift = coarse_best
    base, _, _, _, _ = build_target(local, local_normals, grid, target_shape, best_orientation, 1200)
    refine_l = best_shift[0] + np.linspace(-0.12 * row_pitch, 0.12 * row_pitch, 7)
    refine_z = (0.0,)
    refined = []
    for dl in refine_l:
        for dz in refine_z:
            shift = np.asarray((dl, 0.0, dz))
            shifted = base + shift
            overlap = shifted[overlap_mask(shifted)]
            score, ctt, ttc = robust_global_score(actual, overlap, 20000)
            feature_score = feature_projection_score(actual_map, shifted, grid)
            refined.append((-feature_score, score, shift))
            records.append(
                {
                    "stage": "refined",
                    "orientation": best_name,
                    "phase_l_vox": dl,
                    "phase_rho_vox": 0.0,
                    "phase_z_vox": dz,
                    "trimmed_ct_to_target_vox": ctt,
                    "trimmed_target_to_ct_vox": ttc,
                    "trimmed_bidirectional_vox": score,
                    "median_feature_projection_correlation": feature_score,
                    "selected": False,
                }
            )
    best_feature = min(item[0] for item in refined)
    feature_tied = [
        item for item in refined
        if item[0] <= best_feature + FEATURE_CORRELATION_TOLERANCE
    ]
    _, best_score, best_shift = min(feature_tied, key=lambda item: item[1])
    eligible = [
        record for record in records
        if record["orientation"] == best_name
        and abs(float(record["phase_l_vox"]) - best_shift[0]) < 1e-8
        and abs(float(record["phase_z_vox"]) - best_shift[2]) < 1e-8
    ]
    eligible[-1]["selected"] = True
    print(
        f"selected {best_name}, phase l/rho/z={best_shift.tolist()}, "
        f"trimmed score={best_score*VOXEL_UM:.1f} um",
        flush=True,
    )
    return best_name, best_orientation, best_shift, records


def neighbors(row: int, column: int) -> list[str]:
    return [
        cid(rr, cc)
        for rr in range(max(0, row - 1), min(VISIBLE_ROWS, row + 2))
        for cc in range(max(0, column - 1), min(COLUMNS, column + 2))
    ]


def interpolate_field(field: np.ndarray, row_coordinate: np.ndarray, column_coordinate: np.ndarray) -> np.ndarray:
    r = np.clip(row_coordinate, 0, VISIBLE_ROWS - 1)
    c = np.clip(column_coordinate, 0, COLUMNS - 1)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1 = np.clip(r0 + 1, 0, VISIBLE_ROWS - 1), np.clip(c0 + 1, 0, COLUMNS - 1)
    fr, fc = (r - r0)[:, None], (c - c0)[:, None]
    return (
        field[r0, c0] * (1 - fr) * (1 - fc)
        + field[r1, c0] * fr * (1 - fc)
        + field[r0, c1] * (1 - fr) * fc
        + field[r1, c1] * fr * fc
    )


def heldout_metric(actual: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> float:
    scores = []
    allowed = fit_ids()
    for key in report_ids():
            _, row_text, column_text = key.split("_")
            row, column = int(row_text[1:]), int(column_text[1:])
            a = actual[key]
            t = target[key]
            a = evenly_sample(a[split_mask(a)], 850)
            t = evenly_sample(t[split_mask(t)], 850)
            ah = np.vstack([actual[n] for n in neighbors(row, column) if n in allowed and len(actual[n])])
            th = np.vstack([target[n] for n in neighbors(row, column) if n in allowed and len(target[n])])
            if not len(a) or not len(t) or not len(ah) or not len(th):
                continue
            ctt = cKDTree(th).query(a, workers=-1)[0]
            ttc = cKDTree(ah).query(t, workers=-1)[0]
            scores.append(0.5 * (float(np.mean(ctt)) + float(np.mean(ttc))))
    return float(np.mean(scores))


def fit_smooth_field(
    actual: dict[str, np.ndarray],
    base: np.ndarray,
    labels: np.ndarray,
    row_coordinate: np.ndarray,
    column_coordinate: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    screens, candidates = [], []
    allowed = fit_ids()
    for sigma in FIELD_SIGMAS:
        field = np.zeros((VISIBLE_ROWS, COLUMNS, 3), dtype=float)
        for _ in range(FIELD_ITERATIONS):
            current = base + interpolate_field(field, row_coordinate, column_coordinate)
            inside_current, current_labels = label_actual(current, grid)
            target = point_maps(current[inside_current], current_labels)
            observations = np.zeros_like(field)
            weights = np.zeros((VISIBLE_ROWS, COLUMNS), dtype=float)
            for row in range(VISIBLE_ROWS):
                for column in range(COLUMNS):
                    key = cid(row, column)
                    if key not in allowed:
                        continue
                    a = actual[key]
                    t = target[key]
                    if not len(a) or not len(t):
                        continue
                    a = evenly_sample(a[~split_mask(a)], MAX_ACTUAL_POINTS_PER_CELL_FOR_FIT)
                    t = evenly_sample(t[~split_mask(t)], 1400)
                    ah = np.vstack([actual[n] for n in neighbors(row, column) if n in allowed and len(actual[n])])
                    th = np.vstack([target[n] for n in neighbors(row, column) if n in allowed and len(target[n])])
                    dt, it = cKDTree(ah).query(t, workers=-1)
                    da, ia = cKDTree(th).query(a, workers=-1)
                    limit_t = min(5.5, float(np.quantile(dt, 0.72)))
                    limit_a = min(5.5, float(np.quantile(da, 0.72)))
                    vectors = np.vstack(
                        (ah[it[dt <= limit_t]] - t[dt <= limit_t], a[da <= limit_a] - th[ia[da <= limit_a]])
                    )
                    if len(vectors) < 30:
                        continue
                    median = np.median(vectors, axis=0)
                    radial = np.linalg.norm(vectors - median, axis=1)
                    mad = float(np.median(radial))
                    keep = radial <= max(0.75, 2.5 * mad)
                    observations[row, column] = np.median(vectors[keep], axis=0)
                    context_weight = 1.0 if key in set(report_ids()) else 0.25
                    weights[row, column] = context_weight * min(1.0, np.count_nonzero(keep) / 700.0) / (1.0 + mad)
            increment = np.zeros_like(field)
            for axis in range(3):
                numerator = ndimage.gaussian_filter(observations[:, :, axis] * weights, sigma=sigma, mode="nearest")
                denominator = ndimage.gaussian_filter(weights, sigma=sigma, mode="nearest")
                increment[:, :, axis] = numerator / np.maximum(denominator, 1e-8)
            field += FIELD_DAMPING * increment
            magnitude = np.linalg.norm(field, axis=2)
            field *= np.minimum(1.0, FIELD_MAX_VOX / np.maximum(magnitude, 1e-12))[:, :, None]
        current = base + interpolate_field(field, row_coordinate, column_coordinate)
        inside_current, current_labels = label_actual(current, grid)
        score = heldout_metric(actual, point_maps(current[inside_current], current_labels))
        rough = np.vstack((np.diff(field, axis=0).reshape(-1, 3), np.diff(field, axis=1).reshape(-1, 3)))
        record = {
            "sigma_cells": sigma,
            "heldout_equal_cell_bidirectional_mean_um": score * VOXEL_UM,
            "field_rms_um": float(np.sqrt(np.mean(np.sum(field * field, axis=2)))) * VOXEL_UM,
            "field_max_um": float(np.max(np.linalg.norm(field, axis=2))) * VOXEL_UM,
            "field_roughness_um": float(np.sqrt(np.mean(np.sum(rough * rough, axis=1)))) * VOXEL_UM,
            "selected": False,
        }
        print(
            f"field sigma {sigma}: heldout bi={record['heldout_equal_cell_bidirectional_mean_um']:.1f} um",
            flush=True,
        )
        screens.append(record)
        candidates.append((score, field))
    best = int(np.argmin([candidate[0] for candidate in candidates]))
    screens[best]["selected"] = True
    return candidates[best][1], screens


def directional_metrics(
    actual: dict[str, np.ndarray],
    actual_normals: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    target_normals: dict[str, np.ndarray],
    full_target: dict[str, np.ndarray],
) -> tuple[list[dict[str, object]], dict[str, dict[str, np.ndarray]]]:
    rows, arrays = [], {}
    allowed = set(report_ids())
    for key in report_ids():
            _, row_text, column_text = key.split("_")
            row, column = int(row_text[1:]), int(column_text[1:])
            a, an = actual[key], actual_normals[key]
            t, tn = target[key], target_normals[key]
            ft = full_target[key]
            hood = [name for name in neighbors(row, column) if name in allowed]
            th = np.vstack([target[n] for n in hood if len(target[n])])
            tnh = np.vstack([target_normals[n] for n in hood if len(target_normals[n])])
            ah = np.vstack([actual[n] for n in hood if len(actual[n])])
            anh = np.vstack([actual_normals[n] for n in hood if len(actual_normals[n])])
            d_ctt, i_ctt = cKDTree(th).query(a, workers=-1)
            d_ttc, i_ttc = cKDTree(ah).query(t, workers=-1)
            d_full, i_full = cKDTree(ah).query(ft, workers=-1)
            signed_ctt = np.einsum("ij,ij->i", a - th[i_ctt], tnh[i_ctt])
            signed_ttc = np.einsum("ij,ij->i", t - ah[i_ttc], anh[i_ttc])
            signed_full = np.einsum("ij,ij->i", ft - ah[i_full], anh[i_full])
            denominator = np.sum((a - np.mean(a, axis=0)) ** 2) + np.sum((t - np.mean(t, axis=0)) ** 2)
            symmetric_r2 = 1.0 - (np.sum(d_ctt**2) + np.sum(d_ttc**2)) / max(denominator, 1e-12)
            arrays[key] = {
                "ct_to_target_um": d_ctt * VOXEL_UM,
                "target_to_ct_um": d_ttc * VOXEL_UM,
                "signed_ct_to_target_um": signed_ctt * VOXEL_UM,
                "signed_target_to_ct_um": signed_ttc * VOXEL_UM,
                "full_target_to_ct_um": d_full * VOXEL_UM,
                "signed_full_target_to_ct_um": signed_full * VOXEL_UM,
            }
            def stats(values: np.ndarray, prefix: str) -> dict[str, float]:
                return {
                    f"{prefix}_mean_um": float(np.mean(values) * VOXEL_UM),
                    f"{prefix}_std_um": float(np.std(values, ddof=1) * VOXEL_UM),
                    f"{prefix}_median_um": float(np.median(values) * VOXEL_UM),
                    f"{prefix}_p95_um": float(np.percentile(values, 95) * VOXEL_UM),
                }
            record: dict[str, object] = {
                "cell_id": key,
                "row": row,
                "column": column,
                "actual_surface_points": len(a),
                "target_overlap_points": len(t),
                "target_full_points": len(ft),
                **stats(d_ctt, "ct_to_target"),
                **stats(d_ttc, "target_to_ct"),
                "bidirectional_mean_um": 0.5 * (float(np.mean(d_ctt)) + float(np.mean(d_ttc))) * VOXEL_UM,
                "symmetric_geometric_r2": float(symmetric_r2),
                "signed_ct_to_target_mean_um": float(np.mean(signed_ctt)) * VOXEL_UM,
                "signed_ct_to_target_std_um": float(np.std(signed_ctt, ddof=1)) * VOXEL_UM,
                "signed_target_to_ct_mean_um": float(np.mean(signed_ttc)) * VOXEL_UM,
                "signed_target_to_ct_std_um": float(np.std(signed_ttc, ddof=1)) * VOXEL_UM,
                "full_target_to_ct_mean_um": float(np.mean(d_full)) * VOXEL_UM,
                "full_target_to_ct_std_um": float(np.std(d_full, ddof=1)) * VOXEL_UM,
                "full_target_coverage_46um": float(np.mean(d_full * VOXEL_UM <= 46.0)),
                "full_target_coverage_92um": float(np.mean(d_full * VOXEL_UM <= 92.0)),
                "full_target_coverage_138um": float(np.mean(d_full * VOXEL_UM <= 138.0)),
            }
            rows.append(record)
    return rows, arrays


def classify_diagnostics(rows: list[dict[str, object]]) -> None:
    fields = ("bidirectional_mean_um", "full_target_to_ct_mean_um")
    for column in range(COLUMNS):
        members = [record for record in rows if int(record["column"]) == column]
        centers, scales = {}, {}
        for field in fields:
            values = np.asarray([float(record[field]) for record in members])
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            centers[field], scales[field] = median, max(1.0, 1.4826 * mad)
        support = np.asarray([float(record["actual_surface_points"]) for record in members])
        support_median = max(1.0, float(np.median(support)))
        for record in members:
            reasons = []
            severities = []
            for field, wording in (
                ("bidirectional_mean_um", "high overlap-region directional SD"),
                ("full_target_to_ct_mean_um", "high full-target missing-feature SD"),
            ):
                z = (float(record[field]) - centers[field]) / scales[field]
                if z > 2.5:
                    reasons.append(wording)
                    severities.append(z)
            if float(record["actual_surface_points"]) < 0.55 * support_median:
                reasons.append("low retained CT surface support")
                severities.append(3.0)
            if len(reasons) >= 2 or (severities and max(severities) > 3.5):
                status = "high-priority review"
            elif reasons:
                status = "review"
            else:
                status = "typical"
            record["diagnostic_status"] = status
            record["diagnostic_reasons"] = "; ".join(reasons) if reasons else "none"
            record["included_in_statistics"] = True


def pooled_summary(rows: list[dict[str, object]], arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    result: dict[str, object] = {}
    mappings = {
        "ct_to_target": "ct_to_target_um",
        "target_to_ct": "target_to_ct_um",
        "signed_ct_to_target": "signed_ct_to_target_um",
        "signed_target_to_ct": "signed_target_to_ct_um",
        "full_target_to_ct": "full_target_to_ct_um",
    }
    for name, key in mappings.items():
        values = np.concatenate([item[key] for item in arrays.values()])
        result[name] = {
            "pooled_mean_um": float(np.mean(values)),
            "pooled_std_um": float(np.std(values, ddof=1)),
            "pooled_median_um": float(np.median(values)),
            "pooled_p05_um": float(np.percentile(values, 5)),
            "pooled_p95_um": float(np.percentile(values, 95)),
        }
    result["equal_cell"] = {
        "ct_to_target_mean_um": float(np.mean([float(r["ct_to_target_mean_um"]) for r in rows])),
        "ct_to_target_cell_to_cell_std_um": float(np.std([float(r["ct_to_target_mean_um"]) for r in rows], ddof=1)),
        "target_to_ct_mean_um": float(np.mean([float(r["target_to_ct_mean_um"]) for r in rows])),
        "target_to_ct_cell_to_cell_std_um": float(np.std([float(r["target_to_ct_mean_um"]) for r in rows], ddof=1)),
        "bidirectional_mean_um": float(np.mean([float(r["bidirectional_mean_um"]) for r in rows])),
        "bidirectional_cell_to_cell_std_um": float(np.std([float(r["bidirectional_mean_um"]) for r in rows], ddof=1)),
        "full_target_to_ct_mean_um": float(np.mean([float(r["full_target_to_ct_mean_um"]) for r in rows])),
        "full_target_to_ct_cell_to_cell_std_um": float(np.std([float(r["full_target_to_ct_mean_um"]) for r in rows], ddof=1)),
        "symmetric_geometric_r2_mean": float(np.mean([float(r["symmetric_geometric_r2"]) for r in rows])),
    }
    return result


def save_distributions(arrays: dict[str, dict[str, np.ndarray]]) -> Path:
    datasets = [
        ("Unsigned CT to target", "ct_to_target_um", "#00a9c7", False),
        ("Unsigned target to CT", "target_to_ct_um", "#d94ea8", False),
        ("Signed CT to target", "signed_ct_to_target_um", "#2070d6", True),
        ("Signed target to CT", "signed_target_to_ct_um", "#a834ad", True),
        ("Full target to CT", "full_target_to_ct_um", "#e69f00", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    for axis, (title, key, color, signed) in zip(axes.ravel(), datasets):
        values = np.concatenate([item[key] for item in arrays.values()])
        if signed:
            bound = float(np.percentile(np.abs(values), 99.5))
            bins = np.linspace(-bound, bound, 85)
            axis.axvline(0.0, color="black", lw=0.8)
        else:
            bound = float(np.percentile(values, 99.5))
            bins = np.linspace(0.0, bound, 85)
        axis.hist(values, bins=bins, color=color, alpha=0.82)
        axis.axvline(np.mean(values), color="#202020", ls="--", label=f"mean {np.mean(values):.1f} um")
        axis.set(title=title, xlabel="Surface deviation (um)", ylabel="Raw surface-point count")
        axis.legend(frameon=False, fontsize=8)
    axes.ravel()[-1].axis("off")
    destination = OUT / "final_gyroid_sheet_surface_deviation_distributions.png"
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    return destination


def save_overview(rows: list[dict[str, object]], grid: np.ndarray, ct: np.ndarray, field: np.ndarray) -> tuple[Path, Path]:
    projection = np.percentile(ct[:, :Y_STOP, :], 95, axis=1)
    low, high = np.percentile(projection, (1.0, 99.7))
    colors = {"typical": "#37e36d", "review": "#ffd43b", "high-priority review": "#ff5b5b"}
    row_map = {str(record["cell_id"]): record for record in rows}
    fig, axis = plt.subplots(figsize=(9, 15), constrained_layout=True)
    axis.imshow(projection, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
    for row in range(VISIBLE_ROWS):
        axis.plot(grid[row, :, 1], grid[row, :, 0], color="#e040fb", lw=0.8, alpha=0.8)
    for column in range(COLUMNS):
        axis.plot(grid[:, column, 1], grid[:, column, 0], color="#e040fb", lw=0.8, alpha=0.8)
    for row in range(VISIBLE_ROWS):
        for column in range(COLUMNS):
            key = cid(row, column)
            if key in set(report_ids()):
                status = str(row_map[key]["diagnostic_status"])
                color, marker = colors[status], "o"
            else:
                color, marker = "#ff9f1c", "x"
            axis.scatter(grid[row, column, 1], grid[row, column, 0], s=56, marker=marker, color=color, edgecolors="black" if marker == "o" else None, linewidths=0.6)
            axis.text(grid[row, column, 1], grid[row, column, 0], f"{row:02d},{column}", fontsize=5.2, ha="left", va="bottom", bbox={"facecolor":"white", "alpha":0.72, "pad":0.25, "edgecolor":"none"})
    axis.set(
        title=f"Final {GEOMETRY_LABEL} diagnostic overview\nGreen=typical, yellow=review, red=high-priority review; orange x=context only",
        xlabel="scanner X voxel (transverse z)", ylabel="scanner Z voxel (longitudinal l)"
    )
    overview = OUT / "final_gyroid_sheet_cell_diagnostic_overview.png"
    fig.savefig(overview, dpi=230, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 14), constrained_layout=True)
    x, z = grid[:, :, 1], grid[:, :, 0]
    axis.quiver(x, z, field[:, :, 2] * VOXEL_UM, -field[:, :, 0] * VOXEL_UM, np.linalg.norm(field, axis=2) * VOXEL_UM, cmap="viridis", angles="xy", scale_units="xy", scale=1.0)
    axis.invert_yaxis()
    axis.set_aspect("equal", adjustable="box")
    axis.set(title="Bounded smooth residual displacement field", xlabel="scanner X voxel", ylabel="scanner Z voxel")
    field_path = OUT / "final_gyroid_sheet_smooth_displacement_field.png"
    fig.savefig(field_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return overview, field_path


def json_points(points: np.ndarray, center: np.ndarray, maximum: int) -> list[list[float]]:
    sampled = evenly_sample(points, maximum)
    return np.round((sampled - center)[:, [2, 1, 0]] * VOXEL_UM, 1).tolist()


def save_interactive(
    rows: list[dict[str, object]],
    actual: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    full_target: dict[str, np.ndarray],
) -> Path:
    row_map = {str(record["cell_id"]): record for record in rows}
    payload = []
    for key in report_ids():
            _, row_text, column_text = key.split("_")
            row, column = int(row_text[1:]), int(column_text[1:])
            center = np.mean(target[key], axis=0)
            context_ids = [name for name in neighbors(row, column) if name != key]
            context = np.vstack([actual[name] for name in context_ids if len(actual[name])])
            payload.append(
                {
                    "id": key,
                    "ct": json_points(actual[key], center, 2200),
                    "target": json_points(target[key], center, 2200),
                    "full": json_points(full_target[key], center, 2200),
                    "context": json_points(context, center, 1700),
                    "metrics": row_map[key],
                }
            )
    data = json.dumps(payload, separators=(",", ":"))
    destination = OUT / "final_analysis_per_cell_interactive_3d.html"
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#111;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#222;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Final gyroid-sheet cell fits</b><select id='pick'></select><label><input id='target' type='checkbox' checked> fitted target</label><label><input id='ctx' type='checkbox'> gray neighbor CT context</label><label><input id='full' type='checkbox'> full nominal target thickness</label><span id='stats'></span></header><div id='plot'></div><script>const cells={data},p=document.getElementById('pick');cells.forEach((c,i)=>{{let o=document.createElement('option');o.value=i;o.textContent=c.id+' · '+c.metrics.diagnostic_status;p.appendChild(o)}});function tr(a,n,c,o,s){{return{{type:'scatter3d',mode:'markers',name:n,x:a.map(q=>q[0]),y:a.map(q=>q[1]),z:a.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}function draw(){{let c=cells[+p.value],q=[];if(document.getElementById('ctx').checked)q.push(tr(c.context,'neighbor CT context','#8b8b8b',.16,1.3));q.push(tr(c.ct,'owned CT','#00d5ef',.82,2.5));if(document.getElementById('target').checked)q.push(tr(c.target,'overlap target','#ef4fff',.34,1.8));if(document.getElementById('full').checked)q.push(tr(c.full,'full nominal target','#f2b632',.22,1.6));let m=c.metrics;document.getElementById('stats').textContent=`CT→T ${{(+m.ct_to_target_mean_um).toFixed(1)}} · T→CT ${{(+m.target_to_ct_mean_um).toFixed(1)}} · bi ${{(+m.bidirectional_mean_um).toFixed(1)}} um · R² ${{(+m.symmetric_geometric_r2).toFixed(3)}} · ${{m.diagnostic_status}}`;Plotly.react('plot',q,{{paper_bgcolor:'#111',font:{{color:'#eee'}},margin:{{l:0,r:0,t:0,b:0}},scene:{{aspectmode:'data',xaxis:{{title:'transverse z'}},yaxis:{{title:'thickness rho'}},zaxis:{{title:'longitudinal l'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}p.onchange=draw;for(const id of ['target','ctx','full'])document.getElementById(id).onchange=draw;draw();</script></body></html>""",
        encoding="utf-8",
    )
    return destination


def write_docx(summary: dict[str, object]) -> Path:
    steps = [
        ("1. Dataset and design", "The intended gyroid-sheet target is 23 longitudinal rows by one thickness cell by four transverse columns. The CT mini-volume contains 20 visible rows."),
        ("2. Manual landmarks", "The user clicked one visually identifiable longitudinal hole in every cell of 18 complete rows by four columns. Raw clicks are preserved. They are landmarks, not geometric centroids and not ownership faces. Rows 18-19 are smooth extrapolations used only for context."),
        ("3. Segmentation", f"One global raw-intensity threshold of {summary['fixed_raw_threshold']:.1f}, obtained by global Otsu segmentation inside the lattice ROI, is used for every cell. Threshold offsets are screened only as sensitivity analysis; no cell receives a separately optimized threshold."),
        ("4. Lattice and ownership", "A smooth lattice follows the manually observed bend. CT surface vertices are assigned to their nearest pitch-normalized lattice node within extrapolated outer faces. The continuous tiled target is first oriented, phase shifted, and smoothly displaced; only then are its points assigned to the same fixed ownership boxes. This order prevents a transformed target cloud from crossing a boundary while retaining the wrong cell label. Ownership is gap-free and nonoverlapping, and neighbor halos reduce sensitivity to the precise shared face."),
        ("5. Thickness handling", f"Scanner thickness slices 0-{Y_STOP-1} are retained and slice {Y_STOP} is excluded. Artificial crop-face surfaces are omitted. Overlap SD uses only the mutually observed thickness. Full-target-to-CT additionally retains the nominal target thickness so missing thickness features contribute to that metric. The beginning-side target and CT coordinates are not independently translated."),
        ("6. Curvilinear anisotropic lattice mapping", "The ideal 65-cubed cell is mapped with the full local two-dimensional Jacobian of the smooth manual lattice. Longitudinal and transverse tangent vectors therefore supply neighbor-consistent local rotation, shear, and anisotropic pitch. This follows CT-observed waviness without granting cells independent unconstrained affine transforms."),
        ("7. Feature-constrained symmetry and periodic phase", f"The ideal and CT cells both show their two dominant projected holes separated along l. Orientations that exchange l and transverse z (90/270 degrees) are therefore excluded even if dense nearest-surface scoring favors them. All eight axis-sign combinations are screened, including the previously omitted simultaneous rho/z reversal representing a 180-degree rotation about l. Candidate symmetries and longitudinal hole branches are ranked primarily by a combination of three-dimensional and through-thickness feature-density correlation across representative cells. Correlations within {FEATURE_CORRELATION_TOLERANCE:.3f} are treated as tied, because smaller differences are not visually decisive; cross-sectional and nearest-surface agreement resolve that tie. Transverse and thickness phase are locked because the manual hole landmarks do not justify free phase changes on those axes. The selected orientation is {summary['selected_orientation']} and the selected l/rho/z phase is {summary['periodic_phase_l_rho_z_vox']} voxels."),
        ("8. Smooth residual displacement", "A bounded displacement field is fitted on the complete 20-by-4 visible lattice, with inferred rows downweighted. Gaussian smoothness is selected using deterministic held-out points. The maximum displacement is capped at three voxels."),
        ("9. Halo-aware SD and triangle validation", "For each reported cell, CT-to-target distances query the target in its one-ring neighborhood and target-to-CT distances query neighboring CT. Their mean is the bidirectional SD. Signed values use the nearest reference-surface normal; unsigned values are magnitudes. The finalized fit is additionally validated without re-optimization by measuring CT and target surface vertices to the continuous triangles of the opposite one-ring surface. This removes surface-sampling density as a major contribution to the reported distance and includes a 12-versus-24 candidate-triangle convergence check."),
        ("10. Reporting and QC", "All 72 manually supported cells remain in statistics. Typical, review, and high-priority review are relative diagnostic labels based on within-column outliers or low surface support. No absolute SD gate rejects a print."),
        ("11. Required representative alignment visuals", "For every analyzed geometry, at least three cells must receive the complete visual audit: a low-SD typical cell, a median-SD typical cell, and a high-error review cell. Each audit includes separate and overlaid isometric CT/target views, three orthographic projections, unsigned and signed distance-colored surfaces, matched thin-slab cross-sections, and an interactive 3-D viewer. Owned CT is cyan, fitted target is magenta, and neighbor-halo CT is light gray so ownership boundaries cannot masquerade as missing geometry."),
        ("12. Adopted post-visual diagnostics", "A bounded residual rigid or similarity transform may be screened as registration QC using deterministic withheld surface points. A transform that reaches its rotation, translation, or scale limit is treated as evidence of possible phase, ownership, missing-topology, or extraction error rather than automatically accepted. A smooth nonfolding local deformation field may be reported separately with displacement, principal-stretch, and Jacobian statistics as a secondary manufacturing-distortion analysis. Neither procedure replaces or lowers the primary undeformed neighbor-halo SD."),
        ("13. Experimental methods not adopted as SD corrections", "Voxel-occupancy hole centers are retained as projected phase and landmark diagnostics, but two projected holes do not determine thickness phase and did not improve withheld three-dimensional SD in the representative-cell pilot. Projected marching-cubes density skeletons are excluded because mesh sampling creates artificial texture. Material medial-sheet fitting is excluded from final quantification because the CT medial topology was incomplete and fitted transforms reached physical bounds. Three-dimensional void-channel axes through thickness remain a proposed future extension, not a current analysis step."),
    ]
    body = "".join(
        f"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{escape(title)}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>"
        for title, text in steps
    )
    document = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body><w:p><w:r><w:rPr><w:b/><w:sz w:val='32'/></w:rPr><w:t>Revised gyroid-sheet CT unit-cell analysis procedure</w:t></w:r></w:p>{body}<w:sectPr><w:pgSz w:w='12240' w:h='15840'/><w:pgMar w:top='1080' w:right='1080' w:bottom='1080' w:left='1080'/></w:sectPr></w:body></w:document>"""
    content_types = """<?xml version='1.0' encoding='UTF-8'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>"""
    relationships = """<?xml version='1.0' encoding='UTF-8'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>"""
    destination = OUT / "renewed_gyroid_sheet_surface_deviation_procedure.docx"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)
    return destination


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid, manual = load_lattice()
    ct = tifffile.imread(CT_PATH).astype(np.float32)
    ct_for_analysis = ct[:, :Y_STOP, :]
    target_mask = np.load(TARGET_PATH).astype(bool)
    threshold = global_otsu(ct, grid)
    print(f"fixed global Otsu threshold={threshold:.3f}", flush=True)

    selected_mask = segment(ct_for_analysis, threshold)
    actual_vertices, actual_normals_all = surface_vertices_normals(selected_mask)
    inside, actual_labels = label_actual(actual_vertices, grid)
    actual_vertices, actual_normals_all = actual_vertices[inside], actual_normals_all[inside]
    actual = point_maps(actual_vertices, actual_labels)
    actual_normals = normal_maps(actual_normals_all, actual_labels)

    local, _, local_normals = periodic_cell_mesh(target_mask)
    selected_screen = SEEDS / OUT.name / "orientation_and_periodic_phase_screen.csv"
    if GEOMETRY_LABEL == "gyroid-sheet" and selected_screen.is_file():
        # Replay the archived phase selected for the reported gyroid-sheet fit.
        with selected_screen.open(newline="", encoding="utf-8-sig") as stream:
            orientation_screen = list(csv.DictReader(stream))
        (selected,) = [row for row in orientation_screen if row["selected"].lower() == "true"]
        orientation_name = selected["orientation"]
        orientation = dict(orientations())[orientation_name]
        phase = np.asarray([float(selected[f"phase_{axis}_vox"]) for axis in ("l", "rho", "z")])
        (OUT / selected_screen.name).write_bytes(selected_screen.read_bytes())
        print(f"reusing archived orientation and phase: {orientation_name}, {phase.tolist()}", flush=True)
    else:
        orientation_name, orientation, phase, orientation_screen = screen_orientation_phase(
            actual_vertices, local, local_normals, grid, target_mask.shape
        )
        write_csv(OUT / "orientation_and_periodic_phase_screen.csv", orientation_screen)

    fit_base, fit_normals, fit_labels, fit_r, fit_c = build_target(
        local, local_normals, grid, target_mask.shape, orientation, FIT_POINTS_PER_CELL
    )
    fit_base += phase
    row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
    column_pitch = float(np.median(np.diff(grid[:, :, 1], axis=1)))
    fit_r += phase[0] / row_pitch
    fit_c += phase[2] / column_pitch
    fit_inside, fit_labels = label_actual(fit_base, grid)
    fit_base = fit_base[fit_inside]
    fit_normals = fit_normals[fit_inside]
    fit_r = fit_r[fit_inside]
    fit_c = fit_c[fit_inside]
    fit_overlap = overlap_mask(fit_base)
    base = fit_base[fit_overlap]
    base_normals = fit_normals[fit_overlap]
    labels = fit_labels[fit_overlap]
    rcoord, ccoord = fit_r[fit_overlap], fit_c[fit_overlap]

    threshold_rows = []
    for offset in THRESHOLD_OFFSETS:
        candidate_threshold = threshold + offset
        mask = segment(ct_for_analysis, candidate_threshold)
        vertices, _ = surface_vertices_normals(mask)
        candidate_inside, _ = label_actual(vertices, grid)
        vertices = vertices[candidate_inside]
        score, ctt, ttc = robust_global_score(vertices, base, 22000)
        threshold_rows.append(
            {
                "threshold_raw": candidate_threshold,
                "offset_from_global_otsu": offset,
                "segmented_voxels": int(np.count_nonzero(mask)),
                "trimmed_ct_to_target_mean_um": ctt * VOXEL_UM,
                "trimmed_target_to_ct_mean_um": ttc * VOXEL_UM,
                "trimmed_bidirectional_mean_um": score * VOXEL_UM,
                "selected": offset == 0,
                "selection_policy": "global Otsu; SD is sensitivity only",
            }
        )
        print(f"threshold {candidate_threshold:.1f}: sensitivity bi={score*VOXEL_UM:.1f} um", flush=True)
    write_csv(OUT / "fixed_threshold_sensitivity_screen.csv", threshold_rows)

    field, field_screen = fit_smooth_field(actual, base, labels, rcoord, ccoord, grid)
    write_csv(OUT / "smooth_displacement_field_screen.csv", field_screen)
    displacement = interpolate_field(field, rcoord, ccoord)
    overlap_points = base + displacement
    overlap_target = point_maps(overlap_points, labels)
    overlap_target_normals = normal_maps(base_normals, labels)

    metric_base, metric_normals, metric_labels, metric_r, metric_c = build_target(
        local, local_normals, grid, target_mask.shape, orientation, METRIC_POINTS_PER_CELL
    )
    metric_base += phase
    metric_r += phase[0] / row_pitch
    metric_c += phase[2] / column_pitch
    metric_displacement = interpolate_field(field, metric_r, metric_c)
    metric_full = metric_base + metric_displacement
    metric_inside, metric_labels = label_actual(metric_full, grid)
    metric_full = metric_full[metric_inside]
    metric_normals = metric_normals[metric_inside]
    metric_labels = metric_labels
    full_target = point_maps(metric_full, metric_labels)
    metric_overlap_keep = overlap_mask(metric_full)
    metric_overlap = metric_full[metric_overlap_keep]
    metric_overlap_labels = metric_labels[metric_overlap_keep]
    metric_overlap_normals = metric_normals[metric_overlap_keep]
    target = point_maps(metric_overlap, metric_overlap_labels)
    target_normals = normal_maps(metric_overlap_normals, metric_overlap_labels)

    rows, arrays = directional_metrics(actual, actual_normals, target, target_normals, full_target)
    classify_diagnostics(rows)
    write_csv(OUT / "final_gyroid_sheet_cell_surface_deviation.csv", rows)
    np.savez_compressed(
        OUT / "final_gyroid_sheet_surface_deviation_distributions_um.npz",
        **{
            f"{key}_{name}": values
            for key, item in arrays.items()
            for name, values in item.items()
        },
    )
    distributions = save_distributions(arrays)
    overview, field_figure = save_overview(rows, grid, ct, field)
    interactive = save_interactive(rows, actual, target, full_target)

    status_counts = {
        status: sum(str(row["diagnostic_status"]) == status for row in rows)
        for status in ("typical", "review", "high-priority review")
    }
    summary: dict[str, object] = {
        "dataset": str(CT_ROOT),
        "intended_design_grid_l_rho_z": [INTENDED_ROWS, 1, COLUMNS],
        "visible_ct_grid_l_rho_z": [VISIBLE_ROWS, 1, COLUMNS],
        "manual_reporting_grid_l_rho_z": [REPORT_ROWS, 1, COLUMNS],
        "cells_reported": REPORT_ROWS * COLUMNS,
        "low_confidence_context_cells": (VISIBLE_ROWS - REPORT_ROWS) * COLUMNS,
        "outside_crop_design_cells": (INTENDED_ROWS - VISIBLE_ROWS) * COLUMNS,
        "fixed_raw_threshold": threshold,
        "threshold_selection": "one global Otsu threshold inside lattice ROI; no per-cell threshold optimization",
        "overlap_scanner_y": [0, Y_STOP],
        "nominal_target_thickness_voxels": int(target_mask.shape[1]),
        "nominal_missing_thickness_fraction_from_extent": 1.0 - Y_STOP / target_mask.shape[1],
        "beginning_side_zeroing": "target and CT share scanner rho=0; no independent rho translation",
        "selected_orientation": orientation_name,
        "orientation_constraint": (
            "two-hole feature pair must remain longitudinal; l/z axis exchanges are excluded; "
            "all eight axis-sign combinations, including 180 degrees about l, are screened"
        ),
        "phase_selection": (
            "longitudinal hole branch selected by combined 3-D/projected feature correlation; "
            f"correlations within {FEATURE_CORRELATION_TOLERANCE:.3f} are tied and resolved by "
            "cross-sectional/nearest-surface agreement; transverse and thickness phases locked"
        ),
        "target_ownership_order": (
            "orient and phase-shift continuous tiled target, apply smooth field, then relabel "
            "to the same gap-free CT ownership boxes"
        ),
        "ownership_phase_l_vox": float(OWNERSHIP_PHASE_L_VOX),
        "periodic_phase_l_rho_z_vox": phase.tolist(),
        "local_pitch": {
            "median_l_vox": float(np.median(np.diff(np.median(grid[:, :, 0], axis=1)))),
            "median_z_vox": float(np.median(np.diff(grid[:, :, 1], axis=1))),
            "anisotropic_design_scale_median_l_rho_z": [
                float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))) / target_mask.shape[0]),
                1.0,
                float(np.median(np.diff(grid[:, :, 1], axis=1)) / target_mask.shape[2]),
            ],
        },
        "lattice_mapping_model": (
            "full local l/z Jacobian from the smooth manual landmark grid; "
            "includes coherent local rotation, shear, and anisotropic pitch"
        ),
        "smooth_field": {
            "selected_sigma_cells": next(float(item["sigma_cells"]) for item in field_screen if item["selected"]),
            "rms_um": float(np.sqrt(np.mean(np.sum(field * field, axis=2)))) * VOXEL_UM,
            "maximum_um": float(np.max(np.linalg.norm(field, axis=2))) * VOXEL_UM,
        },
        "surface_deviation": pooled_summary(rows, arrays),
        "diagnostic_status_counts": status_counts,
        "diagnostic_policy": "relative review labels only; all 72 manual cells remain in statistics",
        "outputs": {
            "cell_csv": str(OUT / "final_gyroid_sheet_cell_surface_deviation.csv"),
            "distribution_figure": str(distributions),
            "diagnostic_overview": str(overview),
            "field_figure": str(field_figure),
            "interactive_3d": str(interactive),
        },
    }
    summary_path = OUT / "final_gyroid_sheet_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    procedure = write_docx(summary)
    summary["outputs"]["procedure_docx"] = str(procedure)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT / "final_gyroid_sheet_pointmaps_and_field.npz",
        actual_points=actual_vertices,
        actual_labels=actual_labels,
        target_overlap_points=metric_overlap,
        target_overlap_labels=metric_overlap_labels,
        target_full_points=metric_full,
        target_full_labels=metric_labels,
        smooth_field_vox=field,
        lattice_grid_zx=grid,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
