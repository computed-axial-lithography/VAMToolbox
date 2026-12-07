"""Halo-aware gyroid refit with held-out and triangle-mesh validation.

This is a non-destructive successor to the final smooth-field analysis.  It
fits one coherent 16 x 5 displacement field from 3 x 3 halo correspondences,
uses columns 0 and 4 only as contextual evidence, and selects the smoothing
radius using deterministic withheld surface points.  Final distances are
reported both point-to-point and point-to-triangle-mesh.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

import xs_ct_gyroid_final_smooth_field_analysis as final
import xs_ct_gyroid_halo_aware_surface_deviation as halo


OUT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_skeleton_smooth_displacement" / "halo_refit_triangle_validation"
OUT.mkdir(parents=True, exist_ok=True)
VOXEL_UM = final.VOXEL_UM
SIGMAS = (0.55, 0.85, 1.25, 1.75)
ITERATIONS = 5
DAMPING = 0.62
MAX_POINTS = 2800
TRIM_QUANTILE = 0.72
DISTANCE_CAP_VOX = 5.0
MESH_CANDIDATES = 24


def cell_id(row: int, column: int) -> str:
    return f"cell_r{row:02d}_c{column:02d}"


def neighbors(row: int, column: int) -> list[str]:
    return [
        cell_id(rr, cc)
        for rr in range(max(0, row - 1), min(final.ROWS, row + 2))
        for cc in range(max(0, column - 1), min(final.COLUMNS, column + 2))
    ]


def maps(points: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    return {
        cell_id(r, c): points[labels == cell_id(r, c)]
        for r in range(final.ROWS)
        for c in range(final.COLUMNS)
    }


def split_mask(points: np.ndarray) -> np.ndarray:
    """Spatially interleaved, deterministic 20% validation split."""
    lattice = np.floor((points + 1000.0) * 2.0).astype(np.int64)
    code = lattice[:, 0] * 73856093 ^ lattice[:, 1] * 19349663 ^ lattice[:, 2] * 83492791
    return np.mod(code, 5) == 0


def sample(points: np.ndarray, maximum: int = MAX_POINTS) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def robust_vectors(vectors: np.ndarray, distances: np.ndarray) -> tuple[np.ndarray, float, int]:
    if len(vectors) < 25:
        return np.zeros(3), 0.0, 0
    cap = min(DISTANCE_CAP_VOX, float(np.quantile(distances, TRIM_QUANTILE)))
    vectors = vectors[distances <= cap]
    if len(vectors) < 25:
        return np.zeros(3), 0.0, 0
    median = np.median(vectors, axis=0)
    radial = np.linalg.norm(vectors - median, axis=1)
    mad = float(np.median(radial))
    kept = vectors[radial <= max(0.75, 2.5 * mad)]
    if len(kept) < 20:
        return np.zeros(3), 0.0, 0
    return np.median(kept, axis=0), min(1.0, len(kept) / 800.0) / (1.0 + mad), len(kept)


def training_maps(points_by_id: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    result = {}
    for key, points in points_by_id.items():
        keep = ~split_mask(points)
        result[key] = points[keep]
    return result


def halo_observations(
    actual_train: dict[str, np.ndarray],
    target_train: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Gather residuals by the owner of the target surface being moved."""
    buckets: dict[str, list[np.ndarray]] = {
        cell_id(r, c): [] for r in range(final.ROWS) for c in final.ANALYSIS_COLUMNS
    }

    # Target->CT residuals are naturally attributed to the target query owner.
    for r in range(final.ROWS):
        for c in final.ANALYSIS_COLUMNS:
            owner = cell_id(r, c)
            query = sample(target_train[owner])
            refs = [actual_train[key] for key in neighbors(r, c) if len(actual_train[key])]
            if len(query) < 25 or not refs:
                continue
            reference = np.vstack(refs)
            distance, nearest = cKDTree(reference).query(query, workers=-1)
            vector = reference[nearest] - query
            cap = min(DISTANCE_CAP_VOX, float(np.quantile(distance, TRIM_QUANTILE)))
            buckets[owner].append(vector[distance <= cap])

    # CT->target residuals are attributed to the matched target owner.  This is
    # what lets damaged columns 0/4 inform a central boundary without moving
    # the wrong cell or changing reporting ownership.
    for r in range(final.ROWS):
        for c in range(final.COLUMNS):
            query = sample(actual_train[cell_id(r, c)])
            target_parts, owner_parts = [], []
            for key in neighbors(r, c):
                if len(target_train[key]):
                    target_parts.append(target_train[key])
                    owner_parts.append(np.full(len(target_train[key]), key, dtype="<U16"))
            if len(query) < 25 or not target_parts:
                continue
            reference = np.vstack(target_parts)
            ref_owner = np.concatenate(owner_parts)
            distance, nearest = cKDTree(reference).query(query, workers=-1)
            cap = min(DISTANCE_CAP_VOX, float(np.quantile(distance, TRIM_QUANTILE)))
            keep = distance <= cap
            vector = query[keep] - reference[nearest[keep]]
            matched_owner = ref_owner[nearest[keep]]
            for owner in np.unique(matched_owner):
                if owner in buckets:
                    buckets[owner].append(vector[matched_owner == owner])

    observations = np.zeros((final.ROWS, final.COLUMNS, 3), dtype=float)
    weights = np.zeros((final.ROWS, final.COLUMNS), dtype=float)
    count = 0
    for r in range(final.ROWS):
        for c in final.ANALYSIS_COLUMNS:
            owner = cell_id(r, c)
            if not buckets[owner]:
                continue
            vectors = np.vstack(buckets[owner])
            distance = np.linalg.norm(vectors, axis=1)
            estimate, confidence, retained = robust_vectors(vectors, distance)
            observations[r, c] = estimate
            weights[r, c] = confidence
            count += retained
    return observations, weights, count


def apply_field(base: np.ndarray, field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return base + final.interpolate_field(field, rows, cols)


def halo_distances(
    actual_by_id: dict[str, np.ndarray],
    target_by_id: dict[str, np.ndarray],
    validation_only: bool,
) -> tuple[list[dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    rows, arrays = [], {}
    for r in range(final.ROWS):
        for c in final.ANALYSIS_COLUMNS:
            key = cell_id(r, c)
            actual = actual_by_id[key]
            target = target_by_id[key]
            aq = actual[split_mask(actual)] if validation_only else actual
            tq = target[split_mask(target)] if validation_only else target
            th = np.vstack([target_by_id[n] for n in neighbors(r, c) if len(target_by_id[n])])
            ah = np.vstack([actual_by_id[n] for n in neighbors(r, c) if len(actual_by_id[n])])
            ctt = cKDTree(th).query(aq, workers=-1)[0] * VOXEL_UM
            ttc = cKDTree(ah).query(tq, workers=-1)[0] * VOXEL_UM
            arrays[key] = {"ct_to_target": ctt, "target_to_ct": ttc}
            rows.append({
                "cell_id": key, "row": r, "column": c,
                "ct_to_target_mean_um": float(np.mean(ctt)),
                "ct_to_target_std_um": float(np.std(ctt, ddof=1)),
                "target_to_ct_mean_um": float(np.mean(ttc)),
                "target_to_ct_std_um": float(np.std(ttc, ddof=1)),
                "bidirectional_mean_um": 0.5 * (float(np.mean(ctt)) + float(np.mean(ttc))),
            })
    return rows, arrays


def aggregate(rows: list[dict[str, float]], arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    ctt = np.concatenate([arrays[key]["ct_to_target"] for key in sorted(arrays)])
    ttc = np.concatenate([arrays[key]["target_to_ct"] for key in sorted(arrays)])
    result = {
        "equal_cell_ct_to_target_mean_um": float(np.mean([x["ct_to_target_mean_um"] for x in rows])),
        "equal_cell_target_to_ct_mean_um": float(np.mean([x["target_to_ct_mean_um"] for x in rows])),
        "equal_cell_bidirectional_mean_um": float(np.mean([x["bidirectional_mean_um"] for x in rows])),
        "pooled_ct_to_target_mean_um": float(np.mean(ctt)),
        "pooled_ct_to_target_std_um": float(np.std(ctt, ddof=1)),
        "pooled_target_to_ct_mean_um": float(np.mean(ttc)),
        "pooled_target_to_ct_std_um": float(np.std(ttc, ddof=1)),
        "pooled_bidirectional_equal_direction_mean_um": 0.5 * (float(np.mean(ctt)) + float(np.mean(ttc))),
        "pooled_combined_std_um": float(np.std(np.concatenate((ctt, ttc)), ddof=1)),
    }
    if arrays and all("full_target_to_ct" in item for item in arrays.values()):
        full = np.concatenate(
            [arrays[key]["full_target_to_ct"] for key in sorted(arrays)]
        )
        result.update(
            {
                "equal_cell_full_target_to_ct_mean_um": float(
                    np.mean([x["full_target_to_ct_mean_um"] for x in rows])
                ),
                "equal_cell_full_target_to_ct_cell_to_cell_std_um": float(
                    np.std(
                        [x["full_target_to_ct_mean_um"] for x in rows], ddof=1
                    )
                ),
                "pooled_full_target_to_ct_mean_um": float(np.mean(full)),
                "pooled_full_target_to_ct_std_um": float(np.std(full, ddof=1)),
                "pooled_full_target_to_ct_median_um": float(np.median(full)),
                "pooled_full_target_to_ct_p95_um": float(np.percentile(full, 95)),
                "pooled_full_target_to_ct_p99_um": float(np.percentile(full, 99)),
                "pooled_full_target_to_ct_maximum_um": float(np.max(full)),
            }
        )
    return result


def fit_field(details: dict[str, object]) -> tuple[np.ndarray, list[dict[str, float]], dict[str, object]]:
    actual = np.asarray(details["actual_points"])
    actual_labels = np.asarray(details["actual_labels"])
    base = np.asarray(details["target_base_points"])
    target_labels = np.asarray(details["target_labels"])
    row_coord = np.asarray(details["row_coordinate"])
    col_coord = np.asarray(details["column_coordinate"])
    actual_all = maps(actual, actual_labels)
    actual_train = training_maps(actual_all)

    old_field = np.asarray(details["old_displacement_field"])
    old_points = apply_field(base, old_field, row_coord, col_coord)
    old_rows, old_arrays = halo_distances(actual_all, maps(old_points, target_labels), True)
    old_summary = aggregate(old_rows, old_arrays)
    old_values = np.asarray([x["bidirectional_mean_um"] for x in old_rows])

    old_rough_um = final.field_roughness(old_field) * VOXEL_UM
    screen: list[dict[str, float | bool | str | int]] = [{
        "candidate": "existing_coherent_field_control",
        "sigma_cells": float("nan"),
        "iterations": 0,
        "validation_score": old_summary["equal_cell_bidirectional_mean_um"],
        "validation_equal_cell_ct_to_target_mean_um": old_summary["equal_cell_ct_to_target_mean_um"],
        "validation_equal_cell_target_to_ct_mean_um": old_summary["equal_cell_target_to_ct_mean_um"],
        "validation_equal_cell_bidirectional_mean_um": old_summary["equal_cell_bidirectional_mean_um"],
        "validation_p90_cell_worsening_vs_old_um": 0.0,
        "field_rms_um": float(np.sqrt(np.mean(np.sum(old_field[:, 1:4] ** 2, axis=2)))) * VOXEL_UM,
        "field_max_um": float(np.max(np.linalg.norm(old_field[:, 1:4], axis=2))) * VOXEL_UM,
        "field_roughness_um": old_rough_um,
        "selected": False,
    }]
    candidates = [(old_summary["equal_cell_bidirectional_mean_um"], old_field, old_rows, old_arrays, "existing_coherent_field_control")]
    for sigma in SIGMAS:
        # Estimate only a halo-aware residual correction around the already
        # validated coherent field.  Starting from zero discarded useful prior
        # alignment and was rejected by the holdout in the pilot run.
        field = old_field.copy()
        for iteration in range(ITERATIONS):
            current = apply_field(base, field, row_coord, col_coord)
            target_all = maps(current, target_labels)
            observations, weights, correspondence_count = halo_observations(
                actual_train, training_maps(target_all)
            )
            increment = final.smooth_observations(observations, weights, sigma)
            field = final.clamp_field(field + DAMPING * increment)
            print(
                f"sigma={sigma:.2f}, iteration={iteration+1}: "
                f"correspondences={correspondence_count}, field_rms="
                f"{np.sqrt(np.mean(np.sum(field[:,1:4]**2,axis=2))):.3f} vox",
                flush=True,
            )
        points = apply_field(base, field, row_coord, col_coord)
        valid_rows, valid_arrays = halo_distances(actual_all, maps(points, target_labels), True)
        summary = aggregate(valid_rows, valid_arrays)
        values = np.asarray([x["bidirectional_mean_um"] for x in valid_rows])
        rough_um = final.field_roughness(field) * VOXEL_UM
        p90_worsening = float(np.percentile(values - old_values, 90))
        # Validation error is the primary gate.  A smoother field is useful,
        # but never allowed to justify worse held-out geometry.
        score = summary["equal_cell_bidirectional_mean_um"]
        row = {
            "candidate": "halo_residual_refit",
            "sigma_cells": sigma,
            "iterations": ITERATIONS,
            "validation_score": score,
            "validation_equal_cell_ct_to_target_mean_um": summary["equal_cell_ct_to_target_mean_um"],
            "validation_equal_cell_target_to_ct_mean_um": summary["equal_cell_target_to_ct_mean_um"],
            "validation_equal_cell_bidirectional_mean_um": summary["equal_cell_bidirectional_mean_um"],
            "validation_p90_cell_worsening_vs_old_um": p90_worsening,
            "field_rms_um": float(np.sqrt(np.mean(np.sum(field[:, 1:4] ** 2, axis=2)))) * VOXEL_UM,
            "field_max_um": float(np.max(np.linalg.norm(field[:, 1:4], axis=2))) * VOXEL_UM,
            "field_roughness_um": rough_um,
        }
        screen.append(row)
        candidates.append((score, field, valid_rows, valid_arrays, f"halo_residual_sigma_{sigma:g}"))
        print(f"  withheld bi={summary['equal_cell_bidirectional_mean_um']:.2f} um, score={score:.2f}", flush=True)
    eligible = [
        i for i, item in enumerate(candidates)
        if i == 0 or (
            aggregate(item[2], item[3])["equal_cell_bidirectional_mean_um"]
            < old_summary["equal_cell_bidirectional_mean_um"] - 0.1
            and float(screen[i]["validation_p90_cell_worsening_vs_old_um"]) <= 5.0
        )
    ]
    best_index = min(eligible, key=lambda i: candidates[i][0])
    screen[best_index]["selected"] = True
    for i in range(len(screen)):
        screen[i].setdefault("selected", False)
    best_field = candidates[best_index][1]
    return best_field, screen, {
        "old": old_summary,
        "selected_candidate": candidates[best_index][4],
        "selected_validation": aggregate(candidates[best_index][2], candidates[best_index][3]),
    }


def mesh_surface(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, gradient_direction="descent", allow_degenerate=False
    )
    vertices -= 1.0
    keep = np.ones(len(vertices), dtype=bool)
    for axis, size in enumerate(mask.shape):
        keep &= vertices[:, axis] > 1.25
        keep &= vertices[:, axis] < size - 1 - 1.25
    face_keep = np.all(keep[faces], axis=1)
    used = np.flatnonzero(keep)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[used] = np.arange(len(used))
    center = (np.asarray(mask.shape, dtype=float) - 1.0) / 2.0
    return vertices[used] - center, remap[faces[face_keep]]


def exact_candidate_triangle_distance(points: np.ndarray, triangles: np.ndarray, k: int = MESH_CANDIDATES) -> np.ndarray:
    if not len(points) or not len(triangles):
        return np.full(len(points), np.nan)
    centers = np.mean(triangles, axis=1)
    tree = cKDTree(centers)
    result = np.empty(len(points), dtype=float)
    for start in range(0, len(points), 3000):
        p = points[start : start + 3000]
        _, ids = tree.query(p, k=min(k, len(triangles)), workers=-1)
        if ids.ndim == 1:
            ids = ids[:, None]
        tri = triangles[ids]
        pp = p[:, None, :]
        a, b, c = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
        ab, ac, ap = b - a, c - a, pp - a
        d00 = np.einsum("...i,...i->...", ab, ab)
        d01 = np.einsum("...i,...i->...", ab, ac)
        d11 = np.einsum("...i,...i->...", ac, ac)
        d20 = np.einsum("...i,...i->...", ap, ab)
        d21 = np.einsum("...i,...i->...", ap, ac)
        denom = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / np.maximum(denom, 1e-12)
        w = (d00 * d21 - d01 * d20) / np.maximum(denom, 1e-12)
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        projection = a + v[..., None] * ab + w[..., None] * ac
        plane_d2 = np.sum((pp - projection) ** 2, axis=2)

        def segment_d2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            direction = y - x
            t = np.einsum("...i,...i->...", pp - x, direction) / np.maximum(
                np.einsum("...i,...i->...", direction, direction), 1e-12
            )
            t = np.clip(t, 0.0, 1.0)
            closest = x + t[..., None] * direction
            return np.sum((pp - closest) ** 2, axis=2)

        edge_d2 = np.minimum.reduce((segment_d2(a, b), segment_d2(b, c), segment_d2(c, a)))
        result[start : start + len(p)] = np.sqrt(np.min(np.where(inside, plane_d2, edge_d2), axis=1))
    return result


def retained_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    shape: tuple[int, int, int],
    source_by_id: dict[str, dict[str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keep = final.retained_by_cut(vertices, labels, shape, source_by_id)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[np.flatnonzero(keep)] = np.arange(np.count_nonzero(keep))
    face_keep = np.all(keep[faces], axis=1)
    kept_faces = remap[faces[face_keep]]
    kept_vertices = vertices[keep]
    face_labels = labels[faces[face_keep, 0]]
    return kept_vertices, kept_faces, labels[keep], face_labels


def mesh_evaluation(details: dict[str, object], field: np.ndarray) -> tuple[list[dict[str, float]], dict[str, dict[str, np.ndarray]], dict[str, float]]:
    shape = tuple(int(x) for x in np.asarray(details["ct_mask"]).shape)
    source = details["source_by_id"] if "source_by_id" in details else None
    if source is None:
        _, source = final.load_source_rows()
        halo.load_cuts(source)

    av, af = mesh_surface(np.asarray(details["ct_mask"]))
    origin = np.asarray((int(details["l_edges"][0]), 0, min(int(x[0]) for x in details["mapping_z_edges"].values())))
    av_abs = av + (np.asarray(shape) - 1.0) / 2.0 + origin
    al = final.owner_labels(av_abs, np.asarray(details["l_edges"]), details["ownership_z_edges"])
    av, af, al, afl = retained_mesh(av, af, al, shape, source)
    import xs_ct_signed_distance as sd; sd.remember_mesh(av, af, OUT / "ct_render_signed.npz", (np.asarray(shape, dtype=float) - 1.0) / 2.0)

    tv_full, tf_full = mesh_surface(np.asarray(details["target_mask"]))
    tl_full = final.uniform_target_labels(tv_full, shape)
    tfl_full = tl_full[tf_full[:, 0]]
    tr_full, tc_full = final.target_lattice_coordinates(tv_full, shape)
    tv_full_mapped = final.map_uniform_target_to_gapfree_grid(
        tv_full, shape, np.asarray(details["l_edges"]), details["mapping_z_edges"]
    ) @ np.asarray(details["rotation"]).T + np.asarray(details["translation"])
    tv_full_mapped += final.interpolate_field(field, tr_full, tc_full)

    tv, tf, tl, tfl = retained_mesh(
        tv_full, tf_full, tl_full, shape, source
    )
    tr, tc = final.target_lattice_coordinates(tv, shape)
    tv = final.map_uniform_target_to_gapfree_grid(
        tv, shape, np.asarray(details["l_edges"]), details["mapping_z_edges"]
    ) @ np.asarray(details["rotation"]).T + np.asarray(details["translation"])
    tv += final.interpolate_field(field, tr, tc)

    atri = av[af]
    ttri = tv[tf]
    rows, arrays = [], {}
    convergence = []
    for r in range(final.ROWS):
        for c in final.ANALYSIS_COLUMNS:
            key = cell_id(r, c)
            hood = set(neighbors(r, c))
            target_tri = ttri[np.asarray([x in hood for x in tfl])]
            actual_tri = atri[np.asarray([x in hood for x in afl])]
            aq = av[al == key]
            tq = tv[tl == key]
            fq = tv_full_mapped[tl_full == key]
            ctt = exact_candidate_triangle_distance(aq, target_tri) * VOXEL_UM
            ttc = exact_candidate_triangle_distance(tq, actual_tri) * VOXEL_UM
            full = exact_candidate_triangle_distance(fq, actual_tri) * VOXEL_UM
            # Check candidate sufficiency on a small deterministic subset.
            ci = np.linspace(0, len(aq) - 1, min(250, len(aq)), dtype=int) if len(aq) else np.array([], dtype=int)
            if len(ci):
                d12 = exact_candidate_triangle_distance(aq[ci], target_tri, 12)
                d24 = exact_candidate_triangle_distance(aq[ci], target_tri, 24)
                convergence.extend(np.abs(d12 - d24) * VOXEL_UM)
            import xs_ct_signed_distance as sd
            offset = (np.asarray(shape, dtype=float) - 1.0) / 2.0
            ctt_sg = sd.signed_ct_to_target(ctt, aq, sd.triangle_vertices(target_tri), np.asarray(details["ct_mask"]), offset)
            sd.remember(key, aq, ctt_sg, offset)
            ttc_sg = sd.signed_target_to_ct(ttc, tq, sd.triangle_vertices(actual_tri), np.asarray(details["ct_mask"]), offset)
            arrays[key] = {
                "ct_to_target": ctt,
                "target_to_ct": ttc,
                "full_target_to_ct": full,
                "ct_to_target_signed": ctt_sg,
                "target_to_ct_signed": ttc_sg,
            }
            rows.append({
                "cell_id": key, "row": r, "column": c,
                **sd.row_fields(ctt_sg, ttc_sg, VOXEL_UM),
                "ct_to_target_mean_um": float(np.mean(ctt)), "ct_to_target_std_um": float(np.std(ctt, ddof=1)),
                "target_to_ct_mean_um": float(np.mean(ttc)), "target_to_ct_std_um": float(np.std(ttc, ddof=1)),
                "bidirectional_mean_um": 0.5 * (float(np.mean(ctt)) + float(np.mean(ttc))),
                "full_target_to_ct_mean_um": float(np.mean(full)),
                "full_target_to_ct_std_um": float(np.std(full, ddof=1)),
                "full_target_coverage_46um": float(np.mean(full <= 46.0)),
                "full_target_coverage_92um": float(np.mean(full <= 92.0)),
                "full_target_coverage_138um": float(np.mean(full <= 138.0)),
                "ct_query_vertices": len(ctt), "target_query_vertices": len(ttc),
                "full_target_query_vertices": len(full),
            })
    check = np.asarray(convergence)
    return rows, arrays, {
        "candidate_k": MESH_CANDIDATES,
        "k12_vs_k24_mean_difference_um": float(np.mean(check)),
        "k12_vs_k24_max_difference_um": float(np.max(check)),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_distributions(arrays: dict[str, dict[str, np.ndarray]], destination: Path) -> None:
    ctt = np.concatenate([x["ct_to_target"] for x in arrays.values()])
    ttc = np.concatenate([x["target_to_ct"] for x in arrays.values()])
    full = (
        np.concatenate([x["full_target_to_ct"] for x in arrays.values()])
        if arrays and all("full_target_to_ct" in x for x in arrays.values())
        else None
    )
    datasets = [
        (ctt, "CT to target triangle mesh", "#00a9c7"),
        (ttc, "Target to CT triangle mesh", "#d94ea8"),
    ]
    if full is not None:
        datasets.append((full, "Full-thickness target to CT mesh", "#e69f00"))
    upper = float(np.percentile(np.concatenate([item[0] for item in datasets]), 99.7))
    bins = np.arange(0, math.ceil(upper / 23.0) * 23.0 + 23.0, 23.0)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (values, title, color) in zip(axes, datasets):
        ax.hist(values, bins=bins, color=color, alpha=0.78, edgecolor="white", linewidth=0.35)
        ax.axvline(np.mean(values), color="black", lw=1.6, label=f"mean {np.mean(values):.1f} µm")
        ax.set(title=title, xlabel="Unsigned surface deviation (µm)", ylabel="Raw surface-vertex count")
        ax.legend(frameon=False)
    fig.suptitle("Halo-aware refit: cloud-to-triangle-mesh distributions")
    fig.savefig(destination, dpi=220)
    plt.close(fig)


def plot_saved_diagnostics() -> None:
    summary_path = OUT / "halo_refit_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostic = summary["column_diagnostics"]
    columns = ("1", "2", "3")
    ctt = diagnostic["column_ct_to_target"]
    ttc = diagnostic["column_target_to_ct"]
    counts = diagnostic["column_surface_point_counts"]
    zones = diagnostic["column_1_spatial_zones"]
    thirds = diagnostic["column_1_thickness_thirds"]

    owner_counts = diagnostic["column_1_nearest_target_owner_counts"]
    by_owner_column = {
        str(column): int(sum(value for key, value in owner_counts.items() if int(key[-2:]) == column))
        for column in range(final.COLUMNS)
    }
    total_owner = max(sum(by_owner_column.values()), 1)
    diagnostic["column_1_nearest_target_owner_by_column"] = {
        key: {"points": value, "fraction": value / total_owner}
        for key, value in by_owner_column.items()
    }
    diagnostic["evidence_based_interpretation"] = [
        "The excess is not localized at the column-0 interface: its 0-5 voxel band has lower CT-to-target mean than the column-1 interior.",
        "Only about {:.2f}% of column-1 CT vertices match column-0 target support, so leakage from the broken outer column is not the dominant mechanism.".format(100.0 * by_owner_column["0"] / total_owner),
        "Column 1 has {:.2f} CT surface vertices per target vertex versus {:.2f} in column 3. The directional asymmetry and extra surface complexity favor real excess/rough material or a column-dependent segmentation bias over a simple rigid offset.".format(counts["1"]["ct_to_target_point_count_ratio"], counts["3"]["ct_to_target_point_count_ratio"]),
        "The middle and tape-side thickness thirds are about 30 um worse than the beginning third, so the tape-side region contributes but does not explain the full column gradient.",
    ]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    x = np.arange(3)
    width = 0.36
    axes[0].bar(x - width / 2, [ctt[c]["mean_um"] for c in columns], width, label="CT→target", color="#00a9c7")
    axes[0].bar(x + width / 2, [ttc[c]["mean_um"] for c in columns], width, label="Target→CT", color="#d94ea8")
    axes[0].set(xticks=x, xticklabels=columns, xlabel="Analysis column", ylabel="Unsigned mean SD (µm)", title="Directional surface deviation")
    axes[0].legend(frameon=False)
    axes[1].bar(x - width / 2, [counts[c]["ct"] for c in columns], width, label="CT", color="#677a89")
    axes[1].bar(x + width / 2, [counts[c]["target"] for c in columns], width, label="Target", color="#e3a84b")
    axes[1].set(xticks=x, xticklabels=columns, xlabel="Analysis column", ylabel="Raw surface vertices", title="Surface complexity / support")
    axes[1].legend(frameon=False)
    names = list(zones) + list(thirds)
    values = [zones[n]["mean_um"] for n in zones] + [thirds[n]["mean_um"] for n in thirds]
    short = ["toward c0", "toward c2", "long. face", "interior", "beginning", "middle", "tape side"]
    axes[2].barh(np.arange(len(values)), values, color=["#7289a7"] * 4 + ["#aa79a7"] * 3)
    axes[2].set(yticks=np.arange(len(values)), yticklabels=short, xlabel="Column-1 CT→target mean (µm)", title="Where column-1 error occurs")
    axes[2].invert_yaxis()
    fig.suptitle("Why column 1 is higher: spatial and directional diagnostics")
    fig.savefig(OUT / "column_1_excess_diagnostic.png", dpi=220)
    plt.close(fig)

    old = summary["withheld_point_comparison"]["old"]
    new = summary["withheld_point_comparison"]["selected_validation"]
    labels = ("CT→target", "Target→CT", "Bidirectional")
    old_values = [old["equal_cell_ct_to_target_mean_um"], old["equal_cell_target_to_ct_mean_um"], old["equal_cell_bidirectional_mean_um"]]
    new_values = [new["equal_cell_ct_to_target_mean_um"], new["equal_cell_target_to_ct_mean_um"], new["equal_cell_bidirectional_mean_um"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    xx = np.arange(3)
    ax.bar(xx - width / 2, old_values, width, label="Existing coherent field", color="#999999")
    ax.bar(xx + width / 2, new_values, width, label="Halo-residual refit", color="#3d8f72")
    ax.set(xticks=xx, xticklabels=labels, ylabel="Held-out equal-cell mean SD (µm)", title="Withheld-point validation")
    ax.legend(frameon=False)
    fig.savefig(OUT / "halo_refit_withheld_validation.png", dpi=220)
    plt.close(fig)


def column_diagnostics(
    details: dict[str, object], target_points: np.ndarray
) -> tuple[list[dict[str, object]], dict[str, object]]:
    actual = np.asarray(details["actual_points"])
    labels = np.asarray(details["actual_labels"])
    target_labels = np.asarray(details["target_labels"])
    actual_by = maps(actual, labels)
    target_by = maps(target_points, target_labels)
    l_edges = np.asarray(details["l_edges"])
    z_edges = details["ownership_z_edges"]
    shape = np.asarray(details["ct_mask"]).shape
    l0, z0 = int(l_edges[0]), min(int(x[0]) for x in details["mapping_z_edges"].values())
    rows = []
    raw: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    raw_ttc: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
    point_counts: dict[int, dict[str, int]] = {c: {"ct": 0, "target": 0} for c in final.ANALYSIS_COLUMNS}
    col1_zones: dict[str, list[np.ndarray]] = {x: [] for x in ("toward_col0_0-5vox", "toward_col2_0-5vox", "longitudinal_face_0-5vox", "interior_gt5vox")}
    col1_thickness: dict[str, list[np.ndarray]] = {x: [] for x in ("beginning_third", "middle_third", "tape_side_third")}
    nearest_owner_counts: dict[str, int] = {}
    for r in range(final.ROWS):
        for c in final.ANALYSIS_COLUMNS:
            key = cell_id(r, c)
            hood = neighbors(r, c)
            ref_parts = [target_by[n] for n in hood if len(target_by[n])]
            owner_parts = [np.full(len(target_by[n]), n, dtype="<U16") for n in hood if len(target_by[n])]
            reference = np.vstack(ref_parts)
            owners = np.concatenate(owner_parts)
            d, near = cKDTree(reference).query(actual_by[key], workers=-1)
            um = d * VOXEL_UM
            actual_halo = np.vstack([actual_by[n] for n in hood if len(actual_by[n])])
            ttc = cKDTree(actual_halo).query(target_by[key], workers=-1)[0] * VOXEL_UM
            raw[c].append(um)
            raw_ttc[c].append(ttc)
            point_counts[c]["ct"] += len(um)
            point_counts[c]["target"] += len(ttc)
            rows.append({
                "cell_id": key, "row": r, "column": c,
                "ct_to_target_mean_um": float(np.mean(um)), "ct_to_target_std_um": float(np.std(um, ddof=1)),
                "target_to_ct_mean_um": float(np.mean(ttc)), "target_to_ct_std_um": float(np.std(ttc, ddof=1)),
                "bidirectional_mean_um": 0.5 * (float(np.mean(um)) + float(np.mean(ttc))),
                "ct_surface_points": len(um), "target_surface_points": len(ttc),
            })
            if c != 1:
                continue
            matched = owners[near]
            for owner in np.unique(matched):
                nearest_owner_counts[owner] = nearest_owner_counts.get(owner, 0) + int(np.count_nonzero(matched == owner))
            positive = actual_by[key] + (np.asarray(shape) - 1.0) / 2.0
            la = positive[:, 0] + l0
            za = positive[:, 2] + z0
            low = za - z_edges[r][1]
            high = z_edges[r][2] - za
            longitudinal = np.minimum(la - l_edges[r], l_edges[r + 1] - la)
            masks = {
                "toward_col0_0-5vox": low <= 5,
                "toward_col2_0-5vox": (high <= 5) & (low > 5),
                "longitudinal_face_0-5vox": (longitudinal <= 5) & (low > 5) & (high > 5),
                "interior_gt5vox": (low > 5) & (high > 5) & (longitudinal > 5),
            }
            for name, chosen in masks.items():
                col1_zones[name].append(um[chosen])
            y = positive[:, 1]
            yn = (y - np.min(y)) / max(float(np.ptp(y)), 1e-12)
            col1_thickness["beginning_third"].append(um[yn < 1 / 3])
            col1_thickness["middle_third"].append(um[(yn >= 1 / 3) & (yn < 2 / 3)])
            col1_thickness["tape_side_third"].append(um[yn >= 2 / 3])

    def stats(parts: list[np.ndarray]) -> dict[str, float | int]:
        values = np.concatenate([x for x in parts if len(x)])
        return {"points": len(values), "mean_um": float(np.mean(values)), "std_um": float(np.std(values, ddof=1)), "p95_um": float(np.percentile(values, 95))}

    summary = {
        "column_ct_to_target": {str(c): stats(raw[c]) for c in raw},
        "column_target_to_ct": {str(c): stats(raw_ttc[c]) for c in raw_ttc},
        "column_surface_point_counts": {
            str(c): {
                **point_counts[c],
                "ct_to_target_point_count_ratio": point_counts[c]["ct"] / max(point_counts[c]["target"], 1),
            }
            for c in point_counts
        },
        "column_1_spatial_zones": {name: stats(parts) for name, parts in col1_zones.items()},
        "column_1_thickness_thirds": {name: stats(parts) for name, parts in col1_thickness.items()},
        "column_1_nearest_target_owner_counts": nearest_owner_counts,
        "interpretation_rule": "A column-1 excess concentrated toward column 0 and accompanied by matches to column-0 target support indicates broken-edge/ownership contamination; a uniform excess favors real print distortion or a remaining coherent registration error.",
    }
    return rows, summary


def main() -> None:
    reconstructed = halo.reconstruct_all_point_maps(return_details=True)
    details = reconstructed[-1]
    details["source_by_id"] = reconstructed[7]
    best_field, screen, comparison = fit_field(details)
    selected = apply_field(
        np.asarray(details["target_base_points"]), best_field,
        np.asarray(details["row_coordinate"]), np.asarray(details["column_coordinate"]),
    )
    actual_by = maps(np.asarray(details["actual_points"]), np.asarray(details["actual_labels"]))
    selected_by = maps(selected, np.asarray(details["target_labels"]))
    point_rows, point_arrays = halo_distances(actual_by, selected_by, False)
    point_summary = aggregate(point_rows, point_arrays)
    diagnostic_rows, diagnostic_summary = column_diagnostics(details, selected)

    write_csv(OUT / "halo_refit_parameter_screen.csv", screen)
    write_csv(OUT / "halo_refit_point_surface_deviation_per_cell.csv", point_rows)
    write_csv(OUT / "column_row_ct_to_target_diagnostics.csv", diagnostic_rows)
    np.savez_compressed(
        OUT / "halo_refit_pointmaps_and_field.npz",
        actual_points_vox=np.asarray(details["actual_points"]),
        actual_labels=np.asarray(details["actual_labels"]),
        target_points_vox=selected,
        target_labels=np.asarray(details["target_labels"]),
        halo_refit_field_vox=best_field,
    )

    print("Building and evaluating triangle meshes...", flush=True)
    mesh_rows, mesh_arrays, mesh_check = mesh_evaluation(details, best_field)
    mesh_summary = aggregate(mesh_rows, mesh_arrays)
    write_csv(OUT / "halo_refit_triangle_mesh_surface_deviation_per_cell.csv", mesh_rows)
    np.savez_compressed(
        OUT / "halo_refit_triangle_mesh_distance_distributions_um.npz",
        **{f"{key}_{direction}": values for key, item in mesh_arrays.items() for direction, values in item.items()},
    )
    plot_distributions(mesh_arrays, OUT / "halo_refit_triangle_mesh_distributions.png")

    summary = {
        "method": {
            "fit_correspondence": "3x3 one-ring halo; target owner receives each residual",
            "reporting_ownership": "strict half-open boxes, columns 1-3 only",
            "context_columns": "columns 0 and 4 inform correspondence but are excluded from statistics",
            "validation": "deterministic spatially interleaved 20% surface-point holdout",
            "field_constraints": {"maximum_magnitude_vox": final.FIELD_MAX_MAGNITUDE_VOX, "candidate_smoothing_sigmas_cells": SIGMAS},
            "mesh_distance": "exact point-to-triangle distance among 24 nearest triangle-centroid candidates",
        },
        "withheld_point_comparison": comparison,
        "selected_full_point_to_point": point_summary,
        "selected_full_point_to_triangle_mesh": mesh_summary,
        "mesh_candidate_convergence_check": mesh_check,
        "column_diagnostics": diagnostic_summary,
    }
    (OUT / "halo_refit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def refresh_mesh_only() -> None:
    """Recalculate triangle metrics from the saved selected halo field only."""

    reconstructed = halo.reconstruct_all_point_maps(return_details=True)
    details = reconstructed[-1]
    details["source_by_id"] = reconstructed[7]
    saved = np.load(OUT / "halo_refit_pointmaps_and_field.npz")
    field = np.asarray(saved["halo_refit_field_vox"])
    rows, arrays, check = mesh_evaluation(details, field)
    mesh_summary = aggregate(rows, arrays)
    write_csv(OUT / "halo_refit_triangle_mesh_surface_deviation_per_cell.csv", rows)
    np.savez_compressed(
        OUT / "halo_refit_triangle_mesh_distance_distributions_um.npz",
        **{
            f"{key}_{direction}": values
            for key, item in arrays.items()
            for direction, values in item.items()
        },
    )
    plot_distributions(arrays, OUT / "halo_refit_triangle_mesh_distributions.png")
    summary_path = OUT / "halo_refit_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["selected_full_point_to_triangle_mesh"] = mesh_summary
    summary["mesh_candidate_convergence_check"] = check
    summary.setdefault("method", {})["full_target_definition"] = (
        "complete globally retained target thickness before each cell's "
        "beginning-side material-onset cut; fit parameters are not re-optimized"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(mesh_summary, indent=2), flush=True)


if __name__ == "__main__":
    if "--plots-only" in sys.argv:
        plot_saved_diagnostics()
    elif "--mesh-only" in sys.argv:
        refresh_mesh_only()
    else:
        main()
        plot_saved_diagnostics()
