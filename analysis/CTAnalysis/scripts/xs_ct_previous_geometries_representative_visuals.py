"""Generate the required three-cell alignment audit for octet and gyroid skeleton."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import representative_rows

import numpy as np
from scipy.spatial import cKDTree
import tifffile

import xs_ct_gyroid_sheet_best_cell_visuals as visual
import xs_ct_gyroid_signed_ct_to_target_distribution as skeleton_signed
import xs_ct_octet_final_sparse_anchor_analysis as octet_analysis
import xs_ct_octet_unitcell_surface_deviation as octet_core


HERE = Path(__file__).parent.parent
VOXEL_UM = 46.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def neighbor_ids(cell_id: str, rows: int, columns: int) -> list[str]:
    parts = cell_id.split("_")
    row, column = int(parts[1][1:]), int(parts[2][1:])
    return [
        f"cell_r{rr:02d}_c{cc:02d}"
        for rr in range(max(0, row - 1), min(rows, row + 2))
        for cc in range(max(0, column - 1), min(columns, column + 2))
    ]


def r2_metric(actual: np.ndarray, target: np.ndarray, actual_halo: np.ndarray, target_halo: np.ndarray) -> float:
    da = cKDTree(target_halo).query(actual, workers=-1)[0]
    dt = cKDTree(actual_halo).query(target, workers=-1)[0]
    denominator = np.sum((actual - np.mean(actual, axis=0)) ** 2) + np.sum(
        (target - np.mean(target, axis=0)) ** 2
    )
    return float(1.0 - (np.sum(da**2) + np.sum(dt**2)) / max(denominator, 1e-12))


def render_package(
    root: Path,
    geometry: str,
    rows: list[dict[str, str]],
    roles: list[tuple[str, dict[str, str]]],
    actual_points: np.ndarray,
    actual_labels: np.ndarray,
    target_points: np.ndarray,
    target_labels: np.ndarray,
    signed_actual: np.ndarray,
    row_count: int,
    column_count: int,
) -> None:
    destination_root = root / "representative_cell_alignment_visuals"
    destination_root.mkdir(parents=True, exist_ok=True)
    records = []
    for role, metric_row in roles:
        key = metric_row["cell_id"]
        hood = neighbor_ids(key, row_count, column_count)
        a_keep = actual_labels == key
        t_keep = target_labels == key
        context_keep = np.isin(actual_labels, hood) & ~a_keep
        a = actual_points[a_keep]
        t = target_points[t_keep]
        context = actual_points[context_keep]
        ah = actual_points[np.isin(actual_labels, hood)]
        th = target_points[np.isin(target_labels, hood)]
        unsigned = cKDTree(th).query(a, workers=-1)[0] * VOXEL_UM
        signed = signed_actual[a_keep]
        normalized = {
            "cell_id": key,
            "ct_to_target_mean_um": metric_row["ct_to_target_mean_um"],
            "target_to_ct_mean_um": metric_row["target_to_ct_mean_um"],
            "bidirectional_mean_um": metric_row["bidirectional_mean_um"],
            "symmetric_geometric_r2": metric_row.get("symmetric_geometric_r2")
            or f"{r2_metric(a, t, ah, th):.8f}",
        }
        visual.ROOT = root
        visual.OUT = destination_root / f"{role}_{key}"
        visual.OUT.mkdir(parents=True, exist_ok=True)
        visual.CELL = key
        origin = np.mean(t, axis=0)
        a_um = (a - origin) * VOXEL_UM
        t_um = (t - origin) * VOXEL_UM
        context_um = (context - origin) * VOXEL_UM
        target_low, target_high = np.min(t_um, axis=0), np.max(t_um, axis=0)
        padding = 0.25 * np.maximum(target_high - target_low, 1.0)
        context_um = context_um[
            np.all((context_um >= target_low - padding) & (context_um <= target_high + padding), axis=1)
        ]
        outputs = [
            visual.three_way_isometric(a_um, t_um, context_um, normalized),
            visual.orthographic_projections(a_um, t_um, context_um, normalized),
            visual.distance_colored(a_um, t_um, context_um, unsigned, signed, normalized),
            visual.thin_slab_sections(a_um, t_um, context_um, normalized),
            visual.interactive(a_um, t_um, context_um, unsigned, signed, normalized),
        ]
        (visual.OUT / "README.md").write_text(
            f"# {role.replace('_', ' ').title()}: {key}\n\n"
            f"Geometry: {geometry}\n\n" + visual.metric_text(normalized) + "\n\n"
            "Cyan is owned CT, magenta is fitted target, and gray is neighboring CT context.\n\n"
            + "\n".join(f"- {path.name}" for path in outputs) + "\n",
            encoding="utf-8",
        )
        records.append({"role": role, **normalized, "folder": str(visual.OUT)})
        print(geometry, role, visual.metric_text(normalized), flush=True)
    with (destination_root / "representative_cell_selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (destination_root / "README.md").write_text(
        f"# {geometry}: required three-cell alignment audit\n\n"
        "Low-SD typical, median-SD typical, and high-error cells are included. "
        "These overlays are registration QC; numerical SD alone cannot validate correspondence.\n",
        encoding="utf-8",
    )


def octet() -> None:
    root = HERE / "standardized_ct_analysis" / "geometries" / "final_analysis_octet_22x4"
    maps = np.load(root / "final_octet_pointmaps_and_field.npz")
    signed = np.load(root / "final_octet_signed_surface_deviation_um.npz")
    status = read_csv(root / "final_octet_cell_diagnostic_status.csv")
    normalized = []
    for item in status:
        normalized.append(
            {
                **item,
                "ct_to_target_mean_um": item["overlap_ct_to_target_mean_um"],
                "target_to_ct_mean_um": item["overlap_target_to_ct_mean_um"],
                "bidirectional_mean_um": item["overlap_bidirectional_mean_um"],
                "symmetric_geometric_r2": "",
            }
        )
    roles = representative_rows(root.name, normalized)
    full_target = maps["target_full_points"]
    overlap = (full_target[:, 1] >= 0) & (full_target[:, 1] < 49)
    # Recreate the exact marching-cubes order used by the signed-distance file.
    # final_octet_pointmaps_and_field.npz stores CT points grouped by cell, so
    # pairing that array directly with the original-order signed labels is invalid.
    ct = tifffile.imread(octet_analysis.CT_PATH).astype(np.float32)
    segmented = octet_core.mask_at_threshold(ct, octet_analysis.THRESHOLD)
    actual, _ = octet_core.surface_points(segmented, 1.0)
    actual += (np.asarray(ct.shape) - 1.0) / 2.0
    actual_labels = octet_analysis.label_actual(
        actual,
        maps["anchor_grid_zx"],
        maps["z_edges"],
        maps["outer_stop_x"],
    )
    keep = (
        (actual[:, 1] >= 0)
        & (actual[:, 1] < octet_analysis.OVERLAP_Y_STOP)
        & (actual_labels != "outside")
    )
    actual, actual_labels = actual[keep], actual_labels[keep]
    if len(actual) != len(signed["signed_ct_to_target_um"]):
        raise RuntimeError("Reconstructed octet CT order does not match signed-distance data")
    render_package(
        root,
        "octet truss",
        normalized,
        roles,
        actual,
        actual_labels.astype(str),
        maps["target_overlap_points"],
        maps["target_labels"][overlap].astype(str),
        signed["signed_ct_to_target_um"],
        16,
        3,
    )


def gyroid_skeleton() -> None:
    root = HERE / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_skeleton_smooth_displacement"
    maps = np.load(root / "final_analysis_pointmaps_and_field.npz")
    base_rows = {item["cell_id"]: item for item in read_csv(root / "final_cell_surface_deviation.csv")}
    halo_rows = read_csv(root / "halo_aware_surface_deviation_per_cell.csv")
    normalized = []
    for item in halo_rows:
        base = base_rows[item["cell_id"]]
        normalized.append(
            {
                **item,
                "status": base["status"],
                "ct_to_target_mean_um": item["halo_ct_to_target_mean_um"],
                "target_to_ct_mean_um": item["halo_target_to_ct_mean_um"],
                "bidirectional_mean_um": item["halo_bidirectional_mean_um"],
                "symmetric_geometric_r2": base["symmetric_geometric_r2"],
            }
        )
    roles = representative_rows(root.name, normalized)
    target, target_normals, target_labels, _, _, _ = skeleton_signed.reconstruct_target_normals(maps)
    actual = maps["actual_points_vox"]
    actual_labels = maps["actual_labels"].astype(str)
    # Halo-aware sign from the nearest target normal.
    signed_values = np.empty(len(actual), dtype=float)
    for key in np.unique(actual_labels):
        hood = neighbor_ids(str(key), 16, 5)
        keep_a = actual_labels == key
        keep_t = np.isin(target_labels, hood)
        distances, nearest = cKDTree(target[keep_t]).query(actual[keep_a], workers=-1)
        reference = target[keep_t][nearest]
        normals = target_normals[keep_t][nearest]
        sign = np.where(np.einsum("ij,ij->i", actual[keep_a] - reference, normals) >= 0, 1.0, -1.0)
        signed_values[keep_a] = distances * sign * VOXEL_UM
    render_package(
        root,
        "gyroid skeleton",
        normalized,
        roles,
        actual,
        actual_labels,
        target,
        target_labels.astype(str),
        signed_values,
        16,
        5,
    )


def main() -> None:
    octet()
    gyroid_skeleton()


if __name__ == "__main__":
    main()
