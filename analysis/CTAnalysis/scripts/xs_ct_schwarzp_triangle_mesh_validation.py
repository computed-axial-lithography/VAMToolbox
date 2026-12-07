"""Continuous triangle-surface SD validation for the final Schwarz-P fit."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from reproduction_paths import target_path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage import measure

import xs_ct_gyroid_sheet_final_analysis as core
import xs_ct_schwarzp_final_analysis as analysis
from xs_ct_gyroid_halo_refit_mesh_validation import exact_candidate_triangle_distance
import xs_ct_signed_distance as sd


OUT = analysis.OUT


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_um": float(np.mean(values)),
        "std_um": float(np.std(values, ddof=1)),
        "median_um": float(np.median(values)),
        "p95_um": float(np.percentile(values, 95)),
        "p99_um": float(np.percentile(values, 99)),
        "maximum_um": float(np.max(values)),
    }


def actual_mesh(mask: np.ndarray, grid: np.ndarray):
    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, gradient_direction="descent", allow_degenerate=False
    )
    vertices -= 1.0
    in_plane, labels = core.label_actual(vertices, grid)
    label_all = np.full(len(vertices), "outside", dtype="<U16")
    label_all[in_plane] = labels
    valid = in_plane & (vertices[:, 1] > core.SURFACE_Y_MARGIN) & (
        vertices[:, 1] < mask.shape[1] - 1.0 - core.SURFACE_Y_MARGIN
    )
    face_valid = np.all(valid[faces], axis=1)
    face_centers = np.mean(vertices[faces[face_valid]], axis=1)
    face_inside, face_labels = core.label_actual(face_centers, grid)
    valid_faces = faces[face_valid][face_inside]
    face_labels = face_labels[face_inside]
    used = np.flatnonzero(valid)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[used] = np.arange(len(used))
    return vertices[valid], label_all[valid], remap[valid_faces], face_labels


def target_meshes(
    local: np.ndarray,
    faces: np.ndarray,
    grid: np.ndarray,
    shape: tuple[int, int, int],
    orientation: np.ndarray,
    phase: np.ndarray,
    field: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    result = {}
    for row in range(core.VISIBLE_ROWS):
        for column in range(core.COLUMNS):
            oriented = local @ orientation.T
            jacobian = core.local_inplane_jacobian(grid, row, column, shape)
            mapped = oriented @ jacobian.T
            mapped[:, 0] += grid[row, column, 0]
            mapped[:, 1] += (shape[1] - 1.0) / 2.0
            mapped[:, 2] += grid[row, column, 1]
            mapped += phase
            row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
            column_pitch = float(np.median(np.diff(grid[:, :, 1], axis=1)))
            rc = row + np.clip(oriented[:, 0] / shape[0], -0.5, 0.5) + phase[0] / row_pitch
            cc = column + np.clip(oriented[:, 2] / shape[2], -0.5, 0.5) + phase[2] / column_pitch
            mapped += core.interpolate_field(field, rc, cc)
            overlap = core.overlap_mask(mapped)
            face_overlap = np.all(overlap[faces], axis=1)
            result[core.cid(row, column)] = {
                "full_vertices": mapped,
                "overlap_vertices": mapped[overlap],
                "full_triangles": mapped[faces],
                "overlap_triangles": mapped[faces[face_overlap]],
            }
    return result


def configure() -> None:
    core.OUT = OUT
    core.CT_ROOT = analysis.CT_ROOT
    core.CT_PATH = analysis.CT_ROOT / "2-mini_vol_crop.tif"
    core.TARGET_PATH = target_path(analysis.CT_ROOT.name, "target_unitcell.npy")
    core.REPORT_ROWS = core.VISIBLE_ROWS = 21
    core.COLUMNS = 4
    core.INTENDED_ROWS = 22
    core.VOXEL_UM = 46.0
    core.Y_STOP = 59
    core.OWNERSHIP_PHASE_L_VOX = analysis.OWNERSHIP_PHASE_L_VOX


def main() -> None:
    configure()
    summary_path = OUT / "final_schwarzp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    grid, _ = analysis.load_lattice()
    saved = np.load(OUT / "final_schwarzp_pointmaps_and_field.npz")
    field = np.asarray(saved["smooth_field_vox"])
    orientation = dict(core.orientations())[summary["selected_orientation"]]
    phase = np.asarray(summary["periodic_phase_l_rho_z_vox"], dtype=float)
    threshold = float(summary["fixed_raw_threshold"])

    ct = tifffile.imread(core.CT_PATH).astype(np.float32)[:, :core.Y_STOP, :]
    ct_mask = core.segment(ct, threshold)
    av, al, af, afl = actual_mesh(ct_mask, grid)
    sd.remember_mesh(av, af, OUT / "ct_render_signed.npz")
    actual_triangles = av[af]
    target_mask = np.load(core.TARGET_PATH).astype(bool)
    local, local_faces, _ = core.periodic_cell_mesh(target_mask)
    targets = target_meshes(local, local_faces, grid, target_mask.shape, orientation, phase, field)

    rows, arrays, convergence = [], {}, []
    for row in range(core.REPORT_ROWS):
        for column in range(core.COLUMNS):
            key = core.cid(row, column)
            hood = set(core.neighbors(row, column))
            target_triangles = np.vstack([targets[name]["overlap_triangles"] for name in hood])
            actual_halo_triangles = actual_triangles[np.asarray([owner in hood for owner in afl])]
            aq = av[al == key]
            tq = targets[key]["overlap_vertices"]
            fq = targets[key]["full_vertices"]
            ctt = exact_candidate_triangle_distance(aq, target_triangles) * core.VOXEL_UM
            ttc = exact_candidate_triangle_distance(tq, actual_halo_triangles) * core.VOXEL_UM
            full = exact_candidate_triangle_distance(fq, actual_halo_triangles) * core.VOXEL_UM
            ctt_sg = sd.signed_ct_to_target(ctt, aq, sd.triangle_vertices(target_triangles), ct_mask)
            sd.remember(key, aq, ctt_sg)
            ttc_sg = sd.signed_target_to_ct(ttc, tq, sd.triangle_vertices(actual_halo_triangles), ct_mask)
            arrays[key] = {"ct_to_target": ctt, "target_to_ct": ttc, "full_target_to_ct": full,
                           "ct_to_target_signed": ctt_sg, "target_to_ct_signed": ttc_sg}
            ctt_s, ttc_s, full_s = stats(ctt), stats(ttc), stats(full)
            rows.append({
                "cell_id": key, "row": row, "column": column,
                **sd.row_fields(ctt_sg, ttc_sg, core.VOXEL_UM),
                **{f"overlap_ct_to_target_{name}": value for name, value in ctt_s.items()},
                **{f"overlap_target_to_ct_{name}": value for name, value in ttc_s.items()},
                "overlap_bidirectional_mean_um": 0.5 * (ctt_s["mean_um"] + ttc_s["mean_um"]),
                **{f"full_thickness_target_to_ct_{name}": value for name, value in full_s.items()},
                "full_target_coverage_46um": float(np.mean(full <= 46.0)),
                "full_target_coverage_92um": float(np.mean(full <= 92.0)),
                "full_target_coverage_138um": float(np.mean(full <= 138.0)),
                "ct_vertices": len(ctt), "overlap_target_vertices": len(ttc), "full_target_vertices": len(full),
            })
            ids = np.linspace(0, len(aq) - 1, min(160, len(aq)), dtype=int)
            if len(ids):
                d12 = exact_candidate_triangle_distance(aq[ids], target_triangles, 12)
                d24 = exact_candidate_triangle_distance(aq[ids], target_triangles, 24)
                convergence.extend(np.abs(d12 - d24) * core.VOXEL_UM)
            print(f"mesh {key}: bi={rows[-1]['overlap_bidirectional_mean_um']:.1f} um", flush=True)

    csv_path = OUT / "final_schwarzp_triangle_mesh_surface_deviation_per_cell.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(
        OUT / "final_schwarzp_triangle_mesh_distance_distributions_um.npz",
        **{f"{key}_{direction}": values for key, item in arrays.items() for direction, values in item.items()},
    )
    directions = ("ct_to_target", "target_to_ct", "full_target_to_ct")
    pooled = {direction: np.concatenate([item[direction] for item in arrays.values()]) for direction in directions}
    mesh_summary = {
        "equal_cell": {
            "overlap_ct_to_target_mean_um": float(np.mean([r["overlap_ct_to_target_mean_um"] for r in rows])),
            "overlap_ct_to_target_cell_to_cell_std_um": float(np.std([r["overlap_ct_to_target_mean_um"] for r in rows], ddof=1)),
            "overlap_target_to_ct_mean_um": float(np.mean([r["overlap_target_to_ct_mean_um"] for r in rows])),
            "overlap_target_to_ct_cell_to_cell_std_um": float(np.std([r["overlap_target_to_ct_mean_um"] for r in rows], ddof=1)),
            "overlap_bidirectional_mean_um": float(np.mean([r["overlap_bidirectional_mean_um"] for r in rows])),
            "overlap_bidirectional_cell_to_cell_std_um": float(np.std([r["overlap_bidirectional_mean_um"] for r in rows], ddof=1)),
            "full_thickness_target_to_ct_mean_um": float(np.mean([r["full_thickness_target_to_ct_mean_um"] for r in rows])),
            "full_thickness_target_to_ct_cell_to_cell_std_um": float(np.std([r["full_thickness_target_to_ct_mean_um"] for r in rows], ddof=1)),
        },
        "pooled": {direction: stats(values) for direction, values in pooled.items()},
        "candidate_triangle_check": {
            "candidate_count": 24,
            "k12_vs_k24_mean_difference_um": float(np.mean(convergence)),
            "k12_vs_k24_max_difference_um": float(np.max(convergence)),
        },
    }
    summary["triangle_mesh_surface_deviation"] = mesh_summary
    summary.setdefault("outputs", {})["triangle_mesh_cell_csv"] = str(csv_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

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
    figure = OUT / "final_schwarzp_triangle_mesh_distributions.png"
    fig.savefig(figure, dpi=220); plt.close(fig)
    summary["outputs"]["triangle_mesh_distribution_figure"] = str(figure)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(mesh_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
