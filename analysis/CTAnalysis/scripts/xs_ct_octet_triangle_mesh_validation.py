"""Continuous triangle-mesh validation for the sparse-anchor octet fit."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

import xs_ct_octet_final_sparse_anchor_analysis as analysis
import xs_ct_octet_unitcell_surface_deviation as core
import xs_ct_signed_distance as sd
from xs_ct_gyroid_halo_refit_mesh_validation import exact_candidate_triangle_distance, mesh_surface


OUT = analysis.OUT


def retained_actual_mesh(mask: np.ndarray, grid: np.ndarray, z_edges: np.ndarray, outer: np.ndarray):
    vertices, faces = mesh_surface(mask)
    vertices = vertices + (np.asarray(mask.shape) - 1.0) / 2.0
    labels = analysis.label_actual(vertices, grid, z_edges, outer)
    valid = (vertices[:, 1] >= 0) & (vertices[:, 1] < analysis.OVERLAP_Y_STOP) & (labels != "outside")
    centroid = np.mean(vertices[faces], axis=1)
    face_labels = analysis.label_actual(centroid, grid, z_edges, outer)
    face_valid = np.all(valid[faces], axis=1) & (face_labels != "outside")
    used = np.flatnonzero(valid)
    remap = np.full(len(vertices), -1, dtype=int); remap[used] = np.arange(len(used))
    return vertices[valid], labels[valid], remap[faces[face_valid]], face_labels[face_valid]


def mapped_target_mesh(local: np.ndarray, faces: np.ndarray, grid: np.ndarray, row_centers: np.ndarray, outer: np.ndarray, shape: tuple[int,int,int], orientation: np.ndarray, field: np.ndarray):
    result = {}
    for row in range(analysis.ROWS):
        for column in range(analysis.COLUMNS):
            key = analysis.cid(row, column)
            mapped, rc, cc = analysis.map_cell(local, row, column, grid, row_centers, outer, shape, orientation)
            mapped += analysis.interpolate_field(field, rc, cc)
            overlap = (mapped[:, 1] >= 0) & (mapped[:, 1] < analysis.OVERLAP_Y_STOP)
            face_overlap = np.all(overlap[faces], axis=1)
            result[key] = {
                "full_vertices": mapped,
                "overlap_vertices": mapped[overlap],
                "full_triangles": mapped[faces],
                "overlap_triangles": mapped[faces[face_overlap]],
            }
    return result


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_um": float(np.mean(values)),
        "std_um": float(np.std(values, ddof=1)),
        "median_um": float(np.median(values)),
        "p95_um": float(np.percentile(values, 95)),
        "p99_um": float(np.percentile(values, 99)),
        "maximum_um": float(np.max(values)),
    }


def main() -> None:
    saved = np.load(OUT / "final_octet_pointmaps_and_field.npz")
    field = np.asarray(saved["field_vox"])
    outer = np.asarray(saved["outer_stop_x"])
    z_edges = np.asarray(saved["z_edges"])
    grid = np.asarray(saved["anchor_grid_zx"])
    row_centers = np.mean(grid[:, :, 0], axis=1)
    summary = json.loads((OUT / "final_octet_summary.json").read_text(encoding="utf-8"))
    orientation = dict(analysis.orientations())[summary["selected_orientation"]]

    ct = tifffile.imread(analysis.CT_PATH).astype(np.float32)
    segmented = core.mask_at_threshold(ct, analysis.THRESHOLD)
    av, al, af, afl = retained_actual_mesh(segmented, grid, z_edges, outer)
    sd.remember_mesh(av, af, OUT / "ct_render_signed.npz")
    local, local_faces = analysis.periodic_cell_mesh(np.load(analysis.TARGET_PATH).astype(bool))
    target = mapped_target_mesh(local, local_faces, grid, row_centers, outer, np.load(analysis.TARGET_PATH).shape, orientation, field)
    actual_triangles = av[af]

    rows, arrays, convergence = [], {}, []
    for row in range(analysis.ROWS):
        for column in range(analysis.COLUMNS):
            key = analysis.cid(row, column)
            hood = set(analysis.neighbor_ids(row, column))
            target_overlap_triangles = np.vstack([target[n]["overlap_triangles"] for n in hood])
            actual_halo_triangles = actual_triangles[np.asarray([owner in hood for owner in afl])]
            aq = av[al == key]
            tq = target[key]["overlap_vertices"]
            fq = target[key]["full_vertices"]
            ctt = exact_candidate_triangle_distance(aq, target_overlap_triangles) * analysis.VOXEL_UM
            ttc = exact_candidate_triangle_distance(tq, actual_halo_triangles) * analysis.VOXEL_UM
            full = exact_candidate_triangle_distance(fq, actual_halo_triangles) * analysis.VOXEL_UM
            ctt_sg = sd.signed_ct_to_target(ctt, aq, sd.triangle_vertices(target_overlap_triangles), segmented)
            sd.remember(key, aq, ctt_sg)
            ttc_sg = sd.signed_target_to_ct(ttc, tq, sd.triangle_vertices(actual_halo_triangles), segmented)
            arrays[key] = {"ct_to_target": ctt, "target_to_ct": ttc, "full_target_to_ct": full,
                           "ct_to_target_signed": ctt_sg, "target_to_ct_signed": ttc_sg}
            ctt_s, ttc_s, full_s = stats(ctt), stats(ttc), stats(full)
            rows.append({
                "cell_id": key, "row": row, "column": column,
                **sd.row_fields(ctt_sg, ttc_sg, analysis.VOXEL_UM),
                **{f"overlap_ct_to_target_{k}": v for k, v in ctt_s.items()},
                **{f"overlap_target_to_ct_{k}": v for k, v in ttc_s.items()},
                "overlap_bidirectional_mean_um": .5 * (ctt_s["mean_um"] + ttc_s["mean_um"]),
                **{f"full_thickness_target_to_ct_{k}": v for k, v in full_s.items()},
                "full_target_coverage_46um": float(np.mean(full <= 46)),
                "full_target_coverage_92um": float(np.mean(full <= 92)),
                "full_target_coverage_138um": float(np.mean(full <= 138)),
                "ct_vertices": len(ctt), "overlap_target_vertices": len(ttc), "full_target_vertices": len(full),
            })
            ids = np.linspace(0, len(aq)-1, min(200,len(aq)), dtype=int)
            if len(ids):
                d12 = exact_candidate_triangle_distance(aq[ids], target_overlap_triangles, 12)
                d24 = exact_candidate_triangle_distance(aq[ids], target_overlap_triangles, 24)
                convergence.extend(abs(d12-d24)*analysis.VOXEL_UM)
            print(f"mesh {key}: bi={rows[-1]['overlap_bidirectional_mean_um']:.1f}, full T->CT={full_s['mean_um']:.1f} um", flush=True)

    path = OUT / "final_octet_triangle_mesh_surface_deviation_per_cell.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(OUT/"final_octet_triangle_mesh_distance_distributions_um.npz",**{f"{key}_{direction}":values for key,item in arrays.items() for direction,values in item.items()})

    pooled={direction:np.concatenate([item[direction] for item in arrays.values()]) for direction in ("ct_to_target","target_to_ct","full_target_to_ct")}
    mesh_summary={
        "equal_cell": {
            "overlap_ct_to_target_mean_um":float(np.mean([r["overlap_ct_to_target_mean_um"] for r in rows])),
            "overlap_ct_to_target_cell_to_cell_std_um":float(np.std([r["overlap_ct_to_target_mean_um"] for r in rows],ddof=1)),
            "overlap_target_to_ct_mean_um":float(np.mean([r["overlap_target_to_ct_mean_um"] for r in rows])),
            "overlap_target_to_ct_cell_to_cell_std_um":float(np.std([r["overlap_target_to_ct_mean_um"] for r in rows],ddof=1)),
            "overlap_bidirectional_mean_um":float(np.mean([r["overlap_bidirectional_mean_um"] for r in rows])),
            "overlap_bidirectional_cell_to_cell_std_um":float(np.std([r["overlap_bidirectional_mean_um"] for r in rows],ddof=1)),
            "full_thickness_target_to_ct_mean_um":float(np.mean([r["full_thickness_target_to_ct_mean_um"] for r in rows])),
            "full_thickness_target_to_ct_cell_to_cell_std_um":float(np.std([r["full_thickness_target_to_ct_mean_um"] for r in rows],ddof=1)),
        },
        "pooled": {direction:stats(values) for direction,values in pooled.items()},
        "full_target_coverage": {str(limit):float(np.mean(pooled["full_target_to_ct"]<=limit)) for limit in (46,92,138)},
        "candidate_triangle_check": {"k":24,"k12_vs_k24_mean_difference_um":float(np.mean(convergence)),"k12_vs_k24_max_difference_um":float(np.max(convergence))},
    }
    summary["triangle_mesh_surface_deviation"] = mesh_summary
    (OUT/"final_octet_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

    upper=float(np.percentile(np.concatenate(list(pooled.values())),99.5));bins=np.arange(0,math.ceil(upper/23)*23+23,23)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
    for ax,direction,title,color in zip(axes,pooled,("Overlap CT→target mesh","Overlap target→CT mesh","Full-thickness target→CT mesh"),("#00a9c7","#d94ea8","#e69f00")):
        values=pooled[direction];ax.hist(values,bins=bins,color=color,alpha=.78);ax.axvline(np.mean(values),color="black",label=f"mean {np.mean(values):.1f} µm");ax.set(xlabel="Unsigned triangle-surface SD (µm)",ylabel="Raw surface-vertex count",title=title);ax.legend(frameon=False)
    fig.savefig(OUT/"final_octet_triangle_mesh_distributions.png",dpi=220);plt.close(fig)
    print(json.dumps(mesh_summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
