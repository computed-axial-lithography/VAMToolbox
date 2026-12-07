"""Continuous point-to-triangle validation of the final Gyroid-sheet fit.

This is a measurement-only validation pass.  It reuses the fixed threshold,
manual lattice, selected symmetry/phase, and smooth displacement field from
``xs_ct_gyroid_sheet_final_analysis.py``; none of those fit parameters is
re-optimized against the triangle-distance results.
"""

from __future__ import annotations

import csv
import json
import math

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage import measure

import xs_ct_gyroid_sheet_final_analysis as analysis
from xs_ct_gyroid_halo_refit_mesh_validation import exact_candidate_triangle_distance
import xs_ct_signed_distance as sd


OUT = analysis.OUT
MESH_CANDIDATES = 24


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
    """Extract the retained CT mesh and gap-free vertex/face ownership."""

    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded,
        level=0.5,
        gradient_direction="descent",
        allow_degenerate=False,
    )
    vertices -= 1.0
    inside, labels = analysis.label_actual(vertices, grid)
    label_all = np.full(len(vertices), "outside", dtype="<U16")
    label_all[inside] = labels
    valid = inside & (vertices[:, 1] > analysis.SURFACE_Y_MARGIN) & (
        vertices[:, 1]
        < mask.shape[1] - 1.0 - analysis.SURFACE_Y_MARGIN
    )

    # First filter on retained vertices. ``label_actual`` returns labels only
    # for its True entries, so ownership must be applied to this reduced face
    # array rather than indexed again with a full-length Boolean mask.
    vertex_valid_faces = faces[np.all(valid[faces], axis=1)]
    face_centers = np.mean(vertices[vertex_valid_faces], axis=1)
    face_inside, face_labels = analysis.label_actual(face_centers, grid)
    kept_faces = vertex_valid_faces[face_inside]
    kept_face_labels = face_labels

    used = np.flatnonzero(valid)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[used] = np.arange(len(used))
    return (
        vertices[valid],
        label_all[valid],
        remap[kept_faces],
        kept_face_labels,
    )


def target_meshes(
    local: np.ndarray,
    faces: np.ndarray,
    grid: np.ndarray,
    shape: tuple[int, int, int],
    orientation: np.ndarray,
    phase: np.ndarray,
    field: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Map each periodic ideal-cell mesh with the finalized coherent fit."""

    result = {}
    row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
    column_pitch = float(np.median(np.diff(grid[:, :, 1], axis=1)))
    oriented = local @ orientation.T
    for row in range(analysis.VISIBLE_ROWS):
        for column in range(analysis.COLUMNS):
            jacobian = analysis.local_inplane_jacobian(grid, row, column, shape)
            mapped = oriented @ jacobian.T
            mapped[:, 0] += grid[row, column, 0]
            mapped[:, 1] += (shape[1] - 1.0) / 2.0
            mapped[:, 2] += grid[row, column, 1]
            mapped += phase

            row_coordinate = (
                row
                + np.clip(oriented[:, 0] / shape[0], -0.5, 0.5)
                + phase[0] / row_pitch
            )
            column_coordinate = (
                column
                + np.clip(oriented[:, 2] / shape[2], -0.5, 0.5)
                + phase[2] / column_pitch
            )
            mapped += analysis.interpolate_field(
                field, row_coordinate, column_coordinate
            )
            overlap = analysis.overlap_mask(mapped)
            face_overlap = np.all(overlap[faces], axis=1)
            result[analysis.cid(row, column)] = {
                "full_vertices": mapped,
                "overlap_vertices": mapped[overlap],
                "full_triangles": mapped[faces],
                "overlap_triangles": mapped[faces[face_overlap]],
            }
    return result


def classify(rows: list[dict[str, object]]) -> None:
    """Add relative, non-exclusionary triangle-distance review labels."""

    fields = (
        "overlap_bidirectional_mean_um",
        "full_thickness_target_to_ct_mean_um",
    )
    for column in range(analysis.COLUMNS):
        members = [item for item in rows if int(item["column"]) == column]
        centers, scales = {}, {}
        for field in fields:
            values = np.asarray([float(item[field]) for item in members])
            center = float(np.median(values))
            mad = float(np.median(np.abs(values - center)))
            centers[field] = center
            scales[field] = max(1.0, 1.4826 * mad)
        support = np.asarray([float(item["ct_vertices"]) for item in members])
        support_median = max(1.0, float(np.median(support)))
        for item in members:
            reasons, severities = [], []
            for field, wording in (
                (fields[0], "high overlap triangle SD"),
                (fields[1], "high full-target missing-feature triangle SD"),
            ):
                score = (float(item[field]) - centers[field]) / scales[field]
                if score > 2.5:
                    reasons.append(wording)
                    severities.append(score)
            if float(item["ct_vertices"]) < 0.55 * support_median:
                reasons.append("low retained CT surface support")
                severities.append(3.0)
            if len(reasons) >= 2 or (severities and max(severities) > 3.5):
                status = "high-priority review"
            elif reasons:
                status = "review"
            else:
                status = "typical"
            item["triangle_diagnostic_status"] = status
            item["triangle_diagnostic_reasons"] = (
                "; ".join(reasons) if reasons else "none"
            )
            item["included_in_statistics"] = True


def write_rows(path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostic_figure(rows: list[dict[str, object]], grid: np.ndarray, ct: np.ndarray):
    projection = np.percentile(ct[:, : analysis.Y_STOP, :], 95, axis=1)
    low, high = np.percentile(projection, (1.0, 99.7))
    row_map = {str(item["cell_id"]): item for item in rows}
    colors = {
        "typical": "#37e36d",
        "review": "#ffd43b",
        "high-priority review": "#ff5b5b",
    }
    figure, axis = plt.subplots(figsize=(9, 15), constrained_layout=True)
    axis.imshow(
        projection,
        cmap="gray",
        origin="upper",
        aspect="auto",
        vmin=low,
        vmax=high,
    )
    for row in range(analysis.VISIBLE_ROWS):
        axis.plot(grid[row, :, 1], grid[row, :, 0], color="#e040fb", lw=0.8)
    for column in range(analysis.COLUMNS):
        axis.plot(grid[:, column, 1], grid[:, column, 0], color="#e040fb", lw=0.8)
    report = set(analysis.report_ids())
    for row in range(analysis.VISIBLE_ROWS):
        for column in range(analysis.COLUMNS):
            key = analysis.cid(row, column)
            if key in report:
                status = str(row_map[key]["triangle_diagnostic_status"])
                color, marker = colors[status], "o"
            else:
                color, marker = "#ff9f1c", "x"
            axis.scatter(
                grid[row, column, 1],
                grid[row, column, 0],
                s=58,
                marker=marker,
                color=color,
                edgecolors="black" if marker == "o" else None,
                linewidths=0.6,
            )
            axis.text(
                grid[row, column, 1],
                grid[row, column, 0],
                f"{row:02d},{column}",
                fontsize=5.2,
                ha="left",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.72, "pad": 0.25, "edgecolor": "none"},
            )
    axis.set(
        title=(
            "Gyroid-sheet continuous triangle-surface QC\n"
            "Green=typical, yellow=review, red=high-priority; orange x=context only"
        ),
        xlabel="scanner X voxel (transverse z)",
        ylabel="scanner Z voxel (longitudinal l)",
    )
    path = OUT / "final_gyroid_sheet_triangle_mesh_diagnostic_overview.png"
    figure.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> None:
    summary_path = OUT / "final_gyroid_sheet_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    grid, _ = analysis.load_lattice()
    saved = np.load(OUT / "final_gyroid_sheet_pointmaps_and_field.npz")
    field = np.asarray(saved["smooth_field_vox"])
    orientation = dict(analysis.orientations())[summary["selected_orientation"]]
    phase = np.asarray(summary["periodic_phase_l_rho_z_vox"], dtype=float)
    threshold = float(summary["fixed_raw_threshold"])

    ct = tifffile.imread(analysis.CT_PATH).astype(np.float32)
    retained_ct = ct[:, : analysis.Y_STOP, :]
    ct_mask = analysis.segment(retained_ct, threshold)
    vertices, labels, faces, face_labels = actual_mesh(ct_mask, grid)
    sd.remember_mesh(vertices, faces, OUT / "ct_render_signed.npz")
    actual_triangles = vertices[faces]

    target_mask = np.load(analysis.TARGET_PATH).astype(bool)
    local, local_faces, _ = analysis.periodic_cell_mesh(target_mask)
    targets = target_meshes(
        local,
        local_faces,
        grid,
        target_mask.shape,
        orientation,
        phase,
        field,
    )

    rows, arrays, convergence = [], {}, []
    for key in analysis.report_ids():
        _, row_text, column_text = key.split("_")
        row, column = int(row_text[1:]), int(column_text[1:])
        neighborhood = set(analysis.neighbors(row, column))
        target_halo = np.vstack(
            [targets[name]["overlap_triangles"] for name in neighborhood]
        )
        actual_halo = actual_triangles[
            np.asarray([owner in neighborhood for owner in face_labels])
        ]
        actual_query = vertices[labels == key]
        target_query = targets[key]["overlap_vertices"]
        full_query = targets[key]["full_vertices"]

        ct_to_target = (
            exact_candidate_triangle_distance(actual_query, target_halo)
            * analysis.VOXEL_UM
        )
        target_to_ct = (
            exact_candidate_triangle_distance(target_query, actual_halo)
            * analysis.VOXEL_UM
        )
        full_target_to_ct = (
            exact_candidate_triangle_distance(full_query, actual_halo)
            * analysis.VOXEL_UM
        )
        ctt_sg = sd.signed_ct_to_target(ct_to_target, actual_query, sd.triangle_vertices(target_halo), ct_mask)
        sd.remember(key, actual_query, ctt_sg)
        ttc_sg = sd.signed_target_to_ct(target_to_ct, target_query, sd.triangle_vertices(actual_halo), ct_mask)
        arrays[key] = {
            "ct_to_target": ct_to_target,
            "target_to_ct": target_to_ct,
            "full_target_to_ct": full_target_to_ct,
            "ct_to_target_signed": ctt_sg,
            "target_to_ct_signed": ttc_sg,
        }
        ctt_stats = stats(ct_to_target)
        ttc_stats = stats(target_to_ct)
        full_stats = stats(full_target_to_ct)
        rows.append(
            {
                "cell_id": key,
                "row": row,
                "column": column,
                **sd.row_fields(ctt_sg, ttc_sg, analysis.VOXEL_UM),
                **{
                    f"overlap_ct_to_target_{name}": value
                    for name, value in ctt_stats.items()
                },
                **{
                    f"overlap_target_to_ct_{name}": value
                    for name, value in ttc_stats.items()
                },
                "overlap_bidirectional_mean_um": 0.5
                * (ctt_stats["mean_um"] + ttc_stats["mean_um"]),
                **{
                    f"full_thickness_target_to_ct_{name}": value
                    for name, value in full_stats.items()
                },
                "full_target_coverage_46um": float(np.mean(full_target_to_ct <= 46.0)),
                "full_target_coverage_92um": float(np.mean(full_target_to_ct <= 92.0)),
                "full_target_coverage_138um": float(np.mean(full_target_to_ct <= 138.0)),
                "ct_vertices": len(ct_to_target),
                "overlap_target_vertices": len(target_to_ct),
                "full_target_vertices": len(full_target_to_ct),
            }
        )
        sample_ids = np.linspace(
            0, len(actual_query) - 1, min(180, len(actual_query)), dtype=int
        )
        if len(sample_ids):
            distance_12 = exact_candidate_triangle_distance(
                actual_query[sample_ids], target_halo, 12
            )
            distance_24 = exact_candidate_triangle_distance(
                actual_query[sample_ids], target_halo, 24
            )
            convergence.extend(np.abs(distance_12 - distance_24) * analysis.VOXEL_UM)
        print(
            f"triangle {key}: bi={rows[-1]['overlap_bidirectional_mean_um']:.1f} um, "
            f"full T->CT={full_stats['mean_um']:.1f} um",
            flush=True,
        )

    classify(rows)
    csv_path = OUT / "final_gyroid_sheet_triangle_mesh_surface_deviation_per_cell.csv"
    write_rows(csv_path, rows)
    npz_path = OUT / "final_gyroid_sheet_triangle_mesh_distance_distributions_um.npz"
    np.savez_compressed(
        npz_path,
        **{
            f"{key}_{direction}": values
            for key, item in arrays.items()
            for direction, values in item.items()
        },
    )

    directions = ("ct_to_target", "target_to_ct", "full_target_to_ct")
    pooled = {
        direction: np.concatenate([item[direction] for item in arrays.values()])
        for direction in directions
    }
    mesh_summary = {
        "equal_cell": {
            "overlap_ct_to_target_mean_um": float(
                np.mean([item["overlap_ct_to_target_mean_um"] for item in rows])
            ),
            "overlap_ct_to_target_cell_to_cell_std_um": float(
                np.std([item["overlap_ct_to_target_mean_um"] for item in rows], ddof=1)
            ),
            "overlap_target_to_ct_mean_um": float(
                np.mean([item["overlap_target_to_ct_mean_um"] for item in rows])
            ),
            "overlap_target_to_ct_cell_to_cell_std_um": float(
                np.std([item["overlap_target_to_ct_mean_um"] for item in rows], ddof=1)
            ),
            "overlap_bidirectional_mean_um": float(
                np.mean([item["overlap_bidirectional_mean_um"] for item in rows])
            ),
            "overlap_bidirectional_cell_to_cell_std_um": float(
                np.std([item["overlap_bidirectional_mean_um"] for item in rows], ddof=1)
            ),
            "full_thickness_target_to_ct_mean_um": float(
                np.mean([item["full_thickness_target_to_ct_mean_um"] for item in rows])
            ),
            "full_thickness_target_to_ct_cell_to_cell_std_um": float(
                np.std([item["full_thickness_target_to_ct_mean_um"] for item in rows], ddof=1)
            ),
        },
        "pooled": {direction: stats(values) for direction, values in pooled.items()},
        "full_target_coverage": {
            str(limit): float(np.mean(pooled["full_target_to_ct"] <= limit))
            for limit in (46, 92, 138)
        },
        "candidate_triangle_check": {
            "candidate_count": MESH_CANDIDATES,
            "k12_vs_k24_mean_difference_um": float(np.mean(convergence)),
            "k12_vs_k24_max_difference_um": float(np.max(convergence)),
        },
        "cells_reported": len(rows),
        "fit_parameters_reoptimized": False,
        "context_policy": "visible rows 18-19 contribute neighbor triangles but are excluded from statistics",
    }

    upper = float(np.percentile(np.concatenate(list(pooled.values())), 99.5))
    bins = np.arange(0, math.ceil(upper / 23.0) * 23.0 + 23.0, 23.0)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for axis, direction, title, color in zip(
        axes,
        directions,
        (
            "Overlap CT to target mesh",
            "Overlap target to CT mesh",
            "Full-thickness target to CT mesh",
        ),
        ("#00a9c7", "#d94ea8", "#e69f00"),
    ):
        values = pooled[direction]
        axis.hist(values, bins=bins, color=color, alpha=0.78)
        axis.axvline(
            np.mean(values),
            color="black",
            label=f"mean {np.mean(values):.1f} um",
        )
        axis.set(
            title=title,
            xlabel="Unsigned triangle-surface SD (um)",
            ylabel="Raw surface-vertex count",
        )
        axis.legend(frameon=False)
    distribution_figure = OUT / "final_gyroid_sheet_triangle_mesh_distributions.png"
    figure.savefig(distribution_figure, dpi=220)
    plt.close(figure)
    diagnostic = diagnostic_figure(rows, grid, ct)

    status_counts = {
        status: sum(item["triangle_diagnostic_status"] == status for item in rows)
        for status in ("typical", "review", "high-priority review")
    }
    summary["triangle_mesh_surface_deviation"] = mesh_summary
    summary["triangle_mesh_diagnostic_status_counts"] = status_counts
    summary["triangle_mesh_review_cells"] = [
        {
            "cell_id": item["cell_id"],
            "status": item["triangle_diagnostic_status"],
            "reasons": item["triangle_diagnostic_reasons"],
        }
        for item in rows
        if item["triangle_diagnostic_status"] != "typical"
    ]
    summary.setdefault("outputs", {}).update(
        {
            "triangle_mesh_cell_csv": str(csv_path),
            "triangle_mesh_distance_distributions_npz": str(npz_path),
            "triangle_mesh_distribution_figure": str(distribution_figure),
            "triangle_mesh_diagnostic_overview": str(diagnostic),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    procedure = analysis.write_docx(summary)
    summary["outputs"]["procedure_docx"] = str(procedure)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(mesh_summary, indent=2), flush=True)
    print(f"triangle diagnostic status: {status_counts}", flush=True)


if __name__ == "__main__":
    main()
