"""Signed surface-distance and population-outlier diagnostics for final octet fit."""

from __future__ import annotations

import csv
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import tifffile
from scipy.spatial import cKDTree

import xs_ct_octet_final_sparse_anchor_analysis as analysis
import xs_ct_octet_unitcell_surface_deviation as core


OUT = analysis.OUT
SIGNED_NPZ = OUT / "final_octet_signed_surface_deviation_um.npz"
SIGNED_CSV = OUT / "final_octet_signed_surface_deviation_per_cell.csv"
SIGNED_FIGURE = OUT / "final_octet_signed_surface_deviation_distributions.png"
STATUS_CSV = OUT / "final_octet_cell_diagnostic_status.csv"
STATUS_FIGURE = OUT / "final_octet_cell_diagnostic_status_overview.png"
STATUS_JSON = OUT / "final_octet_cell_diagnostic_status_summary.json"


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices, dtype=float)
    triangle_normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    for corner in range(3):
        np.add.at(normals, faces[:, corner], triangle_normals)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    return normals


def target_normals(
    saved: np.lib.npyio.NpzFile, orientation: np.ndarray
) -> np.ndarray:
    target_mask = np.load(analysis.TARGET_PATH).astype(bool)
    local, faces = analysis.periodic_cell_mesh(target_mask)
    normals = vertex_normals(local, faces)

    # Confirm that the periodic-mesh winding agrees with outward normals from
    # the original binary target; flip once if its winding is reversed.
    reference_points, reference_normals = core.surface_points(target_mask, 1.0)
    distances, nearest = cKDTree(reference_points).query(local, workers=-1)
    close = distances <= 1.75
    if np.any(close) and np.median(
        np.einsum("ij,ij->i", normals[close], reference_normals[nearest[close]])
    ) < 0:
        normals *= -1.0

    grid = np.asarray(saved["anchor_grid_zx"])
    outer = np.asarray(saved["outer_stop_x"])
    row_centers = np.mean(grid[:, :, 0], axis=1)
    shape = np.asarray(target_mask.shape, dtype=float)
    result = []
    for row in range(analysis.ROWS):
        if row == 0:
            row_pitch = row_centers[1] - row_centers[0]
        elif row == analysis.ROWS - 1:
            row_pitch = row_centers[-1] - row_centers[-2]
        else:
            row_pitch = 0.5 * (row_centers[row + 1] - row_centers[row - 1])
        for column in range(analysis.COLUMNS):
            x0 = grid[row, column, 1]
            x1 = grid[row, column + 1, 1] if column + 1 < analysis.COLUMNS else outer[row]
            scale = np.asarray((row_pitch / shape[0], 1.0, (x1 - x0) / shape[2]))
            mapped = (normals @ orientation.T) / scale[None, :]
            mapped /= np.maximum(np.linalg.norm(mapped, axis=1, keepdims=True), 1e-12)
            result.append(mapped)
    result = np.vstack(result)
    if len(result) != len(saved["target_full_points"]):
        raise RuntimeError("Target normal and saved target-point counts do not match")
    return result


def signed_stats(values: np.ndarray, prefix: str) -> dict[str, float | int]:
    return {
        f"{prefix}_points": int(len(values)),
        f"{prefix}_signed_mean_um": float(np.mean(values)),
        f"{prefix}_signed_std_um": float(np.std(values, ddof=1)),
        f"{prefix}_signed_median_um": float(np.median(values)),
        f"{prefix}_signed_p05_um": float(np.percentile(values, 5)),
        f"{prefix}_signed_p95_um": float(np.percentile(values, 95)),
        f"{prefix}_positive_fraction": float(np.mean(values > 0)),
    }


def robust_high(values: np.ndarray) -> np.ndarray:
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if scale < 1e-9:
        scale = max(float(np.std(values, ddof=1)), 1e-9)
    return (values - median) / scale


def robust_low(values: np.ndarray) -> np.ndarray:
    return robust_high(-values)


def write_csv(path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_signed_figure(ctt: np.ndarray, ttc: np.ndarray) -> None:
    maximum = max(float(np.max(np.abs(ctt))), float(np.max(np.abs(ttc))))
    edge = np.ceil(maximum / 23.0) * 23.0
    bins = np.arange(-edge, edge + 23.0, 23.0)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), constrained_layout=True)
    descriptions = (
        "positive = CT outside target (local excess)",
        "positive = target outside CT (local missing material)",
    )
    for axis, values, title, color, description in zip(
        axes,
        (ctt, ttc),
        ("Signed CT→target", "Signed target→CT"),
        ("#00a9c7", "#d94ea8"),
        descriptions,
    ):
        axis.hist(values, bins=bins, color=color, alpha=0.82)
        axis.axvline(0, color="black", linewidth=1.2)
        axis.axvline(np.mean(values), color="#ff9f1c", linewidth=2,
                     label=f"mean {np.mean(values):.1f} µm")
        axis.set(
            xlabel="Signed nearest-surface distance (µm)",
            ylabel="Raw surface-vertex count per 23-µm bin",
            title=f"{title}\n{description}",
        )
        axis.legend(frameon=False)
        axis.grid(alpha=0.18)
        axis.text(
            0.98,
            0.95,
            f"SD {np.std(values, ddof=1):.1f} µm\nmedian {np.median(values):.1f} µm\nN={len(values):,}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
        )
    fig.suptitle(
        "Octet overlap-region signed surface deviation\n"
        "Point-to-nearest-surface-vertex sign from outward normals; no tail trimming",
        fontsize=14,
    )
    fig.savefig(SIGNED_FIGURE, dpi=230)
    plt.close(fig)


def classify(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    numeric = {
        "overlap_bidirectional_mean_um": np.asarray(
            [float(r["overlap_bidirectional_mean_um"]) for r in rows]
        ),
        "full_thickness_target_to_ct_mean_um": np.asarray(
            [float(r["full_thickness_target_to_ct_mean_um"]) for r in rows]
        ),
        "full_target_coverage_92um": np.asarray(
            [float(r["full_target_coverage_92um"]) for r in rows]
        ),
        "ct_vertices": np.asarray([float(r["ct_vertices"]) for r in rows]),
        "absolute_signed_bias_um": np.asarray(
            [
                max(
                    abs(float(r["ct_to_target_signed_mean_um"])),
                    abs(float(r["target_to_ct_signed_mean_um"])),
                )
                for r in rows
            ]
        ),
    }
    zscores = {name: np.zeros(len(rows)) for name in numeric}
    columns = np.asarray([int(r["column"]) for r in rows])
    for column in range(analysis.COLUMNS):
        keep = columns == column
        zscores["overlap_bidirectional_mean_um"][keep] = robust_high(
            numeric["overlap_bidirectional_mean_um"][keep]
        )
        zscores["full_thickness_target_to_ct_mean_um"][keep] = robust_high(
            numeric["full_thickness_target_to_ct_mean_um"][keep]
        )
        zscores["full_target_coverage_92um"][keep] = robust_low(
            numeric["full_target_coverage_92um"][keep]
        )
        zscores["ct_vertices"][keep] = robust_low(numeric["ct_vertices"][keep])
        zscores["absolute_signed_bias_um"][keep] = robust_high(
            numeric["absolute_signed_bias_um"][keep]
        )

    output = []
    for index, source in enumerate(rows):
        flags = []
        checks = (
            ("overlap_bidirectional_mean_um", "high overlap bidirectional SD"),
            ("full_thickness_target_to_ct_mean_um", "high full-thickness target→CT SD"),
            ("full_target_coverage_92um", "low full-target coverage within 92 µm"),
            ("ct_vertices", "low retained CT surface support"),
            ("absolute_signed_bias_um", "large signed surface bias"),
        )
        severe = False
        for field, reason in checks:
            score = float(zscores[field][index])
            if score > 2.5:
                flags.append(reason)
            severe |= score > 4.0
        finite = all(np.isfinite(values[index]) for values in numeric.values())
        support_failure = (
            int(float(source["ct_vertices"])) < 1000
            or int(float(source["overlap_target_vertices"])) < 1000
        )
        if not finite or support_failure:
            status = "unusable"
            flags.append("invalid or insufficient surface support")
        elif severe or len(flags) >= 2:
            status = "high-priority review"
        elif flags:
            status = "review"
        else:
            status = "typical"
        row = dict(source)
        row.update(
            {
                "diagnostic_status": status,
                "diagnostic_reasons": "; ".join(flags) if flags else "within column-specific population envelope",
                **{f"robust_z_{name}": float(values[index]) for name, values in zscores.items()},
            }
        )
        output.append(row)
    return output


def make_status_figure(rows: list[dict[str, object]]) -> None:
    shape = (analysis.ROWS, analysis.COLUMNS)
    status_code = np.zeros(shape)
    bi = np.full(shape, np.nan)
    full = np.full(shape, np.nan)
    bias = np.full(shape, np.nan)
    code = {"typical": 0, "review": 1, "high-priority review": 2, "unusable": 3}
    for item in rows:
        r, c = int(item["row"]), int(item["column"])
        status_code[r, c] = code[str(item["diagnostic_status"])]
        bi[r, c] = float(item["overlap_bidirectional_mean_um"])
        full[r, c] = float(item["full_thickness_target_to_ct_mean_um"])
        bias[r, c] = max(
            abs(float(item["ct_to_target_signed_mean_um"])),
            abs(float(item["target_to_ct_signed_mean_um"])),
        )

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 13.5), constrained_layout=True)
    cmap = ListedColormap(("#42ad67", "#f0bd35", "#df6a32", "#9a2533"))
    axes[0].imshow(status_code, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    axes[0].set_title("Diagnostic status\n(relative within-column screen)")
    for r in range(shape[0]):
        for c in range(shape[1]):
            axes[0].text(c, r, f"r{r:02d}\nc{c}", ha="center", va="center", fontsize=7)
    panels = (
        (axes[1], bi, "Overlap bidirectional mean", "viridis", "µm"),
        (axes[2], full, "Full-thickness target→CT mean", "magma", "µm"),
        (axes[3], bias, "Larger absolute signed mean", "cividis", "µm"),
    )
    for axis, values, title, color_map, unit in panels:
        image = axis.imshow(values, cmap=color_map, aspect="auto")
        axis.set_title(title)
        fig.colorbar(image, ax=axis, shrink=0.72, label=unit)
        for r in range(shape[0]):
            for c in range(shape[1]):
                axis.text(c, r, f"{values[r,c]:.0f}", ha="center", va="center", fontsize=7,
                          color="white" if values[r, c] > np.nanmedian(values) else "black")
    for axis in axes:
        axis.set_xticks(range(shape[1]), [f"col {c}" for c in range(shape[1])])
        axis.set_yticks(range(shape[0]), [f"row {r}" for r in range(shape[0])])
        axis.set_xlabel("Observed column")
    counts = Counter(str(item["diagnostic_status"]) for item in rows)
    fig.suptitle(
        "Octet final cell diagnostic overview\n"
        f"typical={counts['typical']}, review={counts['review']}, high-priority review={counts['high-priority review']}, unusable={counts['unusable']}\n"
        "Flags identify relative population outliers; flagged cells remain in reported statistics",
        fontsize=14,
    )
    fig.savefig(STATUS_FIGURE, dpi=230)
    plt.close(fig)


def main() -> None:
    saved = np.load(OUT / "final_octet_pointmaps_and_field.npz")
    summary = json.loads((OUT / "final_octet_summary.json").read_text(encoding="utf-8"))
    orientation = dict(analysis.orientations())[summary["selected_orientation"]]

    ct = tifffile.imread(analysis.CT_PATH).astype(np.float32)
    segmented = core.mask_at_threshold(ct, analysis.THRESHOLD)
    actual, actual_normals = core.surface_points(segmented, 1.0)
    actual += (np.asarray(ct.shape) - 1.0) / 2.0
    actual_labels = analysis.label_actual(
        actual,
        np.asarray(saved["anchor_grid_zx"]),
        np.asarray(saved["z_edges"]),
        np.asarray(saved["outer_stop_x"]),
    )
    keep = (
        (actual[:, 1] >= 0)
        & (actual[:, 1] < analysis.OVERLAP_Y_STOP)
        & (actual_labels != "outside")
    )
    actual, actual_normals, actual_labels = actual[keep], actual_normals[keep], actual_labels[keep]

    target_full = np.asarray(saved["target_full_points"])
    target_labels_full = np.asarray(saved["target_labels"])
    target_normals_full = target_normals(saved, orientation)
    overlap = (target_full[:, 1] >= 0) & (target_full[:, 1] < analysis.OVERLAP_Y_STOP)
    target = target_full[overlap]
    target_norm = target_normals_full[overlap]
    target_labels = target_labels_full[overlap]

    distances, nearest = cKDTree(target).query(actual, workers=-1)
    ctt_sign = np.sign(np.einsum("ij,ij->i", actual - target[nearest], target_norm[nearest]))
    ctt_sign[ctt_sign == 0] = 1
    signed_ctt = distances * ctt_sign * analysis.VOXEL_UM

    distances, nearest = cKDTree(actual).query(target, workers=-1)
    ttc_sign = np.sign(np.einsum("ij,ij->i", target - actual[nearest], actual_normals[nearest]))
    ttc_sign[ttc_sign == 0] = 1
    signed_ttc = distances * ttc_sign * analysis.VOXEL_UM

    np.savez_compressed(
        SIGNED_NPZ,
        signed_ct_to_target_um=signed_ctt,
        ct_to_target_cell_id=actual_labels,
        signed_target_to_ct_um=signed_ttc,
        target_to_ct_cell_id=target_labels,
    )
    signed_rows = []
    for row in range(analysis.ROWS):
        for column in range(analysis.COLUMNS):
            key = analysis.cid(row, column)
            signed_rows.append(
                {
                    "cell_id": key,
                    "row": row,
                    "column": column,
                    **signed_stats(signed_ctt[actual_labels == key], "ct_to_target"),
                    **signed_stats(signed_ttc[target_labels == key], "target_to_ct"),
                }
            )
    write_csv(SIGNED_CSV, signed_rows)
    make_signed_figure(signed_ctt, signed_ttc)

    with (OUT / "final_octet_triangle_mesh_surface_deviation_per_cell.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        mesh_rows = list(csv.DictReader(stream))
    signed_map = {item["cell_id"]: item for item in signed_rows}
    combined = []
    for item in mesh_rows:
        merged = dict(item)
        merged.update({k: v for k, v in signed_map[item["cell_id"]].items() if k not in ("row", "column")})
        combined.append(merged)
    classified = classify(combined)
    write_csv(STATUS_CSV, classified)
    make_status_figure(classified)

    counts = Counter(str(item["diagnostic_status"]) for item in classified)
    status_summary = {
        "classification_scope": "relative within-column diagnostic screen; no SD magnitude is an exclusion gate",
        "status_definitions": {
            "typical": "no metric exceeds 2.5 robust within-column scale units",
            "review": "one metric exceeds 2.5 robust within-column scale units",
            "high-priority review": "two or more flags, or any flag exceeds 4 robust scale units",
            "unusable": "nonfinite metric or fewer than 1000 retained CT/target surface vertices",
        },
        "counts": dict(counts),
        "review_cells": [
            {"cell_id": item["cell_id"], "status": item["diagnostic_status"], "reasons": item["diagnostic_reasons"]}
            for item in classified
            if item["diagnostic_status"] != "typical"
        ],
        "signed_distance_definition": {
            "ct_to_target_positive": "segmented CT lies outside the fitted target surface",
            "target_to_ct_positive": "fitted target lies outside the segmented CT surface",
            "method": "nearest surface vertex with sign from the outward normal; final unsigned magnitudes remain triangle-mesh distances",
            "normal_warp_approximation": "target normals include lattice orientation and local anisotropic cell scale; the small smooth displacement-field gradient is neglected",
        },
        "pooled_signed": {
            **signed_stats(signed_ctt, "ct_to_target"),
            **signed_stats(signed_ttc, "target_to_ct"),
        },
    }
    STATUS_JSON.write_text(json.dumps(status_summary, indent=2), encoding="utf-8")
    summary["signed_surface_deviation"] = status_summary["pooled_signed"]
    summary["diagnostic_cell_status"] = {
        "counts": dict(counts),
        "classification_scope": status_summary["classification_scope"],
        "review_cells": status_summary["review_cells"],
    }
    (OUT / "final_octet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(status_summary, indent=2))
    for path in (SIGNED_FIGURE, STATUS_FIGURE, SIGNED_CSV, STATUS_CSV, STATUS_JSON):
        print(path)


if __name__ == "__main__":
    main()
