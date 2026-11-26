"""Summarize comparable global distortion measures for five CT geometries.

The global affine/lattice part is reported as directional shrinkage.  The
non-affine part is reported from the finalized smooth displacement fields at
the reported cell nodes.  In-plane l-z warping is kept separate from rho
because rho displacement was not independently estimated in every pipeline.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent.parent
ROOT = HERE / "standardized_ct_analysis"
GEOMETRIES = ROOT / "geometries"
OUT = ROOT / "five_geometry_summaries"
CANONICAL = OUT / "five_geometry_standardized_summary.csv"
VOXEL_MM = 0.046


FIELD_SPECS = {
    "Octet truss": {
        "path": GEOMETRIES / "final_analysis_octet_22x4" / "final_octet_pointmaps_and_field.npz",
        "key": "field_vox",
        "selection": lambda field: field,
        "nominal_pitch_vox": 0.5 * (66.0 + 65.0),
        "rho_policy": "rho residual locked to zero",
    },
    "Gyroid skeleton": {
        "path": GEOMETRIES / "final_analysis_gyroid_skeleton_smooth_displacement"
        / "halo_refit_triangle_validation" / "halo_refit_pointmaps_and_field.npz",
        "key": "halo_refit_field_vox",
        "selection": lambda field: field[:, 1:4],
        "nominal_pitch_vox": 65.0,
        "rho_policy": "rho residual independently fitted",
    },
    "Gyroid sheet": {
        "path": GEOMETRIES / "final_analysis_gyroid_sheet_23x4"
        / "final_gyroid_sheet_pointmaps_and_field.npz",
        "key": "smooth_field_vox",
        "selection": lambda field: field[:18],
        "nominal_pitch_vox": 65.0,
        "rho_policy": "rho residual locked to zero",
    },
    "Schwarz-P": {
        "path": GEOMETRIES / "final_analysis_schwarzp_22x4"
        / "final_schwarzp_pointmaps_and_field.npz",
        "key": "smooth_field_vox",
        "selection": lambda field: field[1:21],
        "nominal_pitch_vox": 65.0,
        "rho_policy": "rho residual locked to zero",
    },
    "Diamond skeleton": {
        "path": GEOMETRIES / "final_analysis_diamond_skeleton_17x4"
        / "final_diamond_skeleton_pointmaps_and_field.npz",
        "key": "smooth_field_vox",
        "selection": lambda field: field[2:17, :2],
        "nominal_pitch_vox": 65.0,
        "rho_policy": "rho residual independently fitted",
    },
}


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def collect() -> list[dict[str, object]]:
    with CANONICAL.open(newline="", encoding="utf-8-sig") as stream:
        canonical = list(csv.DictReader(stream))

    rows: list[dict[str, object]] = []
    for record in canonical:
        geometry = record["geometry"]
        spec = FIELD_SPECS[geometry]
        with np.load(spec["path"]) as saved:
            field_mm = np.asarray(spec["selection"](saved[spec["key"]]), dtype=float) * VOXEL_MM

        scale_l = float(record["fitted_scale_l"])
        scale_z = float(record["fitted_scale_z"])
        shrink_l = 100.0 * (1.0 - scale_l)
        shrink_z = 100.0 * (1.0 - scale_z)
        in_plane = np.hypot(field_mm[:, :, 0], field_mm[:, :, 2]).ravel()
        rho = field_mm[:, :, 1].ravel()
        nominal_pitch_mm = float(spec["nominal_pitch_vox"]) * VOXEL_MM
        in_plane_rms = rms(in_plane)

        rows.append(
            {
                "geometry": geometry,
                "cells_analyzed": int(record["reported_cells"]),
                "fitted_scale_l": scale_l,
                "fitted_scale_z": scale_z,
                "shrinkage_l_percent": shrink_l,
                "shrinkage_z_percent": shrink_z,
                "equivalent_linear_shrinkage_percent": 100.0 * (1.0 - math.sqrt(scale_l * scale_z)),
                "in_plane_area_contraction_percent": 100.0 * (1.0 - scale_l * scale_z),
                "anisotropy_z_minus_l_percentage_points": shrink_z - shrink_l,
                "absolute_anisotropy_percentage_points": abs(shrink_z - shrink_l),
                "residual_in_plane_field_mean_mm": float(np.mean(in_plane)),
                "residual_in_plane_field_rms_mm": in_plane_rms,
                "residual_in_plane_field_p95_mm": float(np.percentile(in_plane, 95.0)),
                "residual_in_plane_field_max_mm": float(np.max(in_plane)),
                "nominal_mean_cell_pitch_mm": nominal_pitch_mm,
                "residual_in_plane_rms_percent_of_nominal_pitch": 100.0 * in_plane_rms / nominal_pitch_mm,
                "residual_rho_field_rms_mm": rms(rho),
                "rho_field_policy": spec["rho_policy"],
            }
        )
    return rows


def save_csv(rows: list[dict[str, object]]) -> Path:
    path = OUT / "five_geometry_global_distortion_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_json(rows: list[dict[str, object]]) -> Path:
    path = OUT / "five_geometry_global_distortion_summary.json"
    payload = {
        "definitions": {
            "directional_shrinkage": "100 * (1 - fitted lattice scale) along l or z",
            "equivalent_linear_shrinkage": "100 * (1 - sqrt(scale_l * scale_z))",
            "area_contraction": "100 * (1 - scale_l * scale_z)",
            "anisotropy": "shrinkage_z - shrinkage_l in percentage points; positive means stronger z contraction",
            "residual_in_plane_field": "magnitude sqrt(delta_l^2 + delta_z^2) of the finalized smooth displacement field at reported-cell nodes after global lattice mapping",
            "warp_rms": "sqrt(mean(delta_l^2 + delta_z^2)) across the reported-cell displacement-field nodes; an energy-weighted typical coherent positional correction",
            "maximum_warp": "max(sqrt(delta_l^2 + delta_z^2)) across the reported-cell displacement-field nodes; the largest local coherent positional correction represented by the smooth field",
            "rho_warning": "rho residual displacement is separate because it was locked to zero in some pipelines",
        },
        "voxel_size_mm": VOXEL_MM,
        "geometries": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_markdown(rows: list[dict[str, object]]) -> Path:
    path = OUT / "five_geometry_global_distortion_summary.md"
    lines = [
        "# Five-geometry global distortion summary",
        "",
        "| Geometry | n | l shrinkage (%) | z shrinkage (%) | Equivalent linear shrinkage (%) | Area contraction (%) | z-l anisotropy (pp) | Residual in-plane warp RMS (mm) | P95 (mm) | Max (mm) | RMS / nominal pitch (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {geometry} | {cells_analyzed:d} | {shrinkage_l_percent:.2f} | "
            "{shrinkage_z_percent:.2f} | {equivalent_linear_shrinkage_percent:.2f} | "
            "{in_plane_area_contraction_percent:.2f} | {anisotropy_z_minus_l_percentage_points:+.2f} | "
            "{residual_in_plane_field_rms_mm:.4f} | {residual_in_plane_field_p95_mm:.4f} | "
            "{residual_in_plane_field_max_mm:.4f} | {residual_in_plane_rms_percent_of_nominal_pitch:.2f} |".format(**row)
        )
    lines += [
        "",
        "Directional shrinkage is the systematic fitted lattice contraction. Positive z-l anisotropy means z contracted more strongly; negative means l contracted more strongly.",
        "",
        "Residual warp is the smooth non-affine l-z displacement remaining after the global lattice mapping. It is not surface-deviation error. Rho displacement is excluded from the comparable warp magnitude because it was not freely estimated for every geometry.",
        "",
        "For displacement vector d_i = (delta_l_i, delta_z_i) at reported-cell node i, the in-plane warp magnitude is m_i = sqrt(delta_l_i^2 + delta_z_i^2). Warp RMS is sqrt(mean(m_i^2)); it represents the typical coherent correction while weighting larger distortions more strongly. Maximum warp is max(m_i), the single largest node displacement represented by the smooth field.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_figure(rows: list[dict[str, object]]) -> tuple[Path, Path]:
    names = [str(row["geometry"]) for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(11.69, 5.7))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.25, top=0.82, wspace=0.35)

    width = 0.36
    axes[0].bar(x - width / 2, [row["shrinkage_l_percent"] for row in rows], width, label="l", color="#3977b8")
    axes[0].bar(x + width / 2, [row["shrinkage_z_percent"] for row in rows], width, label="z", color="#3a9b68")
    axes[0].set_ylabel("Directional shrinkage (%)")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].set_title("(a) Global lattice contraction", loc="left", fontweight="semibold")

    anisotropy = np.asarray([row["anisotropy_z_minus_l_percentage_points"] for row in rows], dtype=float)
    axes[1].bar(x, anisotropy, color=np.where(anisotropy >= 0, "#d97a31", "#7953a5"))
    axes[1].axhline(0, color="#333333", lw=0.8)
    axes[1].set_ylabel("z - l shrinkage (percentage points)")
    axes[1].set_title("(b) Shrinkage anisotropy", loc="left", fontweight="semibold")

    axes[2].bar(x - width / 2, [row["residual_in_plane_field_rms_mm"] for row in rows], width, label="RMS", color="#14a7a0")
    axes[2].bar(x + width / 2, [row["residual_in_plane_field_max_mm"] for row in rows], width, label="maximum", color="#ef8a17")
    axes[2].set_ylabel("Residual in-plane warp (mm)")
    axes[2].legend(frameon=False)
    axes[2].set_title("(c) Smooth non-affine displacement", loc="left", fontweight="semibold")

    for axis in axes:
        axis.set_xticks(x, names, rotation=28, ha="right")
        axis.grid(axis="y", alpha=0.18)
        axis.tick_params(labelsize=8)

    fig.suptitle("Global distortion across five printed geometries", fontsize=13, fontweight="semibold", y=0.94)
    fig.text(
        0.5,
        0.055,
        "Shrinkage describes the fitted global lattice scale. Residual warp is the finalized smooth l-z displacement field at reported-cell nodes after global mapping; rho is excluded for cross-pipeline comparability.",
        ha="center",
        va="bottom",
        fontsize=8,
        wrap=True,
    )
    png = OUT / "five_geometry_global_distortion_summary.png"
    pdf = OUT / "five_geometry_global_distortion_summary.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)
    return png, pdf


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    rows = collect()
    outputs = [save_csv(rows), save_json(rows), save_markdown(rows), *save_figure(rows)]
    for path in outputs:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
