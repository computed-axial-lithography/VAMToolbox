"""Quantify Schwarz-P macro-scale lattice deformation from manual landmarks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent.parent
ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = HERE / "standardized_ct_analysis" / "five_geometry_summaries"
VOXEL_MM = 0.046
NOMINAL_PITCH_VOX = 65.0
NOMINAL_PITCH_MM = NOMINAL_PITCH_VOX * VOXEL_MM


def load_grid() -> np.ndarray:
    grid = np.full((21, 4, 2), np.nan, dtype=float)
    with (ROOT / "manual_visible_lattice.csv").open(newline="", encoding="utf-8-sig") as stream:
        for item in csv.DictReader(stream):
            row, column = int(item["row"]), int(item["column"])
            grid[row, column] = (
                float(item["landmark_z_voxel"]) * VOXEL_MM,
                float(item["landmark_x_voxel"]) * VOXEL_MM,
            )
    if not np.isfinite(grid).all():
        raise RuntimeError("Incomplete Schwarz-P manual lattice")
    return grid


def derivatives(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_tangent = np.empty_like(grid)
    col_tangent = np.empty_like(grid)
    row_tangent[0] = grid[1] - grid[0]
    row_tangent[-1] = grid[-1] - grid[-2]
    row_tangent[1:-1] = 0.5 * (grid[2:] - grid[:-2])
    col_tangent[:, 0] = grid[:, 1] - grid[:, 0]
    col_tangent[:, -1] = grid[:, -1] - grid[:, -2]
    col_tangent[:, 1:-1] = 0.5 * (grid[:, 2:] - grid[:, :-2])
    return row_tangent, col_tangent


def summarize(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=float).ravel()
    return {
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "std": float(np.std(flat, ddof=1)),
        "minimum": float(np.min(flat)),
        "maximum": float(np.max(flat)),
        "p05": float(np.percentile(flat, 5.0)),
        "p95": float(np.percentile(flat, 95.0)),
        "rms": float(np.sqrt(np.mean(flat**2))),
    }


def affine_statistics(grid: np.ndarray, first_row: int = 0) -> dict[str, object]:
    rows, columns = np.indices(grid.shape[:2])
    keep = rows >= first_row
    nominal = np.column_stack(
        (
            rows[keep] * NOMINAL_PITCH_MM,
            columns[keep] * NOMINAL_PITCH_MM,
        )
    )
    observed = grid[keep]
    design = np.column_stack((nominal, np.ones(len(nominal))))
    coefficients, _, _, _ = np.linalg.lstsq(design, observed, rcond=None)
    affine = coefficients[:2].T
    translation = coefficients[2]
    fitted = design @ coefficients
    residual = observed - fitted
    residual_magnitude = np.linalg.norm(residual, axis=1)

    u, singular, vt = np.linalg.svd(affine)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        singular[-1] *= -1
        rotation = u @ vt
    stretch = vt.T @ np.diag(singular) @ vt

    l_vector = affine[:, 0]
    z_vector = affine[:, 1]
    scale_l = float(np.linalg.norm(l_vector))
    scale_z = float(np.linalg.norm(z_vector))
    included_angle = float(
        np.degrees(
            np.arccos(
                np.clip(
                    np.dot(l_vector, z_vector) / (np.linalg.norm(l_vector) * np.linalg.norm(z_vector)),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    rotation_degrees = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
    r2 = 1.0 - float(np.sum(residual**2)) / float(np.sum((observed - np.mean(observed, axis=0)) ** 2))

    # Row-average non-affine displacement normal to the global l direction is
    # the centerline bending that remains after translation/rotation/scale/shear.
    full_nominal = np.stack(
        np.meshgrid(
            np.arange(grid.shape[0]) * NOMINAL_PITCH_MM,
            np.arange(grid.shape[1]) * NOMINAL_PITCH_MM,
            indexing="ij",
        ),
        axis=-1,
    )
    full_fitted = full_nominal @ affine.T + translation
    full_residual = grid - full_fitted
    l_unit = l_vector / np.linalg.norm(l_vector)
    normal_unit = np.asarray((-l_unit[1], l_unit[0]))
    centerline_residual = np.mean(full_residual[first_row:], axis=1)
    normal_bending = centerline_residual @ normal_unit

    return {
        "rows_used": f"{first_row}-{grid.shape[0] - 1}",
        "landmarks_used": int(np.count_nonzero(keep)),
        "translation_reference": "nominal row-0/column-0 cell center at (l,z)=(0,0) mm",
        "translation_l_mm": float(translation[0]),
        "translation_z_mm": float(translation[1]),
        "polar_rotation_degrees": rotation_degrees,
        "affine_matrix_lz_from_nominal_lz": affine.tolist(),
        "global_scale_l": scale_l,
        "global_scale_z": scale_z,
        "global_shrinkage_l_percent": 100.0 * (1.0 - scale_l),
        "global_shrinkage_z_percent": 100.0 * (1.0 - scale_z),
        "global_axis_included_angle_degrees": included_angle,
        "global_shear_angle_deviation_degrees": included_angle - 90.0,
        "right_stretch_tensor": stretch.tolist(),
        "principal_stretches": singular.tolist(),
        "fit_r2": r2,
        "affine_residual_magnitude_mm": summarize(residual_magnitude),
        "affine_residual_l_mm": summarize(residual[:, 0]),
        "affine_residual_z_mm": summarize(residual[:, 1]),
        "centerline_normal_bending_mm": {
            **summarize(normal_bending),
            "rms": float(np.sqrt(np.mean(normal_bending**2))),
            "peak_to_peak": float(np.ptp(normal_bending)),
            "maximum_absolute": float(np.max(np.abs(normal_bending))),
        },
    }


def lattice_statistics(grid: np.ndarray) -> dict[str, object]:
    row_steps = grid[1:] - grid[:-1]
    col_steps = grid[:, 1:] - grid[:, :-1]
    row_pitch = np.linalg.norm(row_steps, axis=2)
    col_pitch = np.linalg.norm(col_steps, axis=2)
    row_tangent, col_tangent = derivatives(grid)

    row_angle = np.degrees(np.arctan2(row_tangent[:, :, 1], row_tangent[:, :, 0]))
    col_angle = np.degrees(np.arctan2(col_tangent[:, :, 1], col_tangent[:, :, 0]))
    local_rotation = 0.5 * (row_angle + (col_angle - 90.0))
    dot = np.sum(row_tangent * col_tangent, axis=2)
    local_angle = np.degrees(
        np.arccos(
            np.clip(
                dot
                / (
                    np.linalg.norm(row_tangent, axis=2)
                    * np.linalg.norm(col_tangent, axis=2)
                ),
                -1.0,
                1.0,
            )
        )
    )
    local_shear = local_angle - 90.0

    row_stats = summarize(row_pitch)
    col_stats = summarize(col_pitch)
    row_stats.update(
        {
            "coefficient_of_variation_percent": 100.0 * row_stats["std"] / row_stats["mean"],
            "mean_scale_vs_65_vox": row_stats["mean"] / NOMINAL_PITCH_MM,
            "mean_shrinkage_vs_65_vox_percent": 100.0 * (1.0 - row_stats["mean"] / NOMINAL_PITCH_MM),
        }
    )
    col_stats.update(
        {
            "coefficient_of_variation_percent": 100.0 * col_stats["std"] / col_stats["mean"],
            "mean_scale_vs_65_vox": col_stats["mean"] / NOMINAL_PITCH_MM,
            "mean_shrinkage_vs_65_vox_percent": 100.0 * (1.0 - col_stats["mean"] / NOMINAL_PITCH_MM),
        }
    )
    return {
        "nominal_pitch_mm": NOMINAL_PITCH_MM,
        "adjacent_longitudinal_pitch_mm": row_stats,
        "adjacent_transverse_pitch_mm": col_stats,
        "row_mean_longitudinal_pitch_mm": summarize(np.mean(row_pitch, axis=1)),
        "row_mean_transverse_pitch_mm": summarize(np.mean(col_pitch, axis=1)),
        "local_l_axis_rotation_degrees": summarize(row_angle),
        "local_z_axis_rotation_from_nominal_degrees": summarize(col_angle - 90.0),
        "local_mean_frame_rotation_degrees": summarize(local_rotation),
        "local_axis_included_angle_degrees": summarize(local_angle),
        "local_shear_angle_deviation_degrees": {
            **summarize(local_shear),
            "rms": float(np.sqrt(np.mean(local_shear**2))),
        },
    }


def markdown(payload: dict[str, object]) -> str:
    all_fit = payload["global_affine_all_visible_rows"]
    report_fit = payload["global_affine_reported_rows_only"]
    lattice = payload["local_lattice_variation"]
    lp = lattice["adjacent_longitudinal_pitch_mm"]
    zp = lattice["adjacent_transverse_pitch_mm"]
    bend = all_fit["centerline_normal_bending_mm"]
    shear = lattice["local_shear_angle_deviation_degrees"]
    rotation = lattice["local_mean_frame_rotation_degrees"]
    residual = all_fit["affine_residual_magnitude_mm"]
    return f"""# Schwarz-P macro-deformation statistics

The global affine model maps a nominal 65-voxel-pitch regular grid to the 21 x 4 manually reviewed CT landmark grid. Translation is therefore relative to a nominal row-0/column-0 center at the scanner origin; it describes placement, not material deformation. The residual statistics quantify non-affine lattice variation after one global translation, rotation, anisotropic scale, and shear are removed.

## Global affine fit (all 84 visible landmarks)

- Translation: l = {all_fit['translation_l_mm']:.4f} mm, z = {all_fit['translation_z_mm']:.4f} mm.
- Polar rotation: {all_fit['polar_rotation_degrees']:+.4f} degrees.
- Scale l/z: {all_fit['global_scale_l']:.5f} / {all_fit['global_scale_z']:.5f}.
- Shrinkage l/z: {all_fit['global_shrinkage_l_percent']:.2f}% / {all_fit['global_shrinkage_z_percent']:.2f}%.
- Included l-z axis angle: {all_fit['global_axis_included_angle_degrees']:.3f} degrees; shear-angle deviation = {all_fit['global_shear_angle_deviation_degrees']:+.3f} degrees.
- Affine-grid fit R^2: {all_fit['fit_r2']:.6f}.
- Non-affine landmark residual magnitude: mean {residual['mean']:.4f} mm, RMS {residual['rms']:.4f} mm, P95 {residual['p95']:.4f} mm, maximum {residual['maximum']:.4f} mm.

Sensitivity excluding the partial context row r00: rotation {report_fit['polar_rotation_degrees']:+.4f} degrees, l/z shrinkage {report_fit['global_shrinkage_l_percent']:.2f}% / {report_fit['global_shrinkage_z_percent']:.2f}%, shear-angle deviation {report_fit['global_shear_angle_deviation_degrees']:+.3f} degrees.

## Bending and local lattice variation

- Centerline normal bending after global affine removal: RMS {bend['rms']:.4f} mm, maximum absolute {bend['maximum_absolute']:.4f} mm, peak-to-peak {bend['peak_to_peak']:.4f} mm.
- Local frame rotation: mean {rotation['mean']:+.3f} degrees, SD {rotation['std']:.3f} degrees, range {rotation['minimum']:+.3f} to {rotation['maximum']:+.3f} degrees.
- Local shear-angle deviation from 90 degrees: mean {shear['mean']:+.3f} degrees, SD {shear['std']:.3f} degrees, RMS {shear['rms']:.3f} degrees, range {shear['minimum']:+.3f} to {shear['maximum']:+.3f} degrees.

## Changing lattice pitch

- Longitudinal adjacent pitch: mean {lp['mean']:.4f} mm, SD {lp['std']:.4f} mm, CV {lp['coefficient_of_variation_percent']:.2f}%, range {lp['minimum']:.4f}-{lp['maximum']:.4f} mm.
- Transverse adjacent pitch: mean {zp['mean']:.4f} mm, SD {zp['std']:.4f} mm, CV {zp['coefficient_of_variation_percent']:.2f}%, range {zp['minimum']:.4f}-{zp['maximum']:.4f} mm.
- Nominal pitch used for scale comparison: {NOMINAL_PITCH_MM:.4f} mm (65 voxels).

## Standardized pipeline values

The five-geometry report uses median local registered pitch divided by the 65-voxel nominal cell size, rather than the single least-squares affine matrix above. Its adopted Schwarz-P shrinkage is l = 37.6923% and z = 16.7569%. The two estimates answer slightly different questions and should not be silently interchanged.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    payload = {
        "definitions": {
            "global_affine": "least-squares map from nominal 65-voxel regular-grid centers to manual CT centers",
            "translation": "intercept for nominal row-0/column-0 center at (0,0) mm; placement-dependent",
            "global_rotation": "rotation from polar decomposition of the affine map",
            "global_shear": "deviation of the mapped l/z basis included angle from 90 degrees",
            "bending": "row-center residual projected normal to global l after affine removal",
            "local_pitch": "Euclidean distance between adjacent manual landmark centers",
        },
        "global_affine_all_visible_rows": affine_statistics(grid, first_row=0),
        "global_affine_reported_rows_only": affine_statistics(grid, first_row=1),
        "local_lattice_variation": lattice_statistics(grid),
        "standardized_pipeline_shrinkage_percent": {"l": 37.69230769230769, "z": 16.75689377037528},
    }
    json_path = OUT / "schwarzp_macro_deformation_statistics.json"
    md_path = OUT / "schwarzp_macro_deformation_statistics.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(markdown(payload), encoding="utf-8")
    print(f"Saved {json_path}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
