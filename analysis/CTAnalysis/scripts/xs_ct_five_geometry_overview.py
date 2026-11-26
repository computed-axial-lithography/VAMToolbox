"""Build the canonical overview for the five standardized CT analyses.

Only retained ``final_analysis_*`` folders under
``standardized_ct_analysis/geometries`` are read, so superseded exploratory
pipelines cannot silently enter the comparison.
"""

from __future__ import annotations

import csv
import html
import json
import textwrap
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


TEST_ROOT = Path(__file__).resolve().parent.parent
STANDARD_ROOT = TEST_ROOT / "standardized_ct_analysis"
GEOMETRY_ROOT = STANDARD_ROOT / "geometries"
OUTPUT_ROOT = STANDARD_ROOT / "five_geometry_summaries"
VOXEL_UM = 46.0
VOXEL_MM = VOXEL_UM / 1000.0


AFFINE_VARIABLE_DEFINITIONS = (
    (
        "l, z",
        "physical in-plane coordinates",
        "l is longitudinal along the printed strip; z is transverse across its width. Both are reported in mm.",
    ),
    (
        "x_nominal",
        "[l_nominal, z_nominal]^T",
        "Ideal regular-lattice landmark coordinate, referenced to the first landmark in the fitted support (mm).",
    ),
    (
        "x_CT",
        "[l_CT, z_CT]^T",
        "Observed CT landmark coordinate in scanner physical space (mm).",
    ),
    (
        "A",
        "x_CT = A x_nominal + t",
        "Dimensionless 2 x 2 global affine matrix. It jointly contains directional scale, rotation, and shear.",
    ),
    (
        "A_ll",
        "d l_CT / d l_nominal",
        "Change in observed l caused by a unit nominal-l step; the first diagonal element of A.",
    ),
    (
        "A_lz",
        "d l_CT / d z_nominal",
        "Coupling of a nominal-z step into observed l; an off-diagonal rotation/shear term.",
    ),
    (
        "A_zl",
        "d z_CT / d l_nominal",
        "Coupling of a nominal-l step into observed z; an off-diagonal rotation/shear term.",
    ),
    (
        "A_zz",
        "d z_CT / d z_nominal",
        "Change in observed z caused by a unit nominal-z step; the second diagonal element of A.",
    ),
    (
        "t = (Delta l, Delta z)",
        "translation intercept",
        "Placement of the nominal support origin in CT space (mm). It depends on the chosen origin and is not material deformation.",
    ),
    (
        "s_l, s_z",
        "||A[:,l]||, ||A[:,z]||",
        "Lengths of the mapped nominal unit axes; dimensionless directional affine scales.",
    ),
    (
        "epsilon_l, epsilon_z",
        "100 (1 - s_l), 100 (1 - s_z)",
        "Directional affine shrinkage (%). Positive means contraction; negative means expansion.",
    ),
    (
        "rotation",
        "angle of R in A = R U",
        "Rigid in-plane rotation from the polar decomposition of A (degrees); counter-clockwise is positive.",
    ),
    (
        "axis angle",
        "acos[(a_l . a_z) / (s_l s_z)]",
        "Included angle between the two mapped affine basis vectors a_l and a_z (degrees); 90 degrees is orthogonal.",
    ),
    (
        "shear",
        "axis angle - 90 degrees",
        "Angular departure from orthogonality (degrees). Positive is obtuse; negative is acute.",
    ),
    (
        "d_i",
        "x_CT,i - (A x_nominal,i + t)",
        "Non-affine l-z displacement remaining at landmark i after removal of the global affine mapping (mm).",
    ),
    (
        "|d_i|",
        "sqrt(Delta l_i^2 + Delta z_i^2)",
        "True in-plane residual-warp magnitude at landmark i (mm).",
    ),
    (
        "warp RMS",
        "sqrt[mean(|d_i|^2)]",
        "Energy-weighted typical non-affine landmark displacement after affine removal (mm). Not surface-deviation error.",
    ),
    (
        "warp max",
        "max(|d_i|)",
        "Largest non-affine landmark displacement in the fitted support (mm).",
    ),
    (
        "affine R^2",
        "1 - sum(|d_i|^2) / sum(|x_CT,i - mean(x_CT)|^2)",
        "Fraction of total observed landmark-position variation represented by one global affine lattice.",
    ),
    (
        "n",
        "number of landmarks",
        "Count of CT lattice landmarks entering that geometry's affine and warp calculation.",
    ),
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def float_column(path: Path, field: str) -> list[float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [float(row[field]) for row in csv.DictReader(stream)]


def metric(mean: float, std: float) -> dict[str, float]:
    return {"mean_um": float(mean), "cell_to_cell_std_um": float(std)}


def shrinkage_summary(
    scale_l: float,
    scale_rho: float | None,
    scale_z: float,
    *,
    basis: str,
    rho_scale_policy: str,
) -> dict[str, float | str | None]:
    """Describe lattice contraction separately from missing rho extent."""

    shrinkage_l = 100.0 * (1.0 - scale_l)
    shrinkage_z = 100.0 * (1.0 - scale_z)
    return {
        "scale_l": float(scale_l),
        "scale_rho": None if scale_rho is None else float(scale_rho),
        "scale_z": float(scale_z),
        "shrinkage_l_percent": float(shrinkage_l),
        "shrinkage_rho_percent": (
            None if scale_rho is None else float(100.0 * (1.0 - scale_rho))
        ),
        "shrinkage_z_percent": float(shrinkage_z),
        "in_plane_mean_shrinkage_percent": float((shrinkage_l + shrinkage_z) / 2.0),
        "rho_scale_policy": rho_scale_policy,
        "basis": basis,
    }


def rho_missing_summary(
    nominal_vox: float,
    missing_vox: list[float] | np.ndarray,
    *,
    basis: str,
) -> dict[str, float | list[float] | str]:
    """Summarize nominal rho extent absent from each reported cell."""

    missing = np.asarray(missing_vox, dtype=float)
    percent = 100.0 * missing / float(nominal_vox)
    std_vox = float(np.std(missing, ddof=1)) if missing.size > 1 else 0.0
    std_percent = float(np.std(percent, ddof=1)) if percent.size > 1 else 0.0
    return {
        "nominal_vox": float(nominal_vox),
        "retained_mean_vox": float(nominal_vox - np.mean(missing)),
        "missing_mean_vox": float(np.mean(missing)),
        "missing_cell_to_cell_std_vox": std_vox,
        "missing_range_vox": [float(np.min(missing)), float(np.max(missing))],
        "missing_mean_percent": float(np.mean(percent)),
        "missing_cell_to_cell_std_percent": std_percent,
        "missing_range_percent": [float(np.min(percent)), float(np.max(percent))],
        "missing_mean_um": float(np.mean(missing) * VOXEL_UM),
        "missing_range_um": [
            float(np.min(missing) * VOXEL_UM),
            float(np.max(missing) * VOXEL_UM),
        ],
        "basis": basis,
    }


def median_grid_pitches(path: Path, key: str) -> tuple[float, float]:
    """Return median neighboring landmark pitch along l and z."""

    with np.load(path) as data:
        grid = np.asarray(data[key], dtype=float)
    pitch_l = float(np.nanmedian(np.linalg.norm(np.diff(grid, axis=0), axis=2)))
    pitch_z = float(np.nanmedian(np.linalg.norm(np.diff(grid, axis=1), axis=2)))
    return pitch_l, pitch_z


def load_npz_grid(path: Path, key: str) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data[key], dtype=float)


def affine_lattice_summary(
    grid_vox: np.ndarray,
    *,
    nominal_pitch_l_vox: float,
    nominal_pitch_z_vox: float,
    support_note: str,
) -> dict[str, float | str]:
    """Fit one affine lattice and summarize its non-affine residual warp."""

    observed = np.asarray(grid_vox, dtype=float) * VOXEL_MM
    rows, columns = np.indices(observed.shape[:2])
    nominal = np.stack(
        (
            rows * nominal_pitch_l_vox * VOXEL_MM,
            columns * nominal_pitch_z_vox * VOXEL_MM,
        ),
        axis=-1,
    )
    finite = np.isfinite(observed).all(axis=2)
    design = np.column_stack((nominal[finite], np.ones(np.count_nonzero(finite))))
    coefficients, _, _, _ = np.linalg.lstsq(design, observed[finite], rcond=None)
    affine = coefficients[:2].T
    translation = coefficients[2]
    fitted = design @ coefficients
    residual = observed[finite] - fitted
    magnitude = np.linalg.norm(residual, axis=1)
    centered = observed[finite] - np.mean(observed[finite], axis=0)
    denominator = float(np.sum(centered**2))
    r_squared = 1.0 - float(np.sum(residual**2)) / denominator if denominator else float("nan")
    u, _, vt = np.linalg.svd(affine)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    l_vector = affine[:, 0]
    z_vector = affine[:, 1]
    scale_l = float(np.linalg.norm(l_vector))
    scale_z = float(np.linalg.norm(z_vector))
    included_angle = float(
        np.degrees(
            np.arccos(
                np.clip(
                    np.dot(l_vector, z_vector) / (scale_l * scale_z),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    return {
        "affine_matrix_lz_from_nominal_lz": affine.tolist(),
        "translation_l_mm": float(translation[0]),
        "translation_z_mm": float(translation[1]),
        "polar_rotation_degrees": float(
            np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
        ),
        "affine_scale_l": scale_l,
        "affine_scale_z": scale_z,
        "affine_shrinkage_l_percent": 100.0 * (1.0 - scale_l),
        "affine_shrinkage_z_percent": 100.0 * (1.0 - scale_z),
        "axis_included_angle_degrees": included_angle,
        "shear_angle_deviation_degrees": included_angle - 90.0,
        "affine_lattice_r_squared": float(r_squared),
        "non_affine_landmark_warp_rms_mm": float(np.sqrt(np.mean(magnitude**2))),
        "non_affine_landmark_warp_max_mm": float(np.max(magnitude)),
        "landmarks_used": int(np.count_nonzero(finite)),
        "definition": (
            "least-squares affine fit from a nominal regular l-z lattice to the observed CT landmarks; "
            "warp RMS is sqrt(mean(delta_l^2 + delta_z^2)) after affine removal"
        ),
        "support_note": support_note,
    }


def triangle_metrics(equal_cell: dict) -> dict[str, dict[str, float]]:
    return {
        "ct_to_target": metric(
            equal_cell["overlap_ct_to_target_mean_um"],
            equal_cell["overlap_ct_to_target_cell_to_cell_std_um"],
        ),
        "target_to_ct": metric(
            equal_cell["overlap_target_to_ct_mean_um"],
            equal_cell["overlap_target_to_ct_cell_to_cell_std_um"],
        ),
        "bidirectional": metric(
            equal_cell["overlap_bidirectional_mean_um"],
            equal_cell["overlap_bidirectional_cell_to_cell_std_um"],
        ),
        "full_target_to_ct": metric(
            equal_cell["full_thickness_target_to_ct_mean_um"],
            equal_cell["full_thickness_target_to_ct_cell_to_cell_std_um"],
        ),
    }


def point_surface_metrics(equal_cell: dict) -> dict[str, dict[str, float]]:
    return {
        "ct_to_target": metric(
            equal_cell["ct_to_target_mean_um"],
            equal_cell["ct_to_target_cell_to_cell_std_um"],
        ),
        "target_to_ct": metric(
            equal_cell["target_to_ct_mean_um"],
            equal_cell["target_to_ct_cell_to_cell_std_um"],
        ),
        "bidirectional": metric(
            equal_cell["bidirectional_mean_um"],
            equal_cell["bidirectional_cell_to_cell_std_um"],
        ),
        "full_target_to_ct": metric(
            equal_cell["full_target_to_ct_mean_um"],
            equal_cell["full_target_to_ct_cell_to_cell_std_um"],
        ),
    }


def collect() -> list[dict]:
    octet_root = GEOMETRY_ROOT / "final_analysis_octet_22x4"
    octet = load_json(octet_root / "final_octet_summary.json")
    octet_pitch_l, octet_pitch_z = median_grid_pitches(
        octet_root / "final_octet_pointmaps_and_field.npz", "anchor_grid_zx"
    )
    octet_nominal_rho = float(octet["nominal_target_thickness_voxels"])
    octet_retained_rho = float(np.diff(octet["overlap_scanner_y"])[0])
    octet_shrinkage = shrinkage_summary(
        octet_pitch_l / 66.0,
        None,
        octet_pitch_z / 65.0,
        basis="median neighboring registered landmark pitch divided by nominal target-cell l/z size",
        rho_scale_policy="rho scale was locked; missing rho extent is reported separately",
    )
    octet_rho_missing = rho_missing_summary(
        octet_nominal_rho,
        [octet_nominal_rho - octet_retained_rho],
        basis="global retained overlap [0,49) relative to 66-voxel nominal rho thickness",
    )
    octet_macro = affine_lattice_summary(
        load_npz_grid(
            octet_root / "final_octet_pointmaps_and_field.npz", "anchor_grid_zx"
        ),
        nominal_pitch_l_vox=65.5,
        nominal_pitch_z_vox=65.5,
        support_note="all 48 complete observed-cell anchors (16 x 3)",
    )

    skeleton_root = GEOMETRY_ROOT / "final_analysis_gyroid_skeleton_smooth_displacement"
    halo_root = skeleton_root / "halo_refit_triangle_validation"
    skeleton = load_json(halo_root / "halo_refit_summary.json")
    skeleton_final = load_json(skeleton_root / "final_summary.json")
    skeleton_csv = halo_root / "halo_refit_triangle_mesh_surface_deviation_per_cell.csv"
    skeleton_metrics = {}
    mesh = skeleton["selected_full_point_to_triangle_mesh"]
    for key, csv_field, json_field in (
        ("ct_to_target", "ct_to_target_mean_um", "equal_cell_ct_to_target_mean_um"),
        ("target_to_ct", "target_to_ct_mean_um", "equal_cell_target_to_ct_mean_um"),
        ("bidirectional", "bidirectional_mean_um", "equal_cell_bidirectional_mean_um"),
    ):
        values = float_column(skeleton_csv, csv_field)
        skeleton_metrics[key] = metric(mesh[json_field], stdev(values))
    skeleton_metrics["full_target_to_ct"] = metric(
        mesh["equal_cell_full_target_to_ct_mean_um"],
        mesh["equal_cell_full_target_to_ct_cell_to_cell_std_um"],
    )
    skeleton_scales = skeleton_final["continuous_target"][
        "global_anisotropic_scale_l_rho_z"
    ]
    skeleton_shrinkage = shrinkage_summary(
        skeleton_scales[0],
        skeleton_scales[1],
        skeleton_scales[2],
        basis="global anisotropic scale fitted to the continuous 17 x 5 target lattice",
        rho_scale_policy="rho scale was independently fitted before thickness truncation",
    )
    with (skeleton_root / "corrected_thickness_cut_selection.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        skeleton_onset_cuts = [
            float(item["corrected_material_onset_cut_voxels"])
            for item in csv.DictReader(stream)
            if int(item["column"]) in (1, 2, 3)
        ]
    # The global retained window contains rho indices 0..61 (62 voxels), so
    # three nominal voxels are absent at the tape side. The beginning-side
    # material-onset cut is cell-specific and contributes the remaining loss.
    skeleton_missing_vox = 3.0 + np.asarray(skeleton_onset_cuts, dtype=float)
    skeleton_rho_missing = rho_missing_summary(
        65.0,
        skeleton_missing_vox,
        basis=(
            "3 globally absent tape-side voxels plus each reported cell's user-specified "
            "beginning-side material-onset cut"
        ),
    )
    skeleton_grid = np.full((16, 5, 2), np.nan, dtype=float)
    with (skeleton_root / "smooth_displacement_field_nodes.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        for item in csv.DictReader(stream):
            skeleton_grid[int(item["row"]), int(item["column"])] = (
                float(item["l_center_scanner_voxel"]),
                float(item["z_center_scanner_voxel"]),
            )
    skeleton_macro = affine_lattice_summary(
        skeleton_grid,
        nominal_pitch_l_vox=65.0,
        nominal_pitch_z_vox=65.0,
        support_note="all 80 retained visible-lattice nodes; outer columns are geometric context",
    )

    sheet_root = GEOMETRY_ROOT / "final_analysis_gyroid_sheet_23x4"
    sheet = load_json(sheet_root / "final_gyroid_sheet_summary.json")
    sheet_scales = sheet["local_pitch"]["anisotropic_design_scale_median_l_rho_z"]
    sheet_shrinkage = shrinkage_summary(
        sheet_scales[0],
        None,
        sheet_scales[2],
        basis="median local registered lattice pitch divided by nominal target-cell l/z size",
        rho_scale_policy="rho scale was locked; missing rho extent is reported separately",
    )
    sheet_nominal_rho = float(sheet["nominal_target_thickness_voxels"])
    sheet_retained_rho = float(np.diff(sheet["overlap_scanner_y"])[0])
    sheet_rho_missing = rho_missing_summary(
        sheet_nominal_rho,
        [sheet_nominal_rho - sheet_retained_rho],
        basis="global retained overlap [0,52) relative to 65-voxel nominal rho thickness",
    )
    sheet_macro = affine_lattice_summary(
        load_npz_grid(
            sheet_root / "final_gyroid_sheet_pointmaps_and_field.npz", "lattice_grid_zx"
        ),
        nominal_pitch_l_vox=65.0,
        nominal_pitch_z_vox=65.0,
        support_note="all 80 visible-lattice nodes (20 x 4); final two rows are context-only in cell statistics",
    )

    schwarz_root = GEOMETRY_ROOT / "final_analysis_schwarzp_22x4"
    schwarz = load_json(schwarz_root / "final_schwarzp_summary.json")
    schwarz_scales = schwarz["local_pitch"]["anisotropic_design_scale_median_l_rho_z"]
    schwarz_shrinkage = shrinkage_summary(
        schwarz_scales[0],
        None,
        schwarz_scales[2],
        basis="median local registered lattice pitch divided by nominal target-cell l/z size",
        rho_scale_policy="rho scale was locked; missing rho extent is reported separately",
    )
    schwarz_nominal_rho = float(schwarz["nominal_target_thickness_voxels"])
    schwarz_retained_rho = float(np.diff(schwarz["overlap_scanner_y"])[0])
    schwarz_rho_missing = rho_missing_summary(
        schwarz_nominal_rho,
        [schwarz_nominal_rho - schwarz_retained_rho],
        basis="global retained overlap [0,59) relative to 65-voxel nominal rho thickness",
    )
    schwarz_grid = np.full((21, 4, 2), np.nan, dtype=float)
    with (schwarz_root / "manual_visible_lattice.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        for item in csv.DictReader(stream):
            schwarz_grid[int(item["row"]), int(item["column"])] = (
                float(item["landmark_z_voxel"]),
                float(item["landmark_x_voxel"]),
            )
    schwarz_macro = affine_lattice_summary(
        schwarz_grid,
        nominal_pitch_l_vox=65.0,
        nominal_pitch_z_vox=65.0,
        support_note="all 84 visible landmarks; the partial first row is geometric context",
    )

    diamond_root = GEOMETRY_ROOT / "final_analysis_diamond_skeleton_17x4"
    diamond = load_json(diamond_root / "final_diamond_skeleton_summary.json")
    diamond_pitch_l, diamond_pitch_z = median_grid_pitches(
        diamond_root / "final_diamond_skeleton_pointmaps_and_field.npz", "lattice_grid_zx"
    )
    diamond_shrinkage = shrinkage_summary(
        diamond_pitch_l / 65.0,
        None,
        diamond_pitch_z / 65.0,
        basis="median neighboring registered landmark pitch divided by 65-voxel nominal l/z size",
        rho_scale_policy="rho scale was locked; missing rho extent is reported separately",
    )
    diamond_retained_rho = float(np.diff(diamond["overlap_scanner_y"])[0])
    diamond_rho_missing = rho_missing_summary(
        65.0,
        [65.0 - diamond_retained_rho],
        basis="global retained overlap [0,52) relative to 65-voxel nominal rho thickness",
    )
    diamond_grid = load_npz_grid(
        diamond_root / "final_diamond_skeleton_pointmaps_and_field.npz", "lattice_grid_zx"
    )
    diamond_macro = affine_lattice_summary(
        diamond_grid[2:17, :2],
        nominal_pitch_l_vox=65.0,
        nominal_pitch_z_vox=65.0,
        support_note="only the 30 recognizable cells (rows 2-16, columns 0-1); inferred outer nodes excluded",
    )

    return [
        {
            "geometry": "Octet truss",
            "folder": octet_root.name,
            "intended_grid": "22 x 4",
            "intended_cells": 88,
            "reported_cells": int(octet["cells_analyzed"]),
            "method": "point-to-triangle mesh",
            "metrics": triangle_metrics(octet["triangle_mesh_surface_deviation"]["equal_cell"]),
            "shrinkage": octet_shrinkage,
            "rho_missing": octet_rho_missing,
            "macro_deformation": octet_macro,
            "notes": "48 complete cells; one additional partial anchor is context only.",
        },
        {
            "geometry": "Gyroid skeleton",
            "folder": skeleton_root.name,
            "intended_grid": "17 x 5",
            "intended_cells": 85,
            "reported_cells": len(float_column(skeleton_csv, "bidirectional_mean_um")),
            "method": "point-to-triangle mesh",
            "metrics": skeleton_metrics,
            "shrinkage": skeleton_shrinkage,
            "rho_missing": skeleton_rho_missing,
            "macro_deformation": skeleton_macro,
            "notes": (
                "Columns 1-3 are reported; columns 0 and 4 inform halo correspondence only. "
                "The halo refit affects registration/correspondence, while the reported SD uses "
                "the same continuous point-to-triangle mesh metric as the other geometries."
            ),
        },
        {
            "geometry": "Gyroid sheet",
            "folder": sheet_root.name,
            "intended_grid": "23 x 4",
            "intended_cells": 92,
            "reported_cells": int(sheet["cells_reported"]),
            "method": "point-to-triangle mesh",
            "metrics": triangle_metrics(sheet["triangle_mesh_surface_deviation"]["equal_cell"]),
            "shrinkage": sheet_shrinkage,
            "rho_missing": sheet_rho_missing,
            "macro_deformation": sheet_macro,
            "notes": "18 x 4 manually supported cells; fit parameters were not re-optimized during triangle validation.",
        },
        {
            "geometry": "Schwarz-P",
            "folder": schwarz_root.name,
            "intended_grid": "22 x 4",
            "intended_cells": 88,
            "reported_cells": int(schwarz["triangle_mesh_surface_deviation"]["cells_reported"]),
            "method": "point-to-triangle mesh",
            "metrics": triangle_metrics(schwarz["triangle_mesh_surface_deviation"]["equal_cell"]),
            "shrinkage": schwarz_shrinkage,
            "rho_missing": schwarz_rho_missing,
            "macro_deformation": schwarz_macro,
            "notes": "Partial first row is context only; rows 1-20 are reported. A global +5-voxel longitudinal ownership phase makes each shared face bisect the repeated hollow cone.",
        },
        {
            "geometry": "Diamond skeleton",
            "folder": diamond_root.name,
            "intended_grid": "17 x 4",
            "intended_cells": 68,
            "reported_cells": int(diamond["triangle_mesh_surface_deviation"]["cells_reported"]),
            "method": "point-to-triangle mesh",
            "metrics": triangle_metrics(diamond["triangle_mesh_surface_deviation"]["equal_cell"]),
            "shrinkage": diamond_shrinkage,
            "rho_missing": diamond_rho_missing,
            "macro_deformation": diamond_macro,
            "notes": "30 manually supported cells; exposed missing-neighbor boundaries may contract.",
        },
    ]


def flattened(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        flat = {
            key: value
            for key, value in row.items()
            if key not in ("metrics", "shrinkage", "rho_missing", "macro_deformation")
        }
        for direction, values in row["metrics"].items():
            flat[f"{direction}_mean_um"] = values["mean_um"]
            flat[f"{direction}_cell_to_cell_std_um"] = values["cell_to_cell_std_um"]
        for key, value in row["shrinkage"].items():
            if key.startswith("scale_"):
                output_key = f"fitted_{key}"
            elif key == "basis":
                output_key = "shrinkage_basis"
            else:
                output_key = key
            flat[output_key] = value
        for key, value in row["rho_missing"].items():
            if isinstance(value, list):
                value = " to ".join(f"{item:g}" for item in value)
            output_key = "rho_missing_basis" if key == "basis" else f"rho_{key}"
            flat[output_key] = value
        for key, value in row["macro_deformation"].items():
            if key == "affine_matrix_lz_from_nominal_lz":
                value = "; ".join(
                    ", ".join(f"{component:.9g}" for component in matrix_row)
                    for matrix_row in value
                )
            flat[f"macro_{key}"] = value
        result.append(flat)
    return result


def save_csv(rows: list[dict], path: Path) -> None:
    flat = flattened(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def save_figure(rows: list[dict], path: Path) -> None:
    labels = [row["geometry"] for row in rows]
    x = np.arange(len(rows))
    directions = (
        ("ct_to_target", "CT to target", "#3377b8"),
        ("target_to_ct", "Target to CT", "#e07a2f"),
        ("bidirectional", "Bidirectional", "#3a9b68"),
        ("full_target_to_ct", "Full target to CT", "#8a5bb7"),
    )
    fig, ax = plt.subplots(figsize=(14.5, 7.8), constrained_layout=True)
    width = 0.19
    for index, (key, label, color) in enumerate(directions):
        means = [row["metrics"][key]["mean_um"] for row in rows]
        stds = [row["metrics"][key]["cell_to_cell_std_um"] for row in rows]
        ax.bar(
            x + (index - 1.5) * width,
            [np.nan if value is None else value for value in means],
            width,
            yerr=[0.0 if value is None else value for value in stds],
            capsize=3,
            color=color,
            label=label,
        )
    ax.axhline(46.0, color="#333333", linestyle="--", linewidth=1.2, label="one CT voxel")
    ax.set_xticks(x, labels)
    ax.set_ylabel("equal-cell mean surface deviation (um)")
    ax.set_title("Five standardized CT analyses: mean + cell-to-cell sample SD")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=3, frameon=False)
    for index, row in enumerate(rows):
        ax.text(index, 5, f"n={row['reported_cells']}", ha="center", va="bottom", fontsize=9)
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_shrinkage_figure(rows: list[dict], path: Path) -> None:
    labels = [row["geometry"] for row in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(13.5, 6.8), constrained_layout=True)
    width = 0.19
    series = (
        ("shrinkage_l_percent", "Fitted l shrinkage", "#3377b8"),
        ("shrinkage_rho_percent", "Fitted rho shrinkage (when free)", "#8a5bb7"),
        ("shrinkage_z_percent", "Fitted z shrinkage", "#3a9b68"),
    )
    for index, (key, label, color) in enumerate(series):
        values = [row["shrinkage"][key] for row in rows]
        positions = x + (index - 1.5) * width
        bars = ax.bar(
            positions,
            [np.nan if value is None else value for value in values],
            width,
            color=color,
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    missing = [row["rho_missing"]["missing_mean_percent"] for row in rows]
    missing_std = [row["rho_missing"]["missing_cell_to_cell_std_percent"] for row in rows]
    bars = ax.bar(
        x + 1.5 * width,
        missing,
        width,
        yerr=missing_std,
        capsize=3,
        color="#e07a2f",
        hatch="//",
        label="Missing nominal rho feature",
    )
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("percent of nominal dimension (%)")
    ax.set_title("Registered lattice shrinkage and missing rho feature extent")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(bottom=0)
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_affine_warp_figure(rows: list[dict], path: Path) -> None:
    """Compare global affine fit level and remaining non-affine lattice warp."""

    labels = [row["geometry"] for row in rows]
    x = np.arange(len(rows))
    r_squared = [row["macro_deformation"]["affine_lattice_r_squared"] for row in rows]
    warp_rms = [row["macro_deformation"]["non_affine_landmark_warp_rms_mm"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)

    bars = axes[0].bar(x, r_squared, color="#3977b8", width=0.66)
    axes[0].bar_label(bars, fmt="%.5f", padding=3, fontsize=8)
    lower = min(r_squared)
    axes[0].set_ylim(max(0.0, lower - 0.00025), 1.0001)
    axes[0].set_ylabel("Global affine lattice fit $R^2$")
    axes[0].set_title("(a) Fraction represented by one affine lattice", loc="left", fontweight="semibold")

    bars = axes[1].bar(x, warp_rms, color="#14a7a0", width=0.66)
    axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel("Non-affine landmark warp RMS (mm)")
    axes[1].set_title("(b) Residual warp after affine removal", loc="left", fontweight="semibold")

    for axis in axes:
        axis.set_xticks(x, labels, rotation=22, ha="right")
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Affine lattice level and residual warping across five geometries", fontsize=12, fontweight="semibold")
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_affine_parameter_figure(rows: list[dict], path: Path) -> None:
    """Plot the interpretable parameters of each global affine lattice."""

    labels = [row["geometry"] for row in rows]
    x = np.arange(len(rows))
    width = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.8), constrained_layout=True)

    axes[0].bar(
        x - width / 2,
        [row["macro_deformation"]["affine_scale_l"] for row in rows],
        width,
        label="l scale",
        color="#3977b8",
    )
    axes[0].bar(
        x + width / 2,
        [row["macro_deformation"]["affine_scale_z"] for row in rows],
        width,
        label="z scale",
        color="#3a9b68",
    )
    axes[0].set_ylabel("Global affine scale")
    axes[0].set_title("(a) Directional affine scale", loc="left", fontweight="semibold")
    axes[0].legend(frameon=False)

    axes[1].bar(
        x - width / 2,
        [row["macro_deformation"]["polar_rotation_degrees"] for row in rows],
        width,
        label="polar rotation",
        color="#7953a5",
    )
    axes[1].bar(
        x + width / 2,
        [row["macro_deformation"]["shear_angle_deviation_degrees"] for row in rows],
        width,
        label="shear deviation",
        color="#d97a31",
    )
    axes[1].axhline(0, color="#333333", lw=0.8)
    axes[1].set_ylabel("Angle (degrees)")
    axes[1].set_title("(b) Rotation and shear", loc="left", fontweight="semibold")
    axes[1].legend(frameon=False)

    axes[2].bar(
        x - width / 2,
        [row["macro_deformation"]["translation_l_mm"] for row in rows],
        width,
        label="Δl",
        color="#14a7a0",
    )
    axes[2].bar(
        x + width / 2,
        [row["macro_deformation"]["translation_z_mm"] for row in rows],
        width,
        label="Δz",
        color="#ef8a17",
    )
    axes[2].axhline(0, color="#333333", lw=0.8)
    axes[2].set_ylabel("Placement translation (mm)")
    axes[2].set_title("(c) Reference-origin placement", loc="left", fontweight="semibold")
    axes[2].legend(frameon=False)

    for axis in axes:
        axis.set_xticks(x, labels, rotation=24, ha="right")
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Global affine-grid parameters across five geometries", fontsize=12, fontweight="semibold")
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_affine_parameter_table(
    rows: list[dict],
    png_path: Path,
    csv_path: Path,
    pdf_pages: PdfPages,
) -> None:
    """Save a publication-readable affine comparison table and raw CSV."""

    csv_rows = []
    for row in rows:
        values = row["macro_deformation"]
        matrix = values["affine_matrix_lz_from_nominal_lz"]
        csv_rows.append(
            {
                "geometry": row["geometry"],
                "A_ll": matrix[0][0],
                "A_lz": matrix[0][1],
                "A_zl": matrix[1][0],
                "A_zz": matrix[1][1],
                "translation_l_mm": values["translation_l_mm"],
                "translation_z_mm": values["translation_z_mm"],
                "polar_rotation_degrees": values["polar_rotation_degrees"],
                "affine_scale_l": values["affine_scale_l"],
                "affine_scale_z": values["affine_scale_z"],
                "affine_shrinkage_l_percent": values["affine_shrinkage_l_percent"],
                "affine_shrinkage_z_percent": values["affine_shrinkage_z_percent"],
                "axis_included_angle_degrees": values["axis_included_angle_degrees"],
                "shear_angle_deviation_degrees": values["shear_angle_deviation_degrees"],
                "affine_lattice_r_squared": values["affine_lattice_r_squared"],
                "non_affine_warp_rms_mm": values["non_affine_landmark_warp_rms_mm"],
                "non_affine_warp_max_mm": values["non_affine_landmark_warp_max_mm"],
                "landmarks_used": values["landmarks_used"],
                "support_note": values["support_note"],
            }
        )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    first_axis = fig.add_axes((0.035, 0.48, 0.93, 0.38))
    second_axis = fig.add_axes((0.035, 0.15, 0.93, 0.24))
    first_axis.axis("off")
    second_axis.axis("off")

    first_columns = (
        "Geometry",
        "$A_{ll}$",
        "$A_{lz}$",
        "$A_{zl}$",
        "$A_{zz}$",
        "$\\Delta l$\n(mm)",
        "$\\Delta z$\n(mm)",
        "Rotation\n(deg)",
        "$s_l$",
        "$s_z$",
        "Axis angle\n(deg)",
        "Shear\n(deg)",
    )
    first_values = []
    for item in csv_rows:
        first_values.append(
            [
                item["geometry"],
                f"{item['A_ll']:.4f}",
                f"{item['A_lz']:+.4f}",
                f"{item['A_zl']:+.4f}",
                f"{item['A_zz']:.4f}",
                f"{item['translation_l_mm']:+.3f}",
                f"{item['translation_z_mm']:+.3f}",
                f"{item['polar_rotation_degrees']:+.2f}",
                f"{item['affine_scale_l']:.4f}",
                f"{item['affine_scale_z']:.4f}",
                f"{item['axis_included_angle_degrees']:.2f}",
                f"{item['shear_angle_deviation_degrees']:+.2f}",
            ]
        )
    first_table = first_axis.table(
        cellText=first_values,
        colLabels=first_columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=(0.15,) + (0.077,) * 11,
    )
    first_table.auto_set_font_size(False)
    first_table.set_fontsize(8)
    first_table.scale(1.0, 1.55)
    first_axis.set_title(
        "(a) Global affine mapping  $x_{CT}=A x_{nominal}+t$",
        loc="left",
        fontsize=10,
        fontweight="semibold",
        pad=7,
    )

    second_columns = (
        "Geometry",
        "l shrinkage\n(%)",
        "z shrinkage\n(%)",
        "Affine $R^2$",
        "Warp RMS\n(mm)",
        "Warp max\n(mm)",
        "Landmarks\n(n)",
    )
    second_values = []
    for item in csv_rows:
        second_values.append(
            [
                item["geometry"],
                f"{item['affine_shrinkage_l_percent']:.2f}",
                f"{item['affine_shrinkage_z_percent']:.2f}",
                f"{item['affine_lattice_r_squared']:.6f}",
                f"{item['non_affine_warp_rms_mm']:.3f}",
                f"{item['non_affine_warp_max_mm']:.3f}",
                f"{item['landmarks_used']}",
            ]
        )
    second_table = second_axis.table(
        cellText=second_values,
        colLabels=second_columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=(0.19,) + (0.13,) * 6,
    )
    second_table.auto_set_font_size(False)
    second_table.set_fontsize(8)
    second_table.scale(1.0, 1.55)
    second_axis.set_title(
        "(b) Affine contraction, fit level, and residual non-affine warping",
        loc="left",
        fontsize=10,
        fontweight="semibold",
        pad=7,
    )

    for table in (first_table, second_table):
        for (row_index, _), cell in table.get_celld().items():
            cell.set_edgecolor("#9aa7b2")
            cell.set_linewidth(0.65)
            if row_index == 0:
                cell.set_facecolor("#25364a")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("semibold")
            elif row_index % 2 == 0:
                cell.set_facecolor("#eef3f7")

    fig.suptitle("Five-geometry affine-grid parameter comparison", fontsize=13, fontweight="semibold", y=0.945)
    fig.text(
        0.5,
        0.065,
        "Translation is reference-origin placement, not material deformation. Warp is the l-z landmark residual after global affine removal; it is not surface-deviation error.",
        ha="center",
        va="center",
        fontsize=8,
    )
    fig.savefig(png_path, dpi=300, facecolor="white")
    pdf_pages.savefig(fig, dpi=300, facecolor="white")
    plt.close(fig)


def save_affine_variable_definitions(
    pdf_pages: PdfPages,
) -> None:
    """Append the complete affine/warp data dictionary to the canonical PDF."""

    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    axis = fig.add_axes((0.025, 0.085, 0.95, 0.82))
    axis.axis("off")
    cell_text = []
    for variable, equation, definition in AFFINE_VARIABLE_DEFINITIONS:
        # Insert conservative line breaks for the fixed-width A4 table.
        wrapped_definition = "\n".join(textwrap.wrap(definition, width=88))
        cell_text.append((variable, equation, wrapped_definition))
    table = axis.table(
        cellText=cell_text,
        colLabels=("Variable", "Equation or form", "Definition and unit"),
        cellLoc="left",
        colLoc="center",
        loc="center",
        colWidths=(0.17, 0.27, 0.56),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.55)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#9aa7b2")
        cell.set_linewidth(0.6)
        if row_index == 0:
            cell.set_facecolor("#25364a")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("semibold")
            cell.get_text().set_ha("center")
        elif row_index % 2 == 0:
            cell.set_facecolor("#eef3f7")
        if column_index == 0 and row_index > 0:
            cell.get_text().set_fontweight("semibold")
    fig.suptitle("Affine-grid and residual-warp variable definitions", fontsize=13, fontweight="semibold", y=0.965)
    fig.text(
        0.5,
        0.035,
        "Affine shrinkage is derived from one global least-squares affine lattice; median-pitch shrinkage in the standardized overview is a separate estimator.",
        ha="center",
        va="center",
        fontsize=8,
        wrap=True,
    )
    pdf_pages.savefig(fig, dpi=300, facecolor="white")
    plt.close(fig)


def fmt(value: float | None) -> str:
    return "not reported" if value is None else f"{value:.1f}"


def fmt_shrinkage(row: dict) -> str:
    values = row["shrinkage"]
    rho = (
        "locked"
        if values["shrinkage_rho_percent"] is None
        else f"{values['shrinkage_rho_percent']:.1f}"
    )
    return f"{values['shrinkage_l_percent']:.1f} / {rho} / {values['shrinkage_z_percent']:.1f}"


def fmt_affine_parameters(row: dict) -> str:
    values = row["macro_deformation"]
    matrix = values["affine_matrix_lz_from_nominal_lz"]
    return (
        f"A = [[{matrix[0][0]:.4f}, {matrix[0][1]:+.4f}], "
        f"[{matrix[1][0]:+.4f}, {matrix[1][1]:.4f}]]<br>"
        f"scale l/z = {values['affine_scale_l']:.4f} / {values['affine_scale_z']:.4f}<br>"
        f"translation &Delta;l/&Delta;z = {values['translation_l_mm']:+.3f} / "
        f"{values['translation_z_mm']:+.3f} mm<br>"
        f"rotation = {values['polar_rotation_degrees']:+.2f}&deg;; "
        f"shear = {values['shear_angle_deviation_degrees']:+.2f}&deg;"
    )


def fmt_rho_missing(row: dict) -> str:
    values = row["rho_missing"]
    if values["missing_cell_to_cell_std_vox"] > 0:
        vox_range = values["missing_range_vox"]
        um_range = values["missing_range_um"]
        return (
            f"{values['missing_mean_percent']:.1f} &plusmn; "
            f"{values['missing_cell_to_cell_std_percent']:.1f}% "
            f"({values['missing_mean_vox']:.1f} &plusmn; "
            f"{values['missing_cell_to_cell_std_vox']:.1f} vox; "
            f"range {vox_range[0]:.0f}&ndash;{vox_range[1]:.0f} vox / "
            f"{um_range[0]:.0f}&ndash;{um_range[1]:.0f} &micro;m)"
        )
    return (
        f"{values['missing_mean_percent']:.1f}% "
        f"({values['missing_mean_vox']:.0f} vox; {values['missing_mean_um']:.0f} &micro;m)"
    )


def artifact_audit(rows: list[dict]) -> list[dict[str, object]]:
    """Audit functional final-deliverable categories, independent of filenames."""

    audit = []
    for row in rows:
        root = GEOMETRY_ROOT / row["folder"]
        representative_root = root / "representative_cell_alignment_visuals"
        representative_sets = (
            sum(
                any(folder.glob("*interactive_3d.html"))
                for folder in representative_root.iterdir()
                if folder.is_dir()
            )
            if representative_root.exists()
            else 0
        )
        audit.append(
            {
                "geometry": row["geometry"],
                "summary_json": any(root.glob("*summary.json")),
                "triangle_per_cell_csv": any(root.rglob("*triangle_mesh*per_cell.csv")),
                "triangle_distribution_figure": any(root.rglob("*triangle_mesh*distributions*.png")),
                "triangle_distance_arrays": any(root.rglob("*triangle_mesh*distance*.npz")),
                "interactive_all_cell_viewer": any(root.glob("*interactive*3d.html")),
                "spatial_diagnostic_overview": any(root.glob("*overview.png")),
                "representative_visual_sets": representative_sets,
                "procedure_document": any(root.rglob("*.docx")),
                "pointmaps_and_field_data": any(root.rglob("*pointmaps_and_field.npz")),
                "dedicated_smooth_field_figure": any(root.rglob("*smooth*field*.png")),
                "full_target_triangle_metric": row["metrics"]["full_target_to_ct"]["mean_um"] is not None,
            }
        )
    return audit


def save_artifact_audit(rows: list[dict], path: Path) -> list[dict[str, object]]:
    audit = artifact_audit(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    return audit


def save_html(rows: list[dict], path: Path) -> None:
    body = []
    for row in rows:
        cells = []
        for key in ("ct_to_target", "target_to_ct", "bidirectional", "full_target_to_ct"):
            values = row["metrics"][key]
            if values["mean_um"] is None:
                cells.append("<td>not reported</td>")
            else:
                cells.append(
                    f"<td>{fmt(values['mean_um'])} &plusmn; "
                    f"{fmt(values['cell_to_cell_std_um'])}</td>"
                )
        folder = html.escape(row["folder"])
        body.append(
            "<tr>"
            f"<th><a href='../geometries/{folder}/'>{html.escape(row['geometry'])}</a></th>"
            f"<td>{html.escape(row['intended_grid'])}</td>"
            f"<td>{row['intended_cells']}</td>"
            f"<td><strong>{row['reported_cells']}</strong></td>"
            f"<td>{html.escape(row['method'])}</td>"
            + "".join(cells)
            + f"<td>{fmt_shrinkage(row)}</td>"
            + f"<td>{row['shrinkage']['in_plane_mean_shrinkage_percent']:.1f}</td>"
            + f"<td>{fmt_rho_missing(row)}</td>"
            + f"<td>{fmt_affine_parameters(row)}</td>"
            + f"<td>{row['macro_deformation']['affine_lattice_r_squared']:.5f}</td>"
            + f"<td>{row['macro_deformation']['non_affine_landmark_warp_rms_mm']:.3f}</td>"
            + f"<td>{html.escape(row['notes'])}</td></tr>"
        )
    definition_rows = "".join(
        "<tr>"
        f"<th>{html.escape(variable)}</th>"
        f"<td><code>{html.escape(equation)}</code></td>"
        f"<td>{html.escape(definition)}</td>"
        "</tr>"
        for variable, equation, definition in AFFINE_VARIABLE_DEFINITIONS
    )
    checks = artifact_audit(rows)
    check_fields = (
        ("summary_json", "Summary JSON"),
        ("triangle_per_cell_csv", "Triangle per-cell CSV"),
        ("triangle_distribution_figure", "Triangle distribution"),
        ("triangle_distance_arrays", "Triangle arrays"),
        ("interactive_all_cell_viewer", "Interactive viewer"),
        ("spatial_diagnostic_overview", "Spatial QC"),
        ("procedure_document", "Procedure"),
        ("pointmaps_and_field_data", "Point/field data"),
        ("dedicated_smooth_field_figure", "Smooth-field figure"),
        ("full_target_triangle_metric", "Full-target triangle metric"),
    )
    audit_header = "".join(f"<th>{label}</th>" for _, label in check_fields)
    audit_rows = []
    for item in checks:
        availability = "".join(
            f"<td class='center'>{'&#10003;' if item[field] else '&mdash;'}</td>"
            for field, _ in check_fields
        )
        audit_rows.append(
            f"<tr><th>{html.escape(str(item['geometry']))}</th>{availability}"
            f"<td class='center'>{item['representative_visual_sets']}</td></tr>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Five-geometry standardized CT overview</title>
<style>body{{max-width:1700px;margin:auto;padding:28px;font:15px/1.45 Arial;color:#17202a;background:#f5f7fa}}
h1{{margin-bottom:6px}}.note{{background:#fff4d6;border-left:5px solid #d99b13;padding:12px 15px}}
table{{width:100%;border-collapse:collapse;background:white}}th,td{{border:1px solid #c9d1d9;padding:9px;text-align:left;vertical-align:top}}.center{{text-align:center}}
thead th{{background:#25364a;color:white}}a{{color:#1769aa}}img{{max-width:100%;background:white;border:1px solid #ccd4dc}}</style></head>
<body><h1>Five-geometry standardized CT overview</h1>
<p>Surface deviations are equal-cell means in micrometres; uncertainty is sample SD across unit-cell means.</p>
<p class="note">Positive shrinkage is registered lattice contraction relative to the nominal target-cell pitch. The l and z values come from the finalized fitted lattice. Rho shrinkage is shown only when rho scale was independently fitted; otherwise it is marked <strong>locked</strong>. Missing rho feature is the unobserved/truncated nominal thickness and is not counted as shrinkage. One CT voxel is 46 &micro;m.</p>
<p class="note">All five geometries now use continuous point-to-triangle mesh distance, including full-target-to-CT distance. Fitted registration and displacement parameters are not re-optimized during triangle validation.</p>
<p class="note"><strong>Affine lattice parameters</strong> map nominal l-z landmark coordinates to the observed CT lattice. Translation is relative to the first landmark in the fitted support and therefore describes reference-origin placement, not material deformation. <strong>Affine lattice R<sup>2</sup></strong> measures how much of the observed landmark-position variation is represented by one global translation, rotation, anisotropic scale, and shear. <strong>Non-affine landmark warp RMS</strong> is sqrt(mean(&Delta;l<sup>2</sup> + &Delta;z<sup>2</sup>)) after that affine lattice is removed. It describes coherent lattice warping, not CT-to-target surface-deviation error.</p>
<p><a href="five_geometry_standardized_summary.csv">Download CSV</a> &middot; <a href="five_geometry_standardized_summary.json">Download JSON</a> &middot; <a href="five_geometry_final_artifact_audit.csv">Download artifact audit</a></p>
<table><thead><tr><th>Geometry</th><th>Intended grid</th><th>Intended design cells</th><th>Cells analyzed in statistics (n)</th><th>Distance method</th><th>CT to target</th><th>Target to CT</th><th>Bidirectional</th><th>Full target to CT</th><th>Fitted shrinkage l / rho / z (%)</th><th>Mean in-plane shrinkage (%)</th><th>Missing rho feature</th><th>Global affine-grid parameters</th><th>Affine lattice R<sup>2</sup></th><th>Non-affine warp RMS (mm)</th><th>Scope note</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
<h2>Comparison plot</h2><img src="five_geometry_standardized_overview.png" alt="Five geometry surface-deviation comparison">
<h2>Shrinkage and missing rho extent</h2><img src="five_geometry_shrinkage_and_rho_missing.png" alt="Five geometry shrinkage and missing rho comparison">
<h2>Affine level and residual warping</h2><img src="five_geometry_affine_level_and_warp_rms.png" alt="Five geometry affine lattice R squared and non-affine warp RMS comparison">
<h2>Global affine-grid parameters</h2><img src="five_geometry_affine_grid_parameters.png" alt="Five geometry affine scales, rotation, shear, and translation">
<h2>Affine-grid numerical comparison table</h2><img src="five_geometry_affine_grid_parameter_table_A4.png" alt="Five geometry affine-grid parameter comparison table">
<h2>Affine-grid and residual-warp variable definitions</h2>
<p><a href="five_geometry_affine_grid_parameter_table_A4.pdf">Download the consolidated two-page PDF: comparison table + variable definitions</a></p>
<table><thead><tr><th>Variable</th><th>Equation or form</th><th>Definition and unit</th></tr></thead><tbody>{definition_rows}</tbody></table>
<h2>Final artifact audit</h2>
<p>The folders share the core deliverables but are not exact mirrors. A dash identifies a functional gap; geometry-specific diagnostic extras are not listed.</p>
<table><thead><tr><th>Geometry</th>{audit_header}<th>Representative visual sets</th></tr></thead><tbody>{''.join(audit_rows)}</tbody></table>
</body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    save_csv(rows, OUTPUT_ROOT / "five_geometry_standardized_summary.csv")
    (OUTPUT_ROOT / "five_geometry_standardized_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    save_figure(rows, OUTPUT_ROOT / "five_geometry_standardized_overview.png")
    save_shrinkage_figure(rows, OUTPUT_ROOT / "five_geometry_shrinkage_and_rho_missing.png")
    save_affine_warp_figure(rows, OUTPUT_ROOT / "five_geometry_affine_level_and_warp_rms.png")
    save_affine_parameter_figure(rows, OUTPUT_ROOT / "five_geometry_affine_grid_parameters.png")
    with PdfPages(OUTPUT_ROOT / "five_geometry_affine_grid_parameter_table_A4.pdf") as pdf_pages:
        save_affine_parameter_table(
            rows,
            OUTPUT_ROOT / "five_geometry_affine_grid_parameter_table_A4.png",
            OUTPUT_ROOT / "five_geometry_affine_grid_parameter_table.csv",
            pdf_pages,
        )
        save_affine_variable_definitions(pdf_pages)
    save_artifact_audit(rows, OUTPUT_ROOT / "five_geometry_final_artifact_audit.csv")
    save_html(rows, OUTPUT_ROOT / "five_geometry_standardized_overview.html")
    print(f"Wrote standardized five-geometry overview to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
