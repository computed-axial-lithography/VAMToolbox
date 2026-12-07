"""Signed cell-wise surface-deviation table and two-scale histograms.

Run after ``run_analysis.py all`` with the signed-distance hooks in place
(``xs_ct_signed_distance.py``).  Nothing is re-fitted here: the script reads
the per-cell signed point-to-triangle distances written by each geometry's
mesh-validation step, and recomputes the per-landmark residuals of the same
global l-z affine lattice fit that produces Table S6.

Outputs (standardized_ct_analysis/signed_summary/):
  signed_cell_table.csv            proposed replacement for Table 1
  signed_cell_table_per_cell.csv   every reported cell, both directions
  landmark_affine_residuals.csv    per-landmark non-affine residuals (l, z)
  histogram_data_<geometry>.npz    raw values behind each histogram panel
  two_scale_histograms.png/.pdf    one panel per geometry
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import xs_ct_five_geometry_overview as overview

ROOT = Path(__file__).resolve().parent.parent
GEOM = ROOT / "standardized_ct_analysis" / "geometries"
OUT = ROOT / "standardized_ct_analysis" / "signed_summary"

# Per-cell CSV / distance NPZ actually reported in Table S5, plus any row filter.
SOURCES = {
    "Octet truss": (GEOM / "final_analysis_octet_22x4", "final_octet_triangle_mesh_surface_deviation_per_cell.csv",
                    "final_octet_triangle_mesh_distance_distributions_um.npz", None),
    "Gyroid skeleton": (GEOM / "final_analysis_gyroid_skeleton_smooth_displacement" / "halo_refit_triangle_validation",
                        "halo_refit_triangle_mesh_surface_deviation_per_cell.csv",
                        "halo_refit_triangle_mesh_distance_distributions_um.npz", None),
    "Gyroid sheet": (GEOM / "final_analysis_gyroid_sheet_23x4", "final_gyroid_sheet_triangle_mesh_surface_deviation_per_cell.csv",
                     "final_gyroid_sheet_triangle_mesh_distance_distributions_um.npz", None),
    "Schwarz-P": (GEOM / "final_analysis_schwarzp_22x4", "final_schwarzp_triangle_mesh_surface_deviation_per_cell.csv",
                  "final_schwarzp_triangle_mesh_distance_distributions_um.npz", lambda r: int(r["row"]) >= 1),
    "Diamond skeleton": (GEOM / "final_analysis_diamond_skeleton_17x4", "final_diamond_skeleton_triangle_mesh_surface_deviation_per_cell.csv",
                         "final_diamond_skeleton_triangle_mesh_distance_distributions_um.npz", None),
}
ORDER = ["Sheet gyroid", "Skeletal gyroid", "Sheet Schwarz P", "Skeletal diamond", "Octet truss"]
PAPER_NAME = {"Gyroid sheet": "Sheet gyroid", "Gyroid skeleton": "Skeletal gyroid",
              "Schwarz-P": "Sheet Schwarz P", "Diamond skeleton": "Skeletal diamond", "Octet truss": "Octet truss"}

_captured: list[dict] = []
_original_affine = overview.affine_lattice_summary


def _capturing_affine(grid_vox, *, nominal_pitch_l_vox, nominal_pitch_z_vox, support_note):
    result = _original_affine(grid_vox, nominal_pitch_l_vox=nominal_pitch_l_vox,
                              nominal_pitch_z_vox=nominal_pitch_z_vox, support_note=support_note)
    # Same arithmetic as overview.affine_lattice_summary, keeping the residuals.
    observed = np.asarray(grid_vox, dtype=float) * overview.VOXEL_MM
    rows, columns = np.indices(observed.shape[:2])
    nominal = np.stack((rows * nominal_pitch_l_vox * overview.VOXEL_MM,
                        columns * nominal_pitch_z_vox * overview.VOXEL_MM), axis=-1)
    finite = np.isfinite(observed).all(axis=2)
    design = np.column_stack((nominal[finite], np.ones(np.count_nonzero(finite))))
    coefficients, *_ = np.linalg.lstsq(design, observed[finite], rcond=None)
    residual = observed[finite] - design @ coefficients
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    assert abs(rms - result["non_affine_landmark_warp_rms_mm"]) < 1e-12
    _captured.append({"residual_mm": residual, "row": rows[finite], "column": columns[finite]})
    return result


def read_rows(path: Path, keep) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [r for r in rows if keep is None or keep(r)]


def sd1(values) -> float:
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def write_table1(table: list[dict]) -> None:
    """Revised Table 1 (CT -> target signed, um).  TSV pastes into Word via
    Table > Convert Text to Table."""
    head = ["Geometry", "Cells analysed / designed",
            "mu(mu_cell)", "sigma(mu_cell)", "mu(sigma_cell)", "sigma(sigma_cell)",
            "Landmarks", "mu(|r_lattice|)", "sigma(|r_lattice|)"]
    rows = [[r["geometry"], f'{r["cells_analyzed"]} / {r["cells_designed"]}',
             f'{r["mu_mu_cell_signed_um"]:+.0f}', f'{r["sigma_mu_cell_signed_um"]:.0f}',
             f'{r["mu_sigma_cell_signed_um"]:.0f}', f'{r["sigma_sigma_cell_signed_um"]:.0f}',
             str(r["landmarks"]), f'{r["landmark_residual_norm_mean_um"]:.0f}', f'{r["landmark_residual_norm_sd_um"]:.0f}']
            for r in table]
    lines = [chr(9).join(x) for x in [head] + rows]
    (OUT / "table1_revised.tsv").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    with (OUT / "table1_revised.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([head] + rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    overview.affine_lattice_summary = _capturing_affine
    summary_rows = overview.collect()
    assert len(_captured) == len(summary_rows)
    landmarks = {row["geometry"]: cap for row, cap in zip(summary_rows, _captured)}
    meta = {row["geometry"]: row for row in summary_rows}

    table, per_cell_all, landmark_rows, panels = [], [], [], {}
    for geometry, (folder, csv_name, npz_name, keep) in SOURCES.items():
        rows = read_rows(folder / csv_name, keep)
        if "signed_ct_to_target_mean_um" not in rows[0]:
            raise RuntimeError(f"{geometry}: no signed columns; rerun with the signed-distance hooks")
        ids = [r["cell_id"] for r in rows]
        arrays = np.load(folder / npz_name)
        ctt_signed = [arrays[f"{i}_ct_to_target_signed"] for i in ids]
        ttc_signed = [arrays[f"{i}_target_to_ct_signed"] for i in ids]
        mu_cell = [float(np.mean(v)) for v in ctt_signed]
        sigma_cell = [float(np.std(v, ddof=1)) for v in ctt_signed]
        unsigned_mu = [float(np.mean(np.abs(v))) for v in ctt_signed]
        m = meta[geometry]
        assert m["reported_cells"] == len(rows), (geometry, m["reported_cells"], len(rows))
        reported_unsigned = m["metrics"]["ct_to_target"]["mean_um"]
        assert abs(np.mean(unsigned_mu) - reported_unsigned) < 1e-6, (geometry, np.mean(unsigned_mu), reported_unsigned)
        res = landmarks[geometry]["residual_mm"] * 1000.0
        table.append({
            "geometry": PAPER_NAME[geometry],
            "cells_analyzed": len(rows),
            "cells_designed": m["intended_cells"],
            "mu_mu_cell_signed_um": float(np.mean(mu_cell)),
            "sigma_mu_cell_signed_um": sd1(mu_cell),
            "mu_sigma_cell_signed_um": float(np.mean(sigma_cell)),
            "sigma_sigma_cell_signed_um": sd1(sigma_cell),
            "mu_mu_cell_unsigned_um_TableS5": float(np.mean(unsigned_mu)),
            "sigma_mu_cell_unsigned_um_TableS5": sd1(unsigned_mu),
            "mu_mu_cell_signed_target_to_ct_um": float(np.mean([np.mean(v) for v in ttc_signed])),
            "mu_sigma_cell_signed_target_to_ct_um": float(np.mean([np.std(v, ddof=1) for v in ttc_signed])),
            "near_zero_sign_ambiguous_fraction": float(np.mean(np.abs(np.concatenate(ctt_signed)) < 23.0)),
            "landmarks": len(res),
            "landmark_residual_rms_um": float(np.sqrt(np.mean(np.sum(res**2, axis=1)))),
            "landmark_residual_sd_l_um": sd1(res[:, 0]),
            "landmark_residual_sd_z_um": sd1(res[:, 1]),
            "landmark_residual_norm_mean_um": float(np.mean(np.linalg.norm(res, axis=1))),
            "landmark_residual_norm_sd_um": sd1(np.linalg.norm(res, axis=1)),
            "rho_unobserved_percent": m["rho_missing"]["missing_mean_percent"],
        })
        for r, mu, sg in zip(rows, mu_cell, sigma_cell):
            per_cell_all.append({"geometry": PAPER_NAME[geometry], "cell_id": r["cell_id"],
                                 "mu_cell_signed_um": mu, "sigma_cell_signed_um": sg,
                                 **{k: r[k] for k in r if k.startswith("signed_")}})
        cap = landmarks[geometry]
        for (dl, dz), row, col in zip(res, cap["row"], cap["column"]):
            landmark_rows.append({"geometry": PAPER_NAME[geometry], "lattice_row": int(row),
                                  "lattice_column": int(col), "residual_l_um": float(dl), "residual_z_um": float(dz)})
        within = np.concatenate(ctt_signed)
        panels[PAPER_NAME[geometry]] = (within, res)
        np.savez_compressed(OUT / f"histogram_data_{PAPER_NAME[geometry].replace(' ', '_')}.npz",
                            within_cell_signed_ct_to_target_um=within,
                            within_cell_signed_ct_to_target_cell_ids=np.repeat(ids, [len(v) for v in ctt_signed]),
                            landmark_residual_l_um=res[:, 0], landmark_residual_z_um=res[:, 1])
        print(f"{geometry}: signed mu_mu={table[-1]['mu_mu_cell_signed_um']:.1f}, "
              f"mu_sigma={table[-1]['mu_sigma_cell_signed_um']:.1f}, unsigned (S5)={reported_unsigned:.1f} um", flush=True)

    table.sort(key=lambda r: ORDER.index(r["geometry"]))
    for name, rows in (("signed_cell_table.csv", table), ("signed_cell_table_per_cell.csv", per_cell_all),
                       ("landmark_affine_residuals.csv", landmark_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    (OUT / "signed_cell_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    write_table1(table)

    fig, axes = plt.subplots(1, len(ORDER), figsize=(4.0 * len(ORDER), 3.4), sharey=False, constrained_layout=True)
    bins = np.arange(-700, 701, 20)
    for ax, name in zip(axes, ORDER):
        within, res = panels[name]
        ax.hist(within, bins=bins, density=True, color="#2f7fbf", alpha=0.75,
                label=f"within-cell surface\n(n={len(within):,} pts)")
        ax.hist(np.r_[res[:, 0], res[:, 1]], bins=np.arange(-700, 701, 70), density=True, histtype="step", lw=1.6, color="#d9531e",
                label=f"cell position after affine\n(l and z, n={len(res)} cells)")
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set(title=name, xlabel="Signed deviation (µm)", xlim=(-700, 700))
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Probability density (1/µm)")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"two_scale_histograms.{ext}", dpi=300)
    plt.close(fig)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
