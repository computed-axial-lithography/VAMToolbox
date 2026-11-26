"""Generate the figures and tables for SI S16, Further micro-CT fidelity analysis."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
import numpy as np

from reproduction_paths import ROOT, dataset_root
import xs_ct_other_geometry_lattice_division_maps as division
import xs_ct_other_geometry_macro_deformation_visuals as macro
import xs_ct_registration_confidence_proposals as ownership
import xs_ct_schwarzp_macro_deformation_statistics as schwarz_grid
import xs_ct_schwarzp_panel_a_horizontal_standalone as schwarz_division


STANDARD = ROOT / "standardized_ct_analysis"
OUT = STANDARD / "Figures" / "SI16"
TABLE_ORDER = {
    "Gyroid sheet": "Sheet gyroid",
    "Gyroid skeleton": "Skeletal gyroid",
    "Schwarz-P": "Sheet Schwarz P",
    "Diamond skeleton": "Skeletal diamond",
    "Octet truss": "Octet truss",
}


def write_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def export_tables():
    path = STANDARD / "five_geometry_summaries" / "five_geometry_standardized_summary.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        summary = {row["geometry"]: row for row in csv.DictReader(stream)}
    surface, affine = [], []
    for name, display_name in TABLE_ORDER.items():
        row = summary[name]
        surface.append((
            display_name,
            row["reported_cells"],
            f'{float(row["ct_to_target_mean_um"]) / 1000:.3f}',
            f'{float(row["ct_to_target_cell_to_cell_std_um"]) / 1000:.3f}',
            f'{float(row["rho_missing_mean_percent"]):.1f}',
        ))
        affine.append((
            display_name,
            row["macro_landmarks_used"],
            f'{float(row["macro_shear_angle_deviation_degrees"]):.2f}',
            f'{float(row["macro_affine_shrinkage_l_percent"]):.2f}',
            f'{float(row["macro_affine_shrinkage_z_percent"]):.2f}'.rstrip("0").rstrip("."),
            f'{float(row["macro_affine_lattice_r_squared"]):.4f}',
            f'{float(row["macro_non_affine_landmark_warp_rms_mm"]):.3f}',
        ))
    write_table(OUT / "Table_S5.csv", (
        "Geometry", "Cells analyzed", "Mean of cell means (mm)",
        "Between-cell SD of cell means (mm)", "Nominal rho extent unobserved (%)",
    ), surface)
    write_table(OUT / "Table_S6.csv", (
        "Geometry", "Lattice reference points used", "Affine shear-angle deviation (deg)",
        "Affine contraction along l (%)", "Affine contraction along z (%)",
        "Affine R squared", "Residual non-affine landmark-displacement RMS (mm)",
    ), affine)


def save(fig, stem):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def place_panel(axis, path, title):
    image = plt.imread(path)[..., :3]
    rows, columns = np.nonzero(np.min(image, axis=2) < 0.96)
    margin = 12
    image = image[
        max(0, rows.min()-margin):rows.max()+margin+1,
        max(0, columns.min()-margin):columns.max()+margin+1,
    ]
    axis.imshow(image, interpolation="antialiased")
    axis.set_title(title, loc="left", fontsize=9, fontweight="semibold")
    axis.set_axis_off()


def figure_s17(scratch):
    part_a = scratch / "schwarz_division.png"
    part_b = scratch / "schwarz_ownership.png"
    schwarz_division.main(si_panel=part_a, selected_cell=(ownership.ROW, ownership.COLUMN))
    ownership.proposal_traceability_two_panel(ownership.load_data(), ownership_panel=part_b)
    division.OUT.mkdir(parents=True, exist_ok=True)
    components = [
        ("C(i) Sheet gyroid", division.sheet_map()[-2]),
        ("C(ii) Octet truss", division.octet_map()[-2]),
        ("C(iii) Skeletal gyroid", division.skeleton_map()[-2]),
        ("C(iv) Skeletal diamond", division.diamond_map()[-2]),
    ]

    fig = plt.figure(figsize=(8.27, 11.1), facecolor="white")
    layout = fig.add_gridspec(
        4, 2, left=0.055, right=0.975, bottom=0.13, top=0.93,
        height_ratios=(1.55, 1.65, 0.9, 0.9), hspace=0.35, wspace=0.15,
    )
    place_panel(fig.add_subplot(layout[0, :]), part_a, "A  Schwarz-P unit-cell divisions")
    place_panel(fig.add_subplot(layout[1, :]), part_b, "B  Shared longitudinal boundaries")
    for index, (title, path) in enumerate(components):
        place_panel(fig.add_subplot(layout[2 + index//2, index%2]), path, title)
    fig.text(0.5, 0.096, "Cyan outline marks the selected cell in A. Dashed outlines mark its neighbors.",
             ha="center", fontsize=8)
    fig.legend(
        handles=[
            Patch(facecolor="white", edgecolor="#062536", label="Analyzed"),
            Patch(facecolor="#D1495B", alpha=0.35, hatch="////", label="Partial edge"),
            Patch(facecolor="#8B5CF6", alpha=0.35, hatch="////", label="Context"),
            Patch(facecolor="#6B7280", alpha=0.35, hatch="xx", label="Unresolved"),
        ],
        ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.035), fontsize=8,
    )
    save(fig, "Figure_S17")


def load_schwarz():
    folder = STANDARD / "geometries" / "final_analysis_schwarzp_22x4"
    summary = macro.read_json(folder / "final_schwarzp_summary.json")
    data = macro.source.segmented_projection(
        dataset_root("002-tpms_schwarzp") / "2-mini_vol_crop.tif",
        59, float(summary["fixed_raw_threshold"]), "sheet",
    )
    return macro.GeometryData(
        "Schwarz-P", "schwarzp", schwarz_grid.load_grid() / macro.VOXEL_MM, data,
    )


def figure_s18():
    geometries = (
        load_schwarz(), macro.load_gyroid_sheet(), macro.load_octet(),
        macro.load_gyroid_skeleton(), macro.load_diamond_skeleton(),
    )
    fig = plt.figure(figsize=(8.27, 11.25), facecolor="white")
    layout = fig.add_gridspec(
        6, 1, left=0.115, right=0.965, top=0.97, bottom=0.055,
        height_ratios=(1.30, 1.1, 1.05, 0.75, 0.95, 0.65), hspace=0.65,
    )
    schematic = fig.add_subplot(layout[0, 0])
    nominal_cell = np.asarray([(0, 0), (3, 0), (3, 3), (0, 3)])
    affine_blue = "#1676B8"
    observed_orange = "#E66101"
    for index, (label, data) in enumerate(zip(("A(ii)", "B", "C", "D", "E"), geometries)):
        observed = data.observed_grid_vox * macro.VOXEL_MM
        pitch_l = data.nominal_pitch_l_vox * macro.VOXEL_MM
        pitch_z = data.nominal_pitch_z_vox * macro.VOXEL_MM
        _, affine, _, fit, _ = macro.fit_affine(observed, pitch_l, pitch_z)
        if index == 0:
            schematic.add_patch(Polygon(nominal_cell, fill=False, edgecolor="#555555",
                                        linestyle="--", label="Nominal 3 mm cell"))
            schematic.add_patch(Polygon(nominal_cell @ affine.T, facecolor="#B9D9F4",
                                        edgecolor="#0D4F8B", label="Global affine cell"))
        axis = fig.add_subplot(layout[index + 1, 0])
        macro.show_ct(axis, data.projection, alpha=0.76)
        macro.draw_grid(axis, fit, affine_blue, "--", "Global affine grid", 1.05)
        macro.draw_grid(axis, observed, observed_orange, "-", "Observed CT lattice", 1.05)
        finite = np.isfinite(observed).all(axis=2)
        axis.scatter(*fit[finite].T, s=10, facecolor="white", edgecolor=affine_blue,
                     linewidth=0.65, zorder=4)
        axis.scatter(*observed[finite].T, s=9, color=observed_orange,
                     edgecolor="white", linewidth=0.3, zorder=5)
        if data.stem in {"gyroid_sheet", "gyroid_skeleton", "diamond_skeleton"}:
            transverse = np.r_[observed[finite, 1], fit[finite, 1]]
            axis.set_ylim(transverse.min() - pitch_z/2, transverse.max() + pitch_z/2)
        axis.set_title(f"{label}  {data.name}", loc="left", fontsize=9, fontweight="semibold")
        if index == 0:
            axis.legend(loc="lower left", fontsize=8)
        if index != len(geometries) - 1:
            axis.set_xlabel("")
    schematic.set(xlim=(-0.4, 3.35), ylim=(-0.35, 3.35), xlabel="Local l (mm)", ylabel="Local z (mm)")
    schematic.set_title("A(i)  Nominal and affine Schwarz-P unit cell", loc="left",
                        fontsize=9, fontweight="semibold")
    schematic.set_aspect("equal", adjustable="box", anchor="W")
    schematic.grid(alpha=0.25)
    schematic.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
    save(fig, "Figure_S18")


def main():
    from xs_ct_low_sd_half_a4_figure import create_half_a4_figure

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    export_tables()
    create_half_a4_figure(OUT / "Figure_S16")
    with TemporaryDirectory(dir=OUT) as scratch:
        figure_s17(Path(scratch))
    figure_s18()
    print(f"Saved SI S16 tables and figures to {OUT}", flush=True)


if __name__ == "__main__":
    main()
