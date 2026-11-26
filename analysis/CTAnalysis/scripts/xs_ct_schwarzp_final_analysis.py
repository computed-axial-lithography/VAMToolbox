"""Run the renewed manual-landmark unit-cell analysis for Schwarz-P.

This adapter deliberately reuses the tested numerical implementation from the
gyroid-sheet analysis while supplying Schwarz-P data, dimensions, labels and
reporting metadata.  The saved 21 x 4 manually reviewed lattice is the observed
part of the intended 22 x 4 design; the omitted design row is not synthesized.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import dataset_root, target_path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import xs_ct_gyroid_sheet_final_analysis as core


HERE = Path(__file__).parent.parent
OUT = HERE / "standardized_ct_analysis" / "geometries" / "final_analysis_schwarzp_22x4"
CT_ROOT = dataset_root("002-tpms_schwarzp")
LATTICE_CSV = OUT / "manual_visible_lattice.csv"
# The manually picked saddle is a repeatable lattice anchor, but it is not the
# center of the requested periodic ownership cell. A +5 voxel global phase
# puts each longitudinal shared face through a hollow-cone center, assigning
# one half of that feature to each neighboring unit cell.
OWNERSHIP_PHASE_L_VOX = 5.0


def load_lattice() -> tuple[np.ndarray, np.ndarray]:
    with LATTICE_CSV.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    expected = 21 * 4
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} manually saved Schwarz-P landmarks, found {len(records)}")
    grid = np.full((21, 4, 2), np.nan, dtype=float)
    for record in records:
        row, column = int(record["row"]), int(record["column"])
        grid[row, column] = (float(record["landmark_z_voxel"]), float(record["landmark_x_voxel"]))
    if not np.isfinite(grid).all():
        raise RuntimeError("The saved Schwarz-P lattice is incomplete")
    return grid, np.ones((21, 4), dtype=bool)


def write_procedure(summary: dict[str, object]) -> Path:
    steps = [
        ("1. Dataset and design", "The intended Schwarz-P target is 22 longitudinal rows by one thickness cell by four transverse columns. The manually observable CT lattice contains 21 by 4 landmarked positions. Row 0 contains only about half of each unit cell and is retained as extraction context but excluded from final statistics. Rows 1-20 provide the final 20 by 4 reported population; the other design row is unobserved and is not synthesized."),
        ("2. Manual landmarks", "The user reviewed the projected CT image and retained 84 repeating Schwarz-P saddle/footprint landmarks. All landmarks anchor the curvilinear lattice, including the partial first row, but only the 80 complete cells in rows 1-20 are reported. Landmarks are not assumed to be geometric centroids or extraction faces."),
        ("3. Segmentation", f"One global Otsu raw-intensity threshold of {summary['fixed_raw_threshold']:.1f} is calculated inside the manually anchored lattice ROI and applied to every unit cell. Nearby thresholds are reported only as sensitivity checks. No cell-specific threshold is selected to improve surface deviation."),
        ("4. Gap-free ownership", f"Local half-open ownership boxes are derived from the manually picked lattice and share every internal face without gaps or overlaps. Because the picked Schwarz-P saddle is not the center of the requested periodic cell convention, all longitudinal ownership faces receive one global user-validated phase of +{OWNERSHIP_PHASE_L_VOX:.1f} voxels. This places every shared face through a repeated hollow-cone center so neighboring cells own one half each. CT and transformed target surfaces are assigned after their coordinates are established. One-ring neighbor halos are used for distance queries so a boundary point is not penalized merely because it is owned by the adjacent cell."),
        ("5. Thickness handling", f"Scanner thickness slices 0-{core.Y_STOP-1} are retained and high-index slices {core.Y_STOP}-62 are excluded from the positive/right thickness side as substrate/tape. The cutoff is supported by the sharp rise in segmented areal material at slice {core.Y_STOP}. Artificial crop-face surfaces are removed. The overlap metric compares mutually observed thickness; full-target-to-CT additionally tests the nominal target thickness. CT and target remain zeroed at the same beginning side."),
        ("6. Curvilinear target mapping", "The ideal 65-cubed unit cell is tiled through the complete local two-dimensional Jacobian of the manual lattice. Neighbor-consistent longitudinal/transverse rotation, shear and anisotropic pitch follow global bend without granting arbitrary independent affine warps to individual cells."),
        ("7. Symmetry and periodic phase", f"All eight proper/reflected axis-sign branches supported by the fixed l/rho/z correspondence are screened globally, together with periodic longitudinal phase. The same selected branch and phase are used throughout the lattice. The selected orientation is {summary['selected_orientation']} and phase is {summary['periodic_phase_l_rho_z_vox']} voxels."),
        ("8. Smooth residual displacement", "A bounded neighbor-smooth displacement field is fitted across the full observed 21 by 4 lattice. Its smoothing scale is chosen with deterministic held-out surface points and displacement is capped at three voxels."),
        ("9. Surface-deviation definitions", "CT-to-target and target-to-CT are nearest-triangle/nearest-surface directional distances; their equally weighted pooled mean is the bidirectional SD. Signed distances use the nearest reference-surface normal, whereas unsigned values are magnitudes. Missing nominal thickness contributes only to the full-target-to-CT metric."),
        ("10. Diagnostic QC", "Typical, review and high-priority-review are relative diagnostic flags recalculated using only rows 1-20. Row 0 is excluded because it is geometrically incomplete, not because its SD exceeds a gate. No absolute SD cutoff rejects a complete manufactured cell from reporting."),
        ("11. Required visual audit", "At least a low-SD, median-SD and high-error cell receive isometric overlays, orthographic projections, distance-colored maps, matched thin-slab cross-sections and interactive 3-D inspection with gray neighbor CT context."),
    ]
    body = "".join(
        f"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{escape(title)}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>"
        for title, text in steps
    )
    document = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body><w:p><w:r><w:rPr><w:b/><w:sz w:val='32'/></w:rPr><w:t>Renewed Schwarz-P CT unit-cell analysis procedure</w:t></w:r></w:p>{body}<w:sectPr><w:pgSz w:w='12240' w:h='15840'/><w:pgMar w:top='1080' w:right='1080' w:bottom='1080' w:left='1080'/></w:sectPr></w:body></w:document>"""
    destination = OUT / "renewed_schwarzp_surface_deviation_procedure.docx"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", """<?xml version='1.0' encoding='UTF-8'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>""")
        archive.writestr("_rels/.rels", """<?xml version='1.0' encoding='UTF-8'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>""")
        archive.writestr("word/document.xml", document)
    return destination


def rename_outputs() -> None:
    for path in list(OUT.glob("*gyroid_sheet*")):
        path.replace(path.with_name(path.name.replace("gyroid_sheet", "schwarzp")))
    summary_path = OUT / "final_schwarzp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({
        "geometry": "Schwarz-P",
        "intended_design_grid_l_rho_z": [22, 1, 4],
        "visible_ct_grid_l_rho_z": [21, 1, 4],
        "manual_reporting_grid_l_rho_z": [21, 1, 4],
        "cells_reported": 84,
        "low_confidence_context_cells": 0,
        "outside_crop_or_unobserved_design_cells": 4,
        "diagnostic_policy": "relative review labels only; all 84 manually supported cells remain in statistics",
        "orientation_constraint": "global Schwarz-P sign-symmetry and longitudinal periodic-phase screen; one branch is shared by all cells",
        "phase_selection": "global periodic-phase selection; no cell receives an independent phase",
        "manual_landmark_policy": "84 user-reviewed landmarks define the observed 21x4 curvilinear lattice; one intended row is unobserved",
        "retained_scanner_rho_slices": [0, core.Y_STOP - 1],
        "excluded_tape_side_scanner_rho_slices": [core.Y_STOP, 62],
        "tape_side_orientation": "positive/high-index scanner rho side (right side in the standard thickness view)",
        "tape_cut_evidence": "segmented material fraction rises sharply at slice 60; slice 59 is additionally excluded as a user-directed one-slice conservative buffer adjacent to the tape transition",
        "ownership_phase_l_vox": OWNERSHIP_PHASE_L_VOX,
        "ownership_phase_basis": "user-confirmed Schwarz-P convention: every longitudinal shared face bisects a repeated hollow cone so adjacent cells own one half each",
    })
    summary.pop("outside_crop_design_cells", None)
    for key, value in list(summary.get("outputs", {}).items()):
        if isinstance(value, str):
            summary["outputs"][key] = value.replace("gyroid_sheet", "schwarzp")
    procedure = write_procedure(summary)
    summary["outputs"]["procedure_docx"] = str(procedure)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path = OUT / "final_analysis_per_cell_interactive_3d.html"
    if html_path.exists():
        text = html_path.read_text(encoding="utf-8").replace("Final gyroid-sheet cell fits", "Final Schwarz-P cell fits")
        html_path.write_text(text, encoding="utf-8")


def main() -> None:
    core.OUT = OUT
    core.GEOMETRY_LABEL = "Schwarz-P"
    core.CT_ROOT = CT_ROOT
    core.CT_PATH = CT_ROOT / "2-mini_vol_crop.tif"
    core.TARGET_PATH = target_path(CT_ROOT.name, "target_unitcell.npy")
    core.LATTICE_CSV = LATTICE_CSV
    core.REPORT_ROWS = 21
    core.VISIBLE_ROWS = 21
    core.COLUMNS = 4
    core.INTENDED_ROWS = 22
    core.VOXEL_UM = 46.0
    # The raw volume has scanner-rho indices 0..62.  The sharp tape/substrate
    # material rise begins at slice 60; the user requested one additional
    # conservative buffer layer. Retain 0..58 and remove 59..62 from the
    # positive/right thickness side.
    core.Y_STOP = 59
    core.OWNERSHIP_PHASE_L_VOX = OWNERSHIP_PHASE_L_VOX
    core.load_lattice = load_lattice
    core.write_docx = lambda summary: write_procedure(summary)
    core.main()
    rename_outputs()


if __name__ == "__main__":
    main()
