"""Renewed final CT/unit-cell analysis for the partially missing diamond skeleton."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import dataset_root, target_path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tifffile

import xs_ct_gyroid_sheet_final_analysis as core


HERE = Path(__file__).parent.parent
OUT = HERE / "standardized_ct_analysis" / "geometries" / "final_analysis_diamond_skeleton_17x4"
CT_ROOT = dataset_root("006-tpms_diamond_skel")
LATTICE_CSV = OUT / "manual_lattice_17x4.csv"
ROWS, COLUMNS, VOXEL_UM, Y_STOP = 17, 4, 46.0, 52


def configure() -> None:
    core.OUT = OUT; core.GEOMETRY_LABEL = "diamond-skeleton"
    core.CT_ROOT = CT_ROOT; core.CT_PATH = CT_ROOT / "6-mini_vol_crop.tif"
    core.TARGET_PATH = target_path(CT_ROOT.name, "target_unitcell.npy"); core.LATTICE_CSV = LATTICE_CSV
    core.REPORT_ROWS = core.VISIBLE_ROWS = ROWS; core.COLUMNS = COLUMNS; core.INTENDED_ROWS = ROWS
    core.VOXEL_UM = VOXEL_UM; core.Y_STOP = Y_STOP


def load_lattice() -> tuple[np.ndarray, set[str]]:
    with LATTICE_CSV.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != ROWS * COLUMNS:
        raise RuntimeError(f"Expected {ROWS*COLUMNS} lattice records, found {len(rows)}")
    grid = np.empty((ROWS, COLUMNS, 2), dtype=float)
    supported = set()
    for record in rows:
        row, column = int(record["row"]), int(record["column"])
        grid[row, column] = (float(record["landmark_z_voxel"]), float(record["landmark_x_voxel"]))
        if str(record["observed_manual"]).lower() == "true": supported.add(record["cell_id"])
    return grid, supported


def supported_points(points: np.ndarray, grid: np.ndarray, supported: set[str]) -> np.ndarray:
    inside, labels = core.label_actual(points, grid)
    keep = np.zeros(len(points), dtype=bool)
    keep[np.flatnonzero(inside)] = np.isin(labels, list(supported))
    return points[keep]


def screen_orientation_phase(actual: np.ndarray, local: np.ndarray, local_normals: np.ndarray,
                             grid: np.ndarray, shape: tuple[int, int, int], supported: set[str]):
    row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
    col_pitch = float(np.median(np.diff(grid[:, :, 1], axis=1)))
    actual = supported_points(actual, grid, supported)
    inside, labels = core.label_actual(actual, grid)
    actual_map = core.point_maps(actual[inside], labels)

    def target_subset(points: np.ndarray) -> np.ndarray:
        overlap = points[core.overlap_mask(points)]
        in_grid, owners = core.label_actual(overlap, grid)
        overlap = overlap[in_grid]
        return overlap[np.isin(owners, list(supported))]

    records, candidates = [], []
    for name, orientation in core.orientations():
        base, _, _, _, _ = core.build_target(local, local_normals, grid, shape, orientation, 1050)
        for dl in np.linspace(-0.42 * row_pitch, 0.42 * row_pitch, 7):
            for dz in np.linspace(-0.42 * col_pitch, 0.42 * col_pitch, 7):
                shift = np.asarray((dl, 0.0, dz)); shifted = base + shift
                target = target_subset(shifted)
                score, ctt, ttc = core.robust_global_score(actual, target, 12000)
                feature = core.feature_projection_score(actual_map, shifted, grid)
                candidates.append((-feature, score, name, orientation, shift))
                records.append({
                    "stage":"coarse", "orientation":name, "phase_l_vox":dl, "phase_rho_vox":0.0,
                    "phase_z_vox":dz, "trimmed_ct_to_target_vox":ctt,
                    "trimmed_target_to_ct_vox":ttc, "trimmed_bidirectional_vox":score,
                    "median_feature_projection_correlation":feature, "selected":False,
                })
        print(f"phase/orientation screen completed {name}", flush=True)
    best_feature = min(item[0] for item in candidates)
    tied = [item for item in candidates if item[0] <= best_feature + core.FEATURE_CORRELATION_TOLERANCE]
    _, _, best_name, best_orientation, coarse = min(tied, key=lambda item: item[1])
    base, _, _, _, _ = core.build_target(local, local_normals, grid, shape, best_orientation, 1300)
    refined = []
    for dl in coarse[0] + np.linspace(-0.12 * row_pitch, 0.12 * row_pitch, 5):
        for dz in coarse[2] + np.linspace(-0.12 * col_pitch, 0.12 * col_pitch, 5):
            shift = np.asarray((dl, 0.0, dz)); shifted = base + shift
            score, ctt, ttc = core.robust_global_score(actual, target_subset(shifted), 16000)
            feature = core.feature_projection_score(actual_map, shifted, grid)
            refined.append((-feature, score, shift))
            records.append({
                "stage":"refined", "orientation":best_name, "phase_l_vox":dl, "phase_rho_vox":0.0,
                "phase_z_vox":dz, "trimmed_ct_to_target_vox":ctt,
                "trimmed_target_to_ct_vox":ttc, "trimmed_bidirectional_vox":score,
                "median_feature_projection_correlation":feature, "selected":False,
            })
    best_feature = min(item[0] for item in refined)
    tied = [item for item in refined if item[0] <= best_feature + core.FEATURE_CORRELATION_TOLERANCE]
    _, best_score, phase = min(tied, key=lambda item: item[1])
    matches = [r for r in records if r["orientation"] == best_name and
               abs(float(r["phase_l_vox"])-phase[0]) < 1e-8 and abs(float(r["phase_z_vox"])-phase[2]) < 1e-8]
    matches[-1]["selected"] = True
    print(f"selected {best_name}, phase={phase.tolist()}, trimmed score={best_score*VOXEL_UM:.1f} um", flush=True)
    return best_name, best_orientation, phase, records


def parse_id(key: str) -> tuple[int, int]:
    _, r, c = key.split("_"); return int(r[1:]), int(c[1:])


def exposed_boundary_screen(actual, actual_normals, target, target_normals, full_target,
                            grid: np.ndarray, supported: set[str]):
    """Contract only a +z face whose intended transverse neighbor is unsupported."""
    screens = []
    for key in sorted(supported):
        row, column = parse_id(key)
        neighbor = core.cid(row, column + 1) if column + 1 < COLUMNS else None
        if neighbor is None or neighbor in supported:
            screens.append({"cell_id":key, "eligible":False, "side":"none", "selected_cut_fraction":0.0,
                            "selected_cut_vox":0.0, "reason":"no unsupported intended +z neighbor"})
            continue
        right_face = 0.5 * (grid[row, column, 1] + grid[row, column + 1, 1])
        pitch = grid[row, column + 1, 1] - grid[row, column, 1]
        other = [n for n in core.neighbors(row, column) if n in supported and n != key]
        candidates = []
        for fraction in np.linspace(0.0, 0.35, 8):
            limit = right_face - fraction * pitch
            ka, kt = actual[key][:, 2] < limit, target[key][:, 2] < limit
            if np.mean(ka) < 0.55 or np.mean(kt) < 0.55: continue
            a, t = actual[key][ka], target[key][kt]
            th = np.vstack([t] + [target[n] for n in other if len(target[n])])
            ah = np.vstack([a] + [actual[n] for n in other if len(actual[n])])
            ctt = core.cKDTree(th).query(a, workers=-1)[0]
            ttc = core.cKDTree(ah).query(t, workers=-1)[0]
            score = 0.5 * (float(np.mean(ctt)) + float(np.mean(ttc)))
            candidates.append((score, fraction, limit, ka, kt))
            screens.append({"cell_id":key, "eligible":True, "side":"positive transverse z",
                            "cut_fraction":fraction, "cut_vox":fraction*pitch,
                            "retained_ct_fraction":float(np.mean(ka)), "retained_target_fraction":float(np.mean(kt)),
                            "bidirectional_screen_um":score*VOXEL_UM, "selected":False})
        best = min(candidates, key=lambda item:item[0])
        _, fraction, limit, ka, kt = best
        actual[key], actual_normals[key] = actual[key][ka], actual_normals[key][ka]
        target[key], target_normals[key] = target[key][kt], target_normals[key][kt]
        full_keep = full_target[key][:, 2] < limit; full_target[key] = full_target[key][full_keep]
        for record in reversed(screens):
            if record["cell_id"] == key and record.get("cut_fraction") == fraction:
                record["selected"] = True; break
        print(f"boundary {key}: +z cut {fraction:.2f} pitch ({fraction*pitch:.1f} vox)", flush=True)
    return screens


def write_docx(summary: dict[str, object]) -> Path:
    steps = [
        ("1. Design and observable cells", "The intended diamond-skeleton lattice is 17 by one by four. Manual review supports 30 cells: rows 2-16 in columns 0-1. The remaining 38 intended positions are missing or unrecognizable and are excluded independently of surface deviation."),
        ("2. Manual lattice", "All 68 intended nodes remain in a smooth 17 by 4 coordinate field. Thirty nodes are manually supported; missing nodes are smooth context estimates used only to maintain coherent geometry and ownership around supported cells."),
        ("3. Global segmentation", f"One Otsu threshold of {summary['fixed_raw_threshold']:.1f} on the scanner intensity scale is computed inside the lattice ROI after Gaussian smoothing. The same threshold is applied everywhere. Nearby thresholds are sensitivity checks only."),
        ("4. Symmetry and phase", f"A single lattice-wide sign symmetry and periodic l/z phase are screened using only supported cells. The chosen orientation is {summary['selected_orientation']} and phase is {summary['periodic_phase_l_rho_z_vox']} voxels. Thickness phase remains locked to preserve beginning-side zeroing."),
        ("5. Smooth displacement", "Only supported cells contribute residual displacement observations. Their bounded smooth field is interpolated across the lattice; missing CT regions cannot attract the target."),
        ("6. Shared ownership", "Faces between two supported cells remain shared, half-open, gap-free and non-optimizable. Missing regions are not used as valid CT halo references."),
        ("7. User-requested exposed-side benefit of doubt", "Where a supported cell has an unsupported intended neighbor on its positive transverse side, that exterior ownership face may contract inward from zero to 0.35 local pitch. The selected cut minimizes bidirectional SD while retaining at least 55 percent of both CT and target surface support. Every screened cut is reported. This is an explicit boundary sensitivity choice and not a physical deformation fit."),
        ("8. SD and QC", "CT-to-target, target-to-CT, their bidirectional average, signed distributions and full-nominal-thickness target-to-CT are reported. Relative review labels do not act as acceptance gates."),
    ]
    body = "".join(f"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{escape(a)}</w:t></w:r></w:p><w:p><w:r><w:t>{escape(b)}</w:t></w:r></w:p>" for a,b in steps)
    doc = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body><w:p><w:r><w:rPr><w:b/><w:sz w:val='32'/></w:rPr><w:t>Renewed diamond-skeleton CT unit-cell analysis</w:t></w:r></w:p>{body}<w:sectPr><w:pgSz w:w='12240' w:h='15840'/></w:sectPr></w:body></w:document>"""
    path = OUT / "renewed_diamond_skeleton_surface_deviation_procedure.docx"
    with ZipFile(path,"w",ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml","""<?xml version='1.0' encoding='UTF-8'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>""")
        z.writestr("_rels/.rels","""<?xml version='1.0' encoding='UTF-8'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>""")
        z.writestr("word/document.xml",doc)
    return path


def main() -> None:
    configure(); OUT.mkdir(parents=True, exist_ok=True)
    grid, supported = load_lattice(); core.REPORT_CELL_IDS = set(supported); core.FIT_CELL_IDS = set(supported)
    ct = tifffile.imread(core.CT_PATH).astype(np.float32); ct_analysis = ct[:, :Y_STOP, :]
    target_mask = np.load(core.TARGET_PATH).astype(bool)
    threshold = core.global_otsu(ct, grid); print(f"fixed global Otsu threshold={threshold:.3f}", flush=True)
    mask = core.segment(ct_analysis, threshold)
    av, an = core.surface_vertices_normals(mask); inside, labels = core.label_actual(av, grid)
    av, an, labels = av[inside], an[inside], labels
    actual, actual_normals = core.point_maps(av, labels), core.normal_maps(an, labels)
    local, _, local_normals = core.periodic_cell_mesh(target_mask)
    orientation_path = OUT / "orientation_and_periodic_phase_screen.csv"
    if orientation_path.exists():
        with orientation_path.open(newline="", encoding="utf-8") as stream:
            orientation_rows = list(csv.DictReader(stream))
        selected = [record for record in orientation_rows if str(record.get("selected", "")).lower() == "true"]
        if len(selected) != 1:
            raise RuntimeError("Existing orientation screen does not contain exactly one selected candidate")
        orientation_name = str(selected[0]["orientation"])
        orientation = dict(core.orientations())[orientation_name]
        phase = np.asarray((float(selected[0]["phase_l_vox"]), float(selected[0]["phase_rho_vox"]), float(selected[0]["phase_z_vox"])))
        print(f"reusing completed orientation screen: {orientation_name}, phase={phase.tolist()}", flush=True)
    else:
        orientation_name, orientation, phase, orientation_rows = screen_orientation_phase(av, local, local_normals, grid, target_mask.shape, supported)
        core.write_csv(orientation_path, orientation_rows)

    fit_base, fit_normals, fit_labels, fit_r, fit_c = core.build_target(local, local_normals, grid, target_mask.shape, orientation, core.FIT_POINTS_PER_CELL)
    fit_base += phase
    rp=float(np.median(np.diff(np.median(grid[:,:,0],axis=1)))); cp=float(np.median(np.diff(grid[:,:,1],axis=1)))
    fit_r += phase[0]/rp; fit_c += phase[2]/cp
    keep, fit_labels = core.label_actual(fit_base,grid); fit_base,fit_normals,fit_r,fit_c=fit_base[keep],fit_normals[keep],fit_r[keep],fit_c[keep]
    overlap=core.overlap_mask(fit_base); base,base_normals,base_labels=fit_base[overlap],fit_normals[overlap],fit_labels[overlap]
    rcoord,ccoord=fit_r[overlap],fit_c[overlap]

    sensitivity=[]
    for offset in core.THRESHOLD_OFFSETS:
        candidate=threshold+offset; v,_=core.surface_vertices_normals(core.segment(ct_analysis,candidate)); v=supported_points(v,grid,supported)
        target_supported=supported_points(base,grid,supported); score,ctt,ttc=core.robust_global_score(v,target_supported,18000)
        sensitivity.append({"threshold_raw":candidate,"offset_from_global_otsu":offset,"segmented_voxels":int(np.count_nonzero(core.segment(ct_analysis,candidate))),"trimmed_ct_to_target_mean_um":ctt*VOXEL_UM,"trimmed_target_to_ct_mean_um":ttc*VOXEL_UM,"trimmed_bidirectional_mean_um":score*VOXEL_UM,"selected":offset==0,"selection_policy":"global Otsu; SD sensitivity only"})
    core.write_csv(OUT/"fixed_threshold_sensitivity_screen.csv",sensitivity)
    field,field_rows=core.fit_smooth_field(actual,base,base_labels,rcoord,ccoord,grid); core.write_csv(OUT/"smooth_displacement_field_screen.csv",field_rows)

    metric,metric_n,metric_labels,mr,mc=core.build_target(local,local_normals,grid,target_mask.shape,orientation,core.METRIC_POINTS_PER_CELL)
    metric += phase; mr += phase[0]/rp; mc += phase[2]/cp; metric += core.interpolate_field(field,mr,mc)
    keep,metric_labels=core.label_actual(metric,grid); metric,metric_n,metric_labels=metric[keep],metric_n[keep],metric_labels
    full_target=core.point_maps(metric,metric_labels)
    ov=core.overlap_mask(metric); target=core.point_maps(metric[ov],metric_labels[ov]); target_normals=core.normal_maps(metric_n[ov],metric_labels[ov])
    boundary_rows=exposed_boundary_screen(actual,actual_normals,target,target_normals,full_target,grid,supported)
    core.write_csv(OUT/"exposed_missing_neighbor_boundary_screen.csv",boundary_rows)
    rows,arrays=core.directional_metrics(actual,actual_normals,target,target_normals,full_target); core.classify_diagnostics(rows)
    cell_csv=OUT/"final_diamond_skeleton_cell_surface_deviation.csv"; core.write_csv(cell_csv,rows)
    dist_npz=OUT/"final_diamond_skeleton_surface_deviation_distributions_um.npz"
    np.savez_compressed(dist_npz,**{f"{key}_{name}":values for key,item in arrays.items() for name,values in item.items()})
    distribution=core.save_distributions(arrays); distribution.replace(OUT/"final_diamond_skeleton_surface_deviation_distributions.png"); distribution=OUT/"final_diamond_skeleton_surface_deviation_distributions.png"
    overview,field_fig=core.save_overview(rows,grid,ct,field)
    new_overview=OUT/"final_diamond_skeleton_cell_diagnostic_overview.png"; overview.replace(new_overview)
    new_field=OUT/"final_diamond_skeleton_smooth_displacement_field.png"; field_fig.replace(new_field)
    interactive=core.save_interactive(rows,actual,target,full_target)
    status={name:sum(r["diagnostic_status"]==name for r in rows) for name in ("typical","review","high-priority review")}
    chosen_cuts=[r for r in boundary_rows if r.get("selected")]
    summary={
        "dataset":str(CT_ROOT),"geometry":"diamond skeleton","intended_design_grid_l_rho_z":[17,1,4],
        "manually_supported_cells":len(supported),"missing_or_unrecognizable_cells":68-len(supported),
        "reported_cell_ids":sorted(supported),"fixed_raw_threshold":threshold,
        "threshold_selection":"one global Otsu threshold; no per-cell optimization","overlap_scanner_y":[0,Y_STOP],
        "selected_orientation":orientation_name,"periodic_phase_l_rho_z_vox":phase.tolist(),
        "smooth_field":{"selected_sigma_cells":next(float(x["sigma_cells"]) for x in field_rows if x["selected"]),"rms_um":float(np.sqrt(np.mean(np.sum(field*field,axis=2)))*VOXEL_UM),"maximum_um":float(np.max(np.linalg.norm(field,axis=2))*VOXEL_UM)},
        "exposed_boundary_policy":"only +transverse faces adjacent to unsupported intended cells; 0-0.35 pitch; >=55% CT and target support retained",
        "selected_exposed_boundary_cuts":chosen_cuts,"surface_deviation":core.pooled_summary(rows,arrays),
        "diagnostic_status_counts":status,"diagnostic_policy":"relative visual-review labels only; no absolute SD acceptance gate",
        "outputs":{"cell_csv":str(cell_csv),"distribution_figure":str(distribution),"diagnostic_overview":str(new_overview),"field_figure":str(new_field),"interactive_3d":str(interactive),"boundary_screen":str(OUT/"exposed_missing_neighbor_boundary_screen.csv")},
    }
    procedure=write_docx(summary); summary["outputs"]["procedure_docx"]=str(procedure)
    summary_path=OUT/"final_diamond_skeleton_summary.json"; summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # Save metric-aligned points for visual and mesh validation; unsupported cells remain as gray CT context.
    point_blocks=[]; label_blocks=[]
    for row in range(ROWS):
        for column in range(COLUMNS):
            key=core.cid(row,column); point_blocks.append(actual[key]); label_blocks.append(np.full(len(actual[key]),key,dtype="<U16"))
    target_blocks=[target[k] for k in sorted(supported)]; target_labels=[np.full(len(target[k]),k,dtype="<U16") for k in sorted(supported)]
    full_blocks=[full_target[k] for k in sorted(supported)]; full_labels=[np.full(len(full_target[k]),k,dtype="<U16") for k in sorted(supported)]
    np.savez_compressed(OUT/"final_diamond_skeleton_pointmaps_and_field.npz",actual_points=np.vstack(point_blocks),actual_labels=np.concatenate(label_blocks),target_overlap_points=np.vstack(target_blocks),target_overlap_labels=np.concatenate(target_labels),target_full_points=np.vstack(full_blocks),target_full_labels=np.concatenate(full_labels),smooth_field_vox=field,lattice_grid_zx=grid,supported_cell_ids=np.asarray(sorted(supported)))
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__": main()
