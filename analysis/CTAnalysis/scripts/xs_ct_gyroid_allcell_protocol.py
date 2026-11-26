"""Run the validated directional-SD protocol on all 17 x 5 gyroid cells.

This is deliberately separate from the historical 16-row and fixed-quarter
outputs.  Every cell uses the calibration cell's fixed raw threshold, then gets
a bounded beginning-side thickness-cut sweep, periodic in-plane phase
initialization, and a five-start robust rigid point registration.  Every
nonaccepted cell receives explicit, machine-readable QC reasons.
"""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path
from reproduction_paths import dataset_root
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import xs_ct_octet_unitcell_surface_deviation as core
from xs_ct_gyroid_cell_r06_c03_refine import initial_rotations, register, subsample


CT_ROOT = dataset_root("005-tpms_gyroid_skel10")
OUTPUT_ROOT = Path(__file__).with_name("ct_gyroid_skeleton_17x5_protocol")
SOURCE_CSV = OUTPUT_ROOT / "unitcell_surface_deviation_summary.csv"
VOXEL_UM = 46.0
EXPECTED_ROWS = 17
EXPECTED_COLUMNS = 5

# Roughly 13-29% of the 63-voxel scanner thickness.  The selected cut is not
# forced to one quarter; it is screened around that hypothesis.
CUT_CANDIDATES = (8, 10, 12, 14, 16, 18)
# The manual calibration crop has raw maximum 60638.  Its normalized 0.65
# threshold therefore maps to one fixed raw intensity for the whole CT scan.
CALIBRATION_CELL_RAW_MAXIMUM = 60638.0
CALIBRATION_NORMALIZED_THRESHOLD = 0.65
FIXED_RAW_THRESHOLD = (
    CALIBRATION_CELL_RAW_MAXIMUM * CALIBRATION_NORMALIZED_THRESHOLD
)
CONTEXT_PADDING = 8

# Positive-control anchored QC.  The exact raw manual point fit was
# CT->target=176.99, target->CT=95.34, bidirectional=136.16 um.  The mean gates
# allow approximately one additional CT voxel for target coverage and one
# bidirectional voxel for overall mismatch.
QC = {
    "target_to_ct_mean_um_max": 145.0,
    "ct_to_target_mean_um_max": 270.0,
    "bidirectional_mean_um_max": 185.0,
    "target_surface_within_92um_min": 0.45,
    "ct_surface_within_92um_min": 0.20,
    "symmetric_geometric_r2_min": 0.88,
    "rotation_deg_max": 20.0,
    "material_ratio_min": 0.70,
    "material_ratio_max": 3.00,
}

METRIC_FIELDS = (
    "ct_to_target_mean_um",
    "target_to_ct_mean_um",
    "bidirectional_mean_um",
)


def fixed_threshold_mask(block: np.ndarray) -> np.ndarray:
    # Match the calibration segmentation exactly.  Component pruning is not
    # valid here: a periodic gyroid can be split into multiple components by a
    # unit-cell crop face, and deleting them would mimic missing print features.
    return block >= FIXED_RAW_THRESHOLD


def prepare_candidate(
    block: np.ndarray,
    resized_target: np.ndarray,
    cut: int,
) -> dict[str, object] | None:
    measured = fixed_threshold_mask(block)
    reference = resized_target.copy()
    measured[:, :cut, :] = False
    reference[:, :cut, :] = False
    measured_crop = measured[:, cut:, :]
    reference_crop = reference[:, cut:, :]
    measured_fraction = float(np.mean(measured_crop))
    target_fraction = float(np.mean(reference_crop))
    material_ratio = measured_fraction / max(target_fraction, 1e-12)
    if not 0.45 <= material_ratio <= 4.0:
        return None

    phase_limit = max(block.shape[0] // 2, block.shape[2] // 2)
    aligned, phase_shift = core.translated_target_for_mask(
        reference,
        measured,
        max_shift=phase_limit,
        locked_axes=(1,),
        periodic_axes=(0, 2),
    )
    aligned[:, :cut, :] = False
    aligned_crop = aligned[:, cut:, :]
    actual_points, _ = core.surface_points(measured_crop, VOXEL_UM)
    target_points, target_normals = core.surface_points(aligned_crop, VOXEL_UM)
    if len(actual_points) < 250 or len(target_points) < 250:
        return None
    coarse = register(
        actual_points,
        target_points,
        target_normals,
        np.eye(3),
        iterations=12,
    )
    return {
        **coarse,
        "actual_points": actual_points,
        "target_points_raw": target_points,
        "target_normals_raw": target_normals,
        "cut_voxels": cut,
        "retained_thickness_voxels": block.shape[1] - cut,
        "calibration_normalized_threshold": CALIBRATION_NORMALIZED_THRESHOLD,
        "threshold_raw": FIXED_RAW_THRESHOLD,
        "ct_material_fraction": measured_fraction,
        "target_material_fraction": target_fraction,
        "material_ratio": material_ratio,
        "phase_shift": np.asarray(phase_shift, dtype=int),
    }


def choose_best_cut_candidate(
    candidates: list[dict[str, object]],
) -> tuple[dict[str, object], dict[str, float]]:
    """Choose the best bounded missing-thickness hypothesis."""

    per_cut = []
    for cut in CUT_CANDIDATES:
        trials = [row for row in candidates if int(row["cut_voxels"]) == cut]
        if trials:
            per_cut.append(min(trials, key=lambda row: float(row["bidirectional_mean_um"])))
    global_best = min(per_cut, key=lambda row: float(row["bidirectional_mean_um"]))
    selected = global_best
    cut_scores = np.asarray(
        [float(row["bidirectional_mean_um"]) for row in per_cut], dtype=float
    )
    diagnostics = {
        "raw_minimum_bidirectional_um": float(global_best["bidirectional_mean_um"]),
        "selected_minus_raw_minimum_um": 0.0,
        "cut_score_range_um": float(np.ptp(cut_scores)) if len(cut_scores) else np.nan,
        "threshold_score_range_um": 0.0,
    }
    return selected, diagnostics


def refine_candidate(candidate: dict[str, object]) -> dict[str, object]:
    # Local warping should only require modest tilts.  Excluding 90/180/270
    # degree starts prevents periodic gyroid branches from matching the wrong
    # feature family while retaining the starts that fixed r06/c03.
    starts = [item for item in initial_rotations() if item[0].startswith("yawY=+0,")]
    fits = []
    for label, rotation in starts:
        fit = register(
            np.asarray(candidate["actual_points"]),
            np.asarray(candidate["target_points_raw"]),
            np.asarray(candidate["target_normals_raw"]),
            rotation,
            iterations=28,
        )
        fits.append({**fit, "rotation_start": label})
    best = min(fits, key=lambda row: float(row["bidirectional_mean_um"]))
    return {**candidate, **best}


def classify(
    result: dict[str, object],
    row: int,
    z_extent: int,
    x_extent: int,
    median_z_extent: float,
    median_x_extent: float,
    diagnostics: dict[str, float],
) -> tuple[str, str, str, str]:
    reasons: list[str] = []
    categories: list[str] = []

    if row in (0, EXPECTED_ROWS - 1) and z_extent < 0.85 * median_z_extent:
        reasons.append("scan_boundary_truncates_longitudinal_cell")
        categories.append("extraction")
    if not 0.80 * median_z_extent <= z_extent <= 1.20 * median_z_extent:
        reasons.append("longitudinal_extraction_extent_outlier")
        categories.append("extraction")
    if not 0.80 * median_x_extent <= x_extent <= 1.20 * median_x_extent:
        reasons.append("transverse_extraction_extent_outlier")
        categories.append("extraction")

    ratio = float(result["material_ratio"])
    if ratio < QC["material_ratio_min"]:
        reasons.append("segmented_ct_material_below_0.70x_target")
        categories.append("segmentation")
    if ratio > QC["material_ratio_max"]:
        reasons.append("segmented_ct_material_above_3.00x_target")
        categories.append("segmentation")
    if int(result["cut_voxels"]) == max(CUT_CANDIDATES):
        reasons.append("missing_thickness_cut_at_screening_limit")
        categories.append("thickness")
    if float(result["rotation_deg"]) > QC["rotation_deg_max"]:
        reasons.append("registration_rotation_above_20deg")
        categories.append("registration")
    if float(result["symmetric_geometric_r2"]) < QC["symmetric_geometric_r2_min"]:
        reasons.append("registration_geometric_r2_below_0.88")
        categories.append("registration")

    target_mean_fail = (
        float(result["target_to_ct_mean_um"]) > QC["target_to_ct_mean_um_max"]
    )
    target_coverage_fail = (
        float(result["target_surface_within_92um"])
        < QC["target_surface_within_92um_min"]
    )
    if target_mean_fail:
        reasons.append("target_to_ct_mean_above_145um")
        categories.append("missing_target_features")
    if target_coverage_fail:
        reasons.append("target_surface_coverage_within_92um_below_0.45")
        categories.append("missing_target_features")

    ct_mean_fail = float(result["ct_to_target_mean_um"]) > QC["ct_to_target_mean_um_max"]
    ct_coverage_fail = (
        float(result["ct_surface_within_92um"]) < QC["ct_surface_within_92um_min"]
    )
    if ct_mean_fail:
        reasons.append("ct_to_target_mean_above_270um")
        categories.append("extra_or_displaced_ct")
    if ct_coverage_fail:
        reasons.append("ct_surface_coverage_within_92um_below_0.20")
        categories.append("extra_or_displaced_ct")
    if float(result["bidirectional_mean_um"]) > QC["bidirectional_mean_um_max"]:
        reasons.append("bidirectional_mean_above_185um")
        categories.append("overall_mismatch")

    if not reasons:
        return "accepted", "accepted", "", "passes all QC gates"

    priority = (
        "extraction",
        "segmentation",
        "registration",
        "thickness",
        "missing_target_features",
        "extra_or_displaced_ct",
        "overall_mismatch",
    )
    primary = next(category for category in priority if category in categories)
    severe = {
        "scan_boundary_truncates_longitudinal_cell",
        "longitudinal_extraction_extent_outlier",
        "transverse_extraction_extent_outlier",
        "registration_rotation_above_20deg",
        "registration_geometric_r2_below_0.88",
    }
    status = "rejected" if severe.intersection(reasons) or len(set(categories)) >= 3 else "review"
    readable = {
        "extraction": "cell window is truncated or has an implausible detected extent",
        "segmentation": "result depends on an extreme/unstable threshold or implausible CT volume",
        "registration": "rigid fit is geometrically implausible or poorly explained",
        "thickness": "best retained-thickness hypothesis reached the search boundary",
        "missing_target_features": "target surface lacks nearby CT support, consistent with missing features or a bad boundary",
        "extra_or_displaced_ct": "CT contains surface without nearby target support, consistent with extra/displaced material",
        "overall_mismatch": "combined directional surface mismatch exceeds the positive-control envelope",
    }[primary]
    return status, primary, ";".join(reasons), readable


def context_points(
    context: np.ndarray,
    slices: tuple[slice, slice, slice],
    cut: int,
    crop_shape: tuple[int, int, int],
) -> np.ndarray:
    mask = context >= FIXED_RAW_THRESHOLD
    points, _ = core.surface_points(mask, VOXEL_UM)
    if not len(points):
        return points
    context_center = (np.asarray(context.shape, dtype=float) - 1.0) / 2.0
    voxels = points / VOXEL_UM + context_center
    z_slice, _, x_slice = slices
    outside = (
        (voxels[:, 0] < int(z_slice.start))
        | (voxels[:, 0] >= int(z_slice.stop))
        | (voxels[:, 2] < int(x_slice.start))
        | (voxels[:, 2] >= int(x_slice.stop))
    )
    origin = np.asarray((int(z_slice.start), cut, int(x_slice.start)), dtype=float)
    center = (np.asarray(crop_shape, dtype=float) - 1.0) / 2.0
    return (voxels[outside] - origin - center) * VOXEL_UM


def save_cell_figure(row: dict[str, object], destination: Path) -> None:
    actual = subsample(np.asarray(row["actual_points"]), 5000)
    target = subsample(np.asarray(row["target_points"]), 5000)
    forward = np.asarray(row["forward"])
    reverse = np.asarray(row["reverse"])
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True)
    projections = ((2, 0, "through thickness"), (2, 1, "longitudinal"), (1, 0, "transverse"))
    for axis, (horizontal, vertical, title) in zip(axes[:3], projections):
        axis.scatter(actual[:, horizontal], actual[:, vertical], s=1, c="#00bfe7", alpha=0.38, label="CT")
        axis.scatter(target[:, horizontal], target[:, vertical], s=1, c="#ff8c00", alpha=0.38, label="target")
        axis.set_aspect("equal")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0].legend(markerscale=5, fontsize=8)
    upper = max(float(np.percentile(forward, 99)), float(np.percentile(reverse, 99)), 1)
    bins = np.linspace(0, upper, 50)
    axes[3].hist(forward, bins=bins, color="#00bfe7", alpha=0.58, label="CT to target")
    axes[3].hist(reverse, bins=bins, color="#ff8c00", alpha=0.58, label="target to CT")
    axes[3].set_xlabel("nearest-surface distance (um)")
    axes[3].set_ylabel("vertices")
    axes[3].legend(fontsize=8)
    color = {"accepted": "#16833b", "review": "#b17800", "rejected": "#bd2532"}[str(row["status"])]
    figure.suptitle(
        f"{row['cell_id']} | {str(row['status']).upper()} | cut={row['cut_voxels']} | fixed raw T={float(row['threshold_raw']):.0f} | "
        f"CT->target={float(row['ct_to_target_mean_um']):.1f} um | target->CT={float(row['target_to_ct_mean_um']):.1f} um | "
        f"bidirectional={float(row['bidirectional_mean_um']):.1f} um\n{row['reason_explanation']}",
        color=color,
        fontsize=11,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def export_csv(rows: list[dict[str, object]], destination: Path) -> None:
    hidden = {"actual_points", "target_points", "target_points_raw", "target_normals_raw", "target_normals", "signed", "forward", "reverse", "rotation"}
    fields = [key for key in rows[0] if key not in hidden]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            encoded = {}
            for key in fields:
                value = row.get(key, "")
                if isinstance(value, np.ndarray):
                    value = json.dumps(value.round(6).tolist())
                encoded[key] = value
            writer.writerow(encoded)


def save_overview(rows: list[dict[str, object]], destination: Path) -> None:
    arrays = {field: np.full((EXPECTED_ROWS, EXPECTED_COLUMNS), np.nan) for field in METRIC_FIELDS}
    status_grid = np.zeros((EXPECTED_ROWS, EXPECTED_COLUMNS), dtype=int)
    status_codes = {"accepted": 2, "review": 1, "rejected": 0}
    for row in rows:
        r, c = int(row["row"]), int(row["column"])
        for field in METRIC_FIELDS:
            arrays[field][r, c] = float(row[field])
        status_grid[r, c] = status_codes[str(row["status"])]
    figure, axes = plt.subplots(1, 4, figsize=(18, 11), constrained_layout=True)
    titles = ("CT to target mean", "target to CT mean", "bidirectional mean")
    for axis, field, title in zip(axes[:3], METRIC_FIELDS, titles):
        image = axis.imshow(arrays[field], cmap="magma", aspect="auto")
        for r in range(EXPECTED_ROWS):
            for c in range(EXPECTED_COLUMNS):
                axis.text(c, r, f"{arrays[field][r,c]:.0f}", ha="center", va="center", color="white", fontsize=7)
        axis.set_title(f"{title} (um)")
        axis.set_xlabel("column")
        axis.set_ylabel("row")
        figure.colorbar(image, ax=axis, shrink=0.65)
    from matplotlib.colors import ListedColormap
    axes[3].imshow(status_grid, cmap=ListedColormap(["#d73027", "#fdae61", "#1a9850"]), vmin=0, vmax=2, aspect="auto")
    for row in rows:
        axes[3].text(int(row["column"]), int(row["row"]), str(row["primary_rejection_category"]), ha="center", va="center", fontsize=5.5, rotation=35)
    axes[3].set_title("QC: green accepted, amber review, red rejected")
    axes[3].set_xlabel("column")
    axes[3].set_ylabel("row")
    figure.suptitle(
        f"Gyroid skeleton {EXPECTED_ROWS} x {EXPECTED_COLUMNS} "
        "directional surface-deviation audit"
    )
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_rejection_summary(rows: list[dict[str, object]], destination: Path) -> None:
    unaccepted = [row for row in rows if row["status"] != "accepted"]
    counts = Counter(str(row["primary_rejection_category"]) for row in unaccepted)
    labels, values = zip(*counts.most_common()) if counts else ([], [])
    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    axis.barh(labels[::-1], values[::-1], color="#d97732")
    axis.set_xlabel("unaccepted cells")
    axis.set_title("Primary reason each gyroid cell was not accepted")
    for index, value in enumerate(values[::-1]):
        axis.text(value + 0.3, index, str(value), va="center")
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_gallery(rows: list[dict[str, object]], destination: Path) -> None:
    cards = []
    for row in rows:
        image = quote(Path(str(row["figure"])).relative_to(OUTPUT_ROOT).as_posix())
        cards.append(
            f"<figure class='{row['status']}'><a href='{image}' target='_blank'><img src='{image}' loading='lazy'></a>"
            f"<figcaption><b>{row['cell_id']}</b> - {row['status']}<br>CT to target {float(row['ct_to_target_mean_um']):.1f} um; "
            f"target to CT {float(row['target_to_ct_mean_um']):.1f} um; bidirectional {float(row['bidirectional_mean_um']):.1f} um<br>"
            f"<b>{html.escape(str(row['primary_rejection_category']))}</b>: {html.escape(str(row['reason_explanation']))}<br>"
            f"{html.escape(str(row['rejection_reasons']) or 'passes all QC gates')}</figcaption></figure>"
        )
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><style>
body{{max-width:1900px;margin:auto;padding:20px;background:#14171a;color:#eee;font:14px Arial}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(700px,1fr));gap:14px}}figure{{margin:0;padding:8px;background:#24282d;border:3px solid #777}}figure.accepted{{border-color:#35c46a}}figure.review{{border-color:#f1c40f}}figure.rejected{{border-color:#e74c3c}}img{{width:100%}}figcaption{{line-height:1.4;padding:6px}}a{{color:#8ab4f8}}</style></head><body>
<h1>Gyroid skeleton {EXPECTED_ROWS} x {EXPECTED_COLUMNS} all-cell protocol</h1><p>Green=accepted, amber=review, red=rejected. Every card reports CT-to-target, target-to-CT, and their equal-weight bidirectional mean. A nonaccepted cell has explicit diagnostic reasons; extraction/segmentation failures must not be interpreted as print surface error.</p>
<p><a href='allcell_protocol_results.csv'>Results CSV</a> | <a href='allcell_protocol_unaccepted_reasons.csv'>Unaccepted-cell reasons</a> | <a href='allcell_protocol_interactive_3d.html'>Interactive 3-D viewer</a></p><div class='grid'>{''.join(cards)}</div></body></html>""",
        encoding="utf-8",
    )


def save_interactive(rows: list[dict[str, object]], destination: Path) -> None:
    payload = []
    for row in rows:
        actual = subsample(np.asarray(row["actual_points"]), 1600)
        target = subsample(np.asarray(row["target_points"]), 1600)
        context = subsample(np.asarray(row["context_points"]), 1200)
        payload.append({
            "id": row["cell_id"], "status": row["status"], "reason": row["reason_explanation"],
            "ct_to_target": row["ct_to_target_mean_um"], "target_to_ct": row["target_to_ct_mean_um"],
            "bidirectional": row["bidirectional_mean_um"], "cut": row["cut_voxels"], "threshold": row["threshold_raw"],
            "ct": actual[:, [2,1,0]].round(2).tolist(), "target": target[:, [2,1,0]].round(2).tolist(),
            "context": context[:, [2,1,0]].round(2).tolist(),
        })
    data = json.dumps(payload, separators=(",", ":"))
    destination.write_text(f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>
html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Gyroid {EXPECTED_ROWS} x {EXPECTED_COLUMNS} all-cell audit</b><select id='cell'></select><label><input id='context' type='checkbox' checked> gray context CT</label><span id='stats'></span></header><div id='plot'></div><script>
const cells={data};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`${{c.id}} (${{c.status}})`;picker.appendChild(o)}});function tr(p,n,c,s,o){{return{{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}function render(){{const c=cells[+picker.value],t=[];if(document.getElementById('context').checked)t.push(tr(c.context,'context CT','#777',1.3,.22));t.push(tr(c.ct,'selected CT','#00bfe7',2,.48),tr(c.target,'target','#ff8c00',2,.48));document.getElementById('stats').textContent=`${{c.status}} | CT->target=${{c.ct_to_target.toFixed(1)}} um | target->CT=${{c.target_to_ct.toFixed(1)}} um | bi=${{c.bidirectional.toFixed(1)}} um | cut=${{c.cut}}, fixed raw T=${{c.threshold.toFixed(0)}} | ${{c.reason}}`;Plotly.react('plot',t,{{margin:{{l:0,r:0,t:0,b:0}},paper_bgcolor:'#11151a',font:{{color:'#eee'}},scene:{{aspectmode:'data',dragmode:'orbit',xaxis:{{title:'transverse um'}},yaxis:{{title:'thickness um'}},zaxis:{{title:'longitudinal um'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;document.getElementById('context').onchange=render;render();</script></body></html>""", encoding="utf-8")


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"Generate the {EXPECTED_ROWS} x {EXPECTED_COLUMNS} extraction "
            f"source first: {SOURCE_CSV}"
        )
    with SOURCE_CSV.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != EXPECTED_ROWS * EXPECTED_COLUMNS:
        raise RuntimeError(f"Expected 85 cells, found {len(source_rows)} in {SOURCE_CSV}")
    grid = {(int(row["row"]), int(row["column"])): row for row in source_rows}
    z_extents = np.asarray([int(row["z_stop"]) - int(row["z_start"]) for row in source_rows])
    x_extents = np.asarray([int(row["x_stop"]) - int(row["x_start"]) for row in source_rows])
    median_z_extent, median_x_extent = float(np.median(z_extents)), float(np.median(x_extents))
    ct, ideal_target = core.load_inputs(CT_ROOT)
    figure_root = OUTPUT_ROOT / "allcell_protocol_figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    sweep_rows: list[dict[str, object]] = []

    for source in source_rows:
        cell_id = str(source["cell_id"])
        row_index, column_index = int(source["row"]), int(source["column"])
        center, basis, frame = core._local_affine_frame(grid, source)
        context, slices = core._sample_local_affine_context(ct, center, basis, CONTEXT_PADDING, through_padding_voxels=0)
        block = context[slices]
        resized_target = core._resize_mask(ideal_target, block.shape) >= 0.5
        # Use the calibration cell's raw threshold everywhere.  Only the
        # missing-thickness cut remains cell-specific.
        candidates = []
        for cut in CUT_CANDIDATES:
            if block.shape[1] - cut < 25:
                continue
            candidate = prepare_candidate(block, resized_target, cut)
            if candidate is not None:
                candidates.append(candidate)
        for candidate in candidates:
            sweep_rows.append({
                "cell_id": cell_id, "row": row_index, "column": column_index,
                "cut_voxels": candidate["cut_voxels"],
                "threshold_raw": candidate["threshold_raw"],
                "material_ratio": candidate["material_ratio"],
                **{field: candidate[field] for field in METRIC_FIELDS},
            })
        if not candidates:
            raise RuntimeError(f"No valid candidates for {cell_id}")
        selected, diagnostics = choose_best_cut_candidate(candidates)
        best = refine_candidate(selected)
        z_extent = int(source["z_stop"]) - int(source["z_start"])
        x_extent = int(source["x_stop"]) - int(source["x_start"])
        status, primary, reasons, explanation = classify(
            best, row_index, z_extent, x_extent, median_z_extent, median_x_extent, diagnostics
        )
        retained_shape = (block.shape[0], block.shape[1] - int(best["cut_voxels"]), block.shape[2])
        gray_context = context_points(
            context, slices, int(best["cut_voxels"]), retained_shape
        )
        figure_path = figure_root / f"{cell_id}_protocol.png"
        result = {
            "cell_id": cell_id, "row": row_index, "column": column_index,
            "status": status, "primary_rejection_category": primary,
            "rejection_reasons": reasons, "reason_explanation": explanation,
            "z_start": int(source["z_start"]), "z_stop": int(source["z_stop"]),
            "x_start": int(source["x_start"]), "x_stop": int(source["x_stop"]),
            "z_extent_voxels": z_extent, "x_extent_voxels": x_extent,
            "local_longitudinal_tilt_deg": frame["longitudinal_tilt_deg"],
            "local_shear_from_90_deg": frame["in_plane_shear_from_90_deg"],
            **best, **diagnostics, "context_points": gray_context, "figure": str(figure_path),
        }
        rows.append(result)
        save_cell_figure(result, figure_path)
        print(
            f"{cell_id}: {status:8s} cut={int(best['cut_voxels']):2d} Traw={float(best['threshold_raw']):.0f} "
            f"CT->T={float(best['ct_to_target_mean_um']):.1f} T->CT={float(best['target_to_ct_mean_um']):.1f} "
            f"bi={float(best['bidirectional_mean_um']):.1f} | {primary}", flush=True,
        )

    results_csv = OUTPUT_ROOT / "allcell_protocol_results.csv"
    export_csv(rows, results_csv)
    unaccepted_csv = OUTPUT_ROOT / "allcell_protocol_unaccepted_reasons.csv"
    export_csv([row for row in rows if row["status"] != "accepted"], unaccepted_csv)
    sweep_csv = OUTPUT_ROOT / "allcell_protocol_cut_sweep.csv"
    with sweep_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep_rows[0]))
        writer.writeheader(); writer.writerows(sweep_rows)
    overview = OUTPUT_ROOT / "allcell_protocol_overview.png"
    rejection_plot = OUTPUT_ROOT / "allcell_protocol_rejection_summary.png"
    gallery = OUTPUT_ROOT / "allcell_protocol_gallery.html"
    interactive = OUTPUT_ROOT / "allcell_protocol_interactive_3d.html"
    save_overview(rows, overview)
    save_rejection_summary(rows, rejection_plot)
    save_gallery(rows, gallery)
    save_interactive(rows, interactive)
    counts = Counter(str(row["status"]) for row in rows)
    category_counts = Counter(str(row["primary_rejection_category"]) for row in rows if row["status"] != "accepted")
    accepted = [row for row in rows if row["status"] == "accepted"]
    metadata = {
        "dataset": CT_ROOT.name, "nominal_grid": [EXPECTED_ROWS, 1, EXPECTED_COLUMNS],
        "candidate_cells": len(rows), "status_counts": counts,
        "primary_unaccepted_reason_counts": category_counts,
        "metric_definitions": {
            "ct_to_target_mean_um": "mean over CT surface vertices of nearest target-surface distance",
            "target_to_ct_mean_um": "mean over target surface vertices of nearest CT-surface distance",
            "bidirectional_mean_um": "equal-weight mean of the two directional means",
        },
        "positive_control_current_point_fit_um": {"ct_to_target": 176.98708391131177, "target_to_ct": 95.3371283065661, "bidirectional": 136.16210610893893},
        "qc_gates": QC, "cut_candidates": CUT_CANDIDATES,
        "cut_selection": "minimum bidirectional mean within the bounded 8-18 voxel missing-thickness screen; a best cut at 18 is unaccepted because the optimum is not bounded",
        "threshold_calibration": {
            "manual_crop_raw_maximum": CALIBRATION_CELL_RAW_MAXIMUM,
            "manual_crop_normalized_threshold": CALIBRATION_NORMALIZED_THRESHOLD,
            "fixed_raw_threshold_all_cells": FIXED_RAW_THRESHOLD,
        },
        "registration": "complete periodic Z/X phase initialization then five modest-tilt starts and robust rigid ICP",
        "accepted_metric_summary": {
            field: {"mean": float(np.mean([row[field] for row in accepted])) if accepted else None,
                    "sample_std": float(np.std([row[field] for row in accepted], ddof=1)) if len(accepted) > 1 else None}
            for field in METRIC_FIELDS
        },
        "caution": "Cells failing extraction, segmentation, thickness, or registration QC are not valid print-deviation measurements.",
    }
    metadata_path = OUTPUT_ROOT / "allcell_protocol_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Status counts: {dict(counts)}")
    print(f"Unaccepted primary reasons: {dict(category_counts)}")
    print(results_csv); print(unaccepted_csv); print(gallery); print(interactive)


if __name__ == "__main__":
    main()
