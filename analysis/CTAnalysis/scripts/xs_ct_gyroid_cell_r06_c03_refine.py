"""Focused rigid-registration and missing-thickness sweep for gyroid cell r06/c03.

The script deliberately does not overwrite the all-cell results.  It tests
beginning-side thickness cuts from 8 through 16 voxels, selects a physically
plausible CT threshold independently at every cut, and then performs a
multi-start rotation/translation search.  Both the unshifted target phase and
the phase-correlation initialization are tested so a bad periodic phase peak
cannot silently determine the answer.
"""

from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path
from reproduction_paths import dataset_root

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import xs_ct_octet_unitcell_surface_deviation as core


CT_ROOT = dataset_root("005-tpms_gyroid_skel10")
ANALYSIS_ROOT = Path(__file__).with_name("ct_gyroid_skeleton_17x5_protocol")
OUTPUT_ROOT = ANALYSIS_ROOT / "reference_and_validation" / "focused_cell_r06_c03"
CELL_ID = "cell_r06_c03"
VOXEL_UM = 46.0
CUTS = tuple(range(8, 17))
VALID_STOP = 49
CONTEXT_PADDING = 12


def rotation_matrix(axis: int, angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    if axis == 0:  # local longitudinal (Z)
        return np.asarray(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=float)
    if axis == 1:  # local through-thickness (Y)
        return np.asarray(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=float)
    return np.asarray(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=float)


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def symmetric_r2(
    actual: np.ndarray,
    target: np.ndarray,
    forward: np.ndarray,
    reverse: np.ndarray,
) -> float:
    center = (np.sum(actual, axis=0) + np.sum(target, axis=0)) / (
        len(actual) + len(target)
    )
    sst = float(np.sum((actual - center) ** 2) + np.sum((target - center) ** 2))
    return 1.0 - float(np.sum(forward**2) + np.sum(reverse**2)) / max(sst, 1e-12)


def subsample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def register(
    actual: np.ndarray,
    target: np.ndarray,
    normals: np.ndarray,
    initial_rotation: np.ndarray,
    iterations: int = 24,
) -> dict[str, object]:
    target_center = np.mean(target, axis=0)
    actual_center = np.mean(actual, axis=0)
    initial_translation = actual_center - target_center @ initial_rotation.T
    started = target @ initial_rotation.T + initial_translation
    started_normals = normals @ initial_rotation.T
    incremental_rotation, incremental_translation = core.rigid_icp(
        started,
        actual,
        iterations=iterations,
        robust_quantile=0.80,
    )
    registered = started @ incremental_rotation.T + incremental_translation
    registered_normals = started_normals @ incremental_rotation.T
    total_rotation = incremental_rotation @ initial_rotation
    total_translation = (
        initial_translation @ incremental_rotation.T + incremental_translation
    )
    signed, forward, reverse = core.signed_surface_distances(
        actual, registered, registered_normals
    )
    ct_to_target = float(np.mean(forward))
    target_to_ct = float(np.mean(reverse))
    bidirectional = 0.5 * (ct_to_target + target_to_ct)
    return {
        "rotation": total_rotation,
        "translation": total_translation,
        "rotation_deg": rotation_angle_deg(total_rotation),
        "target_points": registered,
        "target_normals": registered_normals,
        "signed": signed,
        "forward": forward,
        "reverse": reverse,
        "ct_to_target_mean_um": ct_to_target,
        "target_to_ct_mean_um": target_to_ct,
        "bidirectional_mean_um": bidirectional,
        "chamfer_rms_um": float(
            np.sqrt(0.5 * (np.mean(forward**2) + np.mean(reverse**2)))
        ),
        "ct_surface_within_92um": float(np.mean(forward <= 2.0 * VOXEL_UM)),
        "target_surface_within_92um": float(np.mean(reverse <= 2.0 * VOXEL_UM)),
        "signed_ct_to_target_mean_um": float(np.mean(signed)),
        "signed_ct_to_target_std_um": float(np.std(signed, ddof=1)),
        "symmetric_geometric_r2": symmetric_r2(
            actual, registered, forward, reverse
        ),
    }


def masks_and_surfaces(
    block: np.ndarray,
    resized_target: np.ndarray,
    threshold: float,
    cut: int,
    target_variant: str,
) -> dict[str, object] | None:
    measured = core.mask_at_threshold(block, threshold)
    measured[:, :cut, :] = False
    measured[:, VALID_STOP:, :] = False
    measured = core._keep_dominant_mask_component(measured, min_fraction=0.60)

    reference = resized_target.copy()
    reference[:, :cut, :] = False
    reference[:, VALID_STOP:, :] = False
    phase_shift = np.zeros(3, dtype=int)
    if target_variant == "phase_correlated":
        # Search the complete unique periodic translation interval.  The
        # previous all-cell run stopped at +/-24 voxels and this particular
        # cell repeatedly landed on that boundary, so its phase optimum was
        # demonstrably censored.
        complete_phase_limit = max(block.shape[0] // 2, block.shape[2] // 2)
        reference, phase_shift = core.translated_target_for_mask(
            reference,
            measured,
            max_shift=complete_phase_limit,
            locked_axes=(1,),
            periodic_axes=(0, 2),
        )
        reference[:, :cut, :] = False
        reference[:, VALID_STOP:, :] = False

    measured_crop = measured[:, cut:VALID_STOP, :]
    reference_crop = reference[:, cut:VALID_STOP, :]
    measured_fraction = float(np.mean(measured_crop))
    target_fraction = float(np.mean(reference_crop))
    material_ratio = measured_fraction / max(target_fraction, 1e-12)
    if not 0.70 <= material_ratio <= 3.00:
        return None
    actual_points, _ = core.surface_points(measured_crop, VOXEL_UM)
    target_points, target_normals = core.surface_points(reference_crop, VOXEL_UM)
    if len(actual_points) < 250 or len(target_points) < 250:
        return None
    return {
        "actual_points": actual_points,
        "target_points_raw": target_points,
        "target_normals_raw": target_normals,
        "measured_fraction": measured_fraction,
        "target_fraction": target_fraction,
        "material_ratio": material_ratio,
        "phase_shift": phase_shift,
        "measured_mask": measured,
    }


def threshold_candidates(
    block: np.ndarray,
    resized_target: np.ndarray,
    cut: int,
    otsu: float,
) -> np.ndarray:
    values = block[:, cut:VALID_STOP, :].ravel()
    target_fraction = float(np.mean(resized_target[:, cut:VALID_STOP, :]))
    desired_fractions = np.linspace(
        0.70 * target_fraction,
        min(0.95, 3.00 * target_fraction),
        10,
    )
    return np.unique(np.append(np.quantile(values, 1.0 - desired_fractions), otsu))


def initial_rotations() -> list[tuple[str, np.ndarray]]:
    starts: list[tuple[str, np.ndarray]] = []
    # Four possible gyroid phases about the known thickness axis, each with
    # modest positive/negative tilts about the two in-plane axes.
    tilts = ((0.0, 0.0), (-15.0, 0.0), (15.0, 0.0), (0.0, -15.0), (0.0, 15.0))
    for yaw, (tilt_z, tilt_x) in product((0.0, 90.0, 180.0, 270.0), tilts):
        rotation = (
            rotation_matrix(2, tilt_x)
            @ rotation_matrix(0, tilt_z)
            @ rotation_matrix(1, yaw)
        )
        starts.append((f"yawY={yaw:+.0f},tiltZ={tilt_z:+.0f},tiltX={tilt_x:+.0f}", rotation))
    return starts


def context_surface_points(
    context: np.ndarray,
    cell_slices: tuple[slice, slice, slice],
    threshold: float,
    cut: int,
    crop_shape: tuple[int, int, int],
) -> np.ndarray:
    mask = core.mask_at_threshold(context, threshold)
    points, _ = core.surface_points(mask, VOXEL_UM)
    if not len(points):
        return points
    context_center = (np.asarray(context.shape, dtype=float) - 1.0) / 2.0
    voxels = points / VOXEL_UM + context_center
    z_slice, _, x_slice = cell_slices
    outside = (
        (voxels[:, 0] < int(z_slice.start))
        | (voxels[:, 0] >= int(z_slice.stop))
        | (voxels[:, 2] < int(x_slice.start))
        | (voxels[:, 2] >= int(x_slice.stop))
    )
    crop_origin = np.asarray((int(z_slice.start), cut, int(x_slice.start)), dtype=float)
    crop_center = (np.asarray(crop_shape, dtype=float) - 1.0) / 2.0
    return (voxels[outside] - crop_origin - crop_center) * VOXEL_UM


def save_sweep_plot(rows: list[dict[str, object]], destination: Path) -> None:
    cuts = np.asarray([row["cut_voxels"] for row in rows], dtype=float)
    retained = VALID_STOP - cuts
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    axes[0].plot(cuts, [row["target_to_ct_mean_um"] for row in rows], "o-", label="target→CT")
    axes[0].plot(cuts, [row["ct_to_target_mean_um"] for row in rows], "o-", label="CT→target")
    axes[0].plot(cuts, [row["bidirectional_mean_um"] for row in rows], "o-", lw=2.5, label="bidirectional")
    axes[0].set_xlabel("removed beginning-side voxels")
    axes[0].set_ylabel("mean surface distance (µm)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(cuts, [row["selected_threshold_raw"] for row in rows], "o-", color="#8a4fff")
    axes[1].set_xlabel("removed beginning-side voxels")
    axes[1].set_ylabel("selected raw threshold")
    axes[1].grid(alpha=0.25)
    axes[2].plot(retained, [row["material_ratio"] for row in rows], "o-", color="#1f9d55")
    axes[2].axhline(1.0, color="black", ls="--", lw=1)
    axes[2].set_xlabel("retained thickness voxels")
    axes[2].set_ylabel("CT / target material fraction")
    axes[2].grid(alpha=0.25)
    best = min(rows, key=lambda row: float(row["bidirectional_mean_um"]))
    figure.suptitle(
        f"{CELL_ID}: missing-thickness sweep; best cut={best['cut_voxels']} "
        f"({best['retained_thickness_voxels']} retained), bidirectional={best['bidirectional_mean_um']:.1f} µm"
    )
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_fit_plot(best: dict[str, object], context_points: np.ndarray, destination: Path) -> None:
    actual = subsample(np.asarray(best["actual_points"]), 7500)
    target = subsample(np.asarray(best["target_points"]), 7500)
    context = subsample(context_points, 10000)
    forward = np.asarray(best["forward"])
    reverse = np.asarray(best["reverse"])
    figure, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    projections = (
        (2, 0, "through-thickness view", "X / µm", "Z / µm"),
        (2, 1, "longitudinal view", "X / µm", "Y / µm"),
        (1, 0, "transverse view", "Y / µm", "Z / µm"),
    )
    for axis, (horizontal, vertical, title, xlabel, ylabel) in zip(axes[0], projections):
        if len(context):
            axis.scatter(context[:, horizontal], context[:, vertical], s=0.45, c="#777777", alpha=0.20, label="context CT")
        axis.scatter(actual[:, horizontal], actual[:, vertical], s=1.0, c="#00bfe7", alpha=0.42, label="selected CT")
        axis.scatter(target[:, horizontal], target[:, vertical], s=1.0, c="#ff8c00", alpha=0.42, label="registered target")
        axis.set_aspect("equal")
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
    axes[0, 0].legend(markerscale=5, fontsize=8)
    upper = max(float(np.percentile(forward, 99)), float(np.percentile(reverse, 99)), 1.0)
    bins = np.linspace(0, upper, 55)
    axes[1, 0].hist(forward, bins=bins, alpha=0.62, color="#00bfe7", label="CT→target")
    axes[1, 0].hist(reverse, bins=bins, alpha=0.62, color="#ff8c00", label="target→CT")
    axes[1, 0].set_xlabel("surface distance (µm)")
    axes[1, 0].set_ylabel("vertices")
    axes[1, 0].legend()
    axes[1, 1].hist(np.asarray(best["signed"]), bins=60, color="#4776e6", alpha=0.78)
    axes[1, 1].axvline(0, color="black", lw=1)
    axes[1, 1].set_xlabel("signed CT→target distance (µm)")
    axes[1, 1].set_ylabel("vertices")
    axes[1, 2].axis("off")
    lines = [
        f"cut: {best['cut_voxels']} voxels ({best['retained_thickness_voxels']} retained)",
        f"threshold: {best['selected_threshold_raw']:.0f}",
        f"target phase: {best['target_variant']}",
        f"phase shift Z/Y/X: {best['phase_shift']}",
        f"coarse start: {best['initial_rotation_label']}",
        f"total rigid rotation: {best['rotation_deg']:.2f}°",
        f"translation Z/Y/X: {np.asarray(best['translation']).round(1).tolist()} µm",
        "",
        f"target→CT: {best['target_to_ct_mean_um']:.1f} µm",
        f"CT→target: {best['ct_to_target_mean_um']:.1f} µm",
        f"bidirectional: {best['bidirectional_mean_um']:.1f} µm",
        f"Chamfer RMS: {best['chamfer_rms_um']:.1f} µm",
        f"symmetric R²: {best['symmetric_geometric_r2']:.4f}",
    ]
    axes[1, 2].text(0.02, 0.98, "\n".join(lines), va="top", fontsize=11)
    figure.suptitle(f"{CELL_ID}: optimized rotation, translation, threshold, and thickness cut")
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_interactive(results: list[dict[str, object]], destination: Path) -> None:
    payload = []
    for result in results:
        actual = subsample(np.asarray(result["actual_points"]), 2500)
        target = subsample(np.asarray(result["target_points"]), 2500)
        context = subsample(np.asarray(result["context_points"]), 3500)
        payload.append(
            {
                "cut": int(result["cut_voxels"]),
                "retained": int(result["retained_thickness_voxels"]),
                "threshold": float(result["selected_threshold_raw"]),
                "variant": str(result["target_variant"]),
                "start": str(result["initial_rotation_label"]),
                "rotation": float(result["rotation_deg"]),
                "translation": np.asarray(result["translation"]).round(2).tolist(),
                "target_to_ct": float(result["target_to_ct_mean_um"]),
                "ct_to_target": float(result["ct_to_target_mean_um"]),
                "bidirectional": float(result["bidirectional_mean_um"]),
                "r2": float(result["symmetric_geometric_r2"]),
                # Plotly axes are transverse, thickness, longitudinal.
                "ct": actual[:, [2, 1, 0]].round(2).tolist(),
                "target": target[:, [2, 1, 0]].round(2).tolist(),
                "context": context[:, [2, 1, 0]].round(2).tolist(),
            }
        )
    data = json.dumps(payload, separators=(",", ":"))
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>
html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}
header{{padding:10px 15px;background:#20262d;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}select,input{{accent-color:#35c46a}}
</style></head><body><header><b>{CELL_ID} refined rigid fit</b><label>cut <select id='cut'></select></label>
<label><input id='context' type='checkbox' checked> gray context CT</label><label><input id='ct' type='checkbox' checked> selected CT</label><label><input id='target' type='checkbox' checked> target</label><span id='stats'></span></header><div id='plot'></div><script>
const fits={data};const picker=document.getElementById('cut');fits.forEach((f,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`${{f.cut}} removed / ${{f.retained}} retained`;picker.appendChild(o)}});
const best=fits.reduce((b,f,i)=>f.bidirectional<fits[b].bidirectional?i:b,0);picker.value=best;
function trace(p,n,c,s,o){{return{{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}
function render(){{const f=fits[+picker.value],t=[];if(document.getElementById('context').checked)t.push(trace(f.context,'context CT','#777777',1.4,.23));if(document.getElementById('ct').checked)t.push(trace(f.ct,'selected CT','#00bfe7',2.0,.50));if(document.getElementById('target').checked)t.push(trace(f.target,'registered target','#ff8c00',2.0,.50));
document.getElementById('stats').textContent=`T=${{f.threshold.toFixed(0)}} | ${{f.variant}} | rotation=${{f.rotation.toFixed(1)}}° | target→CT=${{f.target_to_ct.toFixed(1)}} µm | CT→target=${{f.ct_to_target.toFixed(1)}} µm | bi=${{f.bidirectional.toFixed(1)}} µm | R²=${{f.r2.toFixed(4)}}`;
Plotly.react('plot',t,{{margin:{{l:0,r:0,t:0,b:0}},paper_bgcolor:'#11151a',font:{{color:'#eee'}},scene:{{aspectmode:'data',dragmode:'orbit',xaxis:{{title:'transverse X (µm)'}},yaxis:{{title:'thickness Y (µm)'}},zaxis:{{title:'longitudinal Z (µm)'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}
picker.onchange=render;['context','ct','target'].forEach(id=>document.getElementById(id).onchange=render);render();
</script></body></html>""",
        encoding="utf-8",
    )


def csv_value(value: object) -> object:
    if isinstance(value, np.ndarray):
        return json.dumps(value.round(6).tolist())
    return value


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = ANALYSIS_ROOT / "unitcell_surface_deviation_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    row = next(item for item in rows if item["cell_id"] == CELL_ID)
    grid = {(int(item["row"]), int(item["column"])): item for item in rows}
    ct, target_mask = core.load_inputs(CT_ROOT)
    center, basis, frame = core._local_affine_frame(grid, row)
    context, cell_slices = core._sample_local_affine_context(
        ct,
        center,
        basis,
        CONTEXT_PADDING,
        through_padding_voxels=0,
    )
    block = context[cell_slices]
    _, otsu = core.segment_cell(block)
    resized_target = core._resize_mask(target_mask, block.shape) >= 0.5
    starts = initial_rotations()
    results: list[dict[str, object]] = []
    detailed_rows: list[dict[str, object]] = []

    for cut in CUTS:
        # Stage 1: find the most promising physical threshold independently
        # for each target phase using a short center-aligned ICP.
        candidates: dict[str, list[dict[str, object]]] = {
            "unshifted": [],
            "phase_correlated": [],
        }
        for threshold in threshold_candidates(block, resized_target, cut, otsu):
            for variant in candidates:
                prepared = masks_and_surfaces(
                    block, resized_target, float(threshold), cut, variant
                )
                if prepared is None:
                    continue
                coarse = register(
                    np.asarray(prepared["actual_points"]),
                    np.asarray(prepared["target_points_raw"]),
                    np.asarray(prepared["target_normals_raw"]),
                    np.eye(3),
                    iterations=14,
                )
                candidates[variant].append(
                    {
                        **prepared,
                        **coarse,
                        "threshold": float(threshold),
                        "target_variant": variant,
                    }
                )
        finalists = []
        for variant, trials in candidates.items():
            if trials:
                finalists.append(
                    min(trials, key=lambda item: float(item["bidirectional_mean_um"]))
                )
        if not finalists:
            raise RuntimeError(f"No plausible threshold at cut={cut}")

        # Stage 2: multi-start rotation and translation refinement for the
        # best threshold in each target-phase branch.
        refined: list[dict[str, object]] = []
        for finalist in finalists:
            for start_label, start_rotation in starts:
                fit = register(
                    np.asarray(finalist["actual_points"]),
                    np.asarray(finalist["target_points_raw"]),
                    np.asarray(finalist["target_normals_raw"]),
                    start_rotation,
                )
                trial = {
                    **finalist,
                    **fit,
                    "initial_rotation_label": start_label,
                }
                refined.append(trial)
                detailed_rows.append(
                    {
                        "cut_voxels": cut,
                        "target_variant": finalist["target_variant"],
                        "threshold_raw": finalist["threshold"],
                        "initial_rotation": start_label,
                        "total_rotation_deg": fit["rotation_deg"],
                        "translation_zyx_um": np.asarray(fit["translation"]),
                        "target_to_ct_mean_um": fit["target_to_ct_mean_um"],
                        "ct_to_target_mean_um": fit["ct_to_target_mean_um"],
                        "bidirectional_mean_um": fit["bidirectional_mean_um"],
                    }
                )
        best = min(refined, key=lambda item: float(item["bidirectional_mean_um"]))
        crop_shape = (
            block.shape[0],
            VALID_STOP - cut,
            block.shape[2],
        )
        context_points = context_surface_points(
            context,
            cell_slices,
            float(best["threshold"]),
            cut,
            crop_shape,
        )
        phase = np.asarray(best["phase_shift"], dtype=int)
        result = {
            **best,
            "cut_voxels": cut,
            "retained_thickness_voxels": VALID_STOP - cut,
            "selected_threshold_raw": float(best["threshold"]),
            "phase_shift": phase.tolist(),
            "context_points": context_points,
            "local_frame": frame,
        }
        results.append(result)
        print(
            f"cut={cut:2d}, retained={VALID_STOP-cut:2d}, "
            f"T={float(best['threshold']):.0f}, {best['target_variant']}, "
            f"{best['initial_rotation_label']}, total rotation={float(best['rotation_deg']):.1f} deg, "
            f"target->CT={float(best['target_to_ct_mean_um']):.1f} um, "
            f"CT->target={float(best['ct_to_target_mean_um']):.1f} um, "
            f"bi={float(best['bidirectional_mean_um']):.1f} um",
            flush=True,
        )

    best = min(results, key=lambda item: float(item["bidirectional_mean_um"]))
    sweep_csv = OUTPUT_ROOT / f"{CELL_ID}_rotation_translation_cut_sweep.csv"
    export_fields = (
        "cut_voxels",
        "retained_thickness_voxels",
        "selected_threshold_raw",
        "target_variant",
        "phase_shift",
        "initial_rotation_label",
        "rotation_deg",
        "translation",
        "measured_fraction",
        "target_fraction",
        "material_ratio",
        "target_to_ct_mean_um",
        "ct_to_target_mean_um",
        "bidirectional_mean_um",
        "chamfer_rms_um",
        "signed_ct_to_target_mean_um",
        "signed_ct_to_target_std_um",
        "ct_surface_within_92um",
        "target_surface_within_92um",
        "symmetric_geometric_r2",
    )
    with sweep_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=export_fields)
        writer.writeheader()
        for result in results:
            writer.writerow({key: csv_value(result[key]) for key in export_fields})
    detail_csv = OUTPUT_ROOT / f"{CELL_ID}_rotation_multistart_details.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detailed_rows[0]))
        writer.writeheader()
        writer.writerows(
            {key: csv_value(value) for key, value in detail.items()}
            for detail in detailed_rows
        )
    fit_png = OUTPUT_ROOT / f"{CELL_ID}_refined_fit_with_context.png"
    sweep_png = OUTPUT_ROOT / f"{CELL_ID}_missing_thickness_sweep.png"
    interactive = OUTPUT_ROOT / f"{CELL_ID}_refined_fit_interactive_3d.html"
    save_fit_plot(best, np.asarray(best["context_points"]), fit_png)
    save_sweep_plot(results, sweep_png)
    save_interactive(results, interactive)
    metadata = {
        "cell_id": CELL_ID,
        "cut_range_voxels_inclusive": [min(CUTS), max(CUTS)],
        "valid_stop_voxel": VALID_STOP,
        "thresholds": "10 material-fraction quantiles from 0.70x to 3.00x target plus Otsu, independently per cut",
        "target_phase_branches": ["unshifted", "phase_correlated"],
        "registration": "center translation plus 20 rotation starts, then robust rigid ICP at 80% inlier quantile",
        "context": "thresholded CT surface outside the cell's longitudinal/transverse bounds; excluded from fitting",
        "best": {
            key: csv_value(best[key])
            for key in export_fields
        },
        "outputs": {
            "sweep_csv": str(sweep_csv),
            "multistart_csv": str(detail_csv),
            "fit_png": str(fit_png),
            "sweep_png": str(sweep_png),
            "interactive_html": str(interactive),
        },
    }
    metadata_path = OUTPUT_ROOT / f"{CELL_ID}_refinement_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Best cut: {best['cut_voxels']} voxels")
    print(f"Sweep: {sweep_csv}")
    print(f"Fit figure: {fit_png}")
    print(f"Interactive: {interactive}")


if __name__ == "__main__":
    main()
