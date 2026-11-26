"""Fit all manual gyroid cells with yaw=90 symmetry and optimize shared faces.

The CT is thresholded and surfaced once.  Cell ownership uses half-open scanner
voxel boxes, so every in-plane surface point belongs to exactly one cell.  A
longitudinal boundary is shared by all five cells on either side; transverse
boundaries are shared by the adjacent pair in each row.  Boundary screening
uses one cached rotation start, followed by a five-start final registration.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import xs_ct_gyroid_allcell_protocol as protocol
import xs_ct_octet_unitcell_surface_deviation as core
from xs_ct_gyroid_cell_r06_c03_refine import (
    initial_rotations,
    register,
    rotation_angle_deg,
    rotation_matrix,
    subsample,
)

csv.field_size_limit(2_147_483_647)


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "ct_gyroid_skeleton_manual_16x5_protocol"
OUTPUT_ROOT = SOURCE_ROOT / "symmetry90_gapfree_boundary_protocol"
SOURCE_CSV = SOURCE_ROOT / "manual_centers_16x5.csv"
OLD_RESULTS_CSV = SOURCE_ROOT / "allcell_protocol_results.csv"
VOXEL_UM = 46.0
ROWS = 16
COLUMNS = 5
SEARCH_OFFSETS = (-6, -4, -2, -1, 0, 1, 2, 4, 6)
COARSE_ITERATIONS = 16
FINAL_ITERATIONS = 32
MAX_ALLOWED_CELL_WORSENING_UM = 0.5 * VOXEL_UM


def source_key(row: dict[str, object]) -> tuple[int, int]:
    return int(row["row"]), int(row["column"])


def initial_yaw90_starts() -> list[tuple[str, np.ndarray]]:
    return [
        (label, rotation)
        for label, rotation in initial_rotations()
        if label.startswith("yawY=+90,")
    ]


def global_surface_voxels(
    mask: np.ndarray, rows: dict[tuple[int, int], dict[str, object]]
) -> np.ndarray:
    z0 = max(0, min(int(row["z_start"]) for row in rows.values()) - 4)
    z1 = min(mask.shape[0], max(int(row["z_stop"]) for row in rows.values()) + 4)
    y0 = max(0, min(int(row["y_start"]) for row in rows.values()) - 2)
    y1 = min(mask.shape[1], max(int(row["y_stop"]) for row in rows.values()) + 4)
    x0 = max(0, min(int(row["x_start"]) for row in rows.values()) - 4)
    x1 = min(mask.shape[2], max(int(row["x_stop"]) for row in rows.values()) + 4)
    roi = mask[z0:z1, y0:y1, x0:x1]
    points, _ = core.surface_points(roi, 1.0)
    return points + (np.asarray(roi.shape) - 1.0) / 2.0 + np.asarray((z0, y0, x0))


def prepare_cell(
    ideal_target: np.ndarray,
    mask: np.ndarray,
    surface_voxels: np.ndarray,
    row: dict[str, object],
    cut: int,
) -> dict[str, object] | None:
    starts = np.asarray(
        (int(row["z_start"]), int(row["y_start"]), int(row["x_start"])),
        dtype=int,
    )
    stops = np.asarray(
        (int(row["z_stop"]), int(row["y_stop"]), int(row["x_stop"])),
        dtype=int,
    )
    shape = stops - starts
    if np.any(shape < 8) or cut >= shape[1] - 4:
        return None

    measured = mask[starts[0] : stops[0], starts[1] : stops[1], starts[2] : stops[2]].copy()
    reference = core._resize_mask(ideal_target, tuple(shape)) >= 0.5
    measured[:, :cut, :] = False
    reference[:, :cut, :] = False
    phase_limit = max(int(shape[0]) // 2, int(shape[2]) // 2)
    aligned, phase = core.translated_target_for_mask(
        reference,
        measured,
        max_shift=phase_limit,
        locked_axes=(1,),
        periodic_axes=(0, 2),
    )
    aligned[:, :cut, :] = False
    measured_crop = measured[:, cut:, :]
    aligned_crop = aligned[:, cut:, :]

    retained_start = starts.copy()
    retained_start[1] += cut
    retained_shape = stops - retained_start
    keep = np.all(surface_voxels >= retained_start, axis=1) & np.all(
        surface_voxels < stops, axis=1
    )
    absolute = surface_voxels[keep]
    local_center = retained_start + (retained_shape - 1.0) / 2.0
    actual = (absolute - local_center) * VOXEL_UM
    target, normals = core.surface_points(aligned_crop, VOXEL_UM)
    if len(actual) < 250 or len(target) < 250:
        return None

    measured_fraction = float(np.mean(measured_crop))
    target_fraction = float(np.mean(aligned_crop))
    return {
        "actual_points": actual,
        "actual_voxels_absolute": absolute,
        "target_points_raw": target,
        "target_normals_raw": normals,
        "phase_shift": np.asarray(phase, dtype=int),
        "material_ratio": measured_fraction / max(target_fraction, 1e-12),
        "ct_material_fraction": measured_fraction,
        "target_material_fraction": target_fraction,
        "retained_shape": retained_shape,
        "retained_start": retained_start,
    }


class Fitter:
    def __init__(
        self,
        ideal_target: np.ndarray,
        mask: np.ndarray,
        surface_voxels: np.ndarray,
        cuts: dict[str, int],
    ) -> None:
        self.ideal_target = ideal_target
        self.mask = mask
        self.surface_voxels = surface_voxels
        self.cuts = cuts
        self.cache: dict[tuple[object, ...], dict[str, object] | None] = {}
        self.starts = dict(initial_yaw90_starts())

    def fit(
        self,
        row: dict[str, object],
        labels: tuple[str, ...],
        iterations: int,
    ) -> dict[str, object] | None:
        cell_id = str(row["cell_id"])
        bounds = tuple(
            int(row[field])
            for field in ("z_start", "z_stop", "y_start", "y_stop", "x_start", "x_stop")
        )
        key = (cell_id, *bounds, self.cuts[cell_id], labels, iterations)
        if key in self.cache:
            return self.cache[key]
        prepared = prepare_cell(
            self.ideal_target,
            self.mask,
            self.surface_voxels,
            row,
            self.cuts[cell_id],
        )
        if prepared is None:
            self.cache[key] = None
            return None
        fits = []
        for label in labels:
            fit = register(
                np.asarray(prepared["actual_points"]),
                np.asarray(prepared["target_points_raw"]),
                np.asarray(prepared["target_normals_raw"]),
                self.starts[label],
                iterations=iterations,
            )
            residual = np.asarray(fit["rotation"]) @ rotation_matrix(1, 90.0).T
            fits.append(
                {
                    **prepared,
                    **fit,
                    "rotation_start": label,
                    "residual_rotation_after_symmetry_deg": rotation_angle_deg(residual),
                }
            )
        best = min(fits, key=lambda fit: float(fit["bidirectional_mean_um"]))
        self.cache[key] = best
        return best


def copy_grid(rows: dict[tuple[int, int], dict[str, object]]) -> dict[tuple[int, int], dict[str, object]]:
    return {key: dict(row) for key, row in rows.items()}


def mean_metrics(fits: list[dict[str, object] | None]) -> dict[str, float]:
    if any(fit is None for fit in fits):
        return {"ct_to_target": np.inf, "target_to_ct": np.inf, "bidirectional": np.inf}
    good = [fit for fit in fits if fit is not None]
    return {
        "ct_to_target": float(np.mean([fit["ct_to_target_mean_um"] for fit in good])),
        "target_to_ct": float(np.mean([fit["target_to_ct_mean_um"] for fit in good])),
        "bidirectional": float(np.mean([fit["bidirectional_mean_um"] for fit in good])),
    }


def screen_edge(
    fitter: Fitter,
    rows: dict[tuple[int, int], dict[str, object]],
    affected: list[tuple[int, int]],
    apply_position,
    current_position: int,
    best_labels: dict[str, str],
    edge_kind: str,
    edge_id: str,
) -> tuple[dict[tuple[int, int], dict[str, object]], list[dict[str, object]], dict[str, object]]:
    labels = {
        key: (best_labels[str(rows[key]["cell_id"])],)
        for key in affected
    }
    candidates = []
    for offset in SEARCH_OFFSETS:
        position = current_position + offset
        trial = copy_grid(rows)
        if not apply_position(trial, position):
            continue
        fits = [fitter.fit(trial[key], labels[key], COARSE_ITERATIONS) for key in affected]
        metrics = mean_metrics(fits)
        candidates.append((offset, position, trial, fits, metrics))

    baseline = next(item for item in candidates if item[0] == 0)
    baseline_values = [
        float(fit["bidirectional_mean_um"]) if fit is not None else np.inf
        for fit in baseline[3]
    ]
    eligible = []
    for candidate in candidates:
        values = [
            float(fit["bidirectional_mean_um"]) if fit is not None else np.inf
            for fit in candidate[3]
        ]
        max_worsening = float(np.max(np.asarray(values) - np.asarray(baseline_values)))
        if (
            candidate[4]["bidirectional"] < baseline[4]["bidirectional"]
            and max_worsening <= MAX_ALLOWED_CELL_WORSENING_UM
        ):
            eligible.append(candidate)
    selected = (
        min(eligible, key=lambda item: item[4]["bidirectional"])
        if eligible
        else baseline
    )

    history = []
    for offset, position, _, fits, metrics in candidates:
        record: dict[str, object] = {
            "edge_kind": edge_kind,
            "edge_id": edge_id,
            "initial_position_scanner_voxel": current_position,
            "candidate_position_scanner_voxel": position,
            "shift_voxels": offset,
            "gap_voxels": 0,
            "overlap_voxels": 0,
            "affected_cells": ";".join(str(rows[key]["cell_id"]) for key in affected),
            "mean_ct_to_target_um": metrics["ct_to_target"],
            "mean_target_to_ct_um": metrics["target_to_ct"],
            "mean_bidirectional_um": metrics["bidirectional"],
            "selected": offset == selected[0],
        }
        for metric, field in (
            ("ct_to_target", "ct_to_target_mean_um"),
            ("target_to_ct", "target_to_ct_mean_um"),
            ("bidirectional", "bidirectional_mean_um"),
        ):
            before = [float(fit[field]) for fit in baseline[3] if fit is not None]
            after = [float(fit[field]) for fit in fits if fit is not None]
            record[f"cells_improved_{metric}"] = int(
                sum(a < b for a, b in zip(after, before))
            )
        history.append(record)

    decision = {
        "edge_kind": edge_kind,
        "edge_id": edge_id,
        "old_position": current_position,
        "new_position": selected[1],
        "shift_voxels": selected[0],
        "mean_bidirectional_before_um": baseline[4]["bidirectional"],
        "mean_bidirectional_after_um": selected[4]["bidirectional"],
        "affected_cells": [str(rows[key]["cell_id"]) for key in affected],
    }
    return selected[2], history, decision


def classify(fit: dict[str, object], cut: int) -> tuple[str, str]:
    q = protocol.QC
    reasons = []
    ratio = float(fit["material_ratio"])
    if not q["material_ratio_min"] <= ratio <= q["material_ratio_max"]:
        reasons.append("material_ratio_outside_0.70_to_3.00")
    if cut == max(protocol.CUT_CANDIDATES):
        reasons.append("thickness_cut_at_screening_limit")
    if float(fit["residual_rotation_after_symmetry_deg"]) > q["rotation_deg_max"]:
        reasons.append("residual_rotation_above_20deg")
    if float(fit["symmetric_geometric_r2"]) < q["symmetric_geometric_r2_min"]:
        reasons.append("r2_below_0.88")
    if float(fit["target_to_ct_mean_um"]) > q["target_to_ct_mean_um_max"]:
        reasons.append("target_to_ct_above_145um")
    if float(fit["ct_to_target_mean_um"]) > q["ct_to_target_mean_um_max"]:
        reasons.append("ct_to_target_above_270um")
    if float(fit["bidirectional_mean_um"]) > q["bidirectional_mean_um_max"]:
        reasons.append("bidirectional_above_185um")
    if float(fit["target_surface_within_92um"]) < q["target_surface_within_92um_min"]:
        reasons.append("target_coverage_below_0.45")
    if float(fit["ct_surface_within_92um"]) < q["ct_surface_within_92um_min"]:
        reasons.append("ct_coverage_below_0.20")
    if not reasons:
        return "accepted", ""
    severe = {"residual_rotation_above_20deg", "r2_below_0.88"}
    status = "rejected" if severe.intersection(reasons) or len(reasons) >= 4 else "review"
    return status, ";".join(reasons)


def save_interactive(
    destination: Path,
    rows: dict[tuple[int, int], dict[str, object]],
    fits: dict[str, dict[str, object]],
    surface_voxels: np.ndarray,
    result_rows: list[dict[str, object]],
) -> None:
    result_by_id = {str(row["cell_id"]): row for row in result_rows}
    payload = []
    for key in sorted(rows):
        row = rows[key]
        cell_id = str(row["cell_id"])
        fit = fits[cell_id]
        retained_start = np.asarray(fit["retained_start"], dtype=float)
        retained_shape = np.asarray(fit["retained_shape"], dtype=float)
        center = retained_start + (retained_shape - 1.0) / 2.0
        low = retained_start - np.asarray((5, 0, 5))
        high = retained_start + retained_shape + np.asarray((5, 0, 5))
        keep = np.all(surface_voxels >= low, axis=1) & np.all(surface_voxels < high, axis=1)
        inside = np.all(surface_voxels >= retained_start, axis=1) & np.all(
            surface_voxels < retained_start + retained_shape, axis=1
        )
        context = (surface_voxels[keep & ~inside] - center) * VOXEL_UM
        actual = subsample(np.asarray(fit["actual_points"]), 1800)
        target = subsample(np.asarray(fit["target_points"]), 1800)
        context = subsample(context, 1300)
        result = result_by_id[cell_id]
        payload.append(
            {
                "id": cell_id,
                "status": result["status"],
                "reason": result["rejection_reasons"],
                "cut": int(result["cut_voxels"]),
                "ct_to_target": float(result["ct_to_target_mean_um"]),
                "target_to_ct": float(result["target_to_ct_mean_um"]),
                "bidirectional": float(result["bidirectional_mean_um"]),
                "r2": float(result["symmetric_geometric_r2"]),
                "residual_rotation": float(result["residual_rotation_after_symmetry_deg"]),
                "ct": actual[:, [2, 1, 0]].round(2).tolist(),
                "target": target[:, [2, 1, 0]].round(2).tolist(),
                "context": context[:, [2, 1, 0]].round(2).tolist(),
            }
        )
    data = json.dumps(payload, separators=(",", ":"))
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Gyroid 90-degree symmetry gap-free fits</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Gyroid 16×5 · yaw 90° · gap-free boundaries</b><select id='cell'></select><label><input id='context' type='checkbox' checked> gray context CT</label><span id='stats'></span></header><div id='plot'></div><script>const cells={data};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`${{c.id}} (${{c.status}})`;picker.appendChild(o)}});function tr(p,n,c,s,o){{return{{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}}}}}}function render(){{const c=cells[+picker.value],t=[];if(document.getElementById('context').checked)t.push(tr(c.context,'context CT','#7b7b7b',1.3,.22));t.push(tr(c.ct,'owned CT','#00ccec',2,.50),tr(c.target,'fitted target','#ff8c00',2,.50));document.getElementById('stats').textContent=`${{c.status}} | CT→T ${{c.ct_to_target.toFixed(1)}} µm | T→CT ${{c.target_to_ct.toFixed(1)}} µm | bi ${{c.bidirectional.toFixed(1)}} µm | R² ${{c.r2.toFixed(3)}} | residual rotation ${{c.residual_rotation.toFixed(1)}}° | cut ${{c.cut}}`;Plotly.react('plot',t,{{margin:{{l:0,r:0,t:0,b:0}},paper_bgcolor:'#11151a',font:{{color:'#eee'}},scene:{{aspectmode:'data',dragmode:'orbit',xaxis:{{title:'z / transverse (µm)'}},yaxis:{{title:'rho / thickness (µm)'}},zaxis:{{title:'l / longitudinal (µm)'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;document.getElementById('context').onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with SOURCE_CSV.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != ROWS * COLUMNS:
        raise RuntimeError(f"Expected {ROWS*COLUMNS} manual cells, found {len(source_rows)}")
    rows: dict[tuple[int, int], dict[str, object]] = {
        source_key(row): dict(row) for row in source_rows
    }
    with OLD_RESULTS_CSV.open(newline="", encoding="utf-8") as stream:
        cuts = {row["cell_id"]: int(row["cut_voxels"]) for row in csv.DictReader(stream)}

    ct, ideal_target = core.load_inputs(protocol.CT_ROOT)
    mask = protocol.fixed_threshold_mask(ct)
    surface_voxels = global_surface_voxels(mask, rows)
    fitter = Fitter(ideal_target, mask, surface_voxels, cuts)
    full_labels = tuple(label for label, _ in initial_yaw90_starts())

    print(f"Global CT surface: {len(surface_voxels)} points", flush=True)
    baseline_fits: dict[str, dict[str, object]] = {}
    best_labels: dict[str, str] = {}
    for index, key in enumerate(sorted(rows), 1):
        cell_id = str(rows[key]["cell_id"])
        fit = fitter.fit(rows[key], full_labels, FINAL_ITERATIONS)
        if fit is None:
            raise RuntimeError(f"Baseline fit failed for {cell_id}")
        baseline_fits[cell_id] = fit
        best_labels[cell_id] = str(fit["rotation_start"])
        print(
            f"baseline {index:02d}/{ROWS*COLUMNS}: {cell_id} bi={fit['bidirectional_mean_um']:.1f} um",
            flush=True,
        )

    history: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []

    # Scanner Z corresponds approximately to physical l.  One common boundary
    # is moved across all columns so the row strips remain a complete tiling.
    for r in range(ROWS - 1):
        affected = [(r, c) for c in range(COLUMNS)] + [
            (r + 1, c) for c in range(COLUMNS)
        ]
        current = int(rows[(r, 0)]["z_stop"])

        def apply_l(trial, position, row=r):
            if any(
                position - int(trial[(row, c)]["z_start"]) < 35
                or int(trial[(row + 1, c)]["z_stop"]) - position < 35
                for c in range(COLUMNS)
            ):
                return False
            for c in range(COLUMNS):
                trial[(row, c)]["z_stop"] = position
                trial[(row + 1, c)]["z_start"] = position
            return True

        rows, edge_history, decision = screen_edge(
            fitter, rows, affected, apply_l, current, best_labels,
            "longitudinal_l", f"between_rows_{r:02d}_{r+1:02d}",
        )
        history.extend(edge_history)
        decisions.append(decision)
        print(
            f"l boundary {r:02d}/{r+1:02d}: {decision['shift_voxels']:+d} vox, "
            f"bi {decision['mean_bidirectional_before_um']:.1f}->"
            f"{decision['mean_bidirectional_after_um']:.1f} um",
            flush=True,
        )

    # Scanner X corresponds approximately to physical z.  Each edge is shared
    # by exactly two adjacent cells within its already gap-free row strip.
    for r in range(ROWS):
        for c in range(COLUMNS - 1):
            affected = [(r, c), (r, c + 1)]
            current = int(rows[(r, c)]["x_stop"])

            def apply_z(trial, position, row=r, column=c):
                if (
                    position - int(trial[(row, column)]["x_start"]) < 35
                    or int(trial[(row, column + 1)]["x_stop"]) - position < 35
                ):
                    return False
                trial[(row, column)]["x_stop"] = position
                trial[(row, column + 1)]["x_start"] = position
                return True

            rows, edge_history, decision = screen_edge(
                fitter, rows, affected, apply_z, current, best_labels,
                "transverse_z", f"row_{r:02d}_between_cols_{c:02d}_{c+1:02d}",
            )
            history.extend(edge_history)
            decisions.append(decision)
            print(
                f"z boundary r{r:02d} c{c:02d}/{c+1:02d}: "
                f"{decision['shift_voxels']:+d} vox, bi "
                f"{decision['mean_bidirectional_before_um']:.1f}->"
                f"{decision['mean_bidirectional_after_um']:.1f} um",
                flush=True,
            )

    final_fits: dict[str, dict[str, object]] = {}
    result_rows: list[dict[str, object]] = []
    for index, key in enumerate(sorted(rows), 1):
        row = rows[key]
        cell_id = str(row["cell_id"])
        fit = fitter.fit(row, full_labels, FINAL_ITERATIONS)
        if fit is None:
            raise RuntimeError(f"Final fit failed for {cell_id}")
        final_fits[cell_id] = fit
        status, reasons = classify(fit, cuts[cell_id])
        result = {
            "cell_id": cell_id,
            "row": key[0],
            "column": key[1],
            "status": status,
            "rejection_reasons": reasons,
            "z_start_scanner_approx_l": int(row["z_start"]),
            "z_stop_scanner_approx_l": int(row["z_stop"]),
            "x_start_scanner_approx_z": int(row["x_start"]),
            "x_stop_scanner_approx_z": int(row["x_stop"]),
            "cut_voxels": cuts[cell_id],
            "rotation_start": fit["rotation_start"],
            "residual_rotation_after_symmetry_deg": fit["residual_rotation_after_symmetry_deg"],
            "ct_to_target_mean_um": fit["ct_to_target_mean_um"],
            "target_to_ct_mean_um": fit["target_to_ct_mean_um"],
            "bidirectional_mean_um": fit["bidirectional_mean_um"],
            "chamfer_rms_um": fit["chamfer_rms_um"],
            "ct_surface_within_92um": fit["ct_surface_within_92um"],
            "target_surface_within_92um": fit["target_surface_within_92um"],
            "symmetric_geometric_r2": fit["symmetric_geometric_r2"],
            "material_ratio": fit["material_ratio"],
            "phase_shift": json.dumps(np.asarray(fit["phase_shift"], dtype=int).tolist()),
        }
        result_rows.append(result)
        print(
            f"final {index:02d}/{ROWS*COLUMNS}: {cell_id} {status} "
            f"bi={fit['bidirectional_mean_um']:.1f} um",
            flush=True,
        )

    results_csv = OUTPUT_ROOT / "allcell_symmetry90_gapfree_results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    history_csv = OUTPUT_ROOT / "shared_boundary_screen.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    decision_csv = OUTPUT_ROOT / "shared_boundary_decisions.csv"
    with decision_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)

    arrays = {
        field: np.full((ROWS, COLUMNS), np.nan)
        for field in ("ct_to_target_mean_um", "target_to_ct_mean_um", "bidirectional_mean_um")
    }
    status_map = np.zeros((ROWS, COLUMNS))
    status_value = {"accepted": 2, "review": 1, "rejected": 0}
    for row in result_rows:
        r, c = int(row["row"]), int(row["column"])
        for field in arrays:
            arrays[field][r, c] = float(row[field])
        status_map[r, c] = status_value[str(row["status"])]
    fig, axes = plt.subplots(1, 4, figsize=(19, 8), constrained_layout=True)
    for axis, (field, values) in zip(axes[:3], arrays.items()):
        image = axis.imshow(values, cmap="magma", aspect="auto")
        for r in range(ROWS):
            for c in range(COLUMNS):
                axis.text(c, r, f"{values[r,c]:.0f}", ha="center", va="center", color="white", fontsize=7)
        axis.set_title(field.replace("_mean_um", "").replace("_", " ") + " (µm)")
        axis.set_xlabel("column / transverse z")
        axis.set_ylabel("row / longitudinal l")
        fig.colorbar(image, ax=axis, shrink=0.7)
    from matplotlib.colors import ListedColormap
    axes[3].imshow(status_map, cmap=ListedColormap(["#c0392b", "#d99a2b", "#2e9d57"]), vmin=0, vmax=2, aspect="auto")
    status_letter = {"accepted": "A", "review": "R", "rejected": "X"}
    for r in range(ROWS):
        for c in range(COLUMNS):
            axes[3].text(c, r, status_letter[result_rows[r*COLUMNS+c]["status"]], ha="center", va="center", color="white", fontsize=8)
    axes[3].set_title("QC: A accepted, R review, X rejected")
    axes[3].set_xlabel("column / transverse z")
    axes[3].set_ylabel("row / longitudinal l")
    overview = OUTPUT_ROOT / "allcell_symmetry90_gapfree_overview.png"
    fig.suptitle("Gyroid skeleton: 90° symmetry with conserved shared boundaries")
    fig.savefig(overview, dpi=220, bbox_inches="tight")
    plt.close(fig)

    interactive = OUTPUT_ROOT / "allcell_symmetry90_gapfree_interactive_3d.html"
    save_interactive(interactive, rows, final_fits, surface_voxels, result_rows)
    counts = Counter(str(row["status"]) for row in result_rows)
    summary = {
        "dataset": protocol.CT_ROOT.name,
        "cells": len(result_rows),
        "grid": [ROWS, 1, COLUMNS],
        "axis_mapping": {
            "scanner_Z_array_axis_0": "approximately physical l / longitudinal",
            "scanner_Y_array_axis_1": "approximately physical rho / thickness",
            "scanner_X_array_axis_2": "approximately physical z / transverse",
        },
        "segmentation": {"fixed_raw_threshold": protocol.FIXED_RAW_THRESHOLD},
        "registration": {"allowed_symmetry_yaw_deg": 90, "final_small_tilt_starts": list(full_labels)},
        "boundary_protocol": {
            "search_offsets_voxels": list(SEARCH_OFFSETS),
            "ownership": "half-open boxes; every CT surface point has one owner; gap=overlap=0",
            "selection": "minimum affected-cell mean bidirectional SD with per-cell worsening capped at 23 um",
            "longitudinal_edges_screened": ROWS - 1,
            "transverse_edges_screened": ROWS * (COLUMNS - 1),
            "total_edges_screened": len(decisions),
            "edges_moved": int(sum(int(row["shift_voxels"]) != 0 for row in decisions)),
        },
        "status_counts": dict(counts),
        "mean_surface_deviation_um": {
            field: float(np.mean([float(row[field]) for row in result_rows]))
            for field in ("ct_to_target_mean_um", "target_to_ct_mean_um", "bidirectional_mean_um")
        },
        "outputs": {
            "results_csv": str(results_csv),
            "boundary_screen_csv": str(history_csv),
            "boundary_decisions_csv": str(decision_csv),
            "overview_png": str(overview),
            "interactive_3d": str(interactive),
        },
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
