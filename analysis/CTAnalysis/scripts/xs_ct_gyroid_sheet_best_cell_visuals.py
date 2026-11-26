"""Publication-style CT/target alignment visuals for three representative gyroid-sheet cells."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import representative_rows

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_sheet_23x4"
OUT = ROOT / "representative_cell_alignment_visuals"
RESULTS = ROOT / "final_gyroid_sheet_cell_surface_deviation.csv"
MAPS = ROOT / "final_gyroid_sheet_pointmaps_and_field.npz"
DISTANCES = ROOT / "final_gyroid_sheet_surface_deviation_distributions_um.npz"
VOXEL_UM = 46.0
CT_COLOR = "#00A8C6"
TARGET_COLOR = "#D946C5"
CELL = ""


def sample_ids(length: int, maximum: int) -> np.ndarray:
    if length <= maximum:
        return np.arange(length)
    return np.linspace(0, length - 1, maximum, dtype=int)


def local_cell_basis(grid: np.ndarray, row: int, column: int) -> np.ndarray:
    """Orthonormal scanner-to-local basis with columns l, rho, and z."""
    if row == 0:
        dl = grid[1, column] - grid[0, column]
    elif row == len(grid) - 1:
        dl = grid[-1, column] - grid[-2, column]
    else:
        dl = 0.5 * (grid[row + 1, column] - grid[row - 1, column])
    if column == 0:
        dz = grid[row, 1] - grid[row, 0]
    elif column == grid.shape[1] - 1:
        dz = grid[row, -1] - grid[row, -2]
    else:
        dz = 0.5 * (grid[row, column + 1] - grid[row, column - 1])
    l_axis = np.asarray((dl[0], 0.0, dl[1]), dtype=float)
    z_axis = np.asarray((dz[0], 0.0, dz[1]), dtype=float)
    l_axis /= np.linalg.norm(l_axis)
    z_axis -= np.dot(z_axis, l_axis) * l_axis
    z_axis /= np.linalg.norm(z_axis)
    rho_axis = np.asarray((0.0, 1.0, 0.0))
    return np.column_stack((l_axis, rho_axis, z_axis))


def set_equal_3d(axis, limits: tuple[np.ndarray, np.ndarray]) -> None:
    low, high = limits
    center = 0.5 * (low + high)
    radius = 0.53 * float(np.max(high - low))
    # Display axes are transverse z, longitudinal l, and thickness rho.
    axis.set_xlim(center[2] - radius, center[2] + radius)
    axis.set_ylim(center[0] - radius, center[0] + radius)
    axis.set_zlim(center[1] - radius, center[1] + radius)
    axis.set_box_aspect((1, 1, 1))


def style_3d(axis) -> None:
    axis.view_init(elev=24, azim=-52)
    axis.set_xlabel("Transverse z (um)")
    axis.set_ylabel("Longitudinal l (um)")
    axis.set_zlabel("Thickness rho (um)")
    axis.tick_params(labelsize=7)
    axis.grid(True, alpha=0.22)


def metric_text(row: dict[str, str]) -> str:
    return (
        f"{CELL}: CT to target {float(row['ct_to_target_mean_um']):.1f} um; "
        f"target to CT {float(row['target_to_ct_mean_um']):.1f} um; "
        f"bidirectional {float(row['bidirectional_mean_um']):.1f} um; "
        f"R2 = {float(row['symmetric_geometric_r2']):.3f}"
    )


def three_way_isometric(actual: np.ndarray, target: np.ndarray, context: np.ndarray, row: dict[str, str]) -> Path:
    a, t = actual[sample_ids(len(actual), 5500)], target[sample_ids(len(target), 5500)]
    ctx = context[sample_ids(len(context), 4200)]
    limits = (np.min(np.vstack((a, t, ctx)), axis=0), np.max(np.vstack((a, t, ctx)), axis=0))
    fig = plt.figure(figsize=(17, 6.2), constrained_layout=True)
    panels = (("CT surface", True, False), ("Ideal target after fit", False, True), ("CT/target overlay", True, True))
    for index, (title, show_a, show_t) in enumerate(panels, start=1):
        axis = fig.add_subplot(1, 3, index, projection="3d")
        if show_a:
            axis.scatter(ctx[:, 2], ctx[:, 0], ctx[:, 1], s=1.1, c="#777777", alpha=0.12, depthshade=False, label="neighbor CT context")
        if show_a:
            axis.scatter(a[:, 2], a[:, 0], a[:, 1], s=1.6, c=CT_COLOR, alpha=0.48, depthshade=False, label="owned CT")
        if show_t:
            axis.scatter(t[:, 2], t[:, 0], t[:, 1], s=1.6, c=TARGET_COLOR, alpha=0.42, depthshade=False, label="target")
        style_3d(axis)
        set_equal_3d(axis, limits)
        axis.set_title(title, fontsize=12)
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Representative-cell isometric alignment\n" + metric_text(row), fontsize=14)
    destination = OUT / "01_isometric_ct_target_overlay.png"
    fig.savefig(destination, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return destination


def orthographic_projections(actual: np.ndarray, target: np.ndarray, context: np.ndarray, row: dict[str, str]) -> Path:
    a, t = actual[sample_ids(len(actual), 10000)], target[sample_ids(len(target), 10000)]
    ctx = context[sample_ids(len(context), 9000)]
    projections = (
        (2, 0, "Transverse z (um)", "Longitudinal l (um)", "Through-thickness projection"),
        (1, 0, "Thickness rho (um)", "Longitudinal l (um)", "Transverse projection"),
        (2, 1, "Transverse z (um)", "Thickness rho (um)", "Longitudinal projection"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
    for axis, (horizontal, vertical, xlabel, ylabel, title) in zip(axes, projections):
        axis.scatter(ctx[:, horizontal], ctx[:, vertical], s=1.0, c="#777777", alpha=0.09, rasterized=True, label="neighbor CT context")
        axis.scatter(a[:, horizontal], a[:, vertical], s=1.5, c=CT_COLOR, alpha=0.32, rasterized=True, label="owned CT")
        axis.scatter(t[:, horizontal], t[:, vertical], s=1.5, c=TARGET_COLOR, alpha=0.25, rasterized=True, label="target")
        axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.18)
        axis.legend(frameon=False, markerscale=4)
    fig.suptitle("Local-cell-frame orthographic surface projections\n" + metric_text(row), fontsize=14)
    destination = OUT / "02_orthographic_projection_overlays.png"
    fig.savefig(destination, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return destination


def distance_colored(
    actual: np.ndarray,
    target: np.ndarray,
    context: np.ndarray,
    unsigned: np.ndarray,
    signed: np.ndarray,
    row: dict[str, str],
) -> Path:
    ids = sample_ids(len(actual), 9000)
    a = actual[ids]
    t = target[sample_ids(len(target), 4500)]
    ctx = context[sample_ids(len(context), 3500)]
    limits = (np.min(np.vstack((a, t, ctx)), axis=0), np.max(np.vstack((a, t, ctx)), axis=0))
    upper = float(np.percentile(unsigned, 95))
    signed_bound = float(np.percentile(np.abs(signed), 97.5))
    fig = plt.figure(figsize=(13, 6.3), constrained_layout=True)
    configurations = (
        ("Unsigned CT to target SD", unsigned[ids], "turbo", 0.0, upper, "Unsigned SD (um)"),
        ("Signed CT to target SD", signed[ids], "coolwarm", -signed_bound, signed_bound, "Signed SD (um)"),
    )
    for panel, (title, values, cmap, low, high, label) in enumerate(configurations, start=1):
        axis = fig.add_subplot(1, 2, panel, projection="3d")
        axis.scatter(ctx[:, 2], ctx[:, 0], ctx[:, 1], s=0.8, c="#777777", alpha=0.08, depthshade=False)
        axis.scatter(t[:, 2], t[:, 0], t[:, 1], s=0.9, c="#777777", alpha=0.10, depthshade=False)
        artist = axis.scatter(a[:, 2], a[:, 0], a[:, 1], s=2.0, c=values, cmap=cmap, vmin=low, vmax=high, alpha=0.72, depthshade=False)
        style_3d(axis)
        set_equal_3d(axis, limits)
        axis.set_title(title)
        colorbar = fig.colorbar(artist, ax=axis, shrink=0.62, pad=0.03)
        colorbar.set_label(label)
    fig.suptitle("Spatial distribution of alignment error\n" + metric_text(row), fontsize=14)
    destination = OUT / "03_distance_colored_ct_surface.png"
    fig.savefig(destination, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return destination


def thin_slab_sections(actual: np.ndarray, target: np.ndarray, context: np.ndarray, row: dict[str, str]) -> Path:
    centers = np.median(target, axis=0)
    half_width = 2.0 * VOXEL_UM
    configurations = (
        (1, 2, 0, "Transverse z (um)", "Longitudinal l (um)", "rho-centered slab"),
        (2, 1, 0, "Thickness rho (um)", "Longitudinal l (um)", "z-centered slab"),
        (0, 2, 1, "Transverse z (um)", "Thickness rho (um)", "l-centered slab"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
    for axis, (normal, horizontal, vertical, xlabel, ylabel, title) in zip(axes, configurations):
        keep_a = np.abs(actual[:, normal] - centers[normal]) <= half_width
        keep_t = np.abs(target[:, normal] - centers[normal]) <= half_width
        keep_c = np.abs(context[:, normal] - centers[normal]) <= half_width
        axis.scatter(context[keep_c, horizontal], context[keep_c, vertical], s=2.0, c="#777777", alpha=0.12, label="neighbor CT context")
        axis.scatter(actual[keep_a, horizontal], actual[keep_a, vertical], s=4.0, c=CT_COLOR, alpha=0.55, label="owned CT")
        axis.scatter(target[keep_t, horizontal], target[keep_t, vertical], s=4.0, c=TARGET_COLOR, alpha=0.50, label="target")
        axis.set(title=f"{title} (+/- {half_width:.0f} um)", xlabel=xlabel, ylabel=ylabel)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.18)
        axis.legend(frameon=False)
    fig.suptitle("Matched local-cell-frame thin-slab cross-sections\n" + metric_text(row), fontsize=14)
    destination = OUT / "04_thin_slab_cross_sections.png"
    fig.savefig(destination, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return destination


def interactive(actual: np.ndarray, target: np.ndarray, context: np.ndarray, unsigned: np.ndarray, signed: np.ndarray, row: dict[str, str]) -> Path:
    ai = sample_ids(len(actual), 9000)
    ti = sample_ids(len(target), 6500)
    center = np.mean(target, axis=0)
    # Plotly axes: transverse z, thickness rho, longitudinal l.
    def pts(values: np.ndarray) -> list[list[float]]:
        return np.round((values - center)[:, [2, 1, 0]], 1).tolist()
    payload = {
        "ct": pts(actual[ai]),
        "target": pts(target[ti]),
        "context": pts(context[sample_ids(len(context), 7000)]),
        "unsigned": np.round(unsigned[ai], 1).tolist(),
        "signed": np.round(signed[ai], 1).tolist(),
        "metrics": row,
    }
    data = json.dumps(payload, separators=(",", ":"))
    destination = OUT / "05_representative_cell_alignment_interactive_3d.html"
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#111;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#222;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>{CELL} reader alignment viewer</b><select id='mode'><option value='overlay'>CT/target overlay</option><option value='unsigned'>CT colored by unsigned SD</option><option value='signed'>CT colored by signed SD</option></select><label><input id='ctx' type='checkbox' checked> neighbor CT context</label><span>CT→T {float(row['ct_to_target_mean_um']):.1f} · T→CT {float(row['target_to_ct_mean_um']):.1f} · bi {float(row['bidirectional_mean_um']):.1f} um · R² {float(row['symmetric_geometric_r2']):.3f}</span></header><div id='plot'></div><script>const d={data};function trace(a,n,c,o,s,vals,scale,low,high){{let m={{size:s,color:vals||c,opacity:o}};if(vals){{m.colorscale=scale;m.cmin=low;m.cmax=high;m.colorbar={{title:n+' (um)'}}}}return{{type:'scatter3d',mode:'markers',name:n,x:a.map(q=>q[0]),y:a.map(q=>q[1]),z:a.map(q=>q[2]),marker:m}}}}function draw(){{let mode=document.getElementById('mode').value,q=[trace(d.target,'target','{TARGET_COLOR}',.42,1.7)];if(document.getElementById('ctx').checked)q.unshift(trace(d.context,'neighbor CT context','#888888',.14,1.2));if(mode==='overlay')q.unshift(trace(d.ct,'owned CT','{CT_COLOR}',.55,1.8));else if(mode==='unsigned'){{let hi=[...d.unsigned].sort((a,b)=>a-b)[Math.floor(.95*d.unsigned.length)];q.unshift(trace(d.ct,'unsigned SD',null,.78,2,d.unsigned,'Turbo',0,hi))}}else{{let a=d.signed.map(Math.abs).sort((a,b)=>a-b),hi=a[Math.floor(.975*a.length)];q.unshift(trace(d.ct,'signed SD',null,.78,2,d.signed,'RdBu',-hi,hi))}}Plotly.react('plot',q,{{paper_bgcolor:'#111',font:{{color:'#eee'}},margin:{{l:0,r:0,t:0,b:0}},scene:{{aspectmode:'data',xaxis:{{title:'transverse z (um)'}},yaxis:{{title:'thickness rho (um)'}},zaxis:{{title:'longitudinal l (um)'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}document.getElementById('mode').onchange=draw;document.getElementById('ctx').onchange=draw;draw();</script></body></html>""",
        encoding="utf-8",
    )
    return destination


def generate_cell_visuals(
    selected: dict[str, str],
    role: str,
    maps: np.lib.npyio.NpzFile,
    distances: np.lib.npyio.NpzFile,
) -> list[Path]:
    global CELL, OUT
    CELL = selected["cell_id"]
    OUT = ROOT / "representative_cell_alignment_visuals" / f"{role}_{CELL}"
    OUT.mkdir(parents=True, exist_ok=True)
    actual = maps["actual_points"][maps["actual_labels"] == CELL] * VOXEL_UM
    target = maps["target_overlap_points"][maps["target_overlap_labels"] == CELL] * VOXEL_UM
    parts = CELL.split("_")
    row_index, column_index = int(parts[1][1:]), int(parts[2][1:])
    context_keys = [
        f"cell_r{r:02d}_c{c:02d}"
        for r in range(max(0, row_index - 1), min(len(maps["lattice_grid_zx"]), row_index + 2))
        for c in range(max(0, column_index - 1), min(4, column_index + 2))
        if (r, c) != (row_index, column_index)
    ]
    context = maps["actual_points"][np.isin(maps["actual_labels"], context_keys)] * VOXEL_UM
    target_low, target_high = np.min(target, axis=0), np.max(target, axis=0)
    padding = 0.22 * (target_high - target_low)
    context = context[np.all((context >= target_low - padding) & (context <= target_high + padding), axis=1)]
    origin = np.mean(target, axis=0)
    actual, target, context = actual - origin, target - origin, context - origin
    basis = local_cell_basis(maps["lattice_grid_zx"], row_index, column_index)
    local_actual, local_target, local_context = actual @ basis, target @ basis, context @ basis
    unsigned = distances[f"{CELL}_ct_to_target_um"]
    signed = distances[f"{CELL}_signed_ct_to_target_um"]
    if len(actual) != len(unsigned) or len(actual) != len(signed):
        raise RuntimeError(f"Saved CT points and SD arrays are not index-aligned for {CELL}")
    outputs = [
        three_way_isometric(actual, target, context, selected),
        orthographic_projections(local_actual, local_target, local_context, selected),
        distance_colored(actual, target, context, unsigned, signed, selected),
        thin_slab_sections(local_actual, local_target, local_context, selected),
        interactive(actual, target, context, unsigned, signed, selected),
    ]
    (OUT / "README.md").write_text(
        f"# {role.replace('_', ' ').title()} representative: {CELL}\n\n"
        + metric_text(selected)
        + "\n\nCyan is owned CT, magenta is the fitted target, and light gray is "
        "neighbor-halo CT context.\n\n"
        + "\n".join(f"- {path.name}" for path in outputs)
        + "\n",
        encoding="utf-8",
    )
    return outputs


def main() -> None:
    global OUT
    with RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    representatives = representative_rows(ROOT.name, rows)
    maps = np.load(MAPS)
    distances = np.load(DISTANCES)
    records = []
    for role, selected in representatives:
        outputs = generate_cell_visuals(selected, role, maps, distances)
        records.append(
            {
                "role": role,
                "cell_id": selected["cell_id"],
                "diagnostic_status": selected["diagnostic_status"],
                "ct_to_target_mean_um": selected["ct_to_target_mean_um"],
                "target_to_ct_mean_um": selected["target_to_ct_mean_um"],
                "bidirectional_mean_um": selected["bidirectional_mean_um"],
                "symmetric_geometric_r2": selected["symmetric_geometric_r2"],
                "folder": str(outputs[0].parent),
            }
        )
        print(role, metric_text(selected))
    OUT = ROOT / "representative_cell_alignment_visuals"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "representative_cell_selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    selection_lines = "\n".join(
        f"- {record['role']}: {record['cell_id']} ({record['diagnostic_status']})"
        for record in records
    )
    (OUT / "README.md").write_text(
        "# Required three-cell alignment audit\n\n"
        "This folder contains a low-SD typical, median-SD typical, and high-error "
        "review cell. Every subfolder includes isometric, orthographic, signed/unsigned "
        "distance, thin-slab, and interactive views. These figures are a required "
        "registration check: a low numerical SD is not sufficient when corresponding "
        "holes or branches are visibly translated or rotated.\n\n"
        "Current corrected representatives:\n\n" + selection_lines + "\n\n"
        "The `superseded_pre_ownership_fix` folder contains only archived diagnostic "
        "figures from before transformed targets were reassigned to the fixed ownership boxes. "
        "The `superseded_intermediate_symmetry_fits` folder contains the replaced symmetry trials; "
        "neither archive is part of the final reported visual set.\n",
        encoding="utf-8",
    )
    summary_path = ROOT / "final_gyroid_sheet_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("outputs", {})["representative_cell_alignment_visuals"] = {
        record["role"]: {"cell_id": record["cell_id"], "folder": record["folder"]}
        for record in records
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
