"""Compute signed target-to-CT distances for the final gyroid fit.

Sign convention:
  positive = target point lies outside the segmented CT solid
  negative = target point lies inside the segmented CT solid

Thus, positive target-to-CT values are consistent with missing/undersized
printed material, while negative values are consistent with CT material
extending beyond the intended target surface.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import xs_ct_gyroid_allcell_protocol as protocol
import xs_ct_gyroid_final_smooth_field_analysis as final
import xs_ct_gyroid_signed_ct_to_target_distribution as signed_ct
import xs_ct_octet_unitcell_surface_deviation as core


ROOT = final.OUTPUT_ROOT
VOXEL_UM = final.VOXEL_UM
BIN_WIDTH_UM = VOXEL_UM / 2.0
BOUNDARY_MARGIN_VOX = 2.0


def reconstruct_actual_normals(
    maps: np.lib.npyio.NpzFile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], dict[str, dict[str, str]], float]:
    source_rows, source_by_id = final.load_source_rows()
    with (ROOT / "corrected_thickness_cut_selection.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for record in csv.DictReader(stream):
            source_by_id[record["cell_id"]]["cut_voxels"] = record[
                "corrected_material_onset_cut_voxels"
            ]
    l_edges, z_edges = final.build_edges(source_by_id)
    with (ROOT / "outer_context_boundary_decisions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for decision in csv.DictReader(stream):
            row = int(decision["row"])
            edge = 1 if decision["edge"] == "c00|c01" else 4
            z_edges[row][edge] = int(decision["new_position_scanner_z_voxel"])

    ct, _ = core.load_inputs(protocol.CT_ROOT)
    segmented = protocol.fixed_threshold_mask(ct)
    l0, l1 = int(l_edges[0]), int(l_edges[-1])
    z0 = min(int(edges[0]) for edges in z_edges.values())
    z1 = max(int(edges[-1]) for edges in z_edges.values())
    shape = (l1 - l0, final.Y_STOP, z1 - z0)
    roi = segmented[l0:l1, : final.Y_STOP, z0:z1]
    surface, normals = core.surface_points(roi, 1.0)

    # Confirm outward orientation using the segmented CT itself.
    positive = surface + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    sample = np.linspace(0, len(surface) - 1, min(30000, len(surface)), dtype=int)
    plus = ndimage.map_coordinates(
        roi.astype(float),
        (positive[sample] + 0.75 * normals[sample]).T,
        order=1,
        mode="nearest",
    )
    minus = ndimage.map_coordinates(
        roi.astype(float),
        (positive[sample] - 0.75 * normals[sample]).T,
        order=1,
        mode="nearest",
    )
    orientation_score = float(np.mean(minus - plus))
    if orientation_score < 0:
        normals *= -1.0
        orientation_score *= -1.0

    absolute = positive + np.asarray((l0, 0, z0), dtype=float)
    labels = final.owner_labels(absolute, l_edges, z_edges)
    keep = final.retained_by_cut(surface, labels, shape, source_by_id)
    central = np.asarray([final.analysis_id(label) for label in labels[keep]], dtype=bool)
    actual = surface[keep][central]
    actual_normals = normals[keep][central]
    actual_labels = labels[keep][central]

    saved_actual = np.asarray(maps["actual_points_vox"], dtype=float)
    saved_labels = np.asarray(maps["actual_labels"]).astype(str)
    if (
        len(actual) != len(saved_actual)
        or not np.array_equal(actual_labels, saved_labels)
        or float(np.max(np.abs(actual - saved_actual))) > 1e-8
    ):
        raise RuntimeError("Reconstructed actual CT points do not match the saved point maps")

    with (ROOT / "final_cell_surface_deviation.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        result_by_id = {record["cell_id"]: record for record in csv.DictReader(stream)}
    return actual, actual_normals, actual_labels, shape, result_by_id, orientation_score


def actual_interior_mask(
    points: np.ndarray,
    record: dict[str, str],
    shape: tuple[int, int, int],
    l_origin: int,
    z_origin: int,
) -> np.ndarray:
    positive = points + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    absolute_l = positive[:, 0] + l_origin
    rho = positive[:, 1]
    absolute_z = positive[:, 2] + z_origin
    return (
        (absolute_l >= int(record["l_start_scanner_voxel"]) + BOUNDARY_MARGIN_VOX)
        & (absolute_l < int(record["l_stop_scanner_voxel"]) - BOUNDARY_MARGIN_VOX)
        & (absolute_z >= int(record["z_start_scanner_voxel"]) + BOUNDARY_MARGIN_VOX)
        & (absolute_z < int(record["z_stop_scanner_voxel"]) - BOUNDARY_MARGIN_VOX)
        & (rho >= int(record["cut_voxels"]) + BOUNDARY_MARGIN_VOX)
        & (rho < final.Y_STOP - BOUNDARY_MARGIN_VOX)
    )


def main() -> None:
    maps = np.load(ROOT / "final_analysis_pointmaps_and_field.npz")
    target = np.asarray(maps["target_post_field_vox"], dtype=float)
    target_labels = np.asarray(maps["target_labels"]).astype(str)
    actual, actual_normals, actual_labels, shape, result_by_id, orientation_score = reconstruct_actual_normals(maps)

    source_rows, source_by_id = final.load_source_rows()
    l_edges, z_edges = final.build_edges(source_by_id)
    l_origin = int(l_edges[0])
    z_origin = min(int(edges[0]) for edges in z_edges.values())

    per_cell: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    all_signed: list[np.ndarray] = []
    all_interior: list[np.ndarray] = []
    for row in range(final.ROWS):
        for column in final.ANALYSIS_COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            a_keep = actual_labels == cell_id
            a = actual[a_keep]
            n = actual_normals[a_keep]
            t = target[target_labels == cell_id]
            unsigned_vox, nearest = cKDTree(a).query(t, workers=-1)
            delta = t - a[nearest]
            projection = np.einsum("ij,ij->i", delta, n[nearest])
            sign = np.where(projection >= 0.0, 1.0, -1.0)
            signed_um = unsigned_vox * VOXEL_UM * sign
            reliable = actual_interior_mask(
                a[nearest], result_by_id[cell_id], shape, l_origin, z_origin
            )
            interior_um = signed_um[reliable]
            full_stats = signed_ct.signed_stats(signed_um)
            interior_stats = signed_ct.signed_stats(interior_um)
            record: dict[str, object] = {
                "cell_id": cell_id,
                "row": row,
                "column": column,
                **full_stats,
            }
            record.update({f"interior_{key}": value for key, value in interior_stats.items()})
            rows.append(record)
            per_cell[cell_id] = {
                "values": signed_um,
                "interior": interior_um,
                "stats": full_stats,
                "interior_stats": interior_stats,
            }
            all_signed.append(signed_um)
            all_interior.append(interior_um)

    signed = np.concatenate(all_signed)
    interior = np.concatenate(all_interior)
    overall = signed_ct.signed_stats(signed)
    overall_interior = signed_ct.signed_stats(interior)
    summary = {
        "sign_convention": "positive=target outside segmented CT; negative=target inside segmented CT",
        "interpretation": "positive is consistent with missing/undersized CT material; negative is consistent with CT extending beyond the target surface",
        "distance_magnitude": "nearest-neighbor Euclidean target-to-CT distance",
        "sign_method": "sign of displacement dot outward CT normal",
        "ct_normal_orientation_binary_score": orientation_score,
        "boundary_margin_voxels_for_interior_sensitivity_result": BOUNDARY_MARGIN_VOX,
        "all_retained_points": overall,
        "boundary_masked_interior_points": overall_interior,
    }
    summary_path = ROOT / "signed_target_to_ct_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = ROOT / "signed_target_to_ct_per_cell.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    limit = math.ceil(float(np.max(np.abs(signed))) / BIN_WIDTH_UM) * BIN_WIDTH_UM
    bins = np.arange(-limit, limit + BIN_WIDTH_UM, BIN_WIDTH_UM)
    centers = 0.5 * (bins[:-1] + bins[1:])
    counts, _ = np.histogram(signed, bins=bins)
    interior_counts, _ = np.histogram(interior, bins=bins)

    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axis = axes[0, 0]
    bar_colors = np.where(centers < 0, "#7b6fd0", "#e18a34")
    axis.bar(centers, counts, width=BIN_WIDTH_UM * 0.94, color=bar_colors, alpha=0.76)
    axis.step(centers, interior_counts, where="mid", color="#202020", lw=1.7, label="boundary-masked interior")
    axis.axvline(0, color="black", lw=1.5)
    axis.axvline(overall["signed_mean_um"], color="#1565c0", lw=2, label=f"mean {overall['signed_mean_um']:.1f} µm")
    axis.axvline(overall["signed_median_um"], color="#00897b", lw=2, ls="--", label=f"median {overall['signed_median_um']:.1f} µm")
    axis.set_yscale("log")
    axis.set_xlabel("Signed target→CT distance (µm)")
    axis.set_ylabel("Target surface-point count per 23-µm bin")
    axis.set_title("All target points: negative inside CT, positive outside CT")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)

    signed_mean_grid = np.full((final.ROWS, len(final.ANALYSIS_COLUMNS)), np.nan)
    outside_grid = np.full_like(signed_mean_grid, np.nan)
    for record in rows:
        ci = final.ANALYSIS_COLUMNS.index(int(record["column"]))
        signed_mean_grid[int(record["row"]), ci] = float(record["signed_mean_um"])
        outside_grid[int(record["row"]), ci] = float(record["outside_positive_points"])

    axis = axes[0, 1]
    maximum_mean = max(1.0, float(np.nanmax(np.abs(signed_mean_grid))))
    image = axis.imshow(signed_mean_grid, cmap="coolwarm", vmin=-maximum_mean, vmax=maximum_mean, aspect="auto")
    axis.set_xticks(range(3), ("col 1", "col 2", "col 3"))
    axis.set_yticks(range(final.ROWS), [f"r{row:02d}" for row in range(final.ROWS)])
    axis.set_title("Per-cell mean signed target→CT deviation (µm)")
    figure.colorbar(image, ax=axis, label="µm")

    axis = axes[1, 0]
    image = axis.imshow(outside_grid, cmap="YlOrRd", vmin=0, aspect="auto")
    axis.set_xticks(range(3), ("col 1", "col 2", "col 3"))
    axis.set_yticks(range(final.ROWS), [f"r{row:02d}" for row in range(final.ROWS)])
    axis.set_title("Raw target-point count outside the CT solid")
    figure.colorbar(image, ax=axis, label="Outside-positive target point count")

    axis = axes[1, 1]
    column_values = [
        [float(record["signed_mean_um"]) for record in rows if int(record["column"]) == column]
        for column in final.ANALYSIS_COLUMNS
    ]
    violin = axis.violinplot(column_values, showmedians=True, showextrema=True)
    for body, color in zip(violin["bodies"], ("#fdbb84", "#fc8d59", "#d7301f")):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.65)
    rng = np.random.default_rng(21)
    for index, values in enumerate(column_values, start=1):
        axis.scatter(index + rng.uniform(-0.06, 0.06, len(values)), values, color="#333333", s=18, alpha=0.55)
    axis.axhline(0, color="black", lw=1)
    axis.set_xticks((1, 2, 3), ("col 1", "col 2", "col 3"))
    axis.set_ylabel("Per-cell mean signed deviation (µm)")
    axis.set_title("Distribution of cell-level signed means")
    axis.grid(axis="y", alpha=0.25)

    figure.suptitle(
        "Gyroid skeleton: signed target→CT surface-deviation distribution\n"
        "Positive = target outside CT (missing/undersized); negative = target inside CT",
        fontsize=15,
    )
    png_path = ROOT / "signed_target_to_ct_distribution.png"
    figure.savefig(png_path, dpi=220)
    plt.close(figure)

    payload = []
    for cell_id in sorted(per_cell):
        entry = per_cell[cell_id]
        cell_counts, _ = np.histogram(entry["values"], bins=bins)
        reliable_counts, _ = np.histogram(entry["interior"], bins=bins)
        payload.append(
            {
                "id": cell_id,
                "counts": cell_counts.astype(int).tolist(),
                "interior_counts": reliable_counts.astype(int).tolist(),
                "stats": entry["stats"],
                "interior_stats": entry["interior_stats"],
            }
        )
    html_path = ROOT / "signed_target_to_ct_distribution_per_cell_interactive.html"
    html_path.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Signed target-to-CT distributions</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:10px 14px;background:#20262d;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Signed target→CT distribution</b><select id='cell'></select><span id='stats'></span></header><div id='plot'></div><script>const cells={json.dumps(payload, separators=(',', ':'))};const x={json.dumps(np.round(centers, 6).tolist(), separators=(',', ':'))};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=c.id;picker.appendChild(o)}});function render(){{const c=cells[+picker.value],s=c.stats,si=c.interior_stats;document.getElementById('stats').textContent=`all: mean ${{s.signed_mean_um.toFixed(1)}}, SD ${{s.signed_std_um.toFixed(1)}}, median ${{s.signed_median_um.toFixed(1)}}, outside ${{s.outside_positive_points}}/${{s.points}} points | interior mean ${{si.signed_mean_um.toFixed(1)}} µm`;const traces=[{{type:'bar',name:'all retained target',x:x,y:c.counts,marker:{{color:x.map(v=>v<0?'#7b6fd0':'#e18a34')}},opacity:.76}},{{type:'scatter',mode:'lines',name:'boundary-masked interior',x:x,y:c.interior_counts,line:{{color:'#eeeeee',width:2}}}}];Plotly.react('plot',traces,{{barmode:'overlay',paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#eee'}},margin:{{l:75,r:25,t:30,b:65}},xaxis:{{title:'Signed target→CT distance (µm)',range:[{-limit},{limit}],zeroline:true,zerolinecolor:'#ffffff'}},yaxis:{{title:'Target surface-point count per 23-µm bin',type:'log'}},legend:{{orientation:'h',y:1.05}},shapes:[{{type:'line',x0:0,x1:0,y0:0,y1:1,yref:'paper',line:{{color:'#fff',width:1}}}}]}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )

    print(f"saved {png_path}")
    print(f"saved {html_path}")
    print(f"saved {csv_path}")
    print(
        "all retained: "
        f"mean={overall['signed_mean_um']:.1f}, std={overall['signed_std_um']:.1f}, "
        f"median={overall['signed_median_um']:.1f}, p05={overall['signed_p05_um']:.1f}, "
        f"p95={overall['signed_p95_um']:.1f} um, outside={overall['outside_positive_points']}/{overall['points']}"
    )
    print(
        "boundary-masked interior: "
        f"mean={overall_interior['signed_mean_um']:.1f}, "
        f"outside={overall_interior['outside_positive_points']}/{overall_interior['points']}"
    )


if __name__ == "__main__":
    main()
