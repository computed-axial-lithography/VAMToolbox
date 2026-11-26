"""Compute signed CT-to-target distances for the final gyroid fit.

Sign convention:
  positive = CT point lies outside the fitted target surface
  negative = CT point lies inside the fitted target surface

The absolute value is the existing nearest-neighbor Euclidean CT-to-target
distance.  Its sign comes from the dot product with the outward target normal
at the nearest target point.  Normals are propagated through the complete
grid, rigid, and smooth-field mapping with the inverse-transpose Jacobian.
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
import xs_ct_octet_unitcell_surface_deviation as core


ROOT = final.OUTPUT_ROOT
VOXEL_UM = final.VOXEL_UM
BOUNDARY_MARGIN_VOX = 2.0
BIN_WIDTH_UM = VOXEL_UM / 2.0


def kabsch(source: np.ndarray, destination: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center = np.mean(source, axis=0)
    destination_center = np.mean(destination, axis=0)
    covariance = (source - source_center).T @ (destination - destination_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = destination_center - source_center @ rotation.T
    return rotation, translation


def signed_stats(values: np.ndarray) -> dict[str, float | int]:
    if not len(values):
        return {
            "points": 0,
            "signed_mean_um": float("nan"),
            "signed_std_um": float("nan"),
            "signed_median_um": float("nan"),
            "signed_p05_um": float("nan"),
            "signed_p95_um": float("nan"),
            "mean_absolute_um": float("nan"),
            "outside_positive_points": 0,
            "inside_negative_points": 0,
            "outside_positive_fraction": float("nan"),
            "inside_negative_fraction": float("nan"),
        }
    return {
        "points": int(len(values)),
        "signed_mean_um": float(np.mean(values)),
        "signed_std_um": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "signed_median_um": float(np.median(values)),
        "signed_p05_um": float(np.percentile(values, 5)),
        "signed_p95_um": float(np.percentile(values, 95)),
        "mean_absolute_um": float(np.mean(np.abs(values))),
        "outside_positive_points": int(np.count_nonzero(values > 0)),
        "inside_negative_points": int(np.count_nonzero(values < 0)),
        "outside_positive_fraction": float(np.mean(values > 0)),
        "inside_negative_fraction": float(np.mean(values < 0)),
    }


def reconstruct_target_normals(
    maps: np.lib.npyio.NpzFile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, str]], tuple[int, int, int], float]:
    source_rows, source_by_id = final.load_source_rows()
    l_edges, z_edges = final.build_edges(source_by_id)
    with (ROOT / "corrected_thickness_cut_selection.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for record in csv.DictReader(stream):
            source_by_id[record["cell_id"]]["cut_voxels"] = record[
                "corrected_material_onset_cut_voxels"
            ]

    summary = json.loads((ROOT / "final_summary.json").read_text(encoding="utf-8"))
    shape = tuple(int(value) for value in summary["continuous_target"]["neighborhood_shape_vox"])
    phase = np.asarray(summary["continuous_target"]["global_phase_l_rho_z_vox"], dtype=int)
    _, target_path = core.resolve_input_paths(protocol.CT_ROOT)
    ideal_target = np.load(target_path).astype(bool)
    target_full = final.continuous_target(ideal_target, shape)
    target_phased = np.roll(
        np.roll(target_full, int(phase[0]), axis=0), int(phase[2]), axis=2
    )
    raw_points, raw_normals = core.surface_points(target_phased, 1.0)

    # Verify and, if necessary, correct the marching-cubes normal orientation
    # directly against the binary target: outward points toward lower occupancy.
    positive = raw_points + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    sample = np.linspace(0, len(raw_points) - 1, min(30000, len(raw_points)), dtype=int)
    plus = ndimage.map_coordinates(
        target_phased.astype(float),
        (positive[sample] + 0.75 * raw_normals[sample]).T,
        order=1,
        mode="nearest",
    )
    minus = ndimage.map_coordinates(
        target_phased.astype(float),
        (positive[sample] - 0.75 * raw_normals[sample]).T,
        order=1,
        mode="nearest",
    )
    orientation_score = float(np.mean(minus - plus))
    if orientation_score < 0:
        raw_normals *= -1.0
        orientation_score *= -1.0

    raw_labels = final.uniform_target_labels(raw_points, shape)
    target_keep = final.retained_by_cut(raw_points, raw_labels, shape, source_by_id)
    central_keep = np.asarray(
        [final.analysis_id(label) for label in raw_labels[target_keep]], dtype=bool
    )
    raw_central = raw_points[target_keep][central_keep]
    normal_central = raw_normals[target_keep][central_keep]
    labels_central = raw_labels[target_keep][central_keep]

    gridded = final.map_uniform_target_to_gapfree_grid(
        raw_points, shape, l_edges, z_edges
    )[target_keep][central_keep]
    saved_base = np.asarray(maps["target_pre_field_vox"], dtype=float)
    saved_final = np.asarray(maps["target_post_field_vox"], dtype=float)
    saved_labels = np.asarray(maps["target_labels"]).astype(str)
    if len(gridded) != len(saved_base) or not np.array_equal(labels_central, saved_labels):
        raise RuntimeError("Reconstructed target points do not match the saved point-map order")

    fit_ids = np.linspace(0, len(gridded) - 1, min(80000, len(gridded)), dtype=int)
    rotation, translation = kabsch(gridded[fit_ids], saved_base[fit_ids])
    base_check = gridded @ rotation.T + translation
    rigid_rms = float(np.sqrt(np.mean(np.sum((base_check - saved_base) ** 2, axis=1))))
    if rigid_rms > 1e-5:
        raise RuntimeError(f"Could not reproduce saved rigid target (RMS={rigid_rms:.6g} vox)")

    field = np.asarray(maps["displacement_field_vox"], dtype=float)

    def complete_mapping(points: np.ndarray) -> np.ndarray:
        grid = final.map_uniform_target_to_gapfree_grid(points, shape, l_edges, z_edges)
        base = grid @ rotation.T + translation
        row_coordinate, column_coordinate = final.target_lattice_coordinates(points, shape)
        return base + final.interpolate_field(field, row_coordinate, column_coordinate)

    mapping_rms = float(
        np.sqrt(np.mean(np.sum((complete_mapping(raw_central) - saved_final) ** 2, axis=1)))
    )
    if mapping_rms > 1e-5:
        raise RuntimeError(f"Could not reproduce saved final target (RMS={mapping_rms:.6g} vox)")

    # Transform normals through the full nonlinear mapping.  For x'=F(x), an
    # oriented surface normal transforms as inv(J).T @ n.
    epsilon = 0.25
    jacobian = np.empty((len(raw_central), 3, 3), dtype=float)
    for axis in range(3):
        delta = np.zeros(3, dtype=float)
        delta[axis] = epsilon
        jacobian[:, :, axis] = (
            complete_mapping(raw_central + delta)
            - complete_mapping(raw_central - delta)
        ) / (2.0 * epsilon)
    transformed_normals = np.linalg.solve(
        np.swapaxes(jacobian, 1, 2), normal_central[..., None]
    )[..., 0]
    transformed_normals /= np.maximum(
        np.linalg.norm(transformed_normals, axis=1, keepdims=True), 1e-12
    )
    return saved_final, transformed_normals, saved_labels, source_by_id, shape, orientation_score


def interior_mask(
    points: np.ndarray,
    source: dict[str, str],
    shape: tuple[int, int, int],
    l_origin: int,
    z_origin: int,
) -> np.ndarray:
    positive = points + (np.asarray(shape, dtype=float) - 1.0) / 2.0
    absolute_l = positive[:, 0] + l_origin
    rho = positive[:, 1]
    absolute_z = positive[:, 2] + z_origin
    return (
        (absolute_l >= int(source["z_start_scanner_approx_l"]) + BOUNDARY_MARGIN_VOX)
        & (absolute_l < int(source["z_stop_scanner_approx_l"]) - BOUNDARY_MARGIN_VOX)
        & (absolute_z >= int(source["x_start_scanner_approx_z"]) + BOUNDARY_MARGIN_VOX)
        & (absolute_z < int(source["x_stop_scanner_approx_z"]) - BOUNDARY_MARGIN_VOX)
        & (rho >= int(source["cut_voxels"]) + BOUNDARY_MARGIN_VOX)
        & (rho < final.Y_STOP - BOUNDARY_MARGIN_VOX)
    )


def main() -> None:
    maps = np.load(ROOT / "final_analysis_pointmaps_and_field.npz")
    actual = np.asarray(maps["actual_points_vox"], dtype=float)
    actual_labels = np.asarray(maps["actual_labels"]).astype(str)
    target, target_normals, target_labels, source_by_id, shape, orientation_score = reconstruct_target_normals(maps)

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
            a = actual[actual_labels == cell_id]
            t_keep = target_labels == cell_id
            t = target[t_keep]
            n = target_normals[t_keep]
            unsigned_vox, nearest = cKDTree(t).query(a, workers=-1)
            delta = a - t[nearest]
            projection = np.einsum("ij,ij->i", delta, n[nearest])
            sign = np.where(projection >= 0.0, 1.0, -1.0)
            signed_um = unsigned_vox * VOXEL_UM * sign
            reliable = interior_mask(a, source_by_id[cell_id], shape, l_origin, z_origin)
            interior_um = signed_um[reliable]
            all_signed.append(signed_um)
            all_interior.append(interior_um)
            full_stats = signed_stats(signed_um)
            reliable_stats = signed_stats(interior_um)
            record: dict[str, object] = {
                "cell_id": cell_id,
                "row": row,
                "column": column,
                **full_stats,
            }
            record.update({f"interior_{key}": value for key, value in reliable_stats.items()})
            rows.append(record)
            per_cell[cell_id] = {
                "values": signed_um,
                "interior": interior_um,
                "stats": full_stats,
                "interior_stats": reliable_stats,
            }

    signed = np.concatenate(all_signed)
    interior = np.concatenate(all_interior)
    overall = signed_stats(signed)
    overall_interior = signed_stats(interior)
    summary = {
        "sign_convention": "positive=CT outside fitted target; negative=CT inside fitted target",
        "distance_magnitude": "nearest-neighbor Euclidean CT-to-target distance",
        "sign_method": "sign of displacement dot outward target normal; normals transformed by inverse-transpose Jacobian",
        "normal_orientation_binary_score": orientation_score,
        "boundary_margin_voxels_for_interior_sensitivity_result": BOUNDARY_MARGIN_VOX,
        "all_retained_points": overall,
        "boundary_masked_interior_points": overall_interior,
    }
    summary_path = ROOT / "signed_ct_to_target_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = ROOT / "signed_ct_to_target_per_cell.csv"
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
    bar_colors = np.where(centers < 0, "#337ab7", "#d65f5f")
    axis.bar(centers, counts, width=BIN_WIDTH_UM * 0.94, color=bar_colors, alpha=0.72)
    axis.step(centers, interior_counts, where="mid", color="#202020", lw=1.7, label="boundary-masked interior")
    axis.axvline(0, color="black", lw=1.5)
    axis.axvline(overall["signed_mean_um"], color="#6a3d9a", lw=2, label=f"mean {overall['signed_mean_um']:.1f} µm")
    axis.axvline(overall["signed_median_um"], color="#f0a000", lw=2, ls="--", label=f"median {overall['signed_median_um']:.1f} µm")
    axis.set_yscale("log")
    axis.set_xlabel("Signed CT→target distance (µm)")
    axis.set_ylabel("Retained CT surface-point count per 23-µm bin")
    axis.set_title("All retained CT points: negative inside, positive outside")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)

    signed_mean_grid = np.full((final.ROWS, len(final.ANALYSIS_COLUMNS)), np.nan)
    outside_grid = np.full_like(signed_mean_grid, np.nan)
    for record in rows:
        column_index = final.ANALYSIS_COLUMNS.index(int(record["column"]))
        signed_mean_grid[int(record["row"]), column_index] = float(record["signed_mean_um"])
        outside_grid[int(record["row"]), column_index] = float(record["outside_positive_points"])

    axis = axes[0, 1]
    maximum_mean = max(1.0, float(np.nanmax(np.abs(signed_mean_grid))))
    image = axis.imshow(signed_mean_grid, cmap="coolwarm", vmin=-maximum_mean, vmax=maximum_mean, aspect="auto")
    axis.set_xticks(range(3), ("col 1", "col 2", "col 3"))
    axis.set_yticks(range(final.ROWS), [f"r{row:02d}" for row in range(final.ROWS)])
    axis.set_title("Per-cell mean signed CT→target deviation (µm)")
    figure.colorbar(image, ax=axis, label="µm")

    axis = axes[1, 0]
    image = axis.imshow(outside_grid, cmap="RdYlBu_r", vmin=0, aspect="auto")
    axis.set_xticks(range(3), ("col 1", "col 2", "col 3"))
    axis.set_yticks(range(final.ROWS), [f"r{row:02d}" for row in range(final.ROWS)])
    axis.set_title("Raw count of CT points outside the fitted target")
    figure.colorbar(image, ax=axis, label="Outside-positive CT point count")

    axis = axes[1, 1]
    column_values = [
        [float(record["signed_mean_um"]) for record in rows if int(record["column"]) == column]
        for column in final.ANALYSIS_COLUMNS
    ]
    violin = axis.violinplot(column_values, showmedians=True, showextrema=True)
    for body, color in zip(violin["bodies"], ("#7fcdbb", "#41b6c4", "#2c7fb8")):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.65)
    rng = np.random.default_rng(17)
    for index, values in enumerate(column_values, start=1):
        axis.scatter(index + rng.uniform(-0.06, 0.06, len(values)), values, color="#333333", s=18, alpha=0.55)
    axis.axhline(0, color="black", lw=1)
    axis.set_xticks((1, 2, 3), ("col 1", "col 2", "col 3"))
    axis.set_ylabel("Per-cell mean signed deviation (µm)")
    axis.set_title("Distribution of cell-level signed means")
    axis.grid(axis="y", alpha=0.25)

    figure.suptitle(
        "Gyroid skeleton: signed CT→target surface-deviation distribution\n"
        "Positive = CT outside target; negative = CT inside target",
        fontsize=15,
    )
    png_path = ROOT / "signed_ct_to_target_distribution.png"
    figure.savefig(png_path, dpi=220)
    plt.close(figure)

    payload = []
    for cell_id in sorted(per_cell):
        entry = per_cell[cell_id]
        cell_counts, _ = np.histogram(entry["values"], bins=bins)
        cell_raw_counts = cell_counts.astype(int)
        reliable_counts, _ = np.histogram(entry["interior"], bins=bins)
        reliable_raw_counts = reliable_counts.astype(int)
        payload.append(
            {
                "id": cell_id,
                "counts": cell_raw_counts.tolist(),
                "interior_counts": reliable_raw_counts.tolist(),
                "stats": entry["stats"],
                "interior_stats": entry["interior_stats"],
            }
        )
    html_path = ROOT / "signed_ct_to_target_distribution_per_cell_interactive.html"
    html_path.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Signed CT-to-target distributions</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:10px 14px;background:#20262d;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}</style></head><body><header><b>Signed CT→target distribution</b><select id='cell'></select><span id='stats'></span></header><div id='plot'></div><script>const cells={json.dumps(payload, separators=(',', ':'))};const x={json.dumps(np.round(centers, 6).tolist(), separators=(',', ':'))};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=c.id;picker.appendChild(o)}});function render(){{const c=cells[+picker.value],s=c.stats,si=c.interior_stats;document.getElementById('stats').textContent=`all: mean ${{s.signed_mean_um.toFixed(1)}}, SD ${{s.signed_std_um.toFixed(1)}}, median ${{s.signed_median_um.toFixed(1)}}, outside ${{s.outside_positive_points}}/${{s.points}} points | interior mean ${{si.signed_mean_um.toFixed(1)}} µm`;const traces=[{{type:'bar',name:'all retained CT',x:x,y:c.counts,marker:{{color:x.map(v=>v<0?'#337ab7':'#d65f5f')}},opacity:.72}},{{type:'scatter',mode:'lines',name:'boundary-masked interior',x:x,y:c.interior_counts,line:{{color:'#eeeeee',width:2}}}}];Plotly.react('plot',traces,{{barmode:'overlay',paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#eee'}},margin:{{l:75,r:25,t:30,b:65}},xaxis:{{title:'Signed CT→target distance (µm)',range:[{-limit},{limit}],zeroline:true,zerolinecolor:'#ffffff'}},yaxis:{{title:'CT surface-point count per 23-µm bin',type:'log'}},legend:{{orientation:'h',y:1.05}},shapes:[{{type:'line',x0:0,x1:0,y0:0,y1:1,yref:'paper',line:{{color:'#fff',width:1}}}}]}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )

    print(f"saved {png_path}")
    print(f"saved {html_path}")
    print(f"saved {csv_path}")
    print(
        "all retained: "
        f"mean={overall['signed_mean_um']:.1f}, std={overall['signed_std_um']:.1f}, "
        f"median={overall['signed_median_um']:.1f}, p05={overall['signed_p05_um']:.1f}, "
        f"p95={overall['signed_p95_um']:.1f} um, outside={100*overall['outside_positive_fraction']:.1f}%"
    )
    print(
        "boundary-masked interior: "
        f"mean={overall_interior['signed_mean_um']:.1f}, "
        f"outside={100*overall_interior['outside_positive_fraction']:.1f}%"
    )


if __name__ == "__main__":
    main()
