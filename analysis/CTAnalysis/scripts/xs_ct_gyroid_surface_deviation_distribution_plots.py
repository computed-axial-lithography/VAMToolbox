"""Plot final gyroid point-to-surface distance distributions.

The figures use the same retained CT and post-field target point maps as the
reported 48-cell analysis.  They therefore reproduce the directional arrays
used for the CSV mean, standard deviation, median, and 95th percentile.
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
from scipy.spatial import cKDTree


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_skeleton_smooth_displacement"
POINTMAPS = ROOT / "final_analysis_pointmaps_and_field.npz"
VOXEL_UM = 46.0
ROWS = 16
COLUMNS = (1, 2, 3)
BIN_WIDTH_UM = VOXEL_UM / 2.0


def distances(actual: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ct_to_target = cKDTree(target).query(actual, workers=-1)[0] * VOXEL_UM
    target_to_ct = cKDTree(actual).query(target, workers=-1)[0] * VOXEL_UM
    return ct_to_target, target_to_ct


def stats(values: np.ndarray) -> dict[str, float | int]:
    return {
        "points": int(len(values)),
        "mean_um": float(np.mean(values)),
        "std_um": float(np.std(values, ddof=1)),
        "median_um": float(np.median(values)),
        "p75_um": float(np.percentile(values, 75)),
        "p95_um": float(np.percentile(values, 95)),
        "p99_um": float(np.percentile(values, 99)),
        "maximum_um": float(np.max(values)),
    }


def main() -> None:
    maps = np.load(POINTMAPS)
    actual = np.asarray(maps["actual_points_vox"], dtype=float)
    target = np.asarray(maps["target_post_field_vox"], dtype=float)
    actual_labels = np.asarray(maps["actual_labels"]).astype(str)
    target_labels = np.asarray(maps["target_labels"]).astype(str)

    cell_arrays: dict[str, dict[str, np.ndarray]] = {}
    table_rows: list[dict[str, object]] = []
    cell_means = {"ct_to_target": [], "target_to_ct": [], "bidirectional": []}
    for row in range(ROWS):
        for column in COLUMNS:
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            a = actual[actual_labels == cell_id]
            t = target[target_labels == cell_id]
            forward, reverse = distances(a, t)
            combined = np.concatenate((forward, reverse))
            arrays = {
                "ct_to_target": forward,
                "target_to_ct": reverse,
                "bidirectional": combined,
            }
            cell_arrays[cell_id] = arrays
            cell_means["ct_to_target"].append(float(np.mean(forward)))
            cell_means["target_to_ct"].append(float(np.mean(reverse)))
            # This is the reported bidirectional mean: equal weighting of the
            # two directional means, independent of their point counts.
            cell_means["bidirectional"].append(
                0.5 * (float(np.mean(forward)) + float(np.mean(reverse)))
            )
            for direction, values in arrays.items():
                row_stats = stats(values)
                if direction == "bidirectional":
                    row_stats["mean_um"] = cell_means["bidirectional"][-1]
                table_rows.append(
                    {
                        "cell_id": cell_id,
                        "row": row,
                        "column": column,
                        "direction": direction,
                        **row_stats,
                    }
                )

    pooled = {
        direction: np.concatenate(
            [cell_arrays[cell_id][direction] for cell_id in sorted(cell_arrays)]
        )
        for direction in ("ct_to_target", "target_to_ct", "bidirectional")
    }
    pooled_stats = {direction: stats(values) for direction, values in pooled.items()}
    pooled_stats["bidirectional"]["mean_um"] = 0.5 * (
        pooled_stats["ct_to_target"]["mean_um"]
        + pooled_stats["target_to_ct"]["mean_um"]
    )

    csv_path = ROOT / "surface_deviation_distribution_statistics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)

    colors = {
        "ct_to_target": "#00a9c7",
        "target_to_ct": "#d94ea8",
        "bidirectional": "#7556c9",
    }
    titles = {
        "ct_to_target": "CT → target",
        "target_to_ct": "Target → CT",
        "bidirectional": "Bidirectional combined",
    }
    console_titles = {
        "ct_to_target": "CT-to-target",
        "target_to_ct": "Target-to-CT",
        "bidirectional": "Bidirectional combined",
    }
    full_max = max(float(np.max(values)) for values in pooled.values())
    bins = np.arange(0.0, math.ceil(full_max / BIN_WIDTH_UM) * BIN_WIDTH_UM + BIN_WIDTH_UM, BIN_WIDTH_UM)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    for axis, direction in zip(axes.flat[:3], titles):
        values = pooled[direction]
        summary = pooled_stats[direction]
        axis.hist(
            values,
            bins=bins,
            color=colors[direction],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.25,
        )
        axis.axvline(summary["mean_um"], color="#202020", lw=2, label=f"mean {summary['mean_um']:.1f} µm")
        axis.axvline(summary["median_um"], color="#f0a000", lw=2, ls="--", label=f"median {summary['median_um']:.1f} µm")
        axis.axvline(summary["p95_um"], color="#c52b2f", lw=2, ls=":", label=f"p95 {summary['p95_um']:.1f} µm")
        axis.set_title(f"{titles[direction]} point-distance distribution")
        axis.set_xlabel("Nearest-surface distance (µm)")
        axis.set_ylabel("Surface-point count per 23-µm bin")
        axis.set_yscale("log")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=9)

    axis = axes.flat[3]
    datasets = [
        np.asarray(cell_means["ct_to_target"]),
        np.asarray(cell_means["target_to_ct"]),
        np.asarray(cell_means["bidirectional"]),
    ]
    violins = axis.violinplot(datasets, showmeans=False, showmedians=True, showextrema=True)
    for body, color in zip(violins["bodies"], colors.values()):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.55)
    rng = np.random.default_rng(8)
    for index, (values, color) in enumerate(zip(datasets, colors.values()), start=1):
        axis.scatter(index + rng.uniform(-0.075, 0.075, len(values)), values, s=15, color=color, alpha=0.6)
    axis.set_xticks((1, 2, 3), ("CT→target", "Target→CT", "Bidirectional"))
    axis.set_ylabel("Per-cell mean surface deviation (µm)")
    axis.set_title("Distribution of the 48 cell-level means")
    axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Gyroid skeleton: final post-field surface-deviation distributions\n"
        "Top/left panels pool retained surface points; lower/right panel weights each cell equally",
        fontsize=15,
    )
    png_path = ROOT / "surface_deviation_distributions.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)

    max_edge = float(bins[-1])
    centers = 0.5 * (bins[:-1] + bins[1:])
    payload = []
    for cell_id in sorted(cell_arrays):
        distributions = {}
        for direction, values in cell_arrays[cell_id].items():
            counts, _ = np.histogram(values, bins=bins)
            raw_counts = counts.astype(int)
            summary = stats(values)
            if direction == "bidirectional":
                summary["mean_um"] = 0.5 * (
                    float(np.mean(cell_arrays[cell_id]["ct_to_target"]))
                    + float(np.mean(cell_arrays[cell_id]["target_to_ct"]))
                )
            distributions[direction] = {
                "counts": raw_counts.tolist(),
                "stats": summary,
            }
        payload.append({"id": cell_id, "distributions": distributions})

    html_path = ROOT / "surface_deviation_distributions_per_cell_interactive.html"
    html_path.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Per-cell SD distributions</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#11151a;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:10px 14px;background:#20262d;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}#plot{{min-height:0}}#stats{{white-space:pre-wrap}}</style></head><body><header><b>Final point-to-surface distance distributions</b><select id='cell'></select><span id='stats'></span></header><div id='plot'></div><script>const cells={json.dumps(payload, separators=(',', ':'))};const x={json.dumps(np.round(centers, 6).tolist(), separators=(',', ':'))};const picker=document.getElementById('cell');cells.forEach((c,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=c.id;picker.appendChild(o)}});const defs=[['ct_to_target','CT → target','#00a9c7'],['target_to_ct','Target → CT','#d94ea8'],['bidirectional','Bidirectional combined','#7556c9']];function render(){{const c=cells[+picker.value];const traces=defs.map(d=>({{type:'scatter',mode:'lines',name:d[1],x:x,y:c.distributions[d[0]].counts,line:{{color:d[2],width:2}},fill:'tozeroy',opacity:.62}}));const s=defs.map(d=>{{const q=c.distributions[d[0]].stats;return `${{d[1]}}: mean ${{q.mean_um.toFixed(1)}}, SD ${{q.std_um.toFixed(1)}}, median ${{q.median_um.toFixed(1)}}, p95 ${{q.p95_um.toFixed(1)}} µm`}}).join('  |  ');document.getElementById('stats').textContent=s;Plotly.react('plot',traces,{{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#eee'}},margin:{{l:70,r:25,t:25,b:65}},xaxis:{{title:'Nearest-surface distance (µm)',range:[0,{max_edge}]}},yaxis:{{title:'Surface-point count per 23-µm bin',type:'log'}},legend:{{orientation:'h',y:1.05}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}picker.onchange=render;render();</script></body></html>""",
        encoding="utf-8",
    )

    summary_path = ROOT / "surface_deviation_pooled_distribution_summary.json"
    summary_path.write_text(json.dumps(pooled_stats, indent=2), encoding="utf-8")
    print(f"saved {png_path}")
    print(f"saved {html_path}")
    print(f"saved {csv_path}")
    for direction in titles:
        s = pooled_stats[direction]
        print(
            f"{console_titles[direction]}: mean={s['mean_um']:.1f}, std={s['std_um']:.1f}, "
            f"median={s['median_um']:.1f}, p95={s['p95_um']:.1f} um"
        )


if __name__ == "__main__":
    main()
