"""Required three-cell alignment audit for the final diamond-skeleton fit."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import representative_rows

import numpy as np

import xs_ct_gyroid_sheet_best_cell_visuals as visual


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_diamond_skeleton_17x4"


def main() -> None:
    visual.ROOT = ROOT; visual.OUT = ROOT / "representative_cell_alignment_visuals"
    visual.RESULTS = ROOT / "final_diamond_skeleton_cell_surface_deviation.csv"
    visual.MAPS = ROOT / "final_diamond_skeleton_pointmaps_and_field.npz"
    visual.DISTANCES = ROOT / "final_diamond_skeleton_surface_deviation_distributions_um.npz"
    with visual.RESULTS.open(newline="", encoding="utf-8") as stream: rows = list(csv.DictReader(stream))
    selected = representative_rows(ROOT.name, rows)
    maps, distances = np.load(visual.MAPS), np.load(visual.DISTANCES); records=[]
    for role,row in selected:
        outputs=visual.generate_cell_visuals(row,role,maps,distances)
        records.append({"role":role,"cell_id":row["cell_id"],"diagnostic_status":row["diagnostic_status"],"ct_to_target_mean_um":row["ct_to_target_mean_um"],"target_to_ct_mean_um":row["target_to_ct_mean_um"],"bidirectional_mean_um":row["bidirectional_mean_um"],"full_target_to_ct_mean_um":row["full_target_to_ct_mean_um"],"symmetric_geometric_r2":row["symmetric_geometric_r2"],"folder":str(outputs[0].parent)})
        print(role,visual.metric_text(row),flush=True)
    root=ROOT/"representative_cell_alignment_visuals"; root.mkdir(parents=True,exist_ok=True)
    with (root/"representative_cell_selection.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (root/"README.md").write_text("# Diamond-skeleton representative alignment audit\n\nCyan is owned CT, magenta is fitted target, and gray is neighboring CT context. Missing/unrecognizable cells are context only and never metrics.\n",encoding="utf-8")
    summary_path=ROOT/"final_diamond_skeleton_summary.json"; summary=json.loads(summary_path.read_text(encoding="utf-8"))
    summary["outputs"]["representative_cell_alignment_visuals"]={r["role"]:{"cell_id":r["cell_id"],"folder":r["folder"]} for r in records}
    summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__": main()
