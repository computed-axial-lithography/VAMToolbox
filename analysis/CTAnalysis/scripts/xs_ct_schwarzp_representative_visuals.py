"""Create the required three-cell visual audit for the Schwarz-P analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import representative_rows

import numpy as np

import xs_ct_gyroid_sheet_best_cell_visuals as visual


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_schwarzp_22x4"


def main() -> None:
    visual.ROOT = ROOT
    visual.OUT = ROOT / "representative_cell_alignment_visuals"
    filtered_results = ROOT / "final_schwarzp_cell_surface_deviation_rows01_20.csv"
    visual.RESULTS = filtered_results if filtered_results.exists() else ROOT / "final_schwarzp_cell_surface_deviation.csv"
    visual.MAPS = ROOT / "final_schwarzp_pointmaps_and_field.npz"
    visual.DISTANCES = ROOT / "final_schwarzp_surface_deviation_distributions_um.npz"
    with visual.RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    representatives = representative_rows(ROOT.name, rows)
    maps = np.load(visual.MAPS)
    distances = np.load(visual.DISTANCES)
    records = []
    for role, selected in representatives:
        outputs = visual.generate_cell_visuals(selected, role, maps, distances)
        records.append({
            "role": role,
            "cell_id": selected["cell_id"],
            "diagnostic_status": selected["diagnostic_status"],
            "ct_to_target_mean_um": selected["ct_to_target_mean_um"],
            "target_to_ct_mean_um": selected["target_to_ct_mean_um"],
            "bidirectional_mean_um": selected["bidirectional_mean_um"],
            "symmetric_geometric_r2": selected["symmetric_geometric_r2"],
            "folder": str(outputs[0].parent),
        })
        print(role, visual.metric_text(selected), flush=True)
    visual.OUT = ROOT / "representative_cell_alignment_visuals"
    visual.OUT.mkdir(parents=True, exist_ok=True)
    with (visual.OUT / "representative_cell_selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (visual.OUT / "README.md").write_text(
        "# Required three-cell Schwarz-P alignment audit\n\n"
        "Low, median, and highest-SD complete representative cells are shown. Cyan is owned CT, "
        "magenta is the fitted target, and gray is neighboring CT context. Numerical SD "
        "does not replace visual phase, rotation, translation, and ownership inspection.\n",
        encoding="utf-8",
    )
    summary_path = ROOT / "final_schwarzp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("outputs", {})["representative_cell_alignment_visuals"] = {
        record["role"]: {"cell_id": record["cell_id"], "folder": record["folder"]}
        for record in records
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
