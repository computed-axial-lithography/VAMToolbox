"""Add relative triangle-mesh review labels and a spatial QC map."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile

import xs_ct_diamond_skeleton_final_analysis as analysis


OUT=analysis.OUT


def main() -> None:
    path=OUT/"final_diamond_skeleton_triangle_mesh_surface_deviation_per_cell.csv"
    with path.open(newline="",encoding="utf-8") as stream: rows=list(csv.DictReader(stream))
    fields=("overlap_bidirectional_mean_um","full_thickness_target_to_ct_mean_um")
    for column in (0,1):
        members=[r for r in rows if int(r["column"])==column]; centers={};scales={}
        for field in fields:
            values=np.asarray([float(r[field]) for r in members]);med=float(np.median(values));mad=float(np.median(abs(values-med)))
            centers[field]=med;scales[field]=max(1.,1.4826*mad)
        for row in members:
            reasons=[];severity=[]
            for field,wording in ((fields[0],"high overlap triangle SD"),(fields[1],"high full-target missing-feature triangle SD")):
                z=(float(row[field])-centers[field])/scales[field]
                if z>2.5: reasons.append(wording);severity.append(z)
            if len(reasons)>=2 or (severity and max(severity)>3.5): status="high-priority review"
            elif reasons: status="review"
            else: status="typical"
            row["triangle_diagnostic_status"]=status;row["triangle_diagnostic_reasons"]="; ".join(reasons) if reasons else "none"
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    grid,_=analysis.load_lattice();ct=tifffile.imread(analysis.CT_ROOT/"6-mini_vol_crop.tif")
    projection=np.percentile(ct[:,:analysis.Y_STOP,:],95,axis=1);lo,hi=np.percentile(projection,(1,99.7))
    rowmap={r["cell_id"]:r for r in rows};colors={"typical":"#37e36d","review":"#ffd43b","high-priority review":"#ff5b5b"}
    fig,axis=plt.subplots(figsize=(9,15),constrained_layout=True);axis.imshow(projection,cmap="gray",origin="upper",aspect="auto",vmin=lo,vmax=hi)
    for r in range(17): axis.plot(grid[r,:,1],grid[r,:,0],color="#e040fb",lw=.8,alpha=.8)
    for c in range(4): axis.plot(grid[:,c,1],grid[:,c,0],color="#e040fb",lw=.8,alpha=.8)
    for r in range(17):
        for c in range(4):
            key=f"cell_r{r:02d}_c{c:02d}"
            if key in rowmap: color,marker=colors[rowmap[key]["triangle_diagnostic_status"]],"o"
            else: color,marker="#ff9f1c","x"
            axis.scatter(grid[r,c,1],grid[r,c,0],s=58,marker=marker,color=color,edgecolors="black" if marker=="o" else None,linewidths=.6)
            axis.text(grid[r,c,1],grid[r,c,0],f"{r:02d},{c}",fontsize=5.2,ha="left",va="bottom",bbox={"facecolor":"white","alpha":.72,"pad":.25,"edgecolor":"none"})
    axis.set(title="Diamond-skeleton continuous triangle-surface QC\nGreen=typical, yellow=review, red=high-priority review; orange x=missing/context only",xlabel="scanner X voxel (transverse z)",ylabel="scanner Z voxel (longitudinal l)")
    figure=OUT/"final_diamond_skeleton_triangle_mesh_diagnostic_overview.png";fig.savefig(figure,dpi=230,bbox_inches="tight");plt.close(fig)
    summary_path=OUT/"final_diamond_skeleton_summary.json";summary=json.loads(summary_path.read_text(encoding="utf-8"))
    summary["triangle_mesh_diagnostic_status_counts"]={s:sum(r["triangle_diagnostic_status"]==s for r in rows) for s in ("typical","review","high-priority review")}
    summary["triangle_mesh_review_cells"]=[{"cell_id":r["cell_id"],"status":r["triangle_diagnostic_status"],"reasons":r["triangle_diagnostic_reasons"]} for r in rows if r["triangle_diagnostic_status"]!="typical"]
    summary["outputs"]["triangle_mesh_diagnostic_overview"]=str(figure);summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary["triangle_mesh_diagnostic_status_counts"]);print(summary["triangle_mesh_review_cells"])


if __name__=="__main__":main()
