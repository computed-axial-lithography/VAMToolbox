"""Continuous triangle-surface validation for the partial diamond skeleton."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile

import xs_ct_gyroid_sheet_final_analysis as core
import xs_ct_diamond_skeleton_final_analysis as analysis
import xs_ct_schwarzp_triangle_mesh_validation as meshcore
from xs_ct_gyroid_halo_refit_mesh_validation import exact_candidate_triangle_distance
import xs_ct_signed_distance as sd


OUT = analysis.OUT


def selected_limits(grid: np.ndarray) -> dict[str, float]:
    with (OUT/"exposed_missing_neighbor_boundary_screen.csv").open(newline="",encoding="utf-8") as stream:
        records=list(csv.DictReader(stream))
    limits={}
    for record in records:
        if str(record.get("selected","")).lower() != "true": continue
        row,column=analysis.parse_id(record["cell_id"])
        right=.5*(grid[row,column,1]+grid[row,column+1,1])
        limits[record["cell_id"]]=right-float(record["cut_vox"])
    return limits


def main() -> None:
    analysis.configure(); grid,supported=analysis.load_lattice()
    core.REPORT_CELL_IDS=set(supported); core.FIT_CELL_IDS=set(supported)
    summary_path=OUT/"final_diamond_skeleton_summary.json"; summary=json.loads(summary_path.read_text(encoding="utf-8"))
    field=np.load(OUT/"final_diamond_skeleton_pointmaps_and_field.npz")["smooth_field_vox"]
    orientation=dict(core.orientations())[summary["selected_orientation"]]
    phase=np.asarray(summary["periodic_phase_l_rho_z_vox"],dtype=float)
    threshold=float(summary["fixed_raw_threshold"])
    ct=tifffile.imread(core.CT_PATH).astype(np.float32)[:,:core.Y_STOP,:]
    ct_mask=core.segment(ct,threshold)
    av,al,af,afl=meshcore.actual_mesh(ct_mask,grid)
    sd.remember_mesh(av, af, OUT / "ct_render_signed.npz")
    actual_triangles=av[af]
    target_mask=np.load(core.TARGET_PATH).astype(bool); local,faces,_=core.periodic_cell_mesh(target_mask)
    targets=meshcore.target_meshes(local,faces,grid,target_mask.shape,orientation,phase,field)
    limits=selected_limits(grid)

    # Remove triangles crossing the user-authorized exposed-side contraction.
    keep_faces=np.asarray([owner in supported for owner in afl])
    for index,owner in enumerate(afl):
        if owner in limits and np.any(actual_triangles[index,:,2] >= limits[owner]): keep_faces[index]=False
    actual_triangles=actual_triangles[keep_faces]; afl=afl[keep_faces]
    for key,limit in limits.items():
        t=targets[key]
        ov_v=t["overlap_vertices"][:,2] < limit; full_v=t["full_vertices"][:,2] < limit
        t["overlap_vertices"]=t["overlap_vertices"][ov_v]; t["full_vertices"]=t["full_vertices"][full_v]
        t["overlap_triangles"]=t["overlap_triangles"][np.all(t["overlap_triangles"][:,:,2] < limit,axis=1)]
        t["full_triangles"]=t["full_triangles"][np.all(t["full_triangles"][:,:,2] < limit,axis=1)]

    rows,arrays,convergence=[],{},[]
    for key in sorted(supported):
        row,column=analysis.parse_id(key); hood={n for n in core.neighbors(row,column) if n in supported}
        tt=np.vstack([targets[n]["overlap_triangles"] for n in hood])
        at=actual_triangles[np.asarray([owner in hood for owner in afl])]
        aq=av[al==key]
        if key in limits: aq=aq[aq[:,2] < limits[key]]
        tq,fq=targets[key]["overlap_vertices"],targets[key]["full_vertices"]
        ctt=exact_candidate_triangle_distance(aq,tt)*core.VOXEL_UM
        ttc=exact_candidate_triangle_distance(tq,at)*core.VOXEL_UM
        full=exact_candidate_triangle_distance(fq,at)*core.VOXEL_UM
        ctt_sg=sd.signed_ct_to_target(ctt,aq,sd.triangle_vertices(tt),ct_mask)
        sd.remember(key, aq, ctt_sg)
        ttc_sg=sd.signed_target_to_ct(ttc,tq,sd.triangle_vertices(at),ct_mask)
        arrays[key]={"ct_to_target":ctt,"target_to_ct":ttc,"full_target_to_ct":full,"ct_to_target_signed":ctt_sg,"target_to_ct_signed":ttc_sg}
        cs,ts,fs=meshcore.stats(ctt),meshcore.stats(ttc),meshcore.stats(full)
        rows.append({"cell_id":key,"row":row,"column":column,**sd.row_fields(ctt_sg,ttc_sg,core.VOXEL_UM),
                     **{f"overlap_ct_to_target_{n}":v for n,v in cs.items()},
                     **{f"overlap_target_to_ct_{n}":v for n,v in ts.items()},
                     "overlap_bidirectional_mean_um":.5*(cs["mean_um"]+ts["mean_um"]),
                     **{f"full_thickness_target_to_ct_{n}":v for n,v in fs.items()},
                     "selected_exposed_cut_vox":float(.5*(grid[row,column,1]+grid[row,column+1,1])-limits[key]) if key in limits else 0.0,
                     "ct_vertices":len(ctt),"overlap_target_vertices":len(ttc),"full_target_vertices":len(full)})
        ids=np.linspace(0,len(aq)-1,min(150,len(aq)),dtype=int)
        if len(ids):
            convergence.extend(abs(exact_candidate_triangle_distance(aq[ids],tt,12)-exact_candidate_triangle_distance(aq[ids],tt,24))*core.VOXEL_UM)
        print(f"mesh {key}: bi={rows[-1]['overlap_bidirectional_mean_um']:.1f} um",flush=True)
    csv_path=OUT/"final_diamond_skeleton_triangle_mesh_surface_deviation_per_cell.csv"
    core.write_csv(csv_path,rows)
    np.savez_compressed(OUT/"final_diamond_skeleton_triangle_mesh_distance_distributions_um.npz",**{f"{k}_{d}":v for k,item in arrays.items() for d,v in item.items()})
    directions=("ct_to_target","target_to_ct","full_target_to_ct")
    pooled={d:np.concatenate([item[d] for item in arrays.values()]) for d in directions}
    result={
        "equal_cell":{
            "overlap_ct_to_target_mean_um":float(np.mean([r["overlap_ct_to_target_mean_um"] for r in rows])),
            "overlap_ct_to_target_cell_to_cell_std_um":float(np.std([r["overlap_ct_to_target_mean_um"] for r in rows],ddof=1)),
            "overlap_target_to_ct_mean_um":float(np.mean([r["overlap_target_to_ct_mean_um"] for r in rows])),
            "overlap_target_to_ct_cell_to_cell_std_um":float(np.std([r["overlap_target_to_ct_mean_um"] for r in rows],ddof=1)),
            "overlap_bidirectional_mean_um":float(np.mean([r["overlap_bidirectional_mean_um"] for r in rows])),
            "overlap_bidirectional_cell_to_cell_std_um":float(np.std([r["overlap_bidirectional_mean_um"] for r in rows],ddof=1)),
            "full_thickness_target_to_ct_mean_um":float(np.mean([r["full_thickness_target_to_ct_mean_um"] for r in rows])),
            "full_thickness_target_to_ct_cell_to_cell_std_um":float(np.std([r["full_thickness_target_to_ct_mean_um"] for r in rows],ddof=1)),
        },
        "pooled":{d:meshcore.stats(v) for d,v in pooled.items()},
        "candidate_triangle_check":{"candidate_count":24,"k12_vs_k24_mean_difference_um":float(np.mean(convergence)),"k12_vs_k24_max_difference_um":float(np.max(convergence))},
        "cells_reported":len(rows),"boundary_contraction_applied":True,
    }
    summary["triangle_mesh_surface_deviation"]=result; summary["outputs"]["triangle_mesh_cell_csv"]=str(csv_path)
    upper=float(np.percentile(np.concatenate(list(pooled.values())),99.5));bins=np.arange(0,math.ceil(upper/23)*23+23,23)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
    for ax,d,title,color in zip(axes,directions,("Overlap CT to target","Overlap target to CT","Full-thickness target to CT"),("#00a9c7","#d94ea8","#e69f00")):
        v=pooled[d];ax.hist(v,bins=bins,color=color,alpha=.78);ax.axvline(np.mean(v),color="black",label=f"mean {np.mean(v):.1f} um");ax.set(title=title,xlabel="Unsigned triangle-surface SD (um)",ylabel="Raw surface-vertex count");ax.legend(frameon=False)
    fig.suptitle("Diamond-skeleton triangle-surface deviations: 30 supported cells",fontsize=15)
    figure=OUT/"final_diamond_skeleton_triangle_mesh_distributions.png";fig.savefig(figure,dpi=220);plt.close(fig)
    summary["outputs"]["triangle_mesh_distribution_figure"]=str(figure);summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__": main()
