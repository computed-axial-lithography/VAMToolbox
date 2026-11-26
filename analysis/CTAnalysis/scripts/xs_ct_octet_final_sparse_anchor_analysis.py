"""Final octet analysis from recovered left-corner anchors.

The intended design is 22 x 4.  The saved CT projection contains 16 complete
three-column rows plus one partial context landmark.  This script analyzes the
48 complete observed cells, uses a single fixed threshold, keeps target/CT
ownership gap-free, screens the unsupported outer boundary of column 2, fits a
smooth halo-aware field using held-out points, and reports both overlap-region
and full-nominal-thickness target-to-CT distances.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from reproduction_paths import dataset_root, target_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

import xs_ct_octet_unitcell_surface_deviation as core
from xs_ct_gyroid_halo_refit_mesh_validation import (
    exact_candidate_triangle_distance,
    mesh_surface,
)


TEST = Path(__file__).parent.parent
OUT = TEST / "standardized_ct_analysis" / "geometries" / "final_analysis_octet_22x4"
CT_ROOT = dataset_root("004-octettruss2")
CT_PATH = CT_ROOT / "4-mini_vol_crop.tif"
TARGET_PATH = target_path(CT_ROOT.name, "target_unitcell_crop.npy")
ANCHOR_CSV = OUT / "recovered_manual_left_corner_anchors.csv"

ROWS, COLUMNS = 16, 3
INTENDED_ROWS, INTENDED_COLUMNS = 22, 4
VOXEL_UM = 46.0
THRESHOLD = 31798.0
OVERLAP_Y_STOP = 49
FIELD_SIGMAS = (0.55, 0.85, 1.25, 1.75)
FIELD_ITERATIONS = 5
FIELD_DAMPING = 0.60
FIELD_MAX_VOX = 3.0
MAX_FIT_POINTS_CELL = 2200
OUTER_OFFSETS = tuple(range(-12, 11, 2))


def cid(row: int, column: int) -> str:
    return f"cell_r{row:02d}_c{column:02d}"


def split_mask(points: np.ndarray) -> np.ndarray:
    q = np.floor((points + 1000.0) * 2).astype(np.int64)
    return np.mod(q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791, 5) == 0


def sample(points: np.ndarray, maximum: int = MAX_FIT_POINTS_CELL) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def read_anchors() -> tuple[np.ndarray, np.ndarray, float]:
    with ANCHOR_CSV.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    complete = [r for r in records if int(r["observed_row"]) < ROWS]
    if len(complete) != ROWS * COLUMNS:
        raise RuntimeError(f"Expected {ROWS*COLUMNS} complete anchors, found {len(complete)}")
    grid = np.zeros((ROWS, COLUMNS, 2), dtype=float)
    for record in complete:
        grid[int(record["observed_row"]), int(record["observed_column"])] = (
            float(record["anchor_scanner_z"]), float(record["anchor_scanner_x"])
        )
    context = [r for r in records if int(r["observed_row"]) == ROWS]
    context_z = float(np.mean([float(r["anchor_scanner_z"]) for r in context]))
    return grid, np.asarray(context, dtype=object), context_z


def geometry_from_anchors(grid: np.ndarray, context_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_centers = np.mean(grid[:, :, 0], axis=1)
    z_edges = np.empty(ROWS + 1)
    z_edges[1:ROWS] = 0.5 * (row_centers[:-1] + row_centers[1:])
    z_edges[0] = max(0.0, row_centers[0] - 0.5 * (row_centers[1] - row_centers[0]))
    z_edges[-1] = 0.5 * (row_centers[-1] + context_z)
    x_start = grid[:, :, 1].copy()
    pitch = np.median(np.diff(x_start, axis=1), axis=1)
    nominal_outer_stop = np.minimum(177.0, x_start[:, 2] + pitch)
    return row_centers, z_edges, nominal_outer_stop


def label_actual(points: np.ndarray, grid: np.ndarray, z_edges: np.ndarray, outer_stop: np.ndarray) -> np.ndarray:
    labels = np.full(len(points), "outside", dtype="<U16")
    rr = np.searchsorted(z_edges, points[:, 0], side="right") - 1
    for row in range(ROWS):
        ids = np.flatnonzero(rr == row)
        if not len(ids):
            continue
        edges = np.r_[grid[row, :, 1], outer_stop[row]]
        cc = np.searchsorted(edges, points[ids, 2], side="right") - 1
        for column in range(COLUMNS):
            labels[ids[cc == column]] = cid(row, column)
    return labels


def periodic_cell_mesh(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tiled = np.tile(mask.astype(np.uint8), (3, 3, 3))
    vertices, faces, _, _ = measure.marching_cubes(tiled, level=.5, allow_degenerate=False)
    shape = np.asarray(mask.shape, dtype=float)
    centroid = np.mean(vertices[faces], axis=1)
    keep_faces = np.all((centroid >= shape) & (centroid < 2.0 * shape), axis=1)
    faces = faces[keep_faces]
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=int); remap[used] = np.arange(len(used))
    center = shape + (shape - 1.0) / 2.0
    return vertices[used] - center, remap[faces]


def orientations() -> list[tuple[str, np.ndarray]]:
    result = []
    for flip in (1.0, -1.0):
        reflection = np.diag((1.0, 1.0, flip))
        for k in range(4):
            angle = k * np.pi / 2
            rotation = np.asarray(((np.cos(angle), 0, -np.sin(angle)), (0, 1, 0), (np.sin(angle), 0, np.cos(angle))))
            result.append((f"rot{k*90}_flipx{int(flip)}", rotation @ reflection))
    return result


def map_cell(
    local: np.ndarray,
    row: int,
    column: int,
    grid: np.ndarray,
    row_centers: np.ndarray,
    outer_stop: np.ndarray,
    target_shape: tuple[int, int, int],
    orientation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oriented = local @ orientation.T
    if row == 0:
        row_pitch = row_centers[1] - row_centers[0]
    elif row == ROWS - 1:
        row_pitch = row_centers[-1] - row_centers[-2]
    else:
        row_pitch = 0.5 * (row_centers[row + 1] - row_centers[row - 1])
    x0 = grid[row, column, 1]
    x1 = grid[row, column + 1, 1] if column + 1 < COLUMNS else outer_stop[row]
    mapped = np.empty_like(oriented)
    mapped[:, 0] = row_centers[row] + oriented[:, 0] * row_pitch / target_shape[0]
    mapped[:, 1] = oriented[:, 1] + (target_shape[1] - 1.0) / 2.0
    mapped[:, 2] = 0.5 * (x0 + x1) + oriented[:, 2] * (x1 - x0) / target_shape[2]
    row_fraction = np.clip(oriented[:, 0] / target_shape[0], -.5, .5)
    col_fraction = np.clip(oriented[:, 2] / target_shape[2], -.5, .5)
    return mapped, row + row_fraction, column + col_fraction


def build_target(
    local: np.ndarray,
    grid: np.ndarray,
    row_centers: np.ndarray,
    outer_stop: np.ndarray,
    target_shape: tuple[int, int, int],
    orientation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points, labels, rc, cc = [], [], [], []
    for row in range(ROWS):
        for column in range(COLUMNS):
            mapped, rcoord, ccoord = map_cell(local, row, column, grid, row_centers, outer_stop, target_shape, orientation)
            points.append(mapped); rc.append(rcoord); cc.append(ccoord)
            labels.append(np.full(len(mapped), cid(row, column), dtype="<U16"))
    return np.vstack(points), np.concatenate(labels), np.concatenate(rc), np.concatenate(cc)


def point_maps(points: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    return {cid(r, c): points[labels == cid(r, c)] for r in range(ROWS) for c in range(COLUMNS)}


def neighbor_ids(row: int, column: int) -> list[str]:
    return [cid(rr, cc) for rr in range(max(0, row-1), min(ROWS, row+2)) for cc in range(max(0, column-1), min(COLUMNS, column+2))]


def halo_metrics(actual: dict[str, np.ndarray], target: dict[str, np.ndarray], heldout: bool) -> tuple[list[dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    rows, arrays = [], {}
    for row in range(ROWS):
        for column in range(COLUMNS):
            key = cid(row, column)
            aq, tq = actual[key], target[key]
            if heldout:
                aq, tq = aq[split_mask(aq)], tq[split_mask(tq)]
            th = np.vstack([target[n] for n in neighbor_ids(row, column) if len(target[n])])
            ah = np.vstack([actual[n] for n in neighbor_ids(row, column) if len(actual[n])])
            ctt = cKDTree(th).query(aq, workers=-1)[0] * VOXEL_UM
            ttc = cKDTree(ah).query(tq, workers=-1)[0] * VOXEL_UM
            arrays[key] = {"ct_to_target": ctt, "target_to_ct": ttc}
            rows.append({
                "cell_id": key, "row": row, "column": column,
                "ct_to_target_mean_um": float(np.mean(ctt)), "ct_to_target_std_um": float(np.std(ctt, ddof=1)),
                "target_to_ct_mean_um": float(np.mean(ttc)), "target_to_ct_std_um": float(np.std(ttc, ddof=1)),
                "bidirectional_mean_um": 0.5 * (float(np.mean(ctt)) + float(np.mean(ttc))),
            })
    return rows, arrays


def equal_cell(rows: list[dict[str, float]], field: str = "bidirectional_mean_um") -> float:
    return float(np.mean([item[field] for item in rows]))


def select_orientation(local: np.ndarray, actual: dict[str, np.ndarray], grid: np.ndarray, row_centers: np.ndarray, outer_stop: np.ndarray, shape: tuple[int,int,int]) -> tuple[str, np.ndarray, list[dict[str, object]]]:
    screen = []
    for name, orientation in orientations():
        target, labels, _, _ = build_target(sample(local, 1600), grid, row_centers, outer_stop, shape, orientation)
        overlap = target[:, 1] < OVERLAP_Y_STOP
        rows, _ = halo_metrics(actual, point_maps(target[overlap], labels[overlap]), True)
        score = equal_cell(rows)
        screen.append({"orientation": name, "heldout_bidirectional_mean_um": score, "selected": False})
        print(f"orientation {name}: heldout bi={score:.1f} um", flush=True)
    best = int(np.argmin([item["heldout_bidirectional_mean_um"] for item in screen]))
    screen[best]["selected"] = True
    return screen[best]["orientation"], orientations()[best][1], screen


def interpolate_field(field: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    r = np.clip(r, 0, ROWS-1); c = np.clip(c, 0, COLUMNS-1)
    r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int)
    r1 = np.clip(r0+1, 0, ROWS-1); c1 = np.clip(c0+1, 0, COLUMNS-1)
    fr = (r-r0)[:,None]; fc=(c-c0)[:,None]
    return field[r0,c0]*(1-fr)*(1-fc)+field[r1,c0]*fr*(1-fc)+field[r0,c1]*(1-fr)*fc+field[r1,c1]*fr*fc


def field_roughness(field: np.ndarray) -> float:
    d = np.vstack((np.diff(field,axis=0).reshape(-1,3), np.diff(field,axis=1).reshape(-1,3)))
    return float(np.sqrt(np.mean(np.sum(d*d,axis=1))))


def fit_field(actual: dict[str,np.ndarray], base: np.ndarray, labels: np.ndarray, rc: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray,list[dict[str,object]]]:
    screen=[]; candidates=[]
    for sigma in FIELD_SIGMAS:
        field=np.zeros((ROWS,COLUMNS,3),float)
        for iteration in range(FIELD_ITERATIONS):
            current=base+interpolate_field(field,rc,cc); target=point_maps(current,labels)
            obs=np.zeros_like(field); weights=np.zeros((ROWS,COLUMNS))
            for row in range(ROWS):
                for column in range(COLUMNS):
                    key=cid(row,column)
                    a=sample(actual[key][~split_mask(actual[key])]); t=sample(target[key][~split_mask(target[key])])
                    ah=np.vstack([actual[n] for n in neighbor_ids(row,column) if len(actual[n])])
                    th=np.vstack([target[n] for n in neighbor_ids(row,column) if len(target[n])])
                    dt,it=cKDTree(ah).query(t,workers=-1); da,ia=cKDTree(th).query(a,workers=-1)
                    limt=min(5.,float(np.quantile(dt,.72))); lima=min(5.,float(np.quantile(da,.72)))
                    vectors=np.vstack((ah[it[dt<=limt]]-t[dt<=limt],a[da<=lima]-th[ia[da<=lima]]))
                    if len(vectors)<30: continue
                    med=np.median(vectors,axis=0); radial=np.linalg.norm(vectors-med,axis=1); mad=float(np.median(radial))
                    keep=radial<=max(.75,2.5*mad); obs[row,column]=np.median(vectors[keep],axis=0)
                    weights[row,column]=min(1.,np.count_nonzero(keep)/800)/(1+mad)
            increment=np.zeros_like(field)
            for axis in range(3):
                num=ndimage.gaussian_filter(obs[:,:,axis]*weights,sigma=sigma,mode="nearest")
                den=ndimage.gaussian_filter(weights,sigma=sigma,mode="nearest")
                increment[:,:,axis]=num/np.maximum(den,1e-6)
            field += FIELD_DAMPING*increment
            mag=np.linalg.norm(field,axis=2); field*=np.minimum(1.,FIELD_MAX_VOX/np.maximum(mag,1e-12))[:,:,None]
        current=base+interpolate_field(field,rc,cc); rows,_=halo_metrics(actual,point_maps(current,labels),True)
        p90=float(np.percentile([x["bidirectional_mean_um"] for x in rows],90))
        record={"sigma_cells":sigma,"heldout_bidirectional_mean_um":equal_cell(rows),"heldout_p90_cell_mean_um":p90,"field_rms_um":float(np.sqrt(np.mean(np.sum(field*field,axis=2))))*VOXEL_UM,"field_max_um":float(np.max(np.linalg.norm(field,axis=2)))*VOXEL_UM,"roughness_um":field_roughness(field)*VOXEL_UM,"selected":False}
        screen.append(record); candidates.append((record["heldout_bidirectional_mean_um"],field))
        print(f"field sigma {sigma}: heldout bi={record['heldout_bidirectional_mean_um']:.1f} um",flush=True)
    best=int(np.argmin([x[0] for x in candidates])); screen[best]["selected"]=True
    return candidates[best][1],screen


def screen_outer_boundaries(all_actual: np.ndarray, base_labels: np.ndarray, target: dict[str,np.ndarray], grid: np.ndarray, z_edges: np.ndarray, nominal: np.ndarray) -> tuple[np.ndarray,list[dict[str,object]]]:
    selected=nominal.copy(); records=[]
    for row in range(ROWS):
        row_mask=(all_actual[:,0]>=z_edges[row])&(all_actual[:,0]<z_edges[row+1])
        x0=grid[row,2,1]
        trials=[]
        for offset in OUTER_OFFSETS:
            stop=float(np.clip(nominal[row]+offset,x0+12,all_actual[:,2].max()+1))
            aq=all_actual[row_mask&(all_actual[:,2]>=x0)&(all_actual[:,2]<stop)]
            tq=target[cid(row,2)]
            if len(aq)<100 or len(tq)<100: continue
            av=aq[split_mask(aq)]; tv=tq[split_mask(tq)]
            ctt=float(np.mean(cKDTree(tq).query(av,workers=-1)[0]))*VOXEL_UM
            ttc=float(np.mean(cKDTree(aq).query(tv,workers=-1)[0]))*VOXEL_UM
            bi=.5*(ctt+ttc)
            trials.append({"row":row,"offset_vox":offset,"outer_stop_x":stop,"heldout_ct_to_target_um":ctt,"heldout_target_to_ct_um":ttc,"heldout_bidirectional_um":bi,"ct_validation_points":len(av),"selected":False})
        baseline=min(trials,key=lambda x:abs(x["offset_vox"]))
        best=min(trials,key=lambda x:x["heldout_bidirectional_um"])
        if best["heldout_bidirectional_um"] < baseline["heldout_bidirectional_um"]-1.0:
            best["selected"]=True; selected[row]=best["outer_stop_x"]
        else:
            baseline["selected"]=True
        records.extend(trials)
    return selected,records


def aggregate(rows:list[dict[str,float]],arrays:dict[str,dict[str,np.ndarray]])->dict[str,float]:
    ctt=np.concatenate([x["ct_to_target"] for x in arrays.values()]); ttc=np.concatenate([x["target_to_ct"] for x in arrays.values()])
    return {"equal_cell_ct_to_target_mean_um":float(np.mean([x["ct_to_target_mean_um"] for x in rows])),"equal_cell_target_to_ct_mean_um":float(np.mean([x["target_to_ct_mean_um"] for x in rows])),"equal_cell_bidirectional_mean_um":equal_cell(rows),"pooled_ct_to_target_mean_um":float(np.mean(ctt)),"pooled_ct_to_target_std_um":float(np.std(ctt,ddof=1)),"pooled_target_to_ct_mean_um":float(np.mean(ttc)),"pooled_target_to_ct_std_um":float(np.std(ttc,ddof=1)),"pooled_combined_mean_um":float(np.mean(np.r_[ctt,ttc])),"pooled_combined_std_um":float(np.std(np.r_[ctt,ttc],ddof=1))}


def write_csv(path:Path,rows:list[dict[str,object]])->None:
    with path.open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def save_plots(rows:list[dict[str,float]],arrays:dict[str,dict[str,np.ndarray]],full_arrays:dict[str,np.ndarray],grid:np.ndarray,z_edges:np.ndarray,outer:np.ndarray,ct:np.ndarray)->None:
    ctt=np.concatenate([x["ct_to_target"] for x in arrays.values()]);ttc=np.concatenate([x["target_to_ct"] for x in arrays.values()]);full=np.concatenate(list(full_arrays.values()))
    upper=float(np.percentile(np.r_[ctt,ttc,full],99.5));bins=np.arange(0,math.ceil(upper/23)*23+23,23)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
    for ax,v,title,color in zip(axes,(ctt,ttc,full),("Overlap CT→target","Overlap target→CT","Full-thickness target→CT"),("#00a9c7","#d94ea8","#e69f00")):
        ax.hist(v,bins=bins,color=color,alpha=.78);ax.axvline(np.mean(v),color="black",label=f"mean {np.mean(v):.1f} µm");ax.set(xlabel="Unsigned SD (µm)",ylabel="Raw point count",title=title);ax.legend(frameon=False)
    fig.savefig(OUT/"final_octet_surface_deviation_distributions.png",dpi=220);plt.close(fig)
    projection=np.percentile(ct[:,:OVERLAP_Y_STOP,:],95,axis=1);lo,hi=np.percentile(projection,(1,99.7))
    fig,ax=plt.subplots(figsize=(9,14),constrained_layout=True);ax.imshow(projection,cmap="gray",vmin=lo,vmax=hi,aspect="auto")
    for row in range(ROWS):
        for column in range(COLUMNS):
            x0=grid[row,column,1];x1=grid[row,column+1,1] if column<2 else outer[row]
            color=("#37e36d" if column<2 else "#ffcc33")
            ax.add_patch(plt.Rectangle((x0,z_edges[row]),x1-x0,z_edges[row+1]-z_edges[row],fill=False,edgecolor=color,lw=1.1))
            ax.text(.5*(x0+x1),.5*(z_edges[row]+z_edges[row+1]),f"{row:02d},{column:02d}",fontsize=5.5,ha="center",va="center",bbox={"facecolor":"white","alpha":.7,"pad":.4,"edgecolor":"none"})
    ax.set(title="Recovered left-corner anchors and final gap-free ownership\nYellow: unsupported column-2 outer face screened with held-out SD",xlabel="scanner X voxel",ylabel="scanner Z voxel")
    fig.savefig(OUT/"final_octet_extraction_boundaries.png",dpi=220,bbox_inches="tight");plt.close(fig)


def save_interactive(actual:dict[str,np.ndarray],target:dict[str,np.ndarray],full:dict[str,np.ndarray],rows:list[dict[str,float]])->None:
    payload=[];rowmap={x["cell_id"]:x for x in rows}
    for row in range(ROWS):
        for column in range(COLUMNS):
            key=cid(row,column);center=np.mean(target[key],axis=0)
            def pts(a,n=1800):
                a=sample(a,n)-center;return np.round(a[:,[2,1,0]]*VOXEL_UM,1).tolist()
            payload.append({"id":key,"ct":pts(actual[key]),"overlap":pts(target[key]),"full":pts(full[key]),"m":rowmap[key]})
    data=json.dumps(payload,separators=(",",":"))
    (OUT/"final_octet_per_cell_interactive_3d.html").write_text(f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#111;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:9px 14px;background:#222;display:flex;gap:14px;align-items:center}}#plot{{min-height:0}}</style></head><body><header><b>Final octet observed cells</b><select id='pick'></select><label><input id='full' type='checkbox'> full nominal thickness</label><span id='stats'></span></header><div id='plot'></div><script>const cells={data},p=document.getElementById('pick');cells.forEach((c,i)=>{{let o=document.createElement('option');o.value=i;o.textContent=c.id;p.appendChild(o)}});function t(a,n,c,o){{return{{type:'scatter3d',mode:'markers',name:n,x:a.map(q=>q[0]),y:a.map(q=>q[1]),z:a.map(q=>q[2]),marker:{{size:1.7,color:c,opacity:o}}}}}}function draw(){{let c=cells[+p.value],q=[t(c.ct,'CT','#00ccec',.48),t(c.overlap,'overlap target','#ef4fff',.48)];if(document.getElementById('full').checked)q.push(t(c.full,'full target','#f2b632',.25));document.getElementById('stats').textContent=`CT→T ${{(+c.m.ct_to_target_mean_um).toFixed(1)}} · T→CT ${{(+c.m.target_to_ct_mean_um).toFixed(1)}} · bi ${{(+c.m.bidirectional_mean_um).toFixed(1)}} µm`;Plotly.react('plot',q,{{paper_bgcolor:'#111',font:{{color:'#eee'}},margin:{{l:0,r:0,t:0,b:0}},scene:{{aspectmode:'data',xaxis:{{title:'transverse'}},yaxis:{{title:'thickness'}},zaxis:{{title:'longitudinal'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}p.onchange=draw;document.getElementById('full').onchange=draw;draw();</script></body></html>""",encoding="utf-8")


def main()->None:
    OUT.mkdir(parents=True,exist_ok=True)
    grid,_,context_z=read_anchors();row_centers,z_edges,outer=geometry_from_anchors(grid,context_z)
    ct=tifffile.imread(CT_PATH).astype(np.float32);target_mask=np.load(TARGET_PATH).astype(bool)
    segmented=core.mask_at_threshold(ct,THRESHOLD)
    av,af=mesh_surface(segmented);apos=av+(np.asarray(ct.shape)-1)/2
    valid=(apos[:,1]<OVERLAP_Y_STOP)&(apos[:,1]>=0);av=apos[valid]
    nominal_labels=label_actual(av,grid,z_edges,outer);keep=nominal_labels!="outside";av=av[keep];nominal_labels=nominal_labels[keep]
    actual=point_maps(av,nominal_labels)
    local,local_faces=periodic_cell_mesh(target_mask)
    orientation_name,orientation,orientation_screen=select_orientation(local,actual,grid,row_centers,outer,target_mask.shape)
    full_base,tl,rc,cc=build_target(local,grid,row_centers,outer,target_mask.shape,orientation)
    overlap_keep=(full_base[:,1]>=0)&(full_base[:,1]<OVERLAP_Y_STOP)
    base=full_base[overlap_keep];labels=tl[overlap_keep];orc=rc[overlap_keep];occ=cc[overlap_keep]
    field,field_screen=fit_field(actual,base,labels,orc,occ)
    deformed=base+interpolate_field(field,orc,occ);target=point_maps(deformed,labels)
    outer,outer_screen=screen_outer_boundaries(av,nominal_labels,target,grid,z_edges,outer)
    revised_labels=label_actual(av,grid,z_edges,outer);keep=revised_labels!="outside";actual=point_maps(av[keep],revised_labels[keep])
    field,field_screen_final=fit_field(actual,base,labels,orc,occ)
    deformed=base+interpolate_field(field,orc,occ);target=point_maps(deformed,labels)
    full_deformed=full_base+interpolate_field(field,rc,cc);full_target=point_maps(full_deformed,tl)
    rows,arrays=halo_metrics(actual,target,False)
    full_arrays={}
    for row in range(ROWS):
        for column in range(COLUMNS):
            key=cid(row,column);ah=np.vstack([actual[n] for n in neighbor_ids(row,column) if len(actual[n])]);full_arrays[key]=cKDTree(ah).query(full_target[key],workers=-1)[0]*VOXEL_UM
    for item in rows:
        values=full_arrays[item["cell_id"]];item["full_thickness_target_to_ct_mean_um"]=float(np.mean(values));item["full_thickness_target_to_ct_std_um"]=float(np.std(values,ddof=1));item["full_target_coverage_46um"]=float(np.mean(values<=46));item["full_target_coverage_92um"]=float(np.mean(values<=92));item["full_target_coverage_138um"]=float(np.mean(values<=138))
    write_csv(OUT/"final_octet_cell_surface_deviation.csv",rows);write_csv(OUT/"orientation_screen.csv",orientation_screen);write_csv(OUT/"smooth_field_screen_initial.csv",field_screen);write_csv(OUT/"smooth_field_screen_final.csv",field_screen_final);write_csv(OUT/"column2_outer_boundary_screen.csv",outer_screen)
    save_plots(rows,arrays,full_arrays,grid,z_edges,outer,ct);save_interactive(actual,target,full_target,rows)
    summary={"dataset":str(CT_ROOT),"intended_grid":[INTENDED_ROWS,1,INTENDED_COLUMNS],"observed_complete_grid":[ROWS,1,COLUMNS],"cells_analyzed":ROWS*COLUMNS,"additional_partial_context_anchors":1,"intended_cells_not_analyzed":INTENDED_ROWS*INTENDED_COLUMNS-ROWS*COLUMNS,"intended_cells_with_no_recovered_anchor":INTENDED_ROWS*INTENDED_COLUMNS-ROWS*COLUMNS-1,"warning":"Design cells without a complete recovered anchor may be absent from the print or outside the mini-volume CT crop; they are not assigned a surface distance. The one partial cell is context only.","anchor_landmark":"projected left corner, explicitly not geometric center","threshold_raw":THRESHOLD,"overlap_scanner_y":[0,OVERLAP_Y_STOP],"nominal_target_thickness_voxels":int(target_mask.shape[1]),"retained_overlap_fraction_of_nominal_thickness":OVERLAP_Y_STOP/target_mask.shape[1],"estimated_missing_nominal_thickness_fraction":1-OVERLAP_Y_STOP/target_mask.shape[1],"selected_orientation":orientation_name,"overlap_point_surface_deviation":aggregate(rows,arrays),"full_thickness_target_to_ct":{"equal_cell_mean_um":float(np.mean([x["full_thickness_target_to_ct_mean_um"] for x in rows])),"cell_to_cell_std_um":float(np.std([x["full_thickness_target_to_ct_mean_um"] for x in rows],ddof=1)),"pooled_mean_um":float(np.mean(np.concatenate(list(full_arrays.values())))),"pooled_std_um":float(np.std(np.concatenate(list(full_arrays.values())),ddof=1)),"coverage_46um":float(np.mean(np.concatenate(list(full_arrays.values()))<=46)),"coverage_92um":float(np.mean(np.concatenate(list(full_arrays.values()))<=92)),"coverage_138um":float(np.mean(np.concatenate(list(full_arrays.values()))<=138))},"field":{"rms_um":float(np.sqrt(np.mean(np.sum(field*field,axis=2))))*VOXEL_UM,"max_um":float(np.max(np.linalg.norm(field,axis=2)))*VOXEL_UM},"outer_boundary":{"nominal_stop_x":geometry_from_anchors(grid,context_z)[2].tolist(),"selected_stop_x":outer.tolist(),"rows_changed":int(np.count_nonzero(abs(outer-geometry_from_anchors(grid,context_z)[2])>.1))}}
    (OUT/"final_octet_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    np.savez_compressed(OUT/"final_octet_pointmaps_and_field.npz",actual_points=np.vstack(list(actual.values())),target_overlap_points=deformed,target_full_points=full_deformed,target_labels=tl,field_vox=field,outer_stop_x=outer,z_edges=z_edges,anchor_grid_zx=grid)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
