"""Audit whether Schwarz-P point, mesh, and target views share one orientation."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


HERE = Path(__file__).resolve().parent.parent
ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
OUT = HERE / "standardized_ct_analysis" / "Figures" / "schwarzp_extracted_ct_clouds"
MAPS = ROOT / "final_schwarzp_pointmaps_and_field.npz"
VIEWER = (
    ROOT
    / "representative_cell_alignment_visuals"
    / "low_sd_typical_cell_r11_c02"
    / "06_low_sd_ct_target_mesh_interactive_3d.html"
)
CELL = "cell_r11_c02"
VOXEL_UM = 46.0
CT_COLOR = "#00A8C6"
TARGET_COLOR = "#D946C5"
RENDER_SIZE = (760, 600)


def viewer_payload() -> dict:
    text = VIEWER.read_text(encoding="utf-8")
    start = text.find("const d=")
    end = text.find(",plot=document", start)
    if start < 0 or end < 0:
        raise RuntimeError(f"Could not parse {VIEWER}")
    return json.loads(text[start + len("const d=") : end])


def polydata(item: dict) -> pv.PolyData:
    vertices = np.asarray(item["v"], dtype=float)
    triangles = np.asarray(item["f"], dtype=np.int64)
    faces = np.column_stack(
        (np.full(len(triangles), 3, dtype=np.int64), triangles)
    ).ravel()
    return pv.PolyData(vertices, faces).clean(tolerance=0.0).triangulate()


def point_clouds() -> tuple[np.ndarray, np.ndarray]:
    arrays = np.load(MAPS)
    points = np.asarray(arrays["actual_points"], dtype=float)
    labels = arrays["actual_labels"].astype(str)
    target = np.asarray(arrays["target_overlap_points"], dtype=float)
    target_labels = arrays["target_overlap_labels"].astype(str)
    target_owned = target[target_labels == CELL]
    center = np.mean(target_owned, axis=0)
    owned = points[labels == CELL]
    ct_display = ((owned - center) * VOXEL_UM)[:, [2, 1, 0]]
    target_display = ((target_owned - center) * VOXEL_UM)[:, [2, 1, 0]]
    return ct_display, target_display


def combined_bounds(*arrays: np.ndarray) -> tuple[float, ...]:
    joined = np.vstack(arrays)
    center = 0.5 * (np.min(joined, axis=0) + np.max(joined, axis=0))
    radius = 0.54 * float(np.max(np.ptp(joined, axis=0)))
    return (
        center[0] - radius,
        center[0] + radius,
        center[1] - radius,
        center[1] + radius,
        center[2] - radius,
        center[2] + radius,
    )


def render(
    bounds: tuple[float, ...],
    *,
    points: np.ndarray | None = None,
    ct: pv.PolyData | None = None,
    target: pv.PolyData | None = None,
    target_points: np.ndarray | None = None,
) -> np.ndarray:
    plotter = pv.Plotter(off_screen=True, window_size=RENDER_SIZE)
    plotter.set_background("white")
    if points is not None:
        plotter.add_points(
            points,
            color=CT_COLOR,
            opacity=0.70,
            point_size=2.7,
            render_points_as_spheres=False,
        )
    if target_points is not None:
        plotter.add_points(
            target_points,
            color=TARGET_COLOR,
            opacity=0.62 if points is None else 0.46,
            point_size=2.7,
            render_points_as_spheres=False,
        )
    if ct is not None:
        plotter.add_mesh(
            ct,
            color=CT_COLOR,
            opacity=0.98 if target is None else 0.76,
            smooth_shading=True,
            ambient=0.31,
            diffuse=0.72,
            specular=0.11,
            specular_power=15,
        )
    if target is not None:
        plotter.add_mesh(
            target,
            color=TARGET_COLOR,
            opacity=0.94 if ct is None else 0.31,
            smooth_shading=True,
            ambient=0.33,
            diffuse=0.69,
            specular=0.10,
            specular_power=14,
        )
    corners = np.asarray(
        [
            [bounds[i], bounds[j], bounds[k]]
            for i in (0, 1)
            for j in (2, 3)
            for k in (4, 5)
        ],
        dtype=float,
    )
    plotter.add_points(corners, opacity=0.0, point_size=1)
    plotter.view_isometric()
    plotter.camera.parallel_projection = True
    plotter.reset_camera(bounds=bounds)
    plotter.camera.zoom(1.15)
    image = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    return image


def save_interactive_orientation_explorer(
    ct_points: np.ndarray, target_points: np.ndarray
) -> Path:
    """Write a side-by-side manual point-cloud orientation explorer."""

    def sampled(values: np.ndarray, maximum: int) -> np.ndarray:
        if len(values) <= maximum:
            return values
        return values[np.linspace(0, len(values) - 1, maximum, dtype=int)]

    ct_show = sampled(ct_points, 10000)
    target_show = sampled(target_points, 8000)
    joined = np.vstack((ct_show, target_show))
    center = 0.5 * (np.min(joined, axis=0) + np.max(joined, axis=0))
    radius = 0.56 * float(np.max(np.ptp(joined, axis=0)))
    ranges = [[float(value - radius), float(value + radius)] for value in center]
    payload = {
        "cell": CELL,
        "ct": np.round(ct_show, 1).tolist(),
        "target": np.round(target_show, 1).tolist(),
        "ranges": ranges,
        "axes": {
            "x": "transverse z (um)",
            "y": "thickness rho (um)",
            "z": "longitudinal l (um)",
        },
    }
    template = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Schwarz-P r11_c02 manual orientation explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{height:100%;margin:0;background:#111;color:#eee;font:14px Arial,sans-serif}
body{display:grid;grid-template-rows:auto auto 1fr;min-height:0}
header{padding:9px 14px;background:#202020;display:flex;gap:16px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #444}
.controls{padding:8px 14px;background:#181818;display:flex;gap:15px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #333}
.slider{display:grid;grid-template-columns:auto 175px 48px;gap:7px;align-items:center}
input[type=range]{width:175px}.value{font-variant-numeric:tabular-nums;color:#fff;text-align:right}
button{background:#343434;color:#eee;border:1px solid #666;border-radius:4px;padding:5px 9px;cursor:pointer}button:hover{background:#474747}
#plots{display:grid;grid-template-columns:1fr 1fr;min-height:0;gap:1px;background:#333}
.panel{display:grid;grid-template-rows:auto 1fr;min-width:0;min-height:0;background:#111}
.panel h2{font-size:15px;text-align:center;margin:7px 0 0}.plot{min-width:0;min-height:0}
.note{color:#bbb}.angles{color:#ffd166;font-weight:bold}
@media(max-width:900px){#plots{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}
</style></head><body>
<header>
  <b>Schwarz-P cell r11_c02 — manual CT/target orientation explorer</b>
  <label><input id="lock" type="checkbox" checked> synchronize camera views</label>
  <span class="note">Drag: orbit · wheel: zoom · Shift+drag: pan</span>
</header>
<div class="controls">
  <div class="slider"><label for="rotL">Target about l</label><input id="rotL" type="range" min="-180" max="180" step="1" value="0"><span id="valL" class="value">0°</span></div>
  <div class="slider"><label for="rotR">Target about rho</label><input id="rotR" type="range" min="-180" max="180" step="1" value="0"><span id="valR" class="value">0°</span></div>
  <div class="slider"><label for="rotZ">Target about z</label><input id="rotZ" type="range" min="-180" max="180" step="1" value="0"><span id="valZ" class="value">0°</span></div>
  <button id="resetRot">Reset target rotation</button><button id="resetCam">Reset cameras</button><button id="save">Download angles</button>
  <span id="readout" class="angles">l 0°, rho 0°, z 0°</span>
</div>
<div id="plots">
  <section class="panel"><h2>Extracted CT point cloud</h2><div id="ctPlot" class="plot"></div></section>
  <section class="panel"><h2>Fitted ideal target point cloud</h2><div id="targetPlot" class="plot"></div></section>
</div>
<script>
const d=__DATA__;
const cyan='#00A8C6', magenta='#D946C5';
const rotL=document.getElementById('rotL'),rotR=document.getElementById('rotR'),rotZ=document.getElementById('rotZ');
const valL=document.getElementById('valL'),valR=document.getElementById('valR'),valZ=document.getElementById('valZ');
const readout=document.getElementById('readout'),lock=document.getElementById('lock');
const ctPlot=document.getElementById('ctPlot'),targetPlot=document.getElementById('targetPlot');
const initialCamera={eye:{x:1.55,y:-1.45,z:1.15},up:{x:0,y:0,z:1},center:{x:0,y:0,z:0},projection:{type:'orthographic'}};
const config={responsive:true,scrollZoom:true,displaylogo:false,toImageButtonOptions:{format:'png',scale:2}};
function trace(points,name,color,opacity){return{type:'scatter3d',mode:'markers',name:name,x:points.map(p=>p[0]),y:points.map(p=>p[1]),z:points.map(p=>p[2]),marker:{size:2,color:color,opacity:opacity}}}
function layout(title){return{paper_bgcolor:'#111',plot_bgcolor:'#111',font:{color:'#eee'},margin:{l:0,r:0,t:0,b:0},showlegend:false,scene:{camera:initialCamera,aspectmode:'cube',xaxis:{title:d.axes.x,range:d.ranges[0],backgroundcolor:'#161616',gridcolor:'#444',zerolinecolor:'#777'},yaxis:{title:d.axes.y,range:d.ranges[1],backgroundcolor:'#161616',gridcolor:'#444',zerolinecolor:'#777'},zaxis:{title:d.axes.z,range:d.ranges[2],backgroundcolor:'#161616',gridcolor:'#444',zerolinecolor:'#777'}}}}
const original=d.target.map(p=>p.slice());
const centroid=[0,1,2].map(k=>original.reduce((s,p)=>s+p[k],0)/original.length);
function angles(){return[Number(rotL.value),Number(rotR.value),Number(rotZ.value)]}
function rotatedTarget(){
  const a=angles().map(v=>v*Math.PI/180),cl=Math.cos(a[0]),sl=Math.sin(a[0]),cr=Math.cos(a[1]),sr=Math.sin(a[1]),cz=Math.cos(a[2]),sz=Math.sin(a[2]);
  return original.map(p=>{
    let x=p[0]-centroid[0],y=p[1]-centroid[1],z=p[2]-centroid[2];
    let x1=cl*x-sl*y,y1=sl*x+cl*y,z1=z;                 // about physical l = display Z
    let x2=cr*x1+sr*z1,y2=y1,z2=-sr*x1+cr*z1;         // about physical rho = display Y
    let x3=x2,y3=cz*y2-sz*z2,z3=sz*y2+cz*z2;          // about physical z = display X
    return[x3+centroid[0],y3+centroid[1],z3+centroid[2]];
  });
}
function updateTarget(){
  const p=rotatedTarget(),a=angles();
  Plotly.restyle('targetPlot',{x:[p.map(q=>q[0])],y:[p.map(q=>q[1])],z:[p.map(q=>q[2])]},[0]);
  valL.textContent=a[0]+'°';valR.textContent=a[1]+'°';valZ.textContent=a[2]+'°';
  readout.textContent=`l ${a[0]}°, rho ${a[1]}°, z ${a[2]}°`;
}
Promise.all([
  Plotly.newPlot('ctPlot',[trace(d.ct,'CT',cyan,.72)],layout('CT'),config),
  Plotly.newPlot('targetPlot',[trace(d.target,'target',magenta,.68)],layout('target'),config)
]).then(()=>{
  let syncing=false;
  function syncCamera(other,event){
    if(!lock.checked||syncing||!event['scene.camera'])return;
    syncing=true;Plotly.relayout(other,{'scene.camera':event['scene.camera']}).finally(()=>syncing=false);
  }
  ctPlot.on('plotly_relayout',e=>syncCamera('targetPlot',e));
  targetPlot.on('plotly_relayout',e=>syncCamera('ctPlot',e));
});
[rotL,rotR,rotZ].forEach(s=>s.addEventListener('input',updateTarget));
document.getElementById('resetRot').onclick=()=>{rotL.value=rotR.value=rotZ.value=0;updateTarget()};
document.getElementById('resetCam').onclick=()=>{Plotly.relayout('ctPlot',{'scene.camera':initialCamera});Plotly.relayout('targetPlot',{'scene.camera':initialCamera})};
function cameraState(div){
  const c=div._fullLayout.scene.camera;
  return {eye:{x:c.eye.x,y:c.eye.y,z:c.eye.z},up:{x:c.up.x,y:c.up.y,z:c.up.z},center:{x:c.center.x,y:c.center.y,z:c.center.z},projection:{type:c.projection.type}};
}
document.getElementById('save').onclick=()=>{
  const a=angles(),record={cell:d.cell,rotation_degrees:{l:a[0],rho:a[1],z:a[2]},rotation_order:'l then rho then z; fixed physical axes',ct_camera:cameraState(ctPlot),target_camera:cameraState(targetPlot),note:'display-only manual orientation proposal; not applied to quantitative registration'};
  const blob=new Blob([JSON.stringify(record,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');
  link.href=url;link.download=d.cell+'_manual_orientation.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
</script></body></html>"""
    destination = OUT / "schwarzp_r11_c02_manual_orientation_explorer.html"
    destination.write_text(
        template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))),
        encoding="utf-8",
    )
    return destination


def save_selectable_orientation_explorer() -> Path:
    """Write the all-cell version of the manual point-cloud explorer."""

    def sampled(values: np.ndarray, maximum: int) -> np.ndarray:
        if len(values) <= maximum:
            return values
        return values[np.linspace(0, len(values) - 1, maximum, dtype=int)]

    def encoded(values: np.ndarray) -> dict[str, object]:
        maximum = float(np.max(np.abs(values))) if len(values) else 0.0
        scale = max(0.1, maximum / 32000.0)
        quantized = np.rint(values / scale).astype("<i2")
        return {
            "n": int(len(values)),
            "scale": float(scale),
            "data": base64.b64encode(quantized.tobytes()).decode("ascii"),
        }

    arrays = np.load(MAPS)
    actual = np.asarray(arrays["actual_points"], dtype=float)
    actual_labels = arrays["actual_labels"].astype(str)
    target = np.asarray(arrays["target_overlap_points"], dtype=float)
    target_labels = arrays["target_overlap_labels"].astype(str)
    cell_ids = sorted(
        set(actual_labels).intersection(target_labels),
        key=lambda value: tuple(
            int(piece[1:]) for piece in value.replace("cell_", "").split("_")
        ),
    )
    cells: dict[str, object] = {}
    for cell_id in cell_ids:
        row = int(cell_id.split("_")[1][1:])
        ct_owned = actual[actual_labels == cell_id]
        target_owned = target[target_labels == cell_id]
        if not len(ct_owned) or not len(target_owned):
            continue
        center = np.mean(target_owned, axis=0)
        ct_display = ((ct_owned - center) * VOXEL_UM)[:, [2, 1, 0]]
        target_display = ((target_owned - center) * VOXEL_UM)[:, [2, 1, 0]]
        cells[cell_id] = {
            "ct": encoded(sampled(ct_display, 6000)),
            "target": encoded(sampled(target_display, 5000)),
            "included": row >= 1,
        }
    payload = {
        "default_cell": CELL,
        "cells": cells,
        "axes": {
            "x": "transverse z (um)",
            "y": "thickness rho (um)",
            "z": "longitudinal l (um)",
        },
    }
    template = r"""<!doctype html><html><head><meta charset="utf-8">
<title>Schwarz-P selectable manual orientation explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{height:100%;margin:0;background:#111;color:#eee;font:14px Arial,sans-serif}body{display:grid;grid-template-rows:auto auto 1fr;min-height:0}
header,.controls{padding:8px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #444}header{background:#202020}.controls{background:#181818}
select,button{background:#303030;color:#eee;border:1px solid #666;border-radius:4px;padding:5px 8px}button{cursor:pointer}button:hover{background:#484848}
.slider{display:grid;grid-template-columns:auto 170px 48px;gap:6px;align-items:center}input[type=range]{width:170px}.value{font-variant-numeric:tabular-nums;text-align:right}
#plots{display:grid;grid-template-columns:1fr 1fr;min-height:0;gap:1px;background:#333}.panel{display:grid;grid-template-rows:auto 1fr;min-width:0;min-height:0;background:#111}.panel h2{font-size:15px;text-align:center;margin:7px 0 0}.plot{min-width:0;min-height:0}.note{color:#bbb}.angles{color:#ffd166;font-weight:bold}
@media(max-width:900px){#plots{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}
</style></head><body>
<header><b id="heading">Schwarz-P manual CT/target orientation explorer</b><label>Cell <select id="cellSelect"></select></label><label><input id="lock" type="checkbox" checked> synchronize camera views</label><span id="cellStatus" class="note"></span><span class="note">Drag: orbit | wheel: zoom | Shift+drag: pan</span></header>
<div class="controls">
<div class="slider"><label>Target about l</label><input id="rotL" type="range" min="-180" max="180" step="1" value="0"><span id="valL" class="value">0 deg</span></div>
<div class="slider"><label>Target about rho</label><input id="rotR" type="range" min="-180" max="180" step="1" value="0"><span id="valR" class="value">0 deg</span></div>
<div class="slider"><label>Target about z</label><input id="rotZ" type="range" min="-180" max="180" step="1" value="0"><span id="valZ" class="value">0 deg</span></div>
<button id="resetRot">Reset target rotation</button><button id="resetCam">Reset cameras</button><button id="save">Download angles</button><span id="readout" class="angles">l 0, rho 0, z 0 deg</span></div>
<div id="plots"><section class="panel"><h2>Extracted CT point cloud</h2><div id="ctPlot" class="plot"></div></section><section class="panel"><h2>Fitted ideal target point cloud</h2><div id="targetPlot" class="plot"></div></section></div>
<script>
const d=__DATA__,cyan='#00A8C6',magenta='#D946C5';
const E=id=>document.getElementById(id),rotL=E('rotL'),rotR=E('rotR'),rotZ=E('rotZ'),lock=E('lock'),cellSelect=E('cellSelect'),ctPlot=E('ctPlot'),targetPlot=E('targetPlot');
const initialCamera={eye:{x:1.55,y:-1.45,z:1.15},up:{x:0,y:0,z:1},center:{x:0,y:0,z:0},projection:{type:'orthographic'}},config={responsive:true,scrollZoom:true,displaylogo:false,toImageButtonOptions:{format:'png',scale:2}};
function decode(item){const raw=atob(item.data),buffer=new ArrayBuffer(raw.length),bytes=new Uint8Array(buffer);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);const view=new DataView(buffer),out=[];for(let i=0;i<item.n;i++)out.push([view.getInt16(i*6,true)*item.scale,view.getInt16(i*6+2,true)*item.scale,view.getInt16(i*6+4,true)*item.scale]);return out}
function trace(p,n,c,o){return{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{size:2,color:c,opacity:o}}}
function rangesFor(a,b){const all=a.concat(b),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];all.forEach(p=>{for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k])}});const c=lo.map((v,k)=>(v+hi[k])/2),r=.56*Math.max(...hi.map((v,k)=>v-lo[k]));return c.map(v=>[v-r,v+r])}
let currentCell=d.default_cell,currentCT=[],original=[],centroid=[0,0,0],ranges=[[-1,1],[-1,1],[-1,1]];
function layout(){return{paper_bgcolor:'#111',font:{color:'#eee'},margin:{l:0,r:0,t:0,b:0},showlegend:false,scene:{camera:initialCamera,aspectmode:'cube',xaxis:{title:d.axes.x,range:ranges[0],backgroundcolor:'#161616',gridcolor:'#444'},yaxis:{title:d.axes.y,range:ranges[1],backgroundcolor:'#161616',gridcolor:'#444'},zaxis:{title:d.axes.z,range:ranges[2],backgroundcolor:'#161616',gridcolor:'#444'}}}}
function angles(){return[Number(rotL.value),Number(rotR.value),Number(rotZ.value)]}
function rotated(){const a=angles().map(v=>v*Math.PI/180),cl=Math.cos(a[0]),sl=Math.sin(a[0]),cr=Math.cos(a[1]),sr=Math.sin(a[1]),cz=Math.cos(a[2]),sz=Math.sin(a[2]);return original.map(p=>{let x=p[0]-centroid[0],y=p[1]-centroid[1],z=p[2]-centroid[2];let x1=cl*x-sl*y,y1=sl*x+cl*y,z1=z,x2=cr*x1+sr*z1,y2=y1,z2=-sr*x1+cr*z1,x3=x2,y3=cz*y2-sz*z2,z3=sz*y2+cz*z2;return[x3+centroid[0],y3+centroid[1],z3+centroid[2]]})}
function updateTarget(){const p=rotated(),a=angles();Plotly.restyle(targetPlot,{x:[p.map(q=>q[0])],y:[p.map(q=>q[1])],z:[p.map(q=>q[2])]},[0]);E('valL').textContent=a[0]+' deg';E('valR').textContent=a[1]+' deg';E('valZ').textContent=a[2]+' deg';E('readout').textContent=`l ${a[0]}, rho ${a[1]}, z ${a[2]} deg`}
function resetRotation(){rotL.value=rotR.value=rotZ.value=0;updateTarget()}
function loadCell(cell,resetCamera=true){currentCell=cell;const item=d.cells[cell];currentCT=decode(item.ct);original=decode(item.target);centroid=[0,1,2].map(k=>original.reduce((s,p)=>s+p[k],0)/original.length);ranges=rangesFor(currentCT,original);E('heading').textContent=`Schwarz-P ${cell.replace('cell_','')} - manual CT/target orientation explorer`;E('cellStatus').textContent=item.included?'included in final 80-cell analysis':'row 0 context / excluded from final statistics';Plotly.restyle(ctPlot,{x:[currentCT.map(q=>q[0])],y:[currentCT.map(q=>q[1])],z:[currentCT.map(q=>q[2])]},[0]);resetRotation();const u={'scene.xaxis.range':ranges[0],'scene.yaxis.range':ranges[1],'scene.zaxis.range':ranges[2]};Plotly.relayout(ctPlot,u);Plotly.relayout(targetPlot,u);if(resetCamera){Plotly.relayout(ctPlot,{'scene.camera':initialCamera});Plotly.relayout(targetPlot,{'scene.camera':initialCamera})}}
Object.keys(d.cells).forEach(cell=>{const o=document.createElement('option');o.value=cell;o.textContent=d.cells[cell].included?cell.replace('cell_',''):`${cell.replace('cell_','')} (context/excluded)`;cellSelect.appendChild(o)});cellSelect.value=d.default_cell;
const first=d.cells[d.default_cell];currentCT=decode(first.ct);original=decode(first.target);centroid=[0,1,2].map(k=>original.reduce((s,p)=>s+p[k],0)/original.length);ranges=rangesFor(currentCT,original);
Promise.all([Plotly.newPlot(ctPlot,[trace(currentCT,'CT',cyan,.72)],layout(),config),Plotly.newPlot(targetPlot,[trace(original,'target',magenta,.68)],layout(),config)]).then(()=>{let syncing=false;function sync(other,e){if(!lock.checked||syncing||!e['scene.camera'])return;syncing=true;Plotly.relayout(other,{'scene.camera':e['scene.camera']}).finally(()=>syncing=false)}ctPlot.on('plotly_relayout',e=>sync(targetPlot,e));targetPlot.on('plotly_relayout',e=>sync(ctPlot,e));loadCell(d.default_cell,false)});
[rotL,rotR,rotZ].forEach(s=>s.addEventListener('input',updateTarget));cellSelect.onchange=()=>loadCell(cellSelect.value,true);E('resetRot').onclick=resetRotation;E('resetCam').onclick=()=>{Plotly.relayout(ctPlot,{'scene.camera':initialCamera});Plotly.relayout(targetPlot,{'scene.camera':initialCamera})};
function cameraState(div){const c=div._fullLayout.scene.camera;return{eye:{x:c.eye.x,y:c.eye.y,z:c.eye.z},up:{x:c.up.x,y:c.up.y,z:c.up.z},center:{x:c.center.x,y:c.center.y,z:c.center.z},projection:{type:c.projection.type}}}
E('save').onclick=()=>{const a=angles(),record={cell:currentCell,rotation_degrees:{l:a[0],rho:a[1],z:a[2]},rotation_order:'l then rho then z; fixed physical axes',ct_camera:cameraState(ctPlot),target_camera:cameraState(targetPlot),note:'display-only manual orientation proposal; not applied to quantitative registration'},blob=new Blob([JSON.stringify(record,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=currentCell+'_manual_orientation.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
</script></body></html>"""
    destination = OUT / "schwarzp_selectable_manual_orientation_explorer.html"
    destination.write_text(
        template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = viewer_payload()
    points, target_points = point_clouds()
    ct = polydata(payload["ct"])
    target = polydata(payload["target"])
    bounds = combined_bounds(points, ct.points, target.points)
    panels = (
        ("Extracted CT point cloud", render(bounds, points=points)),
        ("Native CT triangle mesh", render(bounds, ct=ct)),
        ("Fitted ideal target mesh", render(bounds, target=target)),
        ("CT/target overlay", render(bounds, ct=ct, target=target)),
    )
    figure, axes = plt.subplots(1, 4, figsize=(11.69, 4.1), facecolor="white")
    for label, panel, axis in zip(
        (item[0] for item in panels),
        (item[1] for item in panels),
        axes,
    ):
        axis.imshow(panel)
        axis.set_title(label, fontsize=9, fontweight="semibold")
        axis.axis("off")
    figure.suptitle(
        "Schwarz-P r11_c02 orientation audit — identical coordinates, camera, projection, and bounds",
        fontsize=12,
        fontweight="semibold",
        y=0.96,
    )
    figure.text(
        0.5,
        0.035,
        "All panels: x = transverse z, y = thickness rho, z = longitudinal l; PyVista isometric parallel projection.",
        ha="center",
        fontsize=8,
    )
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.10, top=0.86, wspace=0.01)
    stem = OUT / "schwarzp_r11_c02_orientation_audit"
    figure.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(figure)
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {stem.with_suffix('.pdf')}")

    point_bounds = combined_bounds(points, target_points)
    point_panels = (
        ("Extracted CT point cloud", render(point_bounds, points=points)),
        ("Fitted ideal target point cloud", render(point_bounds, target_points=target_points)),
        (
            "CT/target point-cloud overlay",
            render(point_bounds, points=points, target_points=target_points),
        ),
    )
    point_figure, point_axes = plt.subplots(
        1, 3, figsize=(11.69, 4.5), facecolor="white"
    )
    for (label, panel), axis in zip(point_panels, point_axes):
        axis.imshow(panel)
        axis.set_title(label, fontsize=10, fontweight="semibold")
        axis.axis("off")
    point_figure.suptitle(
        "Schwarz-P r11_c02 point-cloud orientation audit — no triangle meshes",
        fontsize=12,
        fontweight="semibold",
        y=0.96,
    )
    point_figure.text(
        0.5,
        0.035,
        "Cyan: extracted CT  |  Magenta: fitted target  |  Identical centered coordinates, bounds, camera, and parallel projection.",
        ha="center",
        fontsize=8,
    )
    point_figure.subplots_adjust(
        left=0.015, right=0.985, bottom=0.10, top=0.86, wspace=0.01
    )
    point_stem = OUT / "schwarzp_r11_c02_point_cloud_orientation_audit"
    point_figure.savefig(point_stem.with_suffix(".png"), dpi=300, facecolor="white")
    point_figure.savefig(point_stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(point_figure)
    print(f"Saved {point_stem.with_suffix('.png')}")
    print(f"Saved {point_stem.with_suffix('.pdf')}")
    explorer = save_interactive_orientation_explorer(points, target_points)
    print(f"Saved {explorer}")
    selectable_explorer = save_selectable_orientation_explorer()
    print(f"Saved {selectable_explorer}")


if __name__ == "__main__":
    main()
