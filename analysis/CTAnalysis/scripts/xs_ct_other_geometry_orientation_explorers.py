"""Create selectable manual CT/target orientation explorers for three geometries."""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent.parent
GEOMETRY_ROOT = HERE / "standardized_ct_analysis" / "geometries"
OUT = HERE / "standardized_ct_analysis" / "Figures" / "manual_orientation_explorers"

GEOMETRIES = (
    (
        "Octet truss",
        "octet_truss",
        GEOMETRY_ROOT / "final_analysis_octet_22x4",
        "final_octet_per_cell_interactive_3d.html",
    ),
    (
        "Gyroid skeleton",
        "gyroid_skeleton",
        GEOMETRY_ROOT / "final_analysis_gyroid_skeleton_smooth_displacement",
        "final_analysis_per_cell_interactive_3d.html",
    ),
    (
        "Gyroid sheet",
        "gyroid_sheet",
        GEOMETRY_ROOT / "final_analysis_gyroid_sheet_23x4",
        "final_analysis_per_cell_interactive_3d.html",
    ),
)


def parse_cells(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    marker = "const cells="
    start = text.find(marker)
    if start < 0:
        raise RuntimeError(f"Could not parse embedded cells from {path}")
    payload = text[start + len(marker) :]
    cells, _ = json.JSONDecoder().raw_decode(payload)
    return cells


def low_sd_cell(folder: Path) -> str:
    path = folder / "representative_cell_alignment_visuals" / "representative_cell_selection.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return next(row["cell_id"] for row in rows if row["role"].startswith("low_sd"))


def sample(values: np.ndarray, maximum: int) -> np.ndarray:
    if len(values) <= maximum:
        return values
    return values[np.linspace(0, len(values) - 1, maximum, dtype=int)]


def encode(values: np.ndarray) -> dict[str, object]:
    maximum = float(np.max(np.abs(values))) if len(values) else 0.0
    scale = max(0.1, maximum / 32000.0)
    quantized = np.rint(values / scale).astype("<i2")
    return {
        "n": int(len(values)),
        "scale": float(scale),
        "data": base64.b64encode(quantized.tobytes()).decode("ascii"),
    }


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>__GEOMETRY__ selectable manual orientation explorer</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>html,body{height:100%;margin:0;background:#111;color:#eee;font:14px Arial,sans-serif}body{display:grid;grid-template-rows:auto auto 1fr;min-height:0}header,.controls{padding:8px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #444}header{background:#202020}.controls{background:#181818}select,button{background:#303030;color:#eee;border:1px solid #666;border-radius:4px;padding:5px 8px}button{cursor:pointer}.slider{display:grid;grid-template-columns:auto 170px 48px;gap:6px;align-items:center}input[type=range]{width:170px}.value{font-variant-numeric:tabular-nums;text-align:right}#plots{display:grid;grid-template-columns:1fr 1fr;min-height:0;gap:1px;background:#333}.panel{display:grid;grid-template-rows:auto 1fr;min-width:0;min-height:0;background:#111}.panel h2{font-size:15px;text-align:center;margin:7px 0 0}.plot{min-width:0;min-height:0}.note{color:#bbb}.angles{color:#ffd166;font-weight:bold}@media(max-width:900px){#plots{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}</style></head><body>
<header><b id="heading">__GEOMETRY__ manual CT/target orientation explorer</b><label>Cell <select id="cellSelect"></select></label><label><input id="lock" type="checkbox" checked> synchronize camera views</label><span id="status" class="note"></span><span class="note">Drag: orbit | wheel: zoom | Shift+drag: pan</span></header>
<div class="controls"><div class="slider"><label>Target about l</label><input id="rotL" type="range" min="-180" max="180" step="1" value="0"><span id="valL" class="value">0 deg</span></div><div class="slider"><label>Target about rho</label><input id="rotR" type="range" min="-180" max="180" step="1" value="0"><span id="valR" class="value">0 deg</span></div><div class="slider"><label>Target about z</label><input id="rotZ" type="range" min="-180" max="180" step="1" value="0"><span id="valZ" class="value">0 deg</span></div><button id="resetRot">Reset target rotation</button><button id="resetCam">Reset cameras</button><button id="save">Download angles</button><span id="readout" class="angles">l 0, rho 0, z 0 deg</span></div>
<div id="plots"><section class="panel"><h2>Extracted CT point cloud</h2><div id="ctPlot" class="plot"></div></section><section class="panel"><h2>Fitted ideal target point cloud</h2><div id="targetPlot" class="plot"></div></section></div>
<script>const d=__DATA__,cyan='#00A8C6',magenta='#D946C5',E=id=>document.getElementById(id),rotL=E('rotL'),rotR=E('rotR'),rotZ=E('rotZ'),lock=E('lock'),pick=E('cellSelect'),ctPlot=E('ctPlot'),targetPlot=E('targetPlot');const camera={eye:{x:1.55,y:-1.45,z:1.15},up:{x:0,y:0,z:1},center:{x:0,y:0,z:0},projection:{type:'orthographic'}},config={responsive:true,scrollZoom:true,displaylogo:false,toImageButtonOptions:{format:'png',scale:2}};
function decode(a){const s=atob(a.data),b=new ArrayBuffer(s.length),u=new Uint8Array(b);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);const v=new DataView(b),o=[];for(let i=0;i<a.n;i++)o.push([v.getInt16(6*i,true)*a.scale,v.getInt16(6*i+2,true)*a.scale,v.getInt16(6*i+4,true)*a.scale]);return o}function trace(p,n,c,o){return{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{size:2,color:c,opacity:o}}}function limits(a,b){const x=a.concat(b),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];x.forEach(p=>{for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k])}});const c=lo.map((v,k)=>(v+hi[k])/2),r=.56*Math.max(...hi.map((v,k)=>v-lo[k]));return c.map(v=>[v-r,v+r])}
let cell=d.default_cell,ct=[],original=[],center=[0,0,0],range=[[-1,1],[-1,1],[-1,1]];function layout(){return{paper_bgcolor:'#111',font:{color:'#eee'},margin:{l:0,r:0,t:0,b:0},showlegend:false,scene:{camera:camera,aspectmode:'cube',xaxis:{title:'transverse z (um)',range:range[0],backgroundcolor:'#161616',gridcolor:'#444'},yaxis:{title:'thickness rho (um)',range:range[1],backgroundcolor:'#161616',gridcolor:'#444'},zaxis:{title:'longitudinal l (um)',range:range[2],backgroundcolor:'#161616',gridcolor:'#444'}}}}function angles(){return[+rotL.value,+rotR.value,+rotZ.value]}
function rotated(){const a=angles().map(v=>v*Math.PI/180),cl=Math.cos(a[0]),sl=Math.sin(a[0]),cr=Math.cos(a[1]),sr=Math.sin(a[1]),cz=Math.cos(a[2]),sz=Math.sin(a[2]);return original.map(p=>{let x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2],x1=cl*x-sl*y,y1=sl*x+cl*y,z1=z,x2=cr*x1+sr*z1,y2=y1,z2=-sr*x1+cr*z1,x3=x2,y3=cz*y2-sz*z2,z3=sz*y2+cz*z2;return[x3+center[0],y3+center[1],z3+center[2]]})}function update(){const p=rotated(),a=angles();Plotly.restyle(targetPlot,{x:[p.map(q=>q[0])],y:[p.map(q=>q[1])],z:[p.map(q=>q[2])]},[0]);E('valL').textContent=a[0]+' deg';E('valR').textContent=a[1]+' deg';E('valZ').textContent=a[2]+' deg';E('readout').textContent=`l ${a[0]}, rho ${a[1]}, z ${a[2]} deg`}function reset(){rotL.value=rotR.value=rotZ.value=0;update()}
function load(id,resetCamera=true){cell=id;const q=d.cells[id];ct=decode(q.ct);original=decode(q.target);center=[0,1,2].map(k=>original.reduce((s,p)=>s+p[k],0)/original.length);range=limits(ct,original);E('heading').textContent=`${d.geometry} ${id.replace('cell_','')} - manual CT/target orientation explorer`;E('status').textContent=q.status;Plotly.restyle(ctPlot,{x:[ct.map(p=>p[0])],y:[ct.map(p=>p[1])],z:[ct.map(p=>p[2])]},[0]);reset();const u={'scene.xaxis.range':range[0],'scene.yaxis.range':range[1],'scene.zaxis.range':range[2]};Plotly.relayout(ctPlot,u);Plotly.relayout(targetPlot,u);if(resetCamera){Plotly.relayout(ctPlot,{'scene.camera':camera});Plotly.relayout(targetPlot,{'scene.camera':camera})}}
Object.keys(d.cells).forEach(id=>{const o=document.createElement('option');o.value=id;o.textContent=id.replace('cell_','')+(d.cells[id].status?` - ${d.cells[id].status}`:'');pick.appendChild(o)});pick.value=d.default_cell;const f=d.cells[d.default_cell];ct=decode(f.ct);original=decode(f.target);center=[0,1,2].map(k=>original.reduce((s,p)=>s+p[k],0)/original.length);range=limits(ct,original);
Promise.all([Plotly.newPlot(ctPlot,[trace(ct,'CT',cyan,.72)],layout(),config),Plotly.newPlot(targetPlot,[trace(original,'target',magenta,.68)],layout(),config)]).then(()=>{let busy=false;function sync(other,e){if(!lock.checked||busy||!e['scene.camera'])return;busy=true;Plotly.relayout(other,{'scene.camera':e['scene.camera']}).finally(()=>busy=false)}ctPlot.on('plotly_relayout',e=>sync(targetPlot,e));targetPlot.on('plotly_relayout',e=>sync(ctPlot,e));load(d.default_cell,false)});[rotL,rotR,rotZ].forEach(s=>s.oninput=update);pick.onchange=()=>load(pick.value,true);E('resetRot').onclick=reset;E('resetCam').onclick=()=>{Plotly.relayout(ctPlot,{'scene.camera':camera});Plotly.relayout(targetPlot,{'scene.camera':camera})};function cameraState(div){const c=div._fullLayout.scene.camera;return{eye:{x:c.eye.x,y:c.eye.y,z:c.eye.z},up:{x:c.up.x,y:c.up.y,z:c.up.z},center:{x:c.center.x,y:c.center.y,z:c.center.z},projection:{type:c.projection.type}}}E('save').onclick=()=>{const a=angles(),r={geometry:d.geometry,cell:cell,rotation_degrees:{l:a[0],rho:a[1],z:a[2]},rotation_order:'l then rho then z; fixed physical axes',ct_camera:cameraState(ctPlot),target_camera:cameraState(targetPlot),note:'manual orientation proposal; not yet applied to quantitative registration'},b=new Blob([JSON.stringify(r,null,2)],{type:'application/json'}),u=URL.createObjectURL(b),x=document.createElement('a');x.href=u;x.download=d.slug+'_'+cell+'_manual_orientation.json';x.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};</script></body></html>"""


def build(geometry: str, slug: str, folder: Path, viewer_name: str) -> tuple[Path, int]:
    source = parse_cells(folder / viewer_name)
    cells: dict[str, object] = {}
    for item in source:
        target_key = next(
            (key for key in ("target", "overlap", "final") if key in item), None
        )
        if "ct" not in item or target_key is None:
            continue
        ct = np.asarray(item["ct"], dtype=float)
        target = np.asarray(item[target_key], dtype=float)
        if ct.ndim != 2 or target.ndim != 2 or not len(ct) or not len(target):
            continue
        status = str(item.get("status", item.get("diagnostic_status", "included")))
        cells[str(item["id"])] = {
            "ct": encode(sample(ct, 6000)),
            "target": encode(sample(target, 5000)),
            "status": status,
        }
    default = low_sd_cell(folder)
    if default not in cells:
        default = next(iter(cells))
    payload = {"geometry": geometry, "slug": slug, "default_cell": default, "cells": cells}
    destination = OUT / f"{slug}_selectable_manual_orientation_explorer.html"
    destination.write_text(
        TEMPLATE.replace("__GEOMETRY__", geometry).replace(
            "__DATA__", json.dumps(payload, separators=(",", ":"))
        ),
        encoding="utf-8",
    )
    return destination, len(cells)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for geometry, slug, folder, viewer_name in GEOMETRIES:
        destination, count = build(geometry, slug, folder, viewer_name)
        records.append((geometry, destination, count))
        print(f"Saved {destination} ({count} cells)")
    readme = OUT / "README.md"
    readme.write_text(
        "# Manual CT/target orientation explorers\n\n"
        + "\n".join(
            f"- {geometry}: `{path.name}` ({count} selectable cells)."
            for geometry, path, count in records
        )
        + "\n\nDiamond skeleton is intentionally omitted. Angle downloads are visual proposals and do not alter quantitative registration.\n",
        encoding="utf-8",
    )
    print(f"Saved {readme}")


if __name__ == "__main__":
    main()
