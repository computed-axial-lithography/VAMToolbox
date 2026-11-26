"""Build the whole observed-octet interactive CT/target viewer."""

from __future__ import annotations

import json

import numpy as np
import tifffile

import xs_ct_octet_final_sparse_anchor_analysis as analysis
import xs_ct_octet_unitcell_surface_deviation as core


def sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, maximum, dtype=int)]


def js(
    points: np.ndarray, center: np.ndarray, maximum: int, rows: np.ndarray
) -> str:
    if len(points) > maximum:
        indices = np.linspace(0, len(points) - 1, maximum, dtype=int)
        chosen = points[indices]
        chosen_rows = rows[indices]
    else:
        chosen = points
        chosen_rows = rows
    # Browser axes: transverse, thickness, longitudinal, all in micrometres.
    chosen = (chosen - center)[:, [2, 1, 0]] * analysis.VOXEL_UM
    packed = np.column_stack((np.round(chosen, 1), chosen_rows.astype(int)))
    return json.dumps(packed.tolist(), separators=(",", ":"))


def main() -> None:
    saved = np.load(analysis.OUT / "final_octet_pointmaps_and_field.npz")
    owned = np.asarray(saved["actual_points"])
    overlap = np.asarray(saved["target_overlap_points"])
    full = np.asarray(saved["target_full_points"])
    target_labels = np.asarray(saved["target_labels"])
    overlap_mask = full[:, 1] < analysis.OVERLAP_Y_STOP
    extension_mask = ~overlap_mask
    extension = full[extension_mask]
    target_rows = np.asarray([int(label[6:8]) for label in target_labels])

    grid = np.asarray(saved["anchor_grid_zx"])
    z_edges = np.asarray(saved["z_edges"])
    outer = np.asarray(saved["outer_stop_x"])
    ct = tifffile.imread(analysis.CT_PATH).astype(np.float32)
    segmented = core.mask_at_threshold(ct, analysis.THRESHOLD)
    raw, _ = core.surface_points(segmented, 1.0)
    raw += (np.asarray(ct.shape) - 1.0) / 2.0
    spatial = (
        (raw[:, 0] >= max(0.0, z_edges[0] - 15.0))
        & (raw[:, 0] < min(ct.shape[0], z_edges[-1] + 35.0))
        & (raw[:, 2] >= max(0.0, np.min(grid[:, 0, 1]) - 15.0))
        & (raw[:, 2] < min(ct.shape[2], np.max(outer) + 18.0))
    )
    raw = raw[spatial]
    context = raw[raw[:, 1] < analysis.OVERLAP_Y_STOP]
    excluded = raw[raw[:, 1] >= analysis.OVERLAP_Y_STOP]
    center = np.mean(overlap, axis=0)

    def geometric_rows(points: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(z_edges, points[:, 0], side="right") - 1, 0, 15)

    # Store detailed master samples; the browser density slider selects an
    # evenly spaced subset without changing any analysis data.
    g = js(context, center, 30000, geometric_rows(context))
    h = js(excluded, center, 15000, geometric_rows(excluded))
    a = js(owned, center, 48000, geometric_rows(owned))
    t = js(overlap, center, 60000, target_rows[overlap_mask])
    e = js(extension, center, 36000, target_rows[extension_mask])
    destination = analysis.OUT / "final_analysis_full_central_columns_interactive_3d.html"
    destination.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Full observed octet fit</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{{height:100%;margin:0;background:#11151a;color:#edf2f7;font:14px Arial}}
body{{display:grid;grid-template-rows:auto 1fr;overflow:hidden}}
header{{padding:10px 14px;background:#20262d;display:flex;align-items:center;gap:15px;flex-wrap:wrap;border-bottom:1px solid #46515d}}
h1{{font-size:18px;margin:0 12px 0 0}} label{{display:flex;align-items:center;gap:5px}}
input{{accent-color:#20d6c7}} input[type=range]{{width:110px}} output{{min-width:32px;color:#71e7dc}}
#plot{{min-height:0}} .note{{color:#b8c4cf}}
</style></head><body>
<header><h1>Octet · full observed 16×3 lattice</h1>
<label>view <select id="view"><option value="lz">global l–z comparison</option><option value="lrho">global l–rho comparison</option><option value="zrho">global z–rho comparison</option><option value="3d">interactive 3-D overlay</option></select></label>
<label><input id="context" type="checkbox"> gray CT context</label>
<label><input id="owned" type="checkbox" checked> cyan owned CT</label>
<label><input id="target" type="checkbox" checked> magenta overlap target</label>
<label><input id="extension" type="checkbox"> orange missing-thickness target</label>
<label><input id="excluded" type="checkbox"> yellow excluded CT Y49–54</label>
<label>rows <select id="rows"><option value="0,15">all 0–15</option><option value="0,3">0–3</option><option value="4,7">4–7</option><option value="8,11">8–11</option><option value="12,15">12–15</option></select></label>
<label>density <input id="density" type="range" min="10" max="100" step="10" value="60"><output id="densityValue">60%</output></label>
<label>point size <input id="size" type="range" min="0.6" max="4" step="0.2" value="1.8"></label>
<span class="note">Drag: rotate · wheel: zoom · Shift+drag: pan</span></header><div id="plot"></div>
<script>
const g={g},h={h},a={a},t={t},e={e};
function thin(p,f){{
  const n=Math.max(1,Math.round(p.length*f));
  if(n>=p.length)return p;
  const out=new Array(n);
  for(let i=0;i<n;i++)out[i]=p[Math.floor(i*(p.length-1)/Math.max(1,n-1))];
  return out;
}}
function trace3d(p,n,c,o,s,f,r0,r1){{
  p=thin(p.filter(q=>q[3]>=r0&&q[3]<=r1),f);
  return {{type:'scatter3d',mode:'markers',name:n,x:p.map(q=>q[0]),y:p.map(q=>q[1]),z:p.map(q=>q[2]),marker:{{size:s,color:c,opacity:o}},hoverinfo:'name'}};
}}
function trace2d(p,n,c,o,s,f,r0,r1,axes,panel){{
  p=thin(p.filter(q=>q[3]>=r0&&q[3]<=r1),f);
  return {{type:'scattergl',mode:'markers',name:n,showlegend:panel===1,xaxis:panel===0?'x':panel===1?'x2':'x3',yaxis:panel===0?'y':panel===1?'y2':'y3',x:p.map(q=>q[axes[0]]),y:p.map(q=>q[axes[1]]),marker:{{size:s,color:c,opacity:o}},hoverinfo:'name'}};
}}
function render(){{
  const s=+document.getElementById('size').value;
  const f=+document.getElementById('density').value/100;
  const view=document.getElementById('view').value;
  const rr=document.getElementById('rows').value.split(',').map(Number),r0=rr[0],r1=rr[1];
  const q=[];
  document.getElementById('densityValue').value=Math.round(f*100)+'%';
  if(view==='3d'){{
    if(document.getElementById('context').checked)q.push(trace3d(g,'segmented CT context','#8e949a',.15,s*.75,f*.5,r0,r1));
    if(document.getElementById('excluded').checked)q.push(trace3d(h,'excluded tape-side CT Y49–54','#e0b52f',.40,s,f,r0,r1));
    if(document.getElementById('owned').checked)q.push(trace3d(a,'retained owned CT','#00d7f4',.82,s,f,r0,r1));
    if(document.getElementById('target').checked)q.push(trace3d(t,'overlap target Y0–48','#f251ff',.30,s*1.05,f,r0,r1));
    if(document.getElementById('extension').checked)q.push(trace3d(e,'nominal target extension Y49–65','#f0a824',.36,s,f,r0,r1));
    Plotly.react('plot',q,{{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#edf2f7'}},margin:{{l:0,r:0,t:0,b:0}},legend:{{x:.01,y:.99,bgcolor:'#111820cc'}},uirevision:'whole-octet',scene:{{aspectmode:'data',dragmode:'orbit',camera:{{projection:{{type:'orthographic'}},eye:{{x:1.45,y:1.25,z:1.25}}}},xaxis:{{title:'z / transverse (µm)',gridcolor:'#46515d'}},yaxis:{{title:'rho / thickness (µm)',gridcolor:'#46515d'}},zaxis:{{title:'l / longitudinal (µm)',gridcolor:'#46515d'}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}});
    return;
  }}
  const axes=view==='lz'?[0,2]:view==='lrho'?[1,2]:[0,1];
  const labels=view==='lz'?['z / transverse (µm)','l / longitudinal (µm)']:view==='lrho'?['rho / thickness (µm)','l / longitudinal (µm)']:['z / transverse (µm)','rho / thickness (µm)'];
  if(document.getElementById('owned').checked)q.push(trace2d(a,'CT','#00d7f4',.70,Math.max(1,s*.75),f,r0,r1,axes,0));
  if(document.getElementById('owned').checked)q.push(trace2d(a,'CT','#00d7f4',.75,Math.max(1,s*.75),f,r0,r1,axes,1));
  if(document.getElementById('target').checked)q.push(trace2d(t,'Target','#f251ff',.42,Math.max(1,s*.7),f,r0,r1,axes,1));
  if(document.getElementById('target').checked)q.push(trace2d(t,'Target','#f251ff',.70,Math.max(1,s*.75),f,r0,r1,axes,2));
  if(document.getElementById('extension').checked){{q.push(trace2d(e,'Missing-thickness target','#f0a824',.35,s*.7,f,r0,r1,axes,1));q.push(trace2d(e,'Missing-thickness target','#f0a824',.35,s*.7,f,r0,r1,axes,2));}}
  if(document.getElementById('context').checked)q.push(trace2d(g,'CT context','#9aa0a6',.12,s*.6,f*.5,r0,r1,axes,1));
  if(document.getElementById('excluded').checked)q.push(trace2d(h,'Excluded CT','#e0b52f',.30,s*.7,f,r0,r1,axes,1));
  const axis={{title:labels[0],gridcolor:'#46515d',zeroline:false}};
  const yax={{title:labels[1],gridcolor:'#46515d',zeroline:false,scaleanchor:'x',scaleratio:1}};
  Plotly.react('plot',q,{{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#edf2f7'}},margin:{{l:55,r:20,t:48,b:55}},legend:{{orientation:'h',x:.34,y:1.10}},annotations:[{{text:'CT only',x:.15,y:1.04,xref:'paper',yref:'paper',showarrow:false}},{{text:'Alignment overlay',x:.50,y:1.04,xref:'paper',yref:'paper',showarrow:false}},{{text:'Target only',x:.85,y:1.04,xref:'paper',yref:'paper',showarrow:false}}],xaxis:{{...axis,domain:[0,.30]}},yaxis:{{...yax,domain:[0,1]}},xaxis2:{{...axis,domain:[.35,.65]}},yaxis2:{{...yax,anchor:'x2',scaleanchor:'x2',domain:[0,1]}},xaxis3:{{...axis,domain:[.70,1]}},yaxis3:{{...yax,anchor:'x3',scaleanchor:'x3',domain:[0,1]}}}},{{responsive:true,scrollZoom:true,displaylogo:false}});
}}
['context','owned','target','extension','excluded'].forEach(id=>document.getElementById(id).onchange=render);
document.getElementById('view').onchange=render;
document.getElementById('rows').onchange=render;
document.getElementById('size').oninput=render;
document.getElementById('density').oninput=render;
render();
</script></body></html>""",
        encoding="utf-8",
    )
    print(destination)


if __name__ == "__main__":
    main()
