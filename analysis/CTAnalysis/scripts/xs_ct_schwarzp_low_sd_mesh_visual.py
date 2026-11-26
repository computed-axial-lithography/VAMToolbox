"""Create an interactive CT/target triangle-mesh viewer for low-SD Schwarz-P."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from reproduction_paths import target_path

import numpy as np
import tifffile
from skimage import measure


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402
import xs_ct_schwarzp_final_analysis as schwarz  # noqa: E402


ROOT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
CELL = "cell_r11_c02"
ROW = 11
COLUMN = 2
Y_STOP = 59
VOXEL_UM = 46.0
OUT = (
    ROOT
    / "representative_cell_alignment_visuals"
    / "low_sd_typical_cell_r11_c02"
)


def compact_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def orientation_matrix(name: str) -> np.ndarray:
    pieces = name.replace("sign_", "").split("_")
    values = []
    for axis, piece in zip(("l", "rho", "z"), pieces):
        if not piece.startswith(axis):
            raise ValueError(f"Unexpected orientation name: {name}")
        values.append(float(piece[len(axis) :]))
    return np.diag(values)


def ct_mesh(
    grid: np.ndarray,
    stored_points: np.ndarray,
    stored_labels: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    ct = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)
    mask = core.segment(ct[:, :Y_STOP, :], threshold)

    owned = stored_points[stored_labels == CELL]
    # A generous l/z halo prevents the local marching-cubes crop from creating
    # artificial caps inside the selected cell's ownership region.
    l0 = max(0, int(np.floor(np.min(owned[:, 0]))) - 5)
    l1 = min(mask.shape[0], int(np.ceil(np.max(owned[:, 0]))) + 6)
    z0 = max(0, int(np.floor(np.min(owned[:, 2]))) - 5)
    z1 = min(mask.shape[2], int(np.ceil(np.max(owned[:, 2]))) + 6)
    crop = mask[l0:l1, :, z0:z1]

    vertices, faces, _, _ = measure.marching_cubes(
        np.pad(crop.astype(np.uint8), 1),
        level=0.5,
        allow_degenerate=False,
    )
    vertices -= 1.0
    vertices += np.asarray((l0, 0.0, z0))
    centers = np.mean(vertices[faces], axis=1)
    y_keep = (
        (centers[:, 1] > core.SURFACE_Y_MARGIN)
        & (centers[:, 1] < Y_STOP - 1.0 - core.SURFACE_Y_MARGIN)
    )
    candidate_indices = np.flatnonzero(y_keep)
    inside, labels = core.label_actual(centers[candidate_indices], grid)
    kept_indices = candidate_indices[inside][labels == CELL]
    return compact_mesh(vertices, faces[kept_indices])


def target_mesh(
    grid: np.ndarray,
    target_mask: np.ndarray,
    field: np.ndarray,
    summary: dict,
) -> tuple[np.ndarray, np.ndarray]:
    local, local_faces, _ = core.periodic_cell_mesh(target_mask)
    orientation = orientation_matrix(str(summary["selected_orientation"]))
    oriented = local @ orientation.T
    phase = np.asarray(summary["periodic_phase_l_rho_z_vox"], dtype=float)
    row_pitch = float(np.median(np.diff(np.median(grid[:, :, 0], axis=1))))
    column_pitch = float(np.median(np.diff(grid[:, :, 1], axis=1)))

    vertices_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    for row in range(max(0, ROW - 1), min(core.VISIBLE_ROWS, ROW + 2)):
        for column in range(max(0, COLUMN - 1), min(core.COLUMNS, COLUMN + 2)):
            jacobian = core.local_inplane_jacobian(
                grid, row, column, target_mask.shape
            )
            mapped = oriented @ jacobian.T
            mapped[:, 0] += grid[row, column, 0]
            mapped[:, 1] += (target_mask.shape[1] - 1.0) / 2.0
            mapped[:, 2] += grid[row, column, 1]
            mapped += phase
            row_coordinate = (
                row
                + np.clip(oriented[:, 0] / target_mask.shape[0], -0.5, 0.5)
                + phase[0] / row_pitch
            )
            column_coordinate = (
                column
                + np.clip(oriented[:, 2] / target_mask.shape[2], -0.5, 0.5)
                + phase[2] / column_pitch
            )
            mapped += core.interpolate_field(field, row_coordinate, column_coordinate)
            offset = sum(len(item) for item in vertices_all)
            vertices_all.append(mapped)
            faces_all.append(local_faces + offset)

    vertices = np.vstack(vertices_all)
    faces = np.vstack(faces_all)
    centers = np.mean(vertices[faces], axis=1)
    overlap = core.overlap_mask(centers)
    candidate_indices = np.flatnonzero(overlap)
    inside, labels = core.label_actual(centers[candidate_indices], grid)
    kept_indices = candidate_indices[inside][labels == CELL]
    return compact_mesh(vertices, faces[kept_indices])


def display_coordinates(vertices: np.ndarray, center: np.ndarray) -> np.ndarray:
    # Plotly convention used throughout this analysis: x=transverse z,
    # y=thickness rho, z=longitudinal l.
    return (vertices - center)[:, [2, 1, 0]] * VOXEL_UM


def rounded_list(values: np.ndarray) -> list:
    return np.round(values, 1).tolist()


def main() -> None:
    core.VISIBLE_ROWS = 21
    core.REPORT_ROWS = 21
    core.COLUMNS = 4
    core.Y_STOP = Y_STOP
    core.OWNERSHIP_PHASE_L_VOX = schwarz.OWNERSHIP_PHASE_L_VOX

    summary_path = ROOT / "final_schwarzp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    arrays = np.load(ROOT / "final_schwarzp_pointmaps_and_field.npz")
    grid = np.asarray(arrays["lattice_grid_zx"], dtype=float)
    actual_points = np.asarray(arrays["actual_points"], dtype=float)
    actual_labels = arrays["actual_labels"].astype(str)
    target_points = np.asarray(arrays["target_overlap_points"], dtype=float)
    target_labels = arrays["target_overlap_labels"].astype(str)
    field = np.asarray(arrays["smooth_field_vox"], dtype=float)

    target_owned = target_points[target_labels == CELL]
    center = np.mean(target_owned, axis=0)
    ct_vertices, ct_faces = ct_mesh(
        grid, actual_points, actual_labels, float(summary["fixed_raw_threshold"])
    )
    target_vertices, target_faces = target_mesh(
        grid,
        np.load(target_path(schwarz.CT_ROOT.name, "target_unitcell.npy")).astype(bool),
        field,
        summary,
    )
    ct_display = display_coordinates(ct_vertices, center)
    target_display = display_coordinates(target_vertices, center)

    payload = {
        "cell": CELL,
        "ct": {
            "v": rounded_list(ct_display),
            "f": ct_faces.astype(int).tolist(),
        },
        "target": {
            "v": rounded_list(target_display),
            "f": target_faces.astype(int).tolist(),
        },
        "rho_min": float(min(np.min(ct_display[:, 1]), np.min(target_display[:, 1]))),
        "rho_max": float(max(np.max(ct_display[:, 1]), np.max(target_display[:, 1]))),
        "cut": {
            "retained": [0, Y_STOP - 1],
            "excluded": [Y_STOP, 62],
            "side": "positive/right scanner thickness side",
        },
    }
    data = json.dumps(payload, separators=(",", ":"))
    destination = OUT / "06_low_sd_ct_target_mesh_interactive_3d.html"
    destination.write_text(
        f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Schwarz-P low-SD CT/target mesh</title><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>html,body{{height:100%;margin:0;background:#101318;color:#eee;font:14px Arial}}body{{display:grid;grid-template-rows:auto 1fr}}header{{padding:8px 12px;background:#20262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}button,input{{cursor:pointer}}label{{white-space:nowrap}}#plot{{min-height:0}}.note{{color:#cfd5db}}</style></head><body><header><b>Schwarz-P · {CELL} · triangle meshes</b><label><input id='showct' type='checkbox' checked> CT</label><label><input id='showtarget' type='checkbox' checked> target</label><label>CT opacity <input id='cta' type='range' min='0.10' max='1' step='0.05' value='0.78'></label><label>target opacity <input id='ta' type='range' min='0.05' max='1' step='0.05' value='0.30'></label><label>retain through ρ <input id='clip' type='range'></label><span id='cliptext'></span><button data-view='iso'>isometric</button><button data-view='thickness'>through thickness</button><button data-view='transverse'>transverse</button><button data-view='longitudinal'>longitudinal</button><span class='note'>Tape-side scanner slices {Y_STOP}–62 excluded before meshing</span></header><div id='plot'></div><script>const d={data},plot=document.getElementById('plot'),clip=document.getElementById('clip');clip.min=Math.floor(d.rho_min);clip.max=Math.ceil(d.rho_max);clip.step=25;clip.value=clip.max;function mesh(source,name,color,opacity){{const v=source.v,f=source.f,limit=+clip.value,keep=f.filter(q=>(v[q[0]][1]+v[q[1]][1]+v[q[2]][1])/3<=limit);return{{type:'mesh3d',name,x:v.map(q=>q[0]),y:v.map(q=>q[1]),z:v.map(q=>q[2]),i:keep.map(q=>q[0]),j:keep.map(q=>q[1]),k:keep.map(q=>q[2]),color,opacity,flatshading:false,lighting:{{ambient:.58,diffuse:.78,specular:.16,roughness:.72,fresnel:.08}},lightposition:{{x:1200,y:-1800,z:2600}},hoverinfo:'skip'}}}}function draw(){{const traces=[];if(document.getElementById('showct').checked)traces.push(mesh(d.ct,'CT mesh','#00b8d4',+document.getElementById('cta').value));if(document.getElementById('showtarget').checked)traces.push(mesh(d.target,'fitted target mesh','#e348c5',+document.getElementById('ta').value));document.getElementById('cliptext').textContent=`${{Math.round(+clip.value)}} µm`;Plotly.react(plot,traces,{{paper_bgcolor:'#101318',plot_bgcolor:'#101318',font:{{color:'#eee'}},margin:{{l:0,r:0,t:0,b:0}},legend:{{x:.01,y:.98}},scene:{{aspectmode:'data',dragmode:'orbit',bgcolor:'#101318',xaxis:{{title:'transverse z (µm)',gridcolor:'#3b424b'}},yaxis:{{title:'thickness ρ (µm)',gridcolor:'#3b424b'}},zaxis:{{title:'longitudinal l (µm)',gridcolor:'#3b424b'}},camera:window.camera||{{eye:{{x:1.55,y:-1.45,z:1.15}}}}}}}},{{responsive:true,scrollZoom:true,displaylogo:false}})}}for(const id of ['showct','showtarget','cta','ta'])document.getElementById(id).oninput=draw;clip.oninput=draw;const cameras={{iso:{{x:1.55,y:-1.45,z:1.15}},thickness:{{x:0,y:-2.3,z:0}},transverse:{{x:2.3,y:0,z:0}},longitudinal:{{x:0,y:0,z:2.3}}}};document.querySelectorAll('button[data-view]').forEach(b=>b.onclick=()=>{{window.camera={{eye:cameras[b.dataset.view]}};Plotly.relayout(plot,{{'scene.camera':window.camera}})}});draw();</script></body></html>""",
        encoding="utf-8",
    )

    readme = OUT / "README.md"
    line = "- 06_low_sd_ct_target_mesh_interactive_3d.html\n"
    text = readme.read_text(encoding="utf-8") if readme.exists() else f"# {CELL}\n\n"
    if line not in text:
        readme.write_text(text.rstrip() + "\n" + line, encoding="utf-8")
    summary.setdefault("outputs", {}).setdefault(
        "representative_cell_alignment_visuals", {}
    )
    summary["outputs"]["schwarzp_low_sd_mesh_viewer"] = str(destination)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Saved {destination}\n"
        f"CT mesh: {len(ct_display)} vertices, {len(ct_faces)} triangles\n"
        f"Target mesh: {len(target_display)} vertices, {len(target_faces)} triangles"
    )


if __name__ == "__main__":
    main()
