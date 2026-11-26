"""Review the intended 17 x 4 diamond-skeleton lattice, including missing cells.

Use one consistent landmark: the center of the projected diamond node/crossing
nearest each proposal marker.  Start from the old automatic 17 x 4 proposal,
move recognizable cells, and delete cells whose landmark cannot be supported.

Controls
--------
left click: drag a nearby point; otherwise restore/add the nearest missing ID
right click: remove the nearest point and mark that design cell unobserved
Backspace/Delete: remove the most recently edited point
C: clear all points
R: restore the automatic 17 x 4 proposal
P: cycle projection styles
G: toggle the unedited proposal
Enter: preview inferred gap-free lattice; Enter again saves and closes
Escape: close without saving
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from reproduction_paths import dataset_root, read_landmarks

import matplotlib
import numpy as np
import tifffile
from scipy import ndimage
from scipy.interpolate import griddata


CT_ROOT = dataset_root("006-tpms_diamond_skel")
CT_PATH = CT_ROOT / "6-mini_vol_crop.tif"
OUTPUT_ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_diamond_skeleton_17x4"
ROWS, COLUMNS = 17, 4
Y_STOP = 52
DISPLAY_THRESHOLD = 33300.0


def load_proposal() -> np.ndarray:
    rows = read_landmarks(OUTPUT_ROOT.name, "manual_lattice_17x4.csv")
    return np.asarray([
        (float(r["landmark_x_voxel"]), float(r["landmark_z_voxel"])) for r in rows
    ]).reshape(ROWS, COLUMNS, 2)


def inferred_grid(points: dict[tuple[int, int], tuple[float, float]], proposal: np.ndarray) -> np.ndarray:
    if len(points) < 4:
        raise ValueError("At least four supported cells are required")
    nodes = np.asarray(list(points), dtype=float)
    residual = np.asarray([points[tuple(map(int, node))] for node in nodes]) - proposal[nodes[:, 0].astype(int), nodes[:, 1].astype(int)]
    query = np.indices((ROWS, COLUMNS)).reshape(2, -1).T
    full_residual = np.zeros((ROWS * COLUMNS, 2), dtype=float)
    for axis in range(2):
        linear = griddata(nodes, residual[:, axis], query, method="linear")
        nearest = griddata(nodes, residual[:, axis], query, method="nearest")
        full_residual[:, axis] = np.where(np.isfinite(linear), linear, nearest)
    full_residual = ndimage.gaussian_filter(full_residual.reshape(ROWS, COLUMNS, 2), sigma=(0.65, 0.55, 0.0))
    grid = proposal + full_residual
    for key, value in points.items():
        grid[key] = value
    row_z = np.mean(grid[:, :, 1], axis=1)
    if np.any(np.diff(row_z) <= 8.0):
        raise ValueError("Inferred row order crosses; check misplaced landmarks")
    if np.any(np.diff(grid[:, :, 0], axis=1) <= 8.0):
        raise ValueError("Inferred column order crosses; check misplaced landmarks")
    return grid


def centers_to_edges(centers: np.ndarray, limit: int) -> np.ndarray:
    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return np.clip(edges, 0.0, float(limit))


def save_grid(grid: np.ndarray, points: dict[tuple[int, int], tuple[float, float]], ct_shape, figure) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    observed = set(points)
    rows = []
    row_edges = centers_to_edges(np.mean(grid[:, :, 1], axis=1), ct_shape[0])
    for row in range(ROWS):
        x_edges = centers_to_edges(grid[row, :, 0], ct_shape[2])
        for column in range(COLUMNS):
            key = (row, column)
            rows.append({
                "row": row, "column": column, "cell_id": f"cell_r{row:02d}_c{column:02d}",
                "landmark_x_voxel": float(grid[key][0]), "landmark_z_voxel": float(grid[key][1]),
                "z_start_initial": float(row_edges[row]), "z_stop_initial": float(row_edges[row + 1]),
                "x_start_initial": float(x_edges[column]), "x_stop_initial": float(x_edges[column + 1]),
                "scanner_y_start": 0, "scanner_y_stop": Y_STOP,
                "observed_manual": key in observed,
                "source": "manual_review" if key in observed else "smooth_inference_for_context",
                "landmark": "projected diamond-skeleton node/crossing",
            })
    path = OUTPUT_ROOT / "manual_lattice_17x4.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    observed_path = OUTPUT_ROOT / "manual_observed_cells.csv"
    supported = [row for row in rows if row["observed_manual"]]
    with observed_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(supported)
    missing = [row["cell_id"] for row in rows if not row["observed_manual"]]
    metadata = {
        "dataset": CT_ROOT.name, "ct_path": str(CT_PATH), "ct_shape_zyx": list(ct_shape),
        "intended_design_grid_l_rho_z": [ROWS, 1, COLUMNS],
        "manual_supported_cells": len(supported), "missing_or_unrecognizable_cells": len(missing),
        "missing_cell_ids": missing, "projection_scanner_y_half_open": [0, Y_STOP],
        "landmark_definition": "projected center of the diamond-skeleton node/crossing nearest the proposal",
        "missing_cell_policy": "not reported; retained only as a smooth inferred context node for gap-free neighboring ownership",
        "median_row_pitch_voxels": float(np.median(np.diff(np.mean(grid[:, :, 1], axis=1)))),
        "median_column_pitch_voxels": float(np.median(np.diff(grid[:, :, 0], axis=1))),
        "lattice_csv": str(path), "observed_csv": str(observed_path),
    }
    (OUTPUT_ROOT / "manual_lattice_17x4.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    figure.savefig(OUTPUT_ROOT / "manual_lattice_verification.png", dpi=230, bbox_inches="tight")
    print(f"Saved {len(supported)} supported cells; {len(missing)} missing/unrecognizable")
    print(path)


class Picker:
    def __init__(self, ct: np.ndarray, preview_only: bool) -> None:
        import matplotlib.pyplot as plt
        self.plt, self.ct_shape = plt, ct.shape
        self.ct = ct[:, :Y_STOP, :]
        self.projections = {
            "95th percentile": np.percentile(self.ct, 95, axis=1),
            "maximum": np.max(self.ct, axis=1),
            "mean": np.mean(self.ct, axis=1),
            "threshold occupancy": np.mean(self.ct >= DISPLAY_THRESHOLD, axis=1),
        }
        self.names, self.view = list(self.projections), 3
        self.proposal = load_proposal()
        observed = read_landmarks(OUTPUT_ROOT.name, "manual_observed_cells.csv")
        indices = [(int(row["row"]), int(row["column"])) for row in observed]
        self.points = {key: tuple(self.proposal[key]) for key in indices}
        self.edit_order = list(self.points)
        self.preview: np.ndarray | None = None
        self.show_automatic = False
        self.drag_key: tuple[int, int] | None = None
        self.figure, self.axis = plt.subplots(figsize=(12, 16), constrained_layout=True)
        if not preview_only:
            self.figure.canvas.mpl_connect("button_press_event", self.on_click)
            self.figure.canvas.mpl_connect("motion_notify_event", self.on_motion)
            self.figure.canvas.mpl_connect("button_release_event", self.on_release)
            self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    def draw(self) -> None:
        from matplotlib.patches import Rectangle
        self.axis.clear(); name = self.names[self.view]; image = self.projections[name]
        if name == "threshold occupancy": low, high = 0.0, max(0.02, float(np.percentile(image, 99.7)))
        else: low, high = np.percentile(image, (1.0, 99.7))
        self.axis.imshow(image, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
        if self.show_automatic:
            p = self.proposal.reshape(-1, 2)
            self.axis.scatter(p[:, 0], p[:, 1], s=48, facecolors="none", edgecolors="#ffd43b", linewidths=1.0, label="unedited proposal")
        for (row, column), (x, z) in self.points.items():
            self.axis.scatter(x, z, s=46, color="#00e5ff", edgecolors="black", linewidths=.5)
            self.axis.text(x, z, f"{row:02d},{column}", fontsize=5.2, ha="center", va="center", color="black")
        if self.preview is not None:
            row_edges = centers_to_edges(np.mean(self.preview[:, :, 1], axis=1), self.ct.shape[0])
            for row in range(ROWS):
                x_edges = centers_to_edges(self.preview[row, :, 0], self.ct.shape[2])
                for column in range(COLUMNS):
                    color = "#35f06f" if (row, column) in self.points else "#ff9f1c"
                    self.axis.add_patch(Rectangle((x_edges[column], row_edges[row]), x_edges[column+1]-x_edges[column], row_edges[row+1]-row_edges[row], fill=False, edgecolor=color, linewidth=1.1, alpha=.95))
                    if (row, column) not in self.points:
                        x, z = self.preview[row, column]
                        self.axis.text(x, z, f"{row:02d},{column}\nmissing", fontsize=5, color="#ff5b00", ha="center")
        self.axis.set_title(
            f"Diamond skeleton intended 17 x 4 | {name}\n{len(self.points)} supported cells; drag recognizable nodes and right-click missing cells\n"
            "Green preview boxes=reported support; orange=missing/context-only"
        )
        self.axis.set(xlabel="scanner x / transverse voxel", ylabel="scanner z / longitudinal voxel")
        self.figure.canvas.draw_idle()

    def nearest_existing(self, event):
        if not self.points or event.xdata is None or event.ydata is None: return None
        keys = list(self.points); xy = np.asarray([self.points[key] for key in keys])
        d = np.linalg.norm(xy - (event.xdata, event.ydata), axis=1); index = int(np.argmin(d))
        return keys[index] if d[index] <= 14.0 else None

    def nearest_missing_id(self, event):
        missing = [(r, c) for r in range(ROWS) for c in range(COLUMNS) if (r, c) not in self.points]
        if not missing: return None
        p = np.asarray([self.proposal[key] for key in missing]); scale = np.asarray((45.0, 52.0))
        d = np.linalg.norm((p - (event.xdata, event.ydata)) / scale, axis=1)
        return missing[int(np.argmin(d))] if np.min(d) <= 0.85 else None

    def on_click(self, event) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None: return
        key = self.nearest_existing(event)
        if event.button == 3:
            if key is not None:
                self.points.pop(key); self.preview = None
        elif event.button == 1:
            if key is not None: self.drag_key = key
            else:
                key = self.nearest_missing_id(event)
                if key is not None:
                    self.points[key] = (float(event.xdata), float(event.ydata)); self.edit_order.append(key); self.preview = None
        self.draw()

    def on_motion(self, event) -> None:
        if self.drag_key is None or event.inaxes is not self.axis or event.xdata is None or event.ydata is None: return
        self.points[self.drag_key] = (float(event.xdata), float(event.ydata)); self.preview = None; self.draw()

    def on_release(self, _event) -> None: self.drag_key = None

    def on_key(self, event) -> None:
        if event.key in ("backspace", "delete") and self.edit_order:
            while self.edit_order and self.edit_order[-1] not in self.points: self.edit_order.pop()
            if self.edit_order: self.points.pop(self.edit_order.pop(), None); self.preview = None
        elif event.key in ("c", "C"): self.points = {}; self.edit_order = []; self.preview = None
        elif event.key in ("r", "R"):
            self.points = {(r, c): tuple(self.proposal[r, c]) for r in range(ROWS) for c in range(COLUMNS)}; self.edit_order = list(self.points); self.preview = None
        elif event.key in ("p", "P"): self.view = (self.view + 1) % len(self.names)
        elif event.key in ("g", "G"): self.show_automatic = not self.show_automatic
        elif event.key == "enter":
            try: grid = inferred_grid(self.points, self.proposal)
            except ValueError as error: print(f"Cannot preview/save: {error}"); self.draw(); return
            if self.preview is None:
                self.preview = grid; print("Preview shown: green=supported, orange=missing. Press Enter again to save.")
            else:
                save_grid(grid, self.points, self.ct_shape, self.figure); self.plt.close(self.figure); return
        elif event.key == "escape": self.plt.close(self.figure); return
        self.draw()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--preview-only", action="store_true"); args = parser.parse_args()
    matplotlib.use("Agg" if args.preview_only else "QtAgg", force=True)
    picker = Picker(tifffile.imread(CT_PATH), args.preview_only)
    if args.preview_only:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        picker.figure.savefig(OUTPUT_ROOT / "automatic_17x4_landmark_proposal.png", dpi=220, bbox_inches="tight")
        print(OUTPUT_ROOT / "automatic_17x4_landmark_proposal.png")
    else:
        print("Opening interactive Qt window. Right-click missing cells; drag supported cyan landmarks.")
        picker.plt.show()


if __name__ == "__main__":
    main()
