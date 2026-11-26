"""Manually verify the visible Schwarz-P lattice for the intended 22 x 1 x 4 design.

Use one consistent landmark: the projected center of the Schwarz-P saddle / 
unit-cell footprint, midway between the four surrounding dark pore regions.
The editable proposal contains the prior 21 x 4 automatic grid plus one
extrapolated possible beginning-edge row.  Save 21 or 22 complete rows; never
add a row that cannot be visually supported.

Controls
--------
left click: add a point, or drag a nearby point
right click: remove nearest point
Backspace/Delete: remove most recently added point
C: clear all editable points
R: restore the 22 x 4 proposal
P: cycle projection styles
G: toggle the unedited proposal
Enter: preview ordered rows and gap-free boxes; Enter again saves and closes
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


CT_ROOT = dataset_root("002-tpms_schwarzp")
CT_PATH = CT_ROOT / "2-mini_vol_crop.tif"
OUTPUT_ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_schwarzp_22x4"
INTENDED_ROWS, COLUMNS = 22, 4
Y_STOP = 61
DISPLAY_THRESHOLD = 34500.0


def centers_to_bounds(centers: np.ndarray, limit: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    edges = np.clip(edges, 0.0, float(limit))
    return np.column_stack((edges[:-1], edges[1:]))


def load_proposal() -> np.ndarray:
    rows = read_landmarks(OUTPUT_ROOT.name, "manual_visible_lattice.csv")
    return np.asarray([
        (float(r["landmark_x_voxel"]), float(r["landmark_z_voxel"])) for r in rows
    ]).reshape(-1, COLUMNS, 2)


def order_points(points_xz: list[tuple[float, float]]) -> np.ndarray:
    points = np.asarray(points_xz, dtype=float)
    if len(points) % COLUMNS:
        raise ValueError(f"Point count {len(points)} is not divisible by four")
    rows = len(points) // COLUMNS
    if rows not in (21, 22):
        raise ValueError(f"Save exactly 84 points (21 rows) or 88 points (22 rows); found {len(points)}")
    points = points[np.argsort(points[:, 1])].reshape(rows, COLUMNS, 2)
    for row in range(rows):
        points[row] = points[row, np.argsort(points[row, :, 0])]
    row_z = np.mean(points[:, :, 1], axis=1)
    row_pitch = float(np.median(np.diff(row_z)))
    col_pitch = float(np.median(np.diff(points[:, :, 0], axis=1)))
    if np.any(np.diff(row_z) <= 0) or np.min(np.diff(row_z)) < 0.35 * row_pitch:
        raise ValueError("Two inferred rows are too close; check for a duplicate or missing point")
    if np.any(np.diff(points[:, :, 0], axis=1) <= 0) or np.min(np.diff(points[:, :, 0], axis=1)) < 0.30 * col_pitch:
        raise ValueError("Two points in one row are too close; check the column assignment")
    return points


def save_grid(grid: np.ndarray, ct_shape: tuple[int, int, int], figure) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    row_z = np.mean(grid[:, :, 1], axis=1)
    z_bounds = centers_to_bounds(row_z, ct_shape[0])
    records = []
    for row in range(len(grid)):
        x_bounds = centers_to_bounds(grid[row, :, 0], ct_shape[2])
        for column in range(COLUMNS):
            records.append({
                "row": row,
                "column": column,
                "cell_id": f"cell_r{row:02d}_c{column:02d}",
                "landmark_x_voxel": float(grid[row, column, 0]),
                "landmark_z_voxel": float(grid[row, column, 1]),
                "z_start_initial": float(z_bounds[row, 0]),
                "z_stop_initial": float(z_bounds[row, 1]),
                "x_start_initial": float(x_bounds[column, 0]),
                "x_stop_initial": float(x_bounds[column, 1]),
                "scanner_y_start": 0,
                "scanner_y_stop": Y_STOP,
                "landmark": "projected Schwarz-P saddle / repeating-footprint center",
                "source": "manual_review",
            })
    csv_path = OUTPUT_ROOT / "manual_visible_lattice.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {
        "dataset": CT_ROOT.name,
        "ct_path": str(CT_PATH),
        "ct_shape_zyx": list(ct_shape),
        "intended_design_grid_l_rho_z": [INTENDED_ROWS, 1, COLUMNS],
        "manually_supported_visible_grid_l_rho_z": [len(grid), 1, COLUMNS],
        "unobserved_design_rows": INTENDED_ROWS - len(grid),
        "projection_scanner_y_half_open": [0, Y_STOP],
        "landmark_definition": "projected Schwarz-P saddle / repeating-footprint center, midway between four neighboring dark pores",
        "boundary_rule": "gap-free midpoint faces inferred after manual review; later neighbor-aware screening may adjust shared faces",
        "median_row_pitch_voxels": float(np.median(np.diff(row_z))),
        "median_column_pitch_voxels": float(np.median(np.diff(grid[:, :, 0], axis=1))),
        "csv": str(csv_path),
    }
    (OUTPUT_ROOT / "manual_visible_lattice.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    figure.savefig(OUTPUT_ROOT / "manual_visible_lattice_verification.png", dpi=230, bbox_inches="tight")
    print(f"Saved {csv_path}")
    print(OUTPUT_ROOT / "manual_visible_lattice_verification.png")


class Picker:
    def __init__(self, ct: np.ndarray, preview_only: bool) -> None:
        import matplotlib.pyplot as plt

        self.plt = plt
        self.ct_shape = ct.shape
        self.ct = ct[:, :Y_STOP, :]
        self.projections = {
            "95th percentile": np.percentile(self.ct, 95, axis=1),
            "maximum": np.max(self.ct, axis=1),
            "mean": np.mean(self.ct, axis=1),
            "threshold occupancy": np.mean(self.ct >= DISPLAY_THRESHOLD, axis=1),
        }
        self.names = list(self.projections)
        self.view = 3
        self.automatic_grid = load_proposal()
        self.automatic = self.automatic_grid.reshape(-1, 2)
        self.points = [tuple(point) for point in self.automatic]
        self.preview: np.ndarray | None = None
        self.show_automatic = False
        self.drag_index: int | None = None
        self.figure, self.axis = plt.subplots(figsize=(10, 16), constrained_layout=True)
        if not preview_only:
            self.figure.canvas.mpl_connect("button_press_event", self.on_click)
            self.figure.canvas.mpl_connect("motion_notify_event", self.on_motion)
            self.figure.canvas.mpl_connect("button_release_event", self.on_release)
            self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    def draw(self) -> None:
        from matplotlib.patches import Rectangle

        self.axis.clear()
        name = self.names[self.view]
        image = self.projections[name]
        if name == "threshold occupancy":
            low, high = 0.0, max(0.02, float(np.percentile(image, 99.7)))
        else:
            low, high = np.percentile(image, (1.0, 99.7))
        self.axis.imshow(image, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
        if self.show_automatic:
            self.axis.scatter(self.automatic[:, 0], self.automatic[:, 1], s=48, facecolors="none",
                              edgecolors="#ffd43b", linewidths=1.0, label="unedited 22 x 4 proposal")
        if self.points:
            points = np.asarray(self.points)
            self.axis.scatter(points[:, 0], points[:, 1], s=44, color="#00e5ff",
                              edgecolors="black", linewidths=.5, label="editable landmarks")
        if self.preview is not None:
            row_z = np.mean(self.preview[:, :, 1], axis=1)
            z_bounds = centers_to_bounds(row_z, self.ct.shape[0])
            for row in range(len(self.preview)):
                x_bounds = centers_to_bounds(self.preview[row, :, 0], self.ct.shape[2])
                for column in range(COLUMNS):
                    x0, x1 = x_bounds[column]
                    z0, z1 = z_bounds[row]
                    self.axis.add_patch(Rectangle((x0, z0), x1-x0, z1-z0, fill=False,
                                                  edgecolor="#35f06f", linewidth=1.0, alpha=.95))
                    x, z = self.preview[row, column]
                    self.axis.text(x, z, f"{row:02d},{column:02d}", ha="center", va="center",
                                   fontsize=5.3, color="black")
        self.axis.set_title(
            f"Schwarz-P intended 22 x 4 | {name}\n"
            f"{len(self.points)} editable points; click the same projected saddle/footprint center in every cell\n"
            "Save 84 points for 21 visible rows or 88 points for 22 visible rows"
        )
        self.axis.set_xlabel("scanner x / transverse voxel")
        self.axis.set_ylabel("scanner z / longitudinal voxel")
        self.axis.legend(loc="upper right", fontsize=8)
        self.figure.canvas.draw_idle()

    def nearest(self, event) -> int | None:
        if not self.points or event.xdata is None or event.ydata is None:
            return None
        points = np.asarray(self.points)
        distance = np.linalg.norm(points - np.asarray((event.xdata, event.ydata)), axis=1)
        index = int(np.argmin(distance))
        return index if distance[index] <= 13.0 else None

    def on_click(self, event) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        index = self.nearest(event)
        if event.button == 3:
            if index is not None:
                self.points.pop(index)
                self.preview = None
        elif event.button == 1:
            if index is None:
                self.points.append((float(event.xdata), float(event.ydata)))
                self.preview = None
            else:
                self.drag_index = index
        self.draw()

    def on_motion(self, event) -> None:
        if self.drag_index is None or event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        self.points[self.drag_index] = (float(event.xdata), float(event.ydata))
        self.preview = None
        self.draw()

    def on_release(self, _event) -> None:
        self.drag_index = None

    def on_key(self, event) -> None:
        if event.key in ("backspace", "delete") and self.points:
            self.points.pop()
            self.preview = None
        elif event.key in ("c", "C"):
            self.points = []
            self.preview = None
        elif event.key in ("r", "R"):
            self.points = [tuple(point) for point in self.automatic]
            self.preview = None
        elif event.key in ("p", "P"):
            self.view = (self.view + 1) % len(self.names)
        elif event.key in ("g", "G"):
            self.show_automatic = not self.show_automatic
        elif event.key == "enter":
            try:
                ordered = order_points(self.points)
            except ValueError as error:
                print(f"Cannot preview/save: {error}")
                self.draw()
                return
            if self.preview is None:
                self.preview = ordered
                print("Preview shown. Check row/column labels and shared boxes, then press Enter again to save.")
            else:
                save_grid(ordered, self.ct_shape, self.figure)
                self.plt.close(self.figure)
                return
        elif event.key == "escape":
            self.plt.close(self.figure)
            return
        self.draw()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if not args.preview_only:
        matplotlib.use("QtAgg", force=True)
    else:
        matplotlib.use("Agg", force=True)
    ct = tifffile.imread(CT_PATH)
    picker = Picker(ct, args.preview_only)
    if args.preview_only:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        picker.figure.savefig(OUTPUT_ROOT / "automatic_22x4_landmark_proposal.png", dpi=220, bbox_inches="tight")
        print(OUTPUT_ROOT / "automatic_22x4_landmark_proposal.png")
    else:
        print("Opening interactive Qt window. Edit cyan points in that window; PNG files are not interactive.")
        picker.plt.show()


if __name__ == "__main__":
    main()
