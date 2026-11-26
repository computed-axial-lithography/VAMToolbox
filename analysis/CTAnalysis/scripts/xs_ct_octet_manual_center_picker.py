"""Interactively verify octet-truss projected left-corner landmarks.

Click the same projected left corner of every observable unit cell.  The
clicks are phase/registration anchors, not geometric centers.  The analysis
will infer cell centers and gap-free ownership boundaries from the anchor
lattice.  The intended design is 22 x 4, but only three columns are observable,
so exactly 66 left-corner anchors are collected and intended column 3 is
recorded as missing.

Controls
--------
left click: add a center
left drag: move the nearest center
right click: remove the nearest center
Backspace/Delete: remove the most recently added center
P: cycle projection views
G: toggle the failed automatic 22 x 4 proposal
C: clear all markers
R: restore the uniform 22 x 4 proposal
Enter: preview ordered row/column anchor labels; Enter again saves and closes
Escape: close without saving
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from reproduction_paths import dataset_root

import matplotlib

matplotlib.use("QtAgg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile


CT_ROOT = dataset_root("004-octettruss2")
CT_PATH = CT_ROOT / "4-mini_vol_crop.tif"
OUTPUT_ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_octet_22x4"
AUTOMATIC_GRID = OUTPUT_ROOT / "grid_calibration_diagnostic.json"
ROWS, COLUMNS = 22, 3
INTENDED_COLUMNS = 4
Y_STOP = 52
DISPLAY_THRESHOLD = 31803.0


def centers_to_bounds(centers: np.ndarray, limit: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = (centers[:-1] + centers[1:]) / 2.0
    edges[0] = centers[0] - (centers[1] - centers[0]) / 2.0
    edges[-1] = centers[-1] + (centers[-1] - centers[-2]) / 2.0
    edges = np.clip(np.rint(edges).astype(int), 0, limit)
    return np.column_stack((edges[:-1], edges[1:]))


def order_centers(points_xz: list[tuple[float, float]]) -> np.ndarray:
    points = np.asarray(points_xz, dtype=float)
    if points.shape != (ROWS * COLUMNS, 2):
        raise ValueError(f"Expected {ROWS*COLUMNS} left-corner anchors; found {len(points)}")
    points = points[np.argsort(points[:, 1])].reshape(ROWS, COLUMNS, 2)
    for row in range(ROWS):
        points[row] = points[row, np.argsort(points[row, :, 0])]
    row_z = np.mean(points[:, :, 1], axis=1)
    pitch = float(np.median(np.diff(row_z)))
    if np.any(np.diff(row_z) <= 0) or np.min(np.diff(row_z)) < 0.35 * pitch:
        raise ValueError("Two rows are too close; check for a duplicate or missing center.")
    return points


def save_grid(grid: np.ndarray, ct_shape: tuple[int, int, int], figure) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    row_z = np.mean(grid[:, :, 1], axis=1)
    records: list[dict[str, object]] = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            records.append({
                "row": row, "column": column, "cell_id": f"cell_r{row:02d}_c{column:02d}",
                "anchor_scanner_z": float(grid[row, column, 1]),
                "anchor_scanner_y": (Y_STOP - 1.0) / 2.0,
                "anchor_scanner_x": float(grid[row, column, 0]),
                "scanner_y_start_for_projection": 0,
                "scanner_y_stop_for_projection": Y_STOP,
                "anchor_landmark": "projected_left_corner_of_unit_cell",
                "anchor_source": "manual_reviewed_projection_click",
            })
    csv_path = OUTPUT_ROOT / "manual_left_corner_anchors_22x3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    metadata = {
        "dataset": CT_ROOT.name, "ct_path": str(CT_PATH), "ct_shape_zyx": list(ct_shape),
        "manual_observable_grid": [ROWS, 1, COLUMNS],
        "intended_design_grid": [ROWS, 1, INTENDED_COLUMNS],
        "missing_intended_columns": [3],
        "landmark_definition": "same projected left corner of every observable unit cell; not its geometric center",
        "boundary_rule": "infer centers and gap-free faces from the reviewed anchor lattice; do not interpret anchors directly as centers",
        "click_count": len(records),
        "projection_y_stop": Y_STOP, "row_centers_z": row_z.tolist(),
        "centers_xz_by_row": grid.tolist(),
        "median_row_pitch_voxels": float(np.median(np.diff(row_z))),
        "median_column_pitch_voxels": float(np.median(np.diff(grid[:, :, 0], axis=1))),
        "csv": str(csv_path),
        "verification_png": str(OUTPUT_ROOT / "manual_left_corner_anchors_22x3_verification.png"),
    }
    (OUTPUT_ROOT / "manual_left_corner_anchors_22x3.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    figure.savefig(OUTPUT_ROOT / "manual_left_corner_anchors_22x3_verification.png", dpi=220, bbox_inches="tight")
    print(f"Saved {csv_path}")
    print(OUTPUT_ROOT / "manual_left_corner_anchors_22x3_verification.png")


class CenterPicker:
    def __init__(self, ct: np.ndarray) -> None:
        self.ct = ct[:, :Y_STOP, :]
        self.projections = {
            "maximum": np.max(self.ct, axis=1),
            "95th percentile": np.percentile(self.ct, 95, axis=1),
            "mean": np.mean(self.ct, axis=1),
            "threshold occupancy": np.mean(self.ct >= DISPLAY_THRESHOLD, axis=1),
        }
        self.names = list(self.projections)
        self.view = 1
        self.automatic = self.load_automatic()
        self.suggested = self.initial_proposal()
        self.points = list(self.suggested)
        self.preview: np.ndarray | None = None
        self.show_automatic = False
        self.drag_index: int | None = None
        self.figure, self.axis = plt.subplots(figsize=(10, 16), constrained_layout=True)
        self.figure.canvas.mpl_connect("button_press_event", self.on_click)
        self.figure.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.figure.canvas.mpl_connect("button_release_event", self.on_release)
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    @staticmethod
    def load_automatic() -> np.ndarray:
        if not AUTOMATIC_GRID.exists():
            return np.empty((0, 2))
        data = json.loads(AUTOMATIC_GRID.read_text(encoding="utf-8"))
        rz = np.asarray(data["row_centers_z"], dtype=float)
        cx = np.asarray(data["column_centers_x_by_row"], dtype=float)
        return np.asarray([(cx[r, c], rz[r]) for r in range(len(rz)) for c in range(cx.shape[1])])

    def initial_proposal(self) -> list[tuple[float, float]]:
        # A genuine 22-row proposal must remain distinct.  The forced automatic
        # detector duplicated centers at Z=929, so use design-spaced rows while
        # retaining its plausible transverse drift.  Automatic columns 0-2 are
        # proposed as the left corners of the three observable cells; automatic
        # column 3 is the unprinted next-cell anchor and is intentionally omitted.
        z = (np.arange(ROWS, dtype=float) + 0.5) * self.ct.shape[0] / ROWS
        if self.automatic.shape == (ROWS * INTENDED_COLUMNS, 2):
            old = self.automatic.reshape(ROWS, INTENDED_COLUMNS, 2)
            old_z = np.mean(old[:, :, 1], axis=1)
            unique = np.r_[True, np.diff(old_z) > 1e-6]
            column_x = np.column_stack([
                np.interp(z, old_z[unique], old[unique, c, 0]) for c in range(COLUMNS)
            ])
        else:
            column_x = np.tile((np.arange(COLUMNS) + 0.5) * self.ct.shape[2] / COLUMNS, (ROWS, 1))
        return [(float(column_x[r, c]), float(z[r])) for r in range(ROWS) for c in range(COLUMNS)]

    def draw(self) -> None:
        self.axis.clear()
        name = self.names[self.view]
        projection = self.projections[name]
        if name == "threshold occupancy":
            low, high = 0.0, max(0.02, float(np.percentile(projection, 99.7)))
        else:
            low, high = np.percentile(projection, (1.0, 99.7))
        self.axis.imshow(projection, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
        if self.show_automatic and len(self.automatic):
            self.axis.scatter(self.automatic[:, 0], self.automatic[:, 1], s=34, facecolors="none", edgecolors="#ffd43b", alpha=.65, label="failed automatic proposal")
        if self.points:
            p = np.asarray(self.points)
            self.axis.scatter(p[:, 0], p[:, 1], s=42, color="#00e5ff", edgecolors="black", linewidths=.5, label="editable centers")
        if self.preview is not None:
            for row in range(ROWS):
                self.axis.plot(self.preview[row, :, 0], self.preview[row, :, 1], color="#35f06f", lw=.8)
                for column in range(COLUMNS):
                    x, z = self.preview[row, column]
                    self.axis.text(x, z, f"{row:02d},{column:02d}", ha="center", va="center", fontsize=5.5, color="black", bbox={"facecolor":"white","alpha":.78,"pad":.5,"edgecolor":"none"})
        state = "Preview ready: Enter saves" if self.preview is not None else f"{len(self.points)}/{ROWS*COLUMNS} left-corner anchors"
        self.axis.set_title(
            f"Octet observable 22 x 3 — click the SAME PROJECTED LEFT CORNER — {name}\n{state}\n"
            "Left:add  Drag:move  Right:remove  Delete:undo  P:view  G:auto  C:clear  R:restore  Enter:preview/save"
        )
        self.axis.set(xlabel="scanner X voxel", ylabel="scanner Z voxel")
        if self.points or self.show_automatic:
            self.axis.legend(loc="upper right", fontsize=8)
        self.figure.canvas.draw_idle()

    def nearest(self, event, maximum_pixels: float | None = None) -> int | None:
        if not self.points or event.x is None or event.y is None:
            return None
        display = self.axis.transData.transform(np.asarray(self.points))
        distance = np.linalg.norm(display - np.asarray((event.x, event.y)), axis=1)
        index = int(np.argmin(distance))
        return None if maximum_pixels is not None and distance[index] > maximum_pixels else index

    def on_click(self, event) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            nearby = self.nearest(event, 12)
            if nearby is None:
                self.points.append((float(event.xdata), float(event.ydata)))
            else:
                self.drag_index = nearby
        elif event.button == 3:
            nearby = self.nearest(event)
            if nearby is not None:
                self.points.pop(nearby)
        self.preview = None; self.draw()

    def on_motion(self, event) -> None:
        if self.drag_index is not None and event.inaxes is self.axis and event.xdata is not None and event.ydata is not None:
            self.points[self.drag_index] = (float(event.xdata), float(event.ydata))
            self.preview = None; self.draw()

    def on_release(self, event) -> None:
        if event.button == 1:
            self.drag_index = None

    def on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in ("backspace", "delete") and self.points:
            self.points.pop(); self.preview = None
        elif key == "p":
            self.view = (self.view + 1) % len(self.names)
        elif key == "g":
            self.show_automatic = not self.show_automatic
        elif key == "c":
            self.points = []; self.preview = None
        elif key == "r":
            self.points = list(self.suggested); self.preview = None
        elif key in ("enter", "return"):
            if self.preview is not None:
                save_grid(self.preview, self.ct.shape, self.figure); plt.close(self.figure); return
            try:
                self.preview = order_centers(self.points)
            except ValueError as error:
                print(error)
        elif key == "escape":
            plt.close(self.figure); return
        self.draw()


def main() -> None:
    if not CT_PATH.exists():
        raise FileNotFoundError(CT_PATH)
    ct = tifffile.imread(CT_PATH).astype(np.float32)
    print("Opening the interactive Qt window. Edit points there; PNG files are not interactive.")
    picker = CenterPicker(ct)
    plt.show(block=True)
    del picker


if __name__ == "__main__":
    main()
