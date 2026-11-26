"""Manually verify the visible 20 x 4 part of the gyroid-sheet lattice.

The editable cyan proposal comes from the earlier full 20 x 4 correlation
diagnostic.  Each marker is the projected center of one repeating unit-cell
footprint (not a material centroid).  Move it to the visual center of the same
repeating void/sheet motif.  Use this landmark consistently across all cells.

The original target-generation script tiled 23 longitudinal rows, one cell in
thickness, and four transverse columns. Only 20 longitudinal center rows are
inside this cropped CT volume; the remaining three design rows extrapolate past
the positive scanner-Z edge. Do not add artificial centers for those rows.

Controls
--------
left click: add a marker, or start dragging a nearby marker
left drag: move the nearest marker
right click: remove the nearest marker
Backspace/Delete: remove the most recently added marker
P: cycle projection views
G: toggle the unedited automatic proposal
C: clear all editable markers
R: restore the visible 20 x 4 proposal
Enter: preview labels and gap-free midpoint boxes; Enter again saves and closes
Escape: close without saving

Run with ``--preview-only`` to write a static proposal image without opening Qt.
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


CT_ROOT = dataset_root("007-tpms_gyroid_sheet0")
CT_PATH = CT_ROOT / "7-mini_vol_crop.tif"
OUTPUT_ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_sheet_23x4"
VISIBLE_ROWS, COLUMNS = 20, 4
INTENDED_ROWS = 23
Y_STOP = 52
DISPLAY_THRESHOLD = 36714.0


def centers_to_bounds(centers: np.ndarray, limit: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    edges = np.clip(edges, 0.0, float(limit))
    return np.column_stack((edges[:-1], edges[1:]))


def order_centers(points_xz: list[tuple[float, float]]) -> np.ndarray:
    points = np.asarray(points_xz, dtype=float)
    expected = VISIBLE_ROWS * COLUMNS
    if points.shape != (expected, 2):
        raise ValueError(f"Expected exactly {expected} centers; found {len(points)}")
    points = points[np.argsort(points[:, 1])].reshape(VISIBLE_ROWS, COLUMNS, 2)
    for row in range(VISIBLE_ROWS):
        points[row] = points[row, np.argsort(points[row, :, 0])]
    row_z = np.mean(points[:, :, 1], axis=1)
    row_pitch = float(np.median(np.diff(row_z)))
    col_pitch = float(np.median(np.diff(points[:, :, 0], axis=1)))
    if np.any(np.diff(row_z) <= 0) or np.min(np.diff(row_z)) < 0.35 * row_pitch:
        raise ValueError("Two inferred rows are too close; check for a duplicate or missing center")
    if np.any(np.diff(points[:, :, 0], axis=1) <= 0) or np.min(
        np.diff(points[:, :, 0], axis=1)
    ) < 0.30 * col_pitch:
        raise ValueError("Two centers within a row are too close; check the column assignment")
    return points


def save_grid(grid: np.ndarray, ct_shape: tuple[int, int, int], figure) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    row_z = np.mean(grid[:, :, 1], axis=1)
    z_bounds = centers_to_bounds(row_z, ct_shape[0])
    records: list[dict[str, object]] = []
    for row in range(VISIBLE_ROWS):
        x_bounds = centers_to_bounds(grid[row, :, 0], ct_shape[2])
        for column in range(COLUMNS):
            records.append(
                {
                    "row": row,
                    "column": column,
                    "cell_id": f"cell_r{row:02d}_c{column:02d}",
                    "center_scanner_z": float(grid[row, column, 1]),
                    "center_scanner_y": (Y_STOP - 1.0) / 2.0,
                    "center_scanner_x": float(grid[row, column, 0]),
                    "z_start_initial": float(z_bounds[row, 0]),
                    "z_stop_initial": float(z_bounds[row, 1]),
                    "x_start_initial": float(x_bounds[column, 0]),
                    "x_stop_initial": float(x_bounds[column, 1]),
                    "scanner_y_start_for_projection": 0,
                    "scanner_y_stop_for_projection": Y_STOP,
                    "landmark": "projected_center_of_repeating_unit_cell_footprint",
                    "source": "manual_review_of_visible_20x4_proposal_from_intended_23x4_design",
                }
            )
    csv_path = OUTPUT_ROOT / "manual_centers_20x4.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {
        "dataset": CT_ROOT.name,
        "ct_path": str(CT_PATH),
        "ct_shape_zyx": list(ct_shape),
        "intended_design_grid_l_rho_z": [INTENDED_ROWS, 1, COLUMNS],
        "reviewed_visible_grid_l_rho_z": [VISIBLE_ROWS, 1, COLUMNS],
        "unobserved_design_rows": list(range(VISIBLE_ROWS, INTENDED_ROWS)),
        "click_count": len(records),
        "projection_scanner_y": [0, Y_STOP],
        "landmark_definition": (
            "projected center of the repeating unit-cell footprint, placed using the same "
            "local gyroid void/sheet motif; not the material center of mass"
        ),
        "initial_source": str(OLD_GRID),
        "boundary_rule": (
            "initial gap-free half-open faces are inferred halfway between reviewed centers; "
            "neighbor-aware boundary screening occurs later"
        ),
        "row_centers_z": row_z.tolist(),
        "centers_xz_by_row": grid.tolist(),
        "median_row_pitch_voxels": float(np.median(np.diff(row_z))),
        "median_column_pitch_voxels": float(np.median(np.diff(grid[:, :, 0], axis=1))),
        "extrapolated_unobserved_row_centers_z": [
            float(row_z[-1] + k * np.median(np.diff(row_z)))
            for k in range(1, INTENDED_ROWS - VISIBLE_ROWS + 1)
        ],
        "design_grid_provenance": (
            "test/test_r2r_save_tiled_target_array.py: gyroid_4x23tiledtarget.npy, "
            "np.tile(target_unitcell, reps=(23, 1, 4))"
        ),
        "csv": str(csv_path),
        "verification_png": str(OUTPUT_ROOT / "manual_centers_20x4_verification.png"),
    }
    (OUTPUT_ROOT / "manual_centers_20x4.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    figure.savefig(
        OUTPUT_ROOT / "manual_centers_20x4_verification.png", dpi=230, bbox_inches="tight"
    )
    print(f"Saved {csv_path}")
    print(OUTPUT_ROOT / "manual_centers_20x4_verification.png")


class CenterPicker:
    def __init__(self, ct: np.ndarray, preview_only: bool = False) -> None:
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
        self.view = 0
        self.automatic = self.load_automatic()
        self.suggested = [(float(p[0]), float(p[1])) for p in self.automatic]
        self.points = list(self.suggested)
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

    @staticmethod
    def load_automatic() -> np.ndarray:
        rows = read_landmarks(OUTPUT_ROOT.name, "initial_visible_lattice_20x4.csv")
        return np.asarray(
            [(float(r["landmark_x_voxel"]), float(r["landmark_z_voxel"])) for r in rows],
            dtype=float,
        )

    def draw(self) -> None:
        from matplotlib.patches import Rectangle

        self.axis.clear()
        name = self.names[self.view]
        projection = self.projections[name]
        if name == "threshold occupancy":
            low, high = 0.0, max(0.02, float(np.percentile(projection, 99.7)))
        else:
            low, high = np.percentile(projection, (1.0, 99.7))
        self.axis.imshow(projection, cmap="gray", origin="upper", aspect="auto", vmin=low, vmax=high)
        if self.show_automatic:
            self.axis.scatter(
                self.automatic[:, 0], self.automatic[:, 1], s=50, facecolors="none",
                edgecolors="#ffd43b", linewidths=1.0, label="unedited automatic proposal",
            )
        if self.points:
            points = np.asarray(self.points)
            self.axis.scatter(
                points[:, 0], points[:, 1], s=44, color="#00e5ff",
                edgecolors="black", linewidths=0.5, label="editable unit-cell centers",
            )
        if self.preview is not None:
            row_z = np.mean(self.preview[:, :, 1], axis=1)
            z_bounds = centers_to_bounds(row_z, self.ct.shape[0])
            for row in range(VISIBLE_ROWS):
                x_bounds = centers_to_bounds(self.preview[row, :, 0], self.ct.shape[2])
                for column in range(COLUMNS):
                    x0, x1 = x_bounds[column]
                    z0, z1 = z_bounds[row]
                    self.axis.add_patch(
                        Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False,
                                  edgecolor="#35f06f", linewidth=0.8, alpha=0.85)
                    )
                    x, z = self.preview[row, column]
                    self.axis.text(
                        x, z, f"{row:02d},{column:02d}", ha="center", va="center",
                        fontsize=5.5, color="black",
                        bbox={"facecolor": "white", "alpha": 0.80, "pad": 0.5, "edgecolor": "none"},
                    )
        state = (
            "Preview ready: Enter saves"
            if self.preview is not None
            else f"{len(self.points)}/{VISIBLE_ROWS*COLUMNS} visible centers"
        )
        self.axis.set_title(
            f"Gyroid sheet: intended 23 x 1 x 4; visible crop 20 x 1 x 4 - {name}\n{state}\n"
            "Move each cyan marker to the same repeating void/sheet motif. "
            "Left:add/drag  Right:remove  P:view  G:auto  C:clear  R:restore  Enter:preview/save"
        )
        self.axis.set(xlabel="scanner X voxel (transverse z)", ylabel="scanner Z voxel (longitudinal l)")
        if self.points or self.show_automatic:
            self.axis.legend(loc="upper right", fontsize=8)
        self.figure.canvas.draw_idle()

    def nearest(self, event, maximum_pixels: float | None = None) -> int | None:
        if not self.points or event.x is None or event.y is None:
            return None
        display = self.axis.transData.transform(np.asarray(self.points))
        distances = np.linalg.norm(display - np.asarray((event.x, event.y)), axis=1)
        index = int(np.argmin(distances))
        return None if maximum_pixels is not None and distances[index] > maximum_pixels else index

    def on_click(self, event) -> None:
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            nearby = self.nearest(event, 12.0)
            if nearby is None:
                self.points.append((float(event.xdata), float(event.ydata)))
            else:
                self.drag_index = nearby
        elif event.button == 3:
            nearby = self.nearest(event)
            if nearby is not None:
                self.points.pop(nearby)
        self.preview = None
        self.draw()

    def on_motion(self, event) -> None:
        if self.drag_index is not None and event.inaxes is self.axis and event.xdata is not None and event.ydata is not None:
            self.points[self.drag_index] = (float(event.xdata), float(event.ydata))
            self.preview = None
            self.draw()

    def on_release(self, event) -> None:
        if event.button == 1:
            self.drag_index = None

    def on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in ("backspace", "delete") and self.points:
            self.points.pop()
            self.preview = None
        elif key == "p":
            self.view = (self.view + 1) % len(self.names)
        elif key == "g":
            self.show_automatic = not self.show_automatic
        elif key == "c":
            self.points = []
            self.preview = None
        elif key == "r":
            self.points = list(self.suggested)
            self.preview = None
        elif key in ("enter", "return"):
            if self.preview is not None:
                save_grid(self.preview, self.ct_shape, self.figure)
                self.plt.close(self.figure)
                return
            try:
                self.preview = order_centers(self.points)
            except ValueError as error:
                print(error)
        elif key == "escape":
            self.plt.close(self.figure)
            return
        self.draw()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    matplotlib.use("Agg" if args.preview_only else "QtAgg", force=True)
    import matplotlib.pyplot as plt

    if not CT_PATH.exists():
        raise FileNotFoundError(CT_PATH)
    ct = tifffile.imread(CT_PATH).astype(np.float32)
    picker = CenterPicker(ct, preview_only=args.preview_only)
    if args.preview_only:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        destination = OUTPUT_ROOT / "initial_visible_20x4_center_proposal.png"
        picker.figure.savefig(destination, dpi=220, bbox_inches="tight")
        plt.close(picker.figure)
        print(destination)
    else:
        print("Opening the interactive Qt window. Edit points there; saved PNG files are not interactive.")
        plt.show(block=True)
    del picker


if __name__ == "__main__":
    main()
