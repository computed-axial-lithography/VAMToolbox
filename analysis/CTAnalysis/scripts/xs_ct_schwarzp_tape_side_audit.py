"""Document the evidence and orientation of the Schwarz-P tape-side cut."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import xs_ct_gyroid_sheet_final_analysis as core  # noqa: E402
import xs_ct_schwarzp_final_analysis as schwarz  # noqa: E402


OUT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_schwarzp_22x4"
)
CUT = 59


def main() -> None:
    summary = json.loads((OUT / "final_schwarzp_summary.json").read_text(encoding="utf-8"))
    threshold = float(summary["fixed_raw_threshold"])
    grid, _ = schwarz.load_lattice()
    ct = tifffile.imread(schwarz.CT_ROOT / "2-mini_vol_crop.tif").astype(np.float32)

    row_mid = np.median(grid[:, :, 0], axis=1)
    row_pitch = float(np.median(np.diff(row_mid)))
    column_pitch_left = grid[:, 1, 1] - grid[:, 0, 1]
    column_pitch_right = grid[:, -1, 1] - grid[:, -2, 1]
    z0 = max(0, int(row_mid[0] - 0.6 * row_pitch))
    z1 = min(ct.shape[0], int(row_mid[-1] + 0.6 * row_pitch))
    x0 = max(0, int(np.median(grid[:, 0, 1] - 0.55 * column_pitch_left)))
    x1 = min(ct.shape[2], int(np.median(grid[:, -1, 1] + 0.55 * column_pitch_right)))
    roi = ct[z0:z1, :, x0:x1]

    smooth = ndimage.gaussian_filter(roi, 0.8)
    segmented = core.segment(roi, threshold)
    rows = []
    for rho in range(ct.shape[1]):
        rows.append(
            {
                "scanner_rho_slice": rho,
                "side": "positive/right thickness side" if rho >= CUT else "retained side",
                "analysis_status": "excluded_tape" if rho >= CUT else "retained",
                "smoothed_raw_mean": float(np.mean(smooth[:, rho, :])),
                "smoothed_raw_p95": float(np.percentile(smooth[:, rho, :], 95)),
                "segmented_material_fraction": float(np.mean(segmented[:, rho, :])),
            }
        )
    csv_path = OUT / "schwarzp_tape_side_material_profile.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure = plt.figure(figsize=(13, 8), facecolor="white", constrained_layout=True)
    grid_spec = figure.add_gridspec(2, 3, width_ratios=(1.15, 1, 1))
    profile_axis = figure.add_subplot(grid_spec[:, 0])
    rho = np.asarray([row["scanner_rho_slice"] for row in rows])
    fraction = np.asarray([row["segmented_material_fraction"] for row in rows])
    profile_axis.plot(rho, fraction, color="#1967b3", lw=2.2, marker="o", ms=3)
    profile_axis.axvspan(CUT - 0.5, ct.shape[1] - 0.5, color="#e45756", alpha=0.18)
    profile_axis.axvline(CUT - 0.5, color="#b22222", lw=1.5, ls="--")
    profile_axis.annotate(
        "positive/right tape side →",
        xy=(62, fraction[62]),
        xytext=(43, 0.78),
        arrowprops={"arrowstyle": "->", "color": "#b22222"},
        color="#8f1818",
        fontsize=10,
    )
    profile_axis.set(
        title="Material profile through scanner thickness",
        xlabel="Scanner ρ slice (increasing toward right/tape side)",
        ylabel="Segmented material fraction in lattice ROI",
        xlim=(-0.5, 62.5),
        ylim=(0, max(0.8, 1.05 * float(np.max(fraction)))),
    )
    profile_axis.grid(alpha=0.2)

    shown_slices = (58, 59, 60, 62)
    display = smooth[:, shown_slices, :]
    vmin, vmax = np.percentile(display, (2, 99.5))
    for axis, scanner_rho in zip(
        (figure.add_subplot(grid_spec[0, 1]), figure.add_subplot(grid_spec[0, 2]),
         figure.add_subplot(grid_spec[1, 1]), figure.add_subplot(grid_spec[1, 2])),
        shown_slices,
    ):
        axis.imshow(
            smooth[:, scanner_rho, :],
            cmap="gray",
            origin="upper",
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
        )
        excluded = scanner_rho >= CUT
        axis.set_title(
            f"ρ slice {scanner_rho}: {'EXCLUDED TAPE SIDE' if excluded else 'LAST RETAINED'}",
            color="#b22222" if excluded else "#18733b",
            fontweight="bold",
        )
        axis.set_xlabel("Transverse scanner x")
        axis.set_ylabel("Longitudinal scanner z")

    figure.suptitle(
        f"Schwarz-P tape-side cutoff verification: retain ρ=0–{CUT-1}, exclude ρ={CUT}–62",
        fontsize=15,
        fontweight="semibold",
    )
    png_path = OUT / "schwarzp_tape_side_cut_verification.png"
    figure.savefig(png_path, dpi=220, facecolor="white")
    plt.close(figure)
    summary.setdefault("outputs", {})["tape_side_cut_verification"] = str(png_path)
    summary["outputs"]["tape_side_material_profile"] = str(csv_path)
    (OUT / "final_schwarzp_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved {png_path}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
