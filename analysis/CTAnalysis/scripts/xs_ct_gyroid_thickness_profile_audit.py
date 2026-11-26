"""Audit CT material profiles along rho before revising gyroid thickness cuts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import xs_ct_gyroid_allcell_protocol as protocol
import xs_ct_octet_unitcell_surface_deviation as core


ROOT = Path(__file__).parent.parent / "standardized_ct_analysis" / "geometries" / "final_analysis_gyroid_skeleton_smooth_displacement"
RESULTS = ROOT / "final_cell_surface_deviation.csv"


def onset_cut(profile: np.ndarray) -> tuple[int, float, float]:
    smooth = ndimage.gaussian_filter1d(profile.astype(float), sigma=0.8, mode="nearest")
    material_level = float(np.percentile(smooth[5:48], 65))
    threshold = max(0.025, 0.25 * material_level)
    onset = 0
    for y in range(0, 15):
        window = smooth[y : y + 4]
        if len(window) == 4 and np.count_nonzero(window >= threshold) >= 3 and float(np.mean(window)) >= threshold:
            onset = y
            break
    return max(0, onset - 1), threshold, material_level


def main() -> None:
    with RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ct, _ = core.load_inputs(protocol.CT_ROOT)
    mask = protocol.fixed_threshold_mask(ct)
    records = []
    profiles = []
    for row in rows:
        l0, l1 = int(row["l_start_scanner_voxel"]), int(row["l_stop_scanner_voxel"])
        z0, z1 = int(row["z_start_scanner_voxel"]), int(row["z_stop_scanner_voxel"])
        profile = np.mean(mask[l0:l1, :52, z0:z1], axis=(0, 2))
        raw_profile = np.mean(ct[l0:l1, :52, z0:z1], axis=(0, 2))
        profiles.append(profile)
        proposed_cut, onset_threshold, material_level = onset_cut(profile)
        for y, (fraction, intensity) in enumerate(zip(profile, raw_profile)):
            records.append({
                "cell_id": row["cell_id"], "row": row["row"], "column": row["column"],
                "rho_voxel": y, "segmented_material_fraction": fraction,
                "mean_raw_intensity": intensity, "old_cut_voxels": row["cut_voxels"],
                "proposed_onset_cut_voxels": proposed_cut,
                "onset_threshold": onset_threshold, "reference_material_level": material_level,
            })
    destination = ROOT / "thickness_material_profiles.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)

    profiles_array = np.asarray(profiles)
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    x = np.arange(52)
    axes[0].fill_between(x, np.percentile(profiles_array, 10, axis=0), np.percentile(profiles_array, 90, axis=0), alpha=.25, label="10–90% cells")
    axes[0].plot(x, np.median(profiles_array, axis=0), lw=2.5, label="median")
    axes[0].plot(x, np.mean(profiles_array, axis=0), lw=1.5, label="mean")
    axes[0].axvline(14, color="tab:red", ls="--", label="proposed hard cap 14")
    axes[0].axvline(18, color="black", ls=":", label="old maximum 18")
    axes[0].set(xlabel="rho / thickness voxel", ylabel="segmented material fraction", title="All 48 central cells")
    axes[0].legend(frameon=False); axes[0].grid(alpha=.2)
    for index, row in enumerate(rows):
        if int(row["row"]) <= 6:
            axes[1].plot(x, profiles_array[index], alpha=.32)
    axes[1].plot(x, np.median(profiles_array[[int(row["row"]) <= 6 for row in rows]], axis=0), color="black", lw=3, label="lower-row median")
    axes[1].axvline(14, color="tab:red", ls="--"); axes[1].axvline(18, color="black", ls=":")
    axes[1].set(xlabel="rho / thickness voxel", ylabel="segmented material fraction", title="Rows 0–6")
    axes[1].legend(frameon=False); axes[1].grid(alpha=.2)
    figure.savefig(ROOT / "thickness_material_profile_audit.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("median segmented profile:", np.round(np.median(profiles_array, axis=0), 4).tolist(), flush=True)
    changes = {(row["cell_id"], onset_cut(profiles_array[index])[0]) for index, row in enumerate(rows)}
    print("proposed cuts:", sorted(changes), flush=True)
    print("saved", destination, flush=True)


if __name__ == "__main__":
    main()
