"""Render the saved final Octet smooth displacement field."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

import xs_ct_octet_final_sparse_anchor_analysis as analysis


def main() -> None:
    saved = np.load(analysis.OUT / "final_octet_pointmaps_and_field.npz")
    field = np.asarray(saved["field_vox"], dtype=float)
    grid = np.asarray(saved["anchor_grid_zx"], dtype=float)
    magnitude = np.linalg.norm(field, axis=2) * analysis.VOXEL_UM

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 13), constrained_layout=True)
    transverse = grid[:, :, 1]
    longitudinal = grid[:, :, 0]
    vector_axis = axes[0, 0]
    quiver = vector_axis.quiver(
        transverse,
        longitudinal,
        field[:, :, 2] * analysis.VOXEL_UM,
        field[:, :, 0] * analysis.VOXEL_UM,
        magnitude,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.005,
    )
    vector_axis.scatter(transverse, longitudinal, s=12, color="#222222")
    vector_axis.invert_yaxis()
    vector_axis.set_aspect("equal", adjustable="box")
    vector_axis.set(
        title="In-plane displacement vectors",
        xlabel="scanner X / transverse voxel",
        ylabel="scanner Z / longitudinal voxel",
    )
    figure.colorbar(quiver, ax=vector_axis, label="3-D displacement magnitude (um)")

    component_names = (
        (0, "Longitudinal component"),
        (1, "Thickness component"),
        (2, "Transverse component"),
    )
    for axis, (component, title) in zip(
        (axes[0, 1], axes[1, 0], axes[1, 1]), component_names
    ):
        values = field[:, :, component] * analysis.VOXEL_UM
        bound = max(float(np.max(np.abs(values))), 1.0)
        image = axis.imshow(values, cmap="coolwarm", vmin=-bound, vmax=bound, aspect="auto")
        axis.set(
            title=title,
            xlabel="transverse column",
            ylabel="longitudinal row",
            xticks=np.arange(field.shape[1]),
        )
        figure.colorbar(image, ax=axis, label="displacement (um)")

    figure.suptitle(
        "Octet final bounded smooth displacement field\n"
        f"RMS={np.sqrt(np.mean(np.sum(field**2, axis=2))) * analysis.VOXEL_UM:.1f} um; "
        f"maximum={np.max(magnitude):.1f} um"
    )
    destination = analysis.OUT / "final_octet_smooth_displacement_field.png"
    figure.savefig(destination, dpi=230, bbox_inches="tight")
    plt.close(figure)

    summary_path = analysis.OUT / "final_octet_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("outputs", {})["smooth_displacement_field_figure"] = str(destination)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
