"""Replacement histograms for Figure 6A and Figure S15A (CT -> target signed error).

For every reported cell, each CT surface vertex is assigned the signed distance
to the nearest point of the registered target surface (+ = printed surface
outside the target, i.e. excess material).  Each panel shows

  * filled histogram : all CT surface points of all reported cells, as % of points
                       per bin (left axis), coloured with the same diverging map
                       as the 3D close-ups (xs_ct_signed_closeups.py)
  * black step line  : the per-cell mean signed error mu_cell, number of cells
                       per bin (right axis)

Text is kept as text (SVG/PDF) so the panels can be edited in Illustrator.
Outputs: standardized_ct_analysis/signed_summary/figures/
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

import xs_ct_signed_table_and_histograms as table

OUT = table.OUT / "figures"
CMAP = plt.get_cmap("RdBu_r")
CLIM_UM = 400.0  # colour saturates at +/- this value (same in the 3D renders)
XLIM_UM = 800.0
BIN_UM = 20.0
CELL_BIN_UM = 20.0
FIGURES = {"fig6A_histograms": ["Sheet gyroid", "Skeletal gyroid", "Octet truss"],
           "figS15A_histograms": ["Sheet Schwarz P", "Skeletal diamond"]}

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial",
                     "font.size": 8, "axes.linewidth": 0.8})


def load() -> dict[str, dict]:
    data = {}
    for geometry, (folder, csv_name, npz_name, keep) in table.SOURCES.items():
        ids = [r["cell_id"] for r in table.read_rows(folder / csv_name, keep)]
        z = np.load(folder / npz_name)
        per_cell = [z[f"{i}_ct_to_target_signed"] for i in ids]
        data[table.PAPER_NAME[geometry]] = {
            "points": np.concatenate(per_cell),
            "mu_cell": np.array([v.mean() for v in per_cell]),
            "sigma_cell": np.array([v.std(ddof=1) for v in per_cell]),
            "rms_cell": np.array([np.sqrt(np.mean(v**2)) for v in per_cell]),
        }
    return data


def panel(ax, d: dict, name: str, show_left: bool, show_right: bool) -> None:
    edges = np.arange(-XLIM_UM, XLIM_UM + BIN_UM, BIN_UM)
    pts = np.clip(d["points"], edges[0], edges[-1] - 1e-6)  # pile overflow into end bins
    counts, _ = np.histogram(pts, edges)
    pct = 100.0 * counts / counts.sum()
    centres = 0.5 * (edges[:-1] + edges[1:])
    norm = colors.Normalize(-CLIM_UM, CLIM_UM)
    ax.bar(centres / 1000, pct, width=BIN_UM / 1000, color=CMAP(norm(centres)), linewidth=0)
    ax.stairs(pct, edges / 1000, color="0.15", lw=0.6)
    ax.axvline(0, color="0.5", lw=0.5, ls=":")
    ax.set_xlim(-XLIM_UM / 1000, XLIM_UM / 1000)
    ax.set_ylim(0, pct.max() * 1.9)  # headroom for the stats text
    ax.tick_params(direction="out", length=2.5)
    if show_left:
        ax.set_ylabel(f"CT surface points (% per {BIN_UM:.0f} µm)")

    ax2 = ax.twinx()
    cedges = np.arange(-XLIM_UM, XLIM_UM + CELL_BIN_UM, CELL_BIN_UM)
    ccounts, _ = np.histogram(d["mu_cell"], cedges)
    ax2.stairs(ccounts, cedges / 1000, color="black", lw=1.1)
    ax2.set_ylim(0, max(ccounts.max() * 1.9, 1))
    ax2.tick_params(direction="out", length=2.5)
    if show_right:
        ax2.set_ylabel("Cells (per-cell mean µ$_{cell}$)")

    mu, sm = d["mu_cell"].mean(), d["mu_cell"].std(ddof=1)
    ax.text(0.03, 0.97,
            f"{name}\n"
            f"µ$_{{µcell}}$ = {mu:+.0f} µm,  σ$_{{µcell}}$ = {sm:.0f} µm\n"
            f"µ$_{{σcell}}$ = {d['sigma_cell'].mean():.0f} µm\n"
            f"RMS = {np.sqrt(np.mean(d['points']**2)):.0f} µm\n"
            f"{len(d['mu_cell'])} cells, {len(d['points']):,} points",
            transform=ax.transAxes, va="top", ha="left", fontsize=6, linespacing=1.25)


def figure(stem: str, names: list[str], data: dict) -> None:
    fig, axes = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.2), constrained_layout=True)
    for i, (ax, name) in enumerate(zip(np.atleast_1d(axes), names)):
        panel(ax, data[name], name, i == 0, i == len(names) - 1)
    fig.supxlabel("Signed distance, CT → target (mm)", fontsize=8)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=400)
    plt.close(fig)


def colorbar() -> None:
    fig, ax = plt.subplots(figsize=(2.2, 0.45), constrained_layout=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(colors.Normalize(-CLIM_UM / 1000, CLIM_UM / 1000), CMAP),
                      cax=ax, orientation="horizontal", extend="both")
    cb.set_label("Signed distance, CT → target (mm)")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"colorbar_signed.{ext}", dpi=400)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    for stem, names in FIGURES.items():
        figure(stem, names, data)
    for name in data:  # single panels, for rearranging in Illustrator
        figure("panel_" + name.replace(" ", "_"), [name], data)
    colorbar()
    stats = {n: {"cells": int(len(d["mu_cell"])), "points": int(len(d["points"])),
                 "mu_mu_cell_um": float(d["mu_cell"].mean()), "sigma_mu_cell_um": float(d["mu_cell"].std(ddof=1)),
                 "mu_sigma_cell_um": float(d["sigma_cell"].mean()), "sigma_sigma_cell_um": float(d["sigma_cell"].std(ddof=1)),
                 "mu_rms_cell_um": float(d["rms_cell"].mean()), "pooled_rms_um": float(np.sqrt(np.mean(d["points"]**2))),
                 "fraction_beyond_xlim": float(np.mean(np.abs(d["points"]) > XLIM_UM))}
             for n, d in data.items()}
    (OUT / "histogram_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
