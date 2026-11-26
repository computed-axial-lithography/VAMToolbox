# Reproduce the five-geometry CT analysis

This bundle starts with the reconstructed, cropped grayscale TIFF volumes used
in the study. It reruns CT segmentation, cell ownership and registration,
point-to-triangle distance evaluation, and the five-geometry lattice analysis.
The original projection-to-volume reconstruction and full-volume cropping
precede the TIFF inputs supplied for this workflow.

## Quick start

Use Python 3.10 and install the pinned numeric dependencies.

```sh
python -m pip install -r requirements.txt
```

Put the five TIFFs in the following locations under this folder or point
`--ct-root` to an existing directory with the same subfolder layout. The
matching design masks are already in `unitcell_reference/`, including the cropped octet
target. TIFFs are supplied separately. Preserve the original gray values and
axis order. The placement and thresholds in this package are calibrated for
these five scans at 46 µm per CT voxel.

| Geometry | TIFF path under the input root | Reported surface cells | Affine landmarks |
|---|---|---:|---:|
| Octet truss | `004-octettruss2/4-mini_vol_crop.tif` | 48 | 48 |
| Gyroid skeleton | `005-tpms_gyroid_skel10/5-mini_vol_crop.tif` | 48 | 80 |
| Gyroid sheet | `007-tpms_gyroid_sheet0/7-mini_vol_crop.tif` | 72 | 80 |
| Schwarz-P | `002-tpms_schwarzp/2-mini_vol_crop.tif` | 80 | 84 |
| Diamond skeleton | `006-tpms_diamond_skel/6-mini_vol_crop.tif` | 30 | 30 |

```sh
python run_analysis.py check
python run_analysis.py all
python run_analysis.py verify
```

`all` runs the fits and mesh validation sequentially. Allow several minutes
per scan. It then writes the combined
reports under `standardized_ct_analysis/five_geometry_summaries/`. Each
geometry folder contains its per-cell CSVs, registered point maps, residual
arrays, and generated diagnostics. Run a single scan with e.g.
`python run_analysis.py gyroid-sheet --ct-root /path/to/CT`. After running the
five scans individually, use `python run_analysis.py summary`. Both `check`
and the analysis confirm the TIFFs against the SHA-256 hashes in
`input_manifest.json`. `verify` compares the regenerated means, between-cell
SDs, thickness extent, and affine statistics with `reference_metrics.json`.

The five TIFF workflows were rerun with the pinned Python 3.10 environment.
The four per-cell mesh-distance means matched the archived results across
all 278 cells to floating-point precision. The regenerated five-geometry
summary also passed `verify`.

## Unit cell reference files

`unitcell_reference/` holds six NumPy arrays that describe the solid and void voxels of
the ideal CAD unit cells. The analysis interprets nonzero voxels as solid.
These geometry inputs are in the solver's `(l, rho, z)` axis order.

| Subfolder | File | Array shape | Use |
|---|---|---|---|
| `002-tpms_schwarzp/` | `target_unitcell.npy` | 65 × 65 × 65 | Schwarz-P reference |
| `004-octettruss2/` | `target_unitcell_crop.npy` | 66 × 66 × 65 | Octet reference used in the analysis |
| `004-octettruss2/` | `target_unitcell.npy` | 92 × 92 × 65 | Original uncropped octet reference retained for provenance |
| `005-tpms_gyroid_skel10/` | `target_unitcell.npy` | 65 × 65 × 65 | Gyroid-skeleton reference |
| `006-tpms_diamond_skel/` | `target_unitcell.npy` | 65 × 65 × 65 | Diamond-skeleton reference |
| `007-tpms_gyroid_sheet0/` | `target_unitcell.npy` | 65 × 65 × 65 | Gyroid-sheet reference |

Supply the grayscale CT TIFFs separately in the matching dataset folders.
The companion calibration files under `seeds/` contain the retained
landmarks and fitting choices. The workflow creates its output arrays and
tables under `standardized_ct_analysis/`.

## Reproduce the SI S16 tables and figures

Run `all` first to generate the quantitative analysis and combined summary.
Then install the visual dependencies and run the supplementary outputs.

```sh
python -m pip install -r requirements-visuals.txt
python run_analysis.py si16 --ct-root /path/to/CT
```

Omit `--ct-root` if the input TIFFs are in `unitcell_reference/`. The command verifies the
original scan checksums and summary values, prepares the representative
cells, and writes the following files under `standardized_ct_analysis/Figures/SI16/`.

| Manuscript item | Generated content |
|---|---|
| Table S5 | Five geometry counts, mean and between-cell SD in mm, and unobserved nominal thickness in percent |
| Table S6 | Landmark counts, affine shear and contractions, affine R², and residual warp RMS |
| Figure S16 | Five representative cell clouds and overlays using the archived cell IDs and camera settings |
| Figure S17 | Schwarz-P cell divisions and the three-cell ownership detail, followed by the four other lattice-division maps |
| Figure S18 | Nominal and affine Schwarz-P schematic and affine-versus-observed lattice overlays for all five geometries |

The script generates Tables S5 and S6 as CSV files and the three figures as
PNG and PDF files. Panels use the manuscript's data and ordering, with figure
layout and annotations set by this script. Table values were verified against
the Word manuscript at its displayed precision. Figure S17A highlights
the same Schwarz-P cell used in panel B, `r11c02` at transverse `z = 7.36 mm`.
The marker in the manuscript image appears over the adjacent `r11c01` cell.
The workflow starts at the
reconstructed TIFFs and reuses the reviewed landmarks and ownership inputs.
The image-correlation proposal routine is in
`scripts/xs_ct_octet_unitcell_surface_deviation.py`. Use its
`--grid-diagnostic --ct-root /path/to/CT/004-octettruss2 --output-root grid_check`
options to inspect candidate locations for the octet scan. The core
reproduction uses the saved analyst-reviewed locations.
The literature-based oxygen-inhibition estimate and the wrapping/thinning
prediction discussed in SI S16 rely on literature and the separate SI S18
mechanical model. They are independent of the CT result tables.

## Study inputs and run order

- Scanner array axes `(Z, Y, X)` correspond to `(l, rho, z)`. The geometry
  scripts encode the original threshold, scanner-thickness interval, target
  phase and orientation policy, and cell reporting rules.
- `seeds/` contains the reviewed sparse octet left-corner anchors, the
  gyroid-sheet reviewed lattice, recovered hole clicks and archived phase
  screen, the Schwarz-P visible lattice, and the diamond lattice with its
  observed-cell flags and selected phase screen. The runner copies these inputs to new result
  directories before analysis. Keep the seed files with the code.
- The gyroid-skeleton workflow uses three retained tables to reconstruct the
  previously optimized shared ownership boxes. The historical manual-click
  and intermediate optimization files were superseded. The copied analysis
  recomputes the material-onset cuts, common rigid fit, smooth field, and
  halo refit from the TIFF and reconstructed ownership, followed by mesh
  distances. The reference tables supply boundary provenance and the earlier
  cuts used to calculate the layers-preserved diagnostic. The historical
  `gyroid_manual_16x5_protocol` and `gyroid_symmetry90_gapfree_allcells` sources
  are included for method inspection and require the earlier manual-center
  CSV if run separately.
- The Schwarz-P fit uses the partial first visible row as context and the
  final aggregation removes it. Diamond reports manually supported cells in
  the two usable columns. The outer columns of the gyroid-skeleton fit are
  context. See `run_analysis.py` for the exact script order for all five scans.
- Reproduction uses the retained annotations. An unrelated TIFF acquired or
  cropped differently needs its own axis calibration, landmarks, segmentation
  and reporting configuration before running these methods.

## Recreate the figures

The core run generates the per-cell mesh statistics and the five-geometry
overview and global-distortion summaries. The additional source files in
`scripts/` reproduce diagnostics, representative-cell views, and manuscript
figures from the core outputs. The example-cell IDs in the archived figures
are recorded in `seeds/representative_cells.json`. Run the scripts with
`python scripts/xs_ct_<name>.py`. If your TIFFs live outside `unitcell_reference/`, set
`CT_REPRO_TIFF_ROOT` to the same path you used with `--ct-root` before running
any supplemental script that opens the scans.

| Deliverable | Supplemental scripts in recommended order (prefix `xs_ct_`, suffix `.py`) |
|---|---|
| Octet signed deviations, CT viewer, and optional target STLs | `octet_signed_and_status`, `octet_smooth_field_figure`, `octet_full_central_columns_viewer`, `export_octet_stls` |
| Gyroid-skeleton signed and halo diagnostics | `gyroid_signed_ct_to_target_distribution`, `gyroid_signed_target_to_ct_distribution`, `gyroid_halo_aware_surface_deviation`, `gyroid_surface_deviation_distribution_plots`, `gyroid_thickness_profile_audit` |
| Three representative cells per geometry | Run the two diagnostic groups above first, then `previous_geometries_representative_visuals`, `gyroid_sheet_best_cell_visuals`, `schwarzp_representative_visuals`, `diamond_skeleton_representative_visuals` |
| Schwarz-P lattice and displacement figures | `schwarzp_macro_deformation_statistics`, `schwarzp_macro_deformation_visual`, `schwarzp_panel_a_horizontal_standalone`, `schwarzp_ct_displacement_field` |
| Lattice and displacement figures for the other four | `other_geometry_lattice_division_maps`, `other_geometry_displacement_field_maps`, `other_geometry_macro_deformation_visuals` |
| Schwarz-P traceability and A4 overlays | `registration_confidence_proposals`. After representative selection, run `schwarzp_low_sd_mesh_visual` and `schwarzp_low_sd_ownership_audit`, then `low_sd_a4_figure`, `low_sd_half_a4_figure`, or `five_geometry_hybrid_a4` |

Install `requirements-visuals.txt` for the optional PyVista renderers and Qt
landmark pickers. The A4 renderers and some point-cloud galleries require a
working off-screen graphics context. Some interactive HTML viewers fetch
Plotly.js from a CDN when opened. The separately retained
`five_geometry_mean_r2` script recreates the legacy point-cloud geometric
R² report, including its pre-halo gyroid-skeleton input. The standardized
affine-landmark R² is generated in the core summary.

The source is copied from the study analysis tree with portable input/output
paths. The included GPL license is inherited from the source repository.
