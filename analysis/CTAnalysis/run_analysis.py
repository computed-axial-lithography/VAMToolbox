"""Run the five-geometry CT reproduction package with the original cropped TIFFs."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
UNITCELL_REFERENCE = ROOT / "unitcell_reference"
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "standardized_ct_analysis"
SEEDS = ROOT / "seeds"

# Analysis directory and ordered stages. Scan paths are in input_manifest.json.
GEOMETRIES = {
    "octet": (
        "final_analysis_octet_22x4",
        ("octet_final_sparse_anchor_analysis", "octet_triangle_mesh_validation"),
    ),
    "gyroid-skeleton": (
        "final_analysis_gyroid_skeleton_smooth_displacement",
        ("gyroid_final_smooth_field_analysis", "gyroid_halo_refit_mesh_validation"),
    ),
    "gyroid-sheet": (
        "final_analysis_gyroid_sheet_23x4",
        ("gyroid_sheet_final_analysis", "gyroid_sheet_triangle_mesh_validation"),
    ),
    "schwarz-p": (
        "final_analysis_schwarzp_22x4",
        ("schwarzp_final_analysis", "schwarzp_triangle_mesh_validation",
         "schwarzp_exclude_partial_first_row"),
    ),
    "diamond-skeleton": (
        "final_analysis_diamond_skeleton_17x4",
        ("diamond_skeleton_final_analysis", "diamond_skeleton_triangle_mesh_validation"),
    ),
}


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs(geometries, tiff_root):
    manifest = read_json("input_manifest.json")
    problems = []
    for geometry in geometries:
        folder, _ = GEOMETRIES[geometry]
        inputs = manifest[geometry]
        tiff_relative = Path(inputs["tiff"])
        tiff = tiff_root / tiff_relative
        if not tiff.is_file():
            problems.append(f"Missing {tiff}")
        elif sha256(tiff) != inputs["tiff_sha256"]:
            problems.append(f"TIFF differs from the study input: {tiff}")
        for filename in inputs["targets"]:
            mask = tiff_relative.parent / filename
            if not (UNITCELL_REFERENCE / mask).is_file():
                problems.append(f"Missing target mask: {mask}")
        for filename in inputs["seeds"]:
            if not (SEEDS / folder / filename).is_file():
                problems.append(f"Missing registration input: {folder}/{filename}")
    if problems:
        raise SystemExit("\n".join(problems) + "\nSee README.md for the exact input layout.")
    print(f"Verified original TIFF checksums and required inputs: {', '.join(geometries)}.", flush=True)


def prepare_geometry(geometry):
    folder, _ = GEOMETRIES[geometry]
    output = RESULTS / "geometries" / folder
    output.mkdir(parents=True, exist_ok=True)
    # Skeleton reconstruction reads its three frozen provenance tables in place.
    if geometry == "gyroid-skeleton":
        return
    for path in (SEEDS / folder).iterdir():
        destination = output / path.name
        if path.is_file() and not destination.exists():
            shutil.copy2(path, destination)


def run_step(name, env):
    print(f"Running {name}", flush=True)
    subprocess.run([sys.executable, str(SCRIPTS / f"xs_ct_{name}.py")],
                   cwd=ROOT, env=env, check=True)


def verify_summary():
    path = RESULTS / "five_geometry_summaries" / "five_geometry_standardized_summary.csv"
    if not path.is_file():
        raise SystemExit("Run the five-geometry summary before verifying the results.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = {row["geometry"]: row for row in csv.DictReader(stream)}
    problems = []
    for geometry, metrics in read_json("reference_metrics.json").items():
        for name, expected in metrics.items():
            value = float(actual[geometry][name])
            # Counts are exact. Other tolerances are in the column's own unit.
            if name in {"reported_cells", "macro_landmarks_used"}:
                tolerance = 0.0
            elif name.endswith("_r_squared"):
                tolerance = 1e-7
            elif name.endswith("_mm"):
                tolerance = 1e-4
            else:
                tolerance = 0.01
            if not math.isclose(value, expected, rel_tol=0.0, abs_tol=tolerance):
                problems.append(f"{geometry} {name}: obtained {value:.9g}, expected {expected:.9g}")
    if problems:
        raise SystemExit("Reference comparison found differences:\n" + "\n".join(problems))
    print("The five-geometry summary matches the study reference metrics.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "all", "summary", "verify", "si16", *GEOMETRIES))
    parser.add_argument("--ct-root", type=Path, default=UNITCELL_REFERENCE,
                        help="parent directory containing the five named TIFF dataset folders")
    args = parser.parse_args()
    env = dict(os.environ, CT_REPRO_TIFF_ROOT=str(args.ct_root.resolve()),
               PYTHONDONTWRITEBYTECODE="1")
    if args.stage == "verify":
        verify_summary()
        return
    if args.stage == "summary":
        for step in ("five_geometry_overview", "five_geometry_global_distortion"):
            run_step(step, env)
        return
    if args.stage == "si16":
        check_inputs(GEOMETRIES, args.ct_root.resolve())
        verify_summary()
        for step in (
            "octet_signed_and_status",
            "gyroid_halo_aware_surface_deviation",
            "previous_geometries_representative_visuals",
            "gyroid_sheet_best_cell_visuals",
            "schwarzp_representative_visuals",
            "diamond_skeleton_representative_visuals",
            "si16",
        ):
            run_step(step, env)
        return
    geometries = tuple(GEOMETRIES) if args.stage in {"check", "all"} else (args.stage,)
    check_inputs(geometries, args.ct_root.resolve())
    if args.stage == "check":
        return
    for geometry in geometries:
        prepare_geometry(geometry)
        for step in GEOMETRIES[geometry][1]:
            run_step(step, env)
    if args.stage == "all":
        for step in ("five_geometry_overview", "five_geometry_global_distortion"):
            run_step(step, env)


if __name__ == "__main__":
    main()
