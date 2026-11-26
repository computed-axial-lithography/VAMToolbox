"""Regenerate the nominal octet-truss single-cell and full-target STLs."""

from __future__ import annotations

import json
from pathlib import Path
from reproduction_paths import dataset_root

import xs_ct_octet_unitcell_surface_deviation as octet


HERE = Path(__file__).resolve().parent.parent
CT_ROOT = dataset_root("004-octettruss2")
OUT = (
    HERE
    / "standardized_ct_analysis"
    / "geometries"
    / "final_analysis_octet_22x4"
    / "stl_models"
)
VOXEL_UM = 46.0


def export(repeats: tuple[int, int, int], filename: str, description: str) -> Path:
    generated = octet.export_detected_ideal_target_stl(
        ct_root=CT_ROOT,
        output_root=OUT,
        voxel_um=VOXEL_UM,
        step_size=1,
        repeats_zyx=repeats,
    )
    generated_metadata = generated.with_suffix(".json")
    destination = OUT / filename
    destination_metadata = destination.with_suffix(".json")
    if generated != destination:
        generated.replace(destination)
    metadata = json.loads(generated_metadata.read_text(encoding="utf-8"))
    metadata.update(
        {
            "stl": str(destination),
            "description": description,
            "design_repeat_counts_l_rho_z": list(repeats),
            "source_geometry": "nominal octet-truss target_unitcell_crop.npy",
        }
    )
    destination_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if generated_metadata != destination_metadata:
        generated_metadata.unlink()
    return destination


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    single = export(
        (1, 1, 1),
        "octet_truss_single_unit_cell_46um.stl",
        "One nominal octet-truss unit cell.",
    )
    full = export(
        (22, 1, 4),
        "octet_truss_full_target_22x1x4_46um.stl",
        "Complete intended octet-truss target: 22 longitudinal rows, one thickness cell, and four transverse columns.",
    )
    readme = OUT / "README.md"
    readme.write_text(
        "# Octet-truss STL models\n\n"
        "Both binary STL files use millimetres and were regenerated from the finalized "
        "`target_unitcell_crop.npy` at 46 micrometres per voxel.\n\n"
        f"- `{single.name}`: one nominal unit cell.\n"
        f"- `{full.name}`: complete intended 22 x 1 x 4 tiled target.\n\n"
        "Each STL has a matching JSON file containing its source, repeat counts, "
        "dimensions, vertex count, and triangle count.\n",
        encoding="utf-8",
    )
    print(f"Saved {single}")
    print(f"Saved {full}")
    print(f"Saved {readme}")


if __name__ == "__main__":
    main()
