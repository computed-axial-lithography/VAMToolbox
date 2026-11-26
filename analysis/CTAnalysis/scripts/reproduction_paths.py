"""Locate the publication inputs, independently of the working directory."""

import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UNITCELL_REFERENCE = ROOT / "unitcell_reference"
SEEDS = ROOT / "seeds"


def dataset_root(dataset: str) -> Path:
    return Path(os.environ.get("CT_REPRO_TIFF_ROOT", UNITCELL_REFERENCE)).resolve() / dataset


def target_path(dataset: str, filename: str) -> Path:
    return UNITCELL_REFERENCE / dataset / filename


def read_landmarks(folder: str, filename: str) -> list[dict[str, str]]:
    with (SEEDS / folder / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def representative_rows(folder: str, rows: list[dict]) -> list[tuple[str, dict]]:
    """Select the same example IDs as the archived figures."""
    selections = json.loads((SEEDS / "representative_cells.json").read_text(encoding="utf-8"))
    by_id = {row["cell_id"]: row for row in rows}
    return [(role, by_id[cell]) for role, cell in selections[folder].items()]
