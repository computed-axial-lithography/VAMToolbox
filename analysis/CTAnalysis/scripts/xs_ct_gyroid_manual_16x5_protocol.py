"""Run the fixed-threshold gyroid protocol on the manual 16 x 5 grid."""

from pathlib import Path

import xs_ct_gyroid_allcell_protocol as protocol


OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "ct_gyroid_skeleton_manual_16x5_protocol"
SOURCE_CSV = OUTPUT_ROOT / "manual_centers_16x5.csv"


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"Recover or export the manual center file first: {SOURCE_CSV}"
        )
    protocol.OUTPUT_ROOT = OUTPUT_ROOT
    protocol.SOURCE_CSV = SOURCE_CSV
    protocol.EXPECTED_ROWS = 16
    protocol.EXPECTED_COLUMNS = 5
    protocol.main()


if __name__ == "__main__":
    main()
