"""Assemble Figure S15 (run with a Python that has PyMuPDF, after xs_ct_figureS15_layout.py).

The page of "CT sections.ai" is placed unchanged as vector content (row ii); the 3D strip
renders (row i) are placed above at the same scale as the section directly below them
(pt per mm from that section's l extent), with a vector 1 cm scale bar along z
(the screen-horizontal direction, which is not foreshortened in the tilted view).
"""
import json
import shutil
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "standardized_ct_analysis" / "signed_summary" / "figureS15"
SECTIONS = OUT / "CT sections_barA_corrected.pdf"  # original page with the column-A 1 cm bar corrected (57.9 -> 53.6 pt)
VOXEL_MM = 0.046
# per column: section-pair x-extent on the page (pt), l-z section image height (pt) and CT crop length in l (voxels)
COLUMNS = [
    ("Sheet gyroid", "A", (49.2, 124.0), 226.6, 919),
    ("Skeletal gyroid", "B", (154.2, 236.1), 226.6, 930),
    ("Sheet Schwarz P", "C", (271.4, 346.2), 226.6, 880),
    ("Skeletal diamond", "D", (379.6, 460.2), 226.6, 930),
    ("Octet truss", "E", (488.6, 563.4), 226.6, 930),
]
ROW_I_BOTTOM = 268.0   # pt; row ii (sections) starts at 290.8
BAR_W = 1.6            # pt, line width of the vector scale bars


def main() -> None:
    scales = json.loads((OUT / "strip_scales.json").read_text())
    src = fitz.open(SECTIONS)
    doc = fitz.open()
    page = doc.new_page(width=src[0].rect.width, height=src[0].rect.height)
    page.show_pdf_page(page.rect, src, 0)   # row ii, kept as vector
    tops = []
    for name, letter, (x0, x1), sec_h_pt, l_vox in COLUMNS:
        pt_per_mm = sec_h_pt / (l_vox * VOXEL_MM)
        s = scales[name]
        h_px, w_px = s["shape"]
        w_pt, h_pt = w_px / s["px_per_mm"] * pt_per_mm, h_px / s["px_per_mm"] * pt_per_mm
        cx = 0.5 * (x0 + x1)
        rect = fitz.Rect(cx - w_pt / 2, ROW_I_BOTTOM - 14 - h_pt, cx + w_pt / 2, ROW_I_BOTTOM - 14)
        page.insert_image(rect, filename=str(OUT / s["png"]))
        tops.append(rect.y0)
        # 1 cm scale bar along z under the render
        bar = 10.0 * pt_per_mm
        y = ROW_I_BOTTOM - 4
        page.draw_line(fitz.Point(rect.x0, y), fitz.Point(rect.x0 + bar, y), color=(0, 0, 0), width=BAR_W)
    top = min(tops)
    for name, letter, (x0, x1), *_ in COLUMNS:
        page.insert_text(fitz.Point(0.5 * (x0 + x1) - 4, top - 12), letter, fontname="hebo", fontsize=12)
    # row labels i / ii and a row-i side label in the style of the existing one (Arial 12, rotated)
    page.insert_text(fitz.Point(12, 0.5 * (top + ROW_I_BOTTOM) + 4), "i", fontname="hebo", fontsize=12)
    page.insert_text(fitz.Point(12, 0.5 * (290.8 + 517.4) + 4), "ii", fontname="hebo", fontsize=12)
    page.insert_text(fitz.Point(42, 0.5 * (top + ROW_I_BOTTOM) + 50), "micro CT 3D rendering",
                     fontname="helv", fontsize=12, rotate=90)
    pdf = OUT / "figureS15_draft.pdf"
    doc.save(pdf, garbage=3, deflate=True)
    shutil.copyfile(pdf, OUT / "figureS15_draft.ai")
    doc[0].get_pixmap(dpi=150).save(OUT / "figureS15_draft.png")
    print("wrote", pdf, "row i top", round(top, 1))


if __name__ == "__main__":
    main()
