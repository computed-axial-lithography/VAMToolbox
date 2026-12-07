"""Revised Table 1 (signed CT->target cell and lattice statistics) as a Word document."""
import csv
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

SUMMARY = Path(__file__).resolve().parents[1] / "standardized_ct_analysis" / "signed_summary"
SRC = SUMMARY / "table1_revised.csv"
OUT = SUMMARY / "Table1_revised.docx"
FONT, SIZE = "Arial", 9

rows = list(csv.reader(SRC.open(encoding="utf-8")))[1:]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height, sec.orientation = Inches(8.5), Inches(11), WD_ORIENT.PORTRAIT
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = FONT, Pt(10)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def runs(par, parts, size=SIZE, bold=False):
    """parts: list of (text, kind) with kind in {'', 'sub', 'it', 'itsub'}."""
    for text, kind in parts:
        r = par.add_run(text)
        r.font.name, r.font.size, r.bold = FONT, Pt(size), bold
        r.italic = "it" in kind
        r.font.subscript = "sub" in kind


# ---- caption (above the table) ----
cap = doc.add_paragraph()
cap.paragraph_format.space_after = Pt(6)
runs(cap, [("Table 1. ", ""), ("Signed deviation of the printed lattices from the target geometry at the cell and lattice levels, "
            "measured by micro-CT.", "")], size=10, bold=True)
cap2 = doc.add_paragraph()
cap2.paragraph_format.space_after = Pt(8)
runs(cap2, [
    ("For each analysed cell, the signed distance from every point on the micro-CT surface to the nearest point of the registered "
     "target surface (positive: printed surface outside the target, i.e. excess material) gives a cell mean ", ""),
    ("μ", "it"), ("cell", "sub"), (" and a cell standard deviation ", ""), ("σ", "it"), ("cell", "sub"),
    (". The table reports the mean (μ) and standard deviation (σ) of these per-cell values over the analysed cells: ", ""),
    ("μ", "it"), ("(", ""), ("μ", "it"), ("cell", "sub"), (") is the systematic over- or under-cure, ", ""),
    ("σ", "it"), ("(", ""), ("μ", "it"), ("cell", "sub"), (") its cell-to-cell variation, and ", ""),
    ("μ", "it"), ("(", ""), ("σ", "it"), ("cell", "sub"), (") the typical surface scatter within a cell. ", ""),
    ("|", ""), ("r", "it"), ("lattice", "sub"),
    ("| is the magnitude of each unit-cell landmark’s residual displacement in the ", ""), ("l", "it"), ("–", ""), ("z", "it"),
    (" plane after a single global affine fit of the lattice (contraction, rotation and shear; Table S6); its mean and standard "
     "deviation over the landmarks quantify cell-position errors that cannot be removed by uniformly straightening the lattice. "
     "Cells analysed are those that could be both registered to the target lattice and compared surface-to-surface (Section S16). "
     "All deviations in µm; micro-CT voxel size 46 µm.", ""),
], size=10)

# ---- table ----
widths = [1.18, 0.8, 0.56, 0.56, 0.56, 0.56, 0.82, 0.73, 0.73]  # inches, sum 6.5
t = doc.add_table(rows=2 + len(rows), cols=9)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
t.autofit = False


def set_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, sz in edges.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000")
        b.append(e)


def fill(cell, parts, align=WD_ALIGN_PARAGRAPH.CENTER, bold=False):
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    runs(p, parts, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


for row in t.rows:
    for c, w in zip(row.cells, widths):
        c.width = Inches(w)

h1, h2 = t.rows[0].cells, t.rows[1].cells
g = h1[0].merge(h2[0]); fill(g, [("Geometry", "")], WD_ALIGN_PARAGRAPH.LEFT, bold=True)
n = h1[1].merge(h2[1]); fill(n, [("Cells analysed / designed", "")], bold=True)
w = h1[2].merge(h1[5]); fill(w, [("Within-cell surface deviation (µm)", "")], bold=True)
lat = h1[6].merge(h1[8]); fill(lat, [("Lattice non-affine residual (µm)", "")], bold=True)
sub = [
    [("μ", "it"), ("(", ""), ("μ", "it"), ("cell", "sub"), (")", "")],
    [("σ", "it"), ("(", ""), ("μ", "it"), ("cell", "sub"), (")", "")],
    [("μ", "it"), ("(", ""), ("σ", "it"), ("cell", "sub"), (")", "")],
    [("σ", "it"), ("(", ""), ("σ", "it"), ("cell", "sub"), (")", "")],
    [("Landmarks", "")],
    [("μ", "it"), ("(|", ""), ("r", "it"), ("lattice", "sub"), ("|)", "")],
    [("σ", "it"), ("(|", ""), ("r", "it"), ("lattice", "sub"), ("|)", "")],
]
for c, parts in zip(h2[2:], sub):
    fill(c, parts, bold=True)

for i, r in enumerate(rows):
    cells = t.rows[2 + i].cells
    for j, val in enumerate(r):
        fill(cells[j], [(val.replace("-", "−"), "")], WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)

# booktabs-style rules: top, under group headers (spanning columns), under header, bottom
for c in t.rows[0].cells:
    set_border(c, top=12)
for c in list(t.rows[0].cells)[2:]:
    set_border(c, bottom=4)
for c in t.rows[1].cells:
    set_border(c, bottom=8)
for c in t.rows[-1].cells:
    set_border(c, bottom=12)

doc.save(OUT)
print("wrote", OUT)
