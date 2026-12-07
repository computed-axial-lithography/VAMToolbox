"""Write a self-contained interactive viewer (plain WebGL, no external libraries)
for the signed-error close-ups.

The viewer uses the same cell blocks, smoothing, colour map, camera convention
(elevation / azimuth) and lighting as xs_ct_signed_closeups.py, so a view found
interactively can be reproduced as a high-resolution render: save the views
from the viewer as closeup_views.json into signed_summary/closeups/ and rerun
xs_ct_signed_closeups.py.

Output: standardized_ct_analysis/signed_summary/closeups/closeup_viewer.html
"""

from __future__ import annotations

import base64
import json

import numpy as np

import xs_ct_signed_closeups as cu
from xs_ct_signed_figure_histograms import CLIM_UM, CMAP

TEMPLATE = cu.OUT.parent.parent.parent / "scripts" / "closeup_viewer_template.html"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def main() -> None:
    cu.OUT.mkdir(parents=True, exist_ok=True)
    cu.load_views()
    payload = {}
    for name in cu.VIEWS:
        p, f, val, block, _ = cu.block_mesh(name)
        s = cu.taubin(p, f)
        n = cu.vertex_normals(s, f)
        payload[name] = {
            "pos": b64(s.astype("<f4")),
            "nrm": b64(np.round(n * 127).astype(np.int8)),
            "val": b64(np.where(np.isnan(val), -1e9, val).astype("<f4")),
            "idx": b64(f.astype("<u4")),
            "elev": cu.VIEWS[name]["elev"], "azim": cu.VIEWS[name]["azim"],
            "cells": sorted(block, key=cu.rc), "triangles": int(len(f)),
        }
        print(name, len(s), "vertices", len(f), "triangles", flush=True)
    cmap = [[float(c) for c in CMAP(x)[:3]] for x in np.linspace(0, 1, 17)]
    meta = {"clim_um": CLIM_UM, "cmap": cmap, "grey": [float(c) for c in cu.GREY[:3]],
            "light": [float(c) for c in cu.LIGHT]}
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__META__*/null", json.dumps(meta)).replace("/*__DATA__*/null", json.dumps(payload))
    out = cu.OUT / "closeup_viewer.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
