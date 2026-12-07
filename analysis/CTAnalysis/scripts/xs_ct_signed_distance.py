"""Sign convention for CT/target surface deviations.

The existing pipelines report unsigned point-to-triangle distances.  This
helper assigns a sign to each of those distances without re-fitting anything:

    + : the printed (CT) surface lies OUTSIDE the target surface
        (excess material, i.e. dilation / over-cure "bloat")
    - : the printed surface lies INSIDE the target surface
        (missing material, i.e. erosion / under-cure)

For a query point q and its nearest point p on the other surface, the segment
q-p lies entirely in CT material when the printed surface is outside the target
and entirely in CT void when it is inside.  The sign is therefore read from the
segmented CT mask, sampled trilinearly at the midpoint of q and p.  This rule is
the same for both query directions (CT -> target and target -> CT) and needs
only the CT mask the surfaces were extracted from, so it is independent of each
pipeline's target-mapping internals (orientation flips, Jacobians, fields).

The nearest point p is taken as the nearest surface vertex of the other mesh
(vertex spacing ~1 voxel).  For |q - p| below ~0.5 voxel (23 um) the midpoint
sits on the CT boundary and the sign is ambiguous; those distances are small,
so they barely affect a cell's signed mean or standard deviation.  The fraction
of such near-zero points is reported so the effect can be checked.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

AMBIGUOUS_VOX = 0.5


def signs(query: np.ndarray, other_vertices: np.ndarray, ct_mask: np.ndarray,
          offset: np.ndarray | None = None) -> np.ndarray:
    """Return +1/-1 per query point (see module docstring).

    ``query`` and ``other_vertices`` are in the same frame; ``offset`` is added
    to convert that frame to voxel-index coordinates of ``ct_mask``.
    """
    if len(query) == 0:
        return np.zeros(0)
    _, nearest = cKDTree(other_vertices).query(query, workers=-1)
    midpoint = 0.5 * (query + other_vertices[nearest])
    if offset is not None:
        midpoint = midpoint + offset
    value = ndimage.map_coordinates(
        ct_mask.astype(np.float32), midpoint.T, order=1, mode="nearest"
    )
    return np.where(value >= 0.5, 1.0, -1.0)


def signed(unsigned_um: np.ndarray, query: np.ndarray, other_vertices: np.ndarray,
           ct_mask: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    return unsigned_um * signs(query, other_vertices, ct_mask, offset)


def signed_stats(values_um: np.ndarray, voxel_um: float) -> dict[str, float]:
    if len(values_um) < 2:
        return {"mean_um": float("nan"), "std_um": float("nan"),
                "median_um": float("nan"), "positive_fraction": float("nan"),
                "near_zero_fraction": float("nan")}
    return {
        "mean_um": float(np.mean(values_um)),
        "std_um": float(np.std(values_um, ddof=1)),
        "median_um": float(np.median(values_um)),
        "positive_fraction": float(np.mean(values_um > 0)),
        "near_zero_fraction": float(np.mean(np.abs(values_um) < AMBIGUOUS_VOX * voxel_um)),
    }


def row_fields(ct_to_target_signed: np.ndarray, target_to_ct_signed: np.ndarray,
               voxel_um: float) -> dict[str, float]:
    out = {}
    for name, values in (("ct_to_target", ct_to_target_signed),
                         ("target_to_ct", target_to_ct_signed)):
        for key, value in signed_stats(values, voxel_um).items():
            out[f"signed_{name}_{key}"] = value
    return out


def triangle_vertices(triangles: np.ndarray) -> np.ndarray:
    return triangles.reshape(-1, 3)


# --- Optional capture of CT surface points for rendering -------------------
# Each mesh-validation script registers its CT surface mesh once and every
# cell's CT query points with their signed CT->target values; the file is
# written when the script exits.  Coordinates are CT-mask voxel indices.
_RENDER: dict[str, np.ndarray] = {}


def remember_mesh(vertices: np.ndarray, faces: np.ndarray, path, offset=None) -> None:
    import atexit
    shift = 0.0 if offset is None else np.asarray(offset, dtype=float)
    _RENDER["mesh_vertices_vox"] = (np.asarray(vertices, dtype=float) + shift).astype(np.float32)
    _RENDER["mesh_faces"] = np.asarray(faces, dtype=np.int32)
    atexit.register(lambda: np.savez_compressed(path, **_RENDER))
    atexit.register(lambda: write_calibration(path.with_name("sign_calibration.json")))


def remember(key: str, query: np.ndarray, signed_um: np.ndarray, offset=None) -> None:
    shift = 0.0 if offset is None else np.asarray(offset, dtype=float)
    _RENDER[f"{key}_query_vox"] = (np.asarray(query, dtype=float) + shift).astype(np.float32)
    _RENDER[f"{key}_ct_to_target_signed_um"] = np.asarray(signed_um, dtype=np.float32)


# --- Robust sign rules (supersede the midpoint rule above) -----------------
# The midpoint rule fails when the CT surface is displaced by a large fraction
# of a feature size: the midpoint can fall in a void or a neighbouring strut,
# so the sign flips while |d| stays continuous (visible as blue/red jumps).
#
# CT -> target: sign of (q - c) . n, where c is the closest point on the target
#   surface and n the (pseudo-)normal there (sum of the normals of all target
#   triangles that attain the minimum distance, which handles closest points on
#   shared edges and vertices).  + = q outside the target solid = excess
#   material.  The target mesh orientation is fixed per call from random probe
#   points (most of a cell is outside the target solid).
# target -> CT: CT occupancy at the target point itself (+ = the target surface
#   lies inside printed material, i.e. the printed surface is outside it).
CANDIDATES = 24
CALIBRATION: list[dict] = []


def closest_point_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorised closest point (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("...i,...i", ab, ap), np.einsum("...i,...i", ac, ap)
    bp = p - b; d3, d4 = np.einsum("...i,...i", ab, bp), np.einsum("...i,...i", ac, bp)
    cp = p - c; d5, d6 = np.einsum("...i,...i", ab, cp), np.einsum("...i,...i", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v = vb / den; w = vc / den
        out = a + ab * v[..., None] + ac * w[..., None]                      # interior
        t_ab = d1 / (d1 - d3); t_ac = d2 / (d2 - d6); t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); out = np.where(m[..., None], a + ab * t_ab[..., None], out)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); out = np.where(m[..., None], a + ac * t_ac[..., None], out)
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0); out = np.where(m[..., None], b + (c - b) * t_bc[..., None], out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    return out


def normal_signs(query: np.ndarray, triangles: np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Unoriented signs (+1/-1 relative to the triangles' winding) and exact distances (input units)."""
    centroids = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    tree = cKDTree(centroids); k = min(CANDIDATES, len(triangles))
    sign = np.ones(len(query)); dist = np.zeros(len(query))
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]
        _, cand = tree.query(q, k=k, workers=-1)
        cand = cand.reshape(len(q), k)
        tri = triangles[cand]
        cp = closest_point_on_triangles(q[:, None, :], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
        d2 = np.sum((q[:, None, :] - cp) ** 2, axis=2)
        best = np.argmin(d2, axis=1); rows = np.arange(len(q))
        dmin = np.sqrt(d2[rows, best])
        tie = d2 <= d2[rows, best][:, None] + 1e-6 + 1e-4 * d2[rows, best][:, None]
        n = np.einsum("qk,qki->qi", tie.astype(float), normals[cand])
        vec = q - cp[rows, best]
        dot = np.einsum("qi,qi->q", vec, n)
        sign[s:s + chunk] = np.where(dot >= 0, 1.0, -1.0)
        dist[s:s + chunk] = dmin
    return sign, dist


def signed_ct_to_target(unsigned_um: np.ndarray, query: np.ndarray, target_vertices_flat: np.ndarray,
                        ct_mask: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    if len(query) == 0:
        return np.zeros(0)
    triangles = target_vertices_flat.reshape(-1, 3, 3)
    s, dist_vox = normal_signs(query, triangles)
    # Orientation from the target geometry alone: every target solid fills well
    # under half of its cell (solid fractions 0.10-0.32), so most random points in
    # the region of the query points must test "outside".
    rng = np.random.default_rng(0)
    tv = triangles.reshape(-1, 3)
    lo, hi = tv.min(0), tv.max(0)                     # whole target neighbourhood (3x3 cells)
    lo, hi = lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)
    probe = lo + (hi - lo) * rng.random((3000, 3))
    ps, _ = normal_signs(probe, triangles)
    outside = float(np.mean(ps > 0))
    flip = outside < 0.5
    if flip:
        s, outside = -s, 1.0 - outside
    if outside < 0.6:
        print(f"WARNING: ambiguous target orientation (probe outside fraction {outside:.2f})", flush=True)
    ref = signs(query, target_vertices_flat, ct_mask, offset)   # old midpoint rule, diagnostic only
    CALIBRATION.append({"points": int(len(query)),
                        "probe_fraction_outside_target": outside,
                        "flipped_mesh_orientation": bool(flip),
                        "agreement_with_old_midpoint_rule": float(np.mean(s == ref)),
                        "voxel_um_check": float(np.median(unsigned_um[dist_vox > 0.5] / dist_vox[dist_vox > 0.5]))
                        if np.any(dist_vox > 0.5) else float("nan")})
    return unsigned_um * s


def signed_target_to_ct(unsigned_um: np.ndarray, query: np.ndarray, _ct_vertices_flat: np.ndarray,
                        ct_mask: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    if len(query) == 0:
        return np.zeros(0)
    pts = query + (0.0 if offset is None else offset)
    value = ndimage.map_coordinates(ct_mask.astype(np.float32), pts.T, order=1, mode="nearest")
    return unsigned_um * np.where(value >= 0.5, 1.0, -1.0)


def write_calibration(path) -> None:
    import json
    path.write_text(json.dumps(CALIBRATION, indent=1), encoding="utf-8")
