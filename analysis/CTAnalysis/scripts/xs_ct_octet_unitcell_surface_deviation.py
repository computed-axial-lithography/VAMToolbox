"""Extract octet unit cells from CT and compare their surfaces with the target.

The CT TIFF is stored as scanner ``(Z, Y, X)``.  In this specimen those axes
approximately correspond to the long/web direction, through-thickness
direction, and transverse direction.  The analysis intentionally retains the
scanner-axis names because the exact ``(l, rho, z)`` camera registration is not
recorded in the TIFF metadata.

Two deviations are reported:

``nominal``
    The measured CT surface versus the target at its original 46 um voxel
    scale.  This includes unit-cell shrinkage and local warping.

``shape_normalized``
    The measured surface versus a target scaled to the locally detected cell
    pitch, followed by rigid ICP.  This removes cell-scale shrinkage and
    reports the remaining shape/surface error.

The existing hand-picked CT crop (Z=588:646, Y=0:52, X=34:82) supplies only a
lattice-phase anchor; it is not reused as measurement data.  Every candidate
cell is independently segmented, registered, scored, and marked accepted,
review, or rejected.  At 46 um/voxel, sub-voxel numerical values should not be
interpreted as sub-voxel metrology accuracy.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from reproduction_paths import dataset_root, target_path as bundled_target_path
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage, signal
from scipy.spatial import cKDTree
from skimage import filters, measure, morphology, transform
from skimage.feature import match_template
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


DEFAULT_CT_ROOT = dataset_root("004-octettruss2")
DEFAULT_OUTPUT_ROOT = Path(__file__).with_name("ct_octet_surface_deviation")
DEFAULT_VOXEL_UM = 46.0
DEFAULT_Y_STOP = 52
UNIT_CELL_PHASE_SEARCH_VOXELS = 24
# Center of the hand-picked Z=588:646 crop in registration_volumebased_unitcell.py.
DEFAULT_PHASE_ANCHOR_Z = 617.0

# Dataset-specific lattice profiles established from the raw-CT grid diagnostics.
# These prevent a generic three-column fallback from silently partitioning four-
# or five-column specimens into unequal, multi-cell-width crops.
DATASET_GRID_PROFILES: dict[str, dict[str, object]] = {
    "004-octettruss2": {
        "rows": 17,
        "columns": 3,
        "column_start_range": (20, 80),
        "column_pitch_range": (35, 60),
        "output_directory": "ct_octet_surface_deviation",
    },
    "005-tpms_gyroid_skel10": {
        # The manufactured target is explicitly tiled 17 x 1 x 5.  The old
        # 16-row value came from rejecting end-adjacent correlation peaks
        # before resolving the alternating gyroid phase.
        "rows": 17,
        "columns": 5,
        # The manually registered positive-control crop is centered at
        # scanner (Z, X) ~= (95.5, 119.5).  It anchors the conventional-cell
        # phase near detected row center 93 and column 1 center 119.
        "phase_anchor_z": 95.5,
        "column_start_range": (64, 82),
        "column_pitch_range": (48, 53),
        "output_directory": "ct_gyroid_skeleton_17x5_protocol",
    },
    "006-tpms_diamond_skel": {
        "rows": 17,
        "columns": 4,
        "column_start_range": (90, 145),
        "column_pitch_range": (42, 60),
        "output_directory": "ct_diamond_skeleton_surface_deviation",
    },
    "007-tpms_gyroid_sheet0": {
        "rows": 20,
        "columns": 4,
        "column_start_range": (70, 105),
        "column_pitch_range": (30, 45),
        "output_directory": "ct_gyroid_sheet_surface_deviation",
    },
    "002-tpms_schwarzp": {
        "rows": 21,
        "columns": 4,
        # Verified from grid_calibration_diagnostic.json.  The generic 0.79
        # template scale suppresses the three end rows and silently produces
        # an 18x4 partition for this scan.
        "template_scale": 0.65,
        "y_stop": 61,
        "column_start_range": (35, 90),
        "column_pitch_range": (45, 60),
        "output_directory": "ct_schwarzp_surface_deviation",
    },
}


@dataclass
class CellResult:
    row: int
    column: int
    cell_id: str
    status: str
    rejection_reason: str
    center_scanner_z: float
    center_scanner_y: float
    center_scanner_x: float
    z_start: int
    z_stop: int
    y_start: int
    y_stop: int
    x_start: int
    x_stop: int
    threshold_raw: float
    material_fraction: float
    template_correlation: float
    scale_scanner_z: float
    scale_scanner_y: float
    scale_scanner_x: float
    shrinkage_scanner_z_percent: float
    shrinkage_scanner_y_percent: float
    shrinkage_scanner_x_percent: float
    actual_surface_points: int
    target_surface_points: int
    shape_coverage_92um: float
    nominal_coverage_92um: float
    shape_signed_mean_um: float
    shape_signed_median_um: float
    shape_signed_std_um: float
    shape_mae_um: float
    shape_rms_um: float
    shape_p95_abs_um: float
    shape_p99_abs_um: float
    nominal_signed_mean_um: float
    nominal_signed_median_um: float
    nominal_signed_std_um: float
    nominal_mae_um: float
    nominal_rms_um: float
    nominal_p95_abs_um: float
    nominal_p99_abs_um: float
    figure: str
    points_file: str


def _resize_mask(mask: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    return transform.resize(
        mask.astype(np.float32),
        shape,
        order=1,
        mode="constant",
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)


def _parse_cell_id_csv(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _keep_dominant_mask_component(
    mask: np.ndarray, min_fraction: float = 0.0
) -> np.ndarray:
    """Optionally keep only the dominant connected mask component.

    This is useful when one disconnected stray structure pulls the fit; the
    threshold is conservative and only removes the majority component when it is
    already clearly dominant.
    """

    if min_fraction <= 0.0 or not np.any(mask):
        return mask
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labels, component_count = ndimage.label(mask.astype(np.uint8), structure=structure)
    if component_count <= 1:
        return mask
    component_sizes = np.bincount(labels.ravel())
    if len(component_sizes) <= 1:
        return mask
    sizes = component_sizes[1:]
    dominant_index = int(np.argmax(sizes)) + 1
    dominant_size = float(sizes[dominant_index - 1])
    total = float(np.count_nonzero(mask))
    if total <= 0:
        return mask
    if dominant_size / total < min_fraction:
        return mask
    return labels == dominant_index


def resolve_dataset_root(ct_root: Path) -> Path:
    """Resolve a geometry dataset directory from either a dataset folder or CT base."""

    search_root = ct_root
    if search_root.is_dir():
        direct_ct = any((search_root / name).exists() for name in ("4-mini_vol_crop.tif", "6-mini_vol_crop.tif"))
        direct_target = any(
            (search_root / name).exists()
            for name in ("target_unitcell_crop.npy", "target_unitcell.npy")
        )
        if not direct_ct or not direct_target:
            candidate_dirs = [
                child
                for child in sorted(search_root.iterdir())
                if child.is_dir()
                and any((child / name).exists() for name in ("4-mini_vol_crop.tif", "6-mini_vol_crop.tif"))
                and any(
                    (child / name).exists()
                    for name in ("target_unitcell_crop.npy", "target_unitcell.npy")
                )
            ]
            if len(candidate_dirs) == 1:
                search_root = candidate_dirs[0]
            elif len(candidate_dirs) > 1:
                found = ", ".join(child.name for child in candidate_dirs)
                raise FileNotFoundError(
                    f"{ct_root} contains multiple geometry folders with CT data: {found}. "
                    "Please pass the exact geometry folder (e.g. ...\\CT\\004-octettruss2)."
                )
    return search_root


def _coerce_output_root(ct_root: Path, output_root: Path | None) -> Path:
    dataset_root = resolve_dataset_root(ct_root)
    if output_root is not None:
        expected = DATASET_GRID_PROFILES.get(dataset_root.name, {}).get(
            "output_directory"
        )
        known_outputs = {
            str(profile["output_directory"]): name
            for name, profile in DATASET_GRID_PROFILES.items()
        }
        if output_root.name in known_outputs and output_root.name != expected:
            raise ValueError(
                f"Refusing to write {dataset_root.name} results into {output_root.name}; "
                f"that directory belongs to {known_outputs[output_root.name]}. "
                f"Use {expected} for this dataset."
            )
        return output_root
    profile = DATASET_GRID_PROFILES.get(dataset_root.name)
    if profile is not None:
        return Path(__file__).with_name(str(profile["output_directory"]))
    if dataset_root == DEFAULT_CT_ROOT:
        return DEFAULT_OUTPUT_ROOT
    if dataset_root.exists():
        return Path(__file__).with_name(f"ct_{dataset_root.name}_surface_deviation")
    return DEFAULT_OUTPUT_ROOT


def _apply_known_grid_profile(args: argparse.Namespace) -> None:
    """Use the verified lattice layout unless manual grid settings are requested."""

    if getattr(args, "manual_grid_settings", False):
        return
    dataset_name = resolve_dataset_root(args.ct_root).name
    profile = DATASET_GRID_PROFILES.get(dataset_name)
    if profile is None:
        return
    args.columns = int(profile["columns"])
    args.expected_rows = int(profile["rows"])
    if "template_scale" in profile:
        args.template_scale = float(profile["template_scale"])
    if "y_stop" in profile:
        args.y_stop = int(profile["y_stop"])
    if "phase_anchor_z" in profile:
        args.phase_anchor_z = float(profile["phase_anchor_z"])
    args.joint_column_tracking = True
    args.joint_column_start_min, args.joint_column_start_max = profile[
        "column_start_range"
    ]
    args.joint_column_pitch_min, args.joint_column_pitch_max = profile[
        "column_pitch_range"
    ]


def _assert_analysis_provenance(ct_root: Path, output_root: Path) -> None:
    """Reject derived analysis when its base summary came from another dataset."""

    metadata_path = output_root / "analysis_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Run the base CT analysis first; missing {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_ct, expected_target = resolve_input_paths(ct_root)

    def normalized(value: str | Path) -> str:
        return str(Path(value).resolve()).replace("\\", "/").casefold()

    actual_ct = metadata.get("ct_path", "")
    actual_target = metadata.get("target_path", "")
    if (
        normalized(actual_ct) != normalized(expected_ct)
        or normalized(actual_target) != normalized(expected_target)
    ):
        raise ValueError(
            "Base-analysis provenance mismatch: "
            f"{output_root.name} contains results from {actual_ct or 'an unknown CT'}, "
            f"but this run requested {expected_ct}. Rerun the base analysis with the "
            "correct dataset before creating derived galleries."
        )


def _artifact_is_current(artifact: Path, source: Path) -> bool:
    """Return whether an optional derived artifact is at least as new as its source."""

    return (
        artifact.exists()
        and source.exists()
        and artifact.stat().st_mtime_ns >= source.stat().st_mtime_ns
    )


def resolve_input_paths(ct_root: Path) -> tuple[Path, Path]:
    """Resolve the dataset-specific CT TIFF and ideal unit-cell array."""
    search_root = resolve_dataset_root(ct_root)

    preferred_ct = ("4-mini_vol_crop.tif", "6-mini_vol_crop.tif")
    ct_path = next((search_root / name for name in preferred_ct if (search_root / name).exists()), None)
    if ct_path is None:
        matches = sorted(search_root.glob("*-mini_vol_crop.tif"))
        ct_path = matches[0] if len(matches) == 1 else None
    preferred_target = ("target_unitcell_crop.npy", "target_unitcell.npy")
    target_path = next(
        (search_root / name for name in preferred_target if (search_root / name).exists()),
        None,
    )
    bundled_target = next(
        (bundled_target_path(search_root.name, name) for name in preferred_target
         if bundled_target_path(search_root.name, name).is_file()),
        None,
    )
    if bundled_target is not None:
        target_path = bundled_target
    if ct_path is None or target_path is None:
        raise FileNotFoundError(
            f"Could not uniquely resolve CT/target inputs under {ct_root}"
        )
    return ct_path, target_path


def load_inputs(ct_root: Path) -> tuple[np.ndarray, np.ndarray]:
    ct_path, target_path = resolve_input_paths(ct_root)
    if not ct_path.exists() or not target_path.exists():
        raise FileNotFoundError(f"Expected {ct_path} and {target_path}")
    ct = tifffile.imread(ct_path).astype(np.float32)
    target = np.load(target_path).astype(bool)
    if ct.ndim != 3 or target.ndim != 3:
        raise ValueError("CT and target must both be 3-D")
    return ct, target


def create_input_diagnostic(ct_root: Path, output_root: Path) -> tuple[Path, Path]:
    """Summarize an unfamiliar CT dataset before lattice calibration."""

    output_root.mkdir(parents=True, exist_ok=True)
    ct_path, target_path = resolve_input_paths(ct_root)
    ct, target = load_inputs(ct_root)
    y_mean = np.mean(ct, axis=(0, 2))
    y_p95 = np.percentile(ct, 95, axis=(0, 2))
    y_p99 = np.percentile(ct, 99, axis=(0, 2))
    y_max = np.max(ct, axis=(0, 2))
    maximum_projection = np.max(ct, axis=1)
    mean_projection = np.mean(ct, axis=1)
    low, high = np.percentile(maximum_projection, (1.0, 99.7))
    mean_low, mean_high = np.percentile(mean_projection, (1.0, 99.7))
    figure, axes = plt.subplots(1, 3, figsize=(20, 8), constrained_layout=True)
    axes[0].imshow(maximum_projection, cmap="gray", aspect="auto", vmin=low, vmax=high)
    axes[0].set_title("Maximum over scanner Y")
    axes[0].set_xlabel("scanner X voxel")
    axes[0].set_ylabel("scanner Z voxel")
    axes[1].imshow(mean_projection, cmap="gray", aspect="auto", vmin=mean_low, vmax=mean_high)
    axes[1].set_title("Mean over scanner Y")
    axes[1].set_xlabel("scanner X voxel")
    axes[1].set_ylabel("scanner Z voxel")
    axes[2].plot(y_mean, label="mean")
    axes[2].plot(y_p95, label="p95")
    axes[2].plot(y_p99, label="p99")
    axes[2].plot(y_max, label="maximum", alpha=0.6)
    axes[2].set_yscale("symlog", linthresh=100)
    axes[2].set_title("Intensity versus scanner Y")
    axes[2].set_xlabel("scanner Y voxel")
    axes[2].set_ylabel("raw CT intensity")
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    figure.suptitle(f"Input diagnostic: {ct_root.name}", fontsize=16)
    figure_path = output_root / "raw_ct_input_diagnostic.png"
    figure.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    summary = {
        "dataset": ct_root.name,
        "ct_path": str(ct_path),
        "target_path": str(target_path),
        "ct_shape_zyx": list(ct.shape),
        "target_shape_zyx": list(target.shape),
        "target_material_fraction": float(np.mean(target)),
        "ct_min": float(np.min(ct)),
        "ct_max": float(np.max(ct)),
        "ct_percentiles": {
            str(level): float(np.percentile(ct, level))
            for level in (0.1, 1, 25, 50, 75, 90, 95, 99, 99.9)
        },
        "scanner_y_mean": y_mean.tolist(),
        "scanner_y_p95": y_p95.tolist(),
        "scanner_y_p99": y_p99.tolist(),
        "scanner_y_max": y_max.tolist(),
    }
    summary_path = output_root / "raw_ct_input_diagnostic.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return figure_path, summary_path


def create_grid_calibration_diagnostic(
    ct_root: Path,
    output_root: Path,
    template_scale: float,
    y_stop: int,
    phase_anchor_z: float,
    column_count: int,
    expected_row_count: int | None,
    joint_column_tracking: bool,
    joint_column_start_range: tuple[int, int],
    joint_column_pitch_range: tuple[int, int],
    column_anchor_min_fraction: float,
    column_anchor_max_fraction: float,
) -> tuple[Path, Path]:
    """Detect and plot only the candidate grid for fast dataset calibration."""

    output_root.mkdir(parents=True, exist_ok=True)
    ct, target = load_inputs(ct_root)
    y_stop = min(int(y_stop), ct.shape[1])
    correlation, template = correlation_volume(ct[:, :y_stop], target, template_scale)
    correlation_zx = np.max(correlation, axis=1)
    row_centers = detect_conventional_rows(
        correlation_zx,
        template.shape[0],
        phase_anchor_z,
        expected_row_count=expected_row_count,
    )
    if joint_column_tracking:
        column_paths = track_columns_joint_lattice(
            correlation_zx,
            row_centers,
            column_count,
            joint_column_start_range,
            joint_column_pitch_range,
        )
    else:
        column_paths = track_columns(
            correlation_zx,
            row_centers,
            template.shape[2],
            column_count,
            anchor_min_fraction=column_anchor_min_fraction,
            anchor_max_fraction=column_anchor_max_fraction,
        )
    raw_projection = np.max(ct[:, :y_stop], axis=1)
    raw_low, raw_high = np.percentile(raw_projection, (1.0, 99.7))
    figure, axes = plt.subplots(1, 2, figsize=(15, 14), constrained_layout=True)
    axes[0].imshow(raw_projection, cmap="gray", aspect="auto", vmin=raw_low, vmax=raw_high)
    axes[0].set_title("Raw maximum-intensity projection")
    axes[1].imshow(correlation_zx, cmap="magma", aspect="auto", vmin=0, vmax=max(0.65, float(np.max(correlation_zx))))
    axes[1].set_title("3-D target correlation")
    for axis in axes:
        for row, z in enumerate(row_centers):
            axis.plot(column_paths[row], np.full(column_count, z), "o-", color="#42f5a7", linewidth=1.1, markersize=4)
            for column, x in enumerate(column_paths[row]):
                axis.text(x, z, f"{row:02d},{column:02d}", fontsize=5, ha="center", va="center", color="black",
                          bbox={"facecolor":"white","alpha":0.72,"pad":0.7,"edgecolor":"none"})
        axis.set_xlabel("scanner X voxel")
        axis.set_ylabel("scanner Z voxel")
    figure.suptitle(f"Grid calibration: {ct_root.name}", fontsize=16)
    figure_path = output_root / "grid_calibration_diagnostic.png"
    figure.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    summary = {
        "dataset": ct_root.name,
        "template_scale": template_scale,
        "template_shape_zyx": list(template.shape),
        "y_stop": y_stop,
        "rows": len(row_centers),
        "columns": column_count,
        "row_centers_z": row_centers.tolist(),
        "column_centers_x_by_row": column_paths.tolist(),
        "median_longitudinal_pitch_voxels": float(np.median(np.diff(row_centers))),
        "median_transverse_pitch_voxels": float(np.median(np.diff(column_paths, axis=1))),
    }
    summary_path = output_root / "grid_calibration_diagnostic.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return figure_path, summary_path


def correlation_volume(
    ct: np.ndarray, target: np.ndarray, template_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    template_shape = tuple(
        max(9, int(round(size * template_scale))) for size in target.shape
    )
    template = _resize_mask(target, template_shape)
    template = ndimage.gaussian_filter(template, 0.55)
    ct_smooth = ndimage.gaussian_filter(ct, 0.7)
    correlation = match_template(ct_smooth, template, pad_input=True).astype(
        np.float32
    )
    return correlation, template


def detect_conventional_rows(
    correlation_zx: np.ndarray,
    template_z: int,
    phase_anchor_z: float,
    expected_row_count: int | None = None,
) -> np.ndarray:
    profile = np.percentile(correlation_zx, 95, axis=1)
    profile = ndimage.gaussian_filter1d(profile, 2.0)
    primitive_distance = max(8, int(round(0.34 * template_z)))
    peaks, _ = signal.find_peaks(
        profile,
        distance=primitive_distance,
        prominence=max(0.008, 0.035 * float(np.ptp(profile))),
    )
    all_peaks = peaks.copy()
    half = template_z / 2.0
    peaks = peaks[(peaks >= half) & (peaks < correlation_zx.shape[0] - half)]
    if len(all_peaks) < 8:
        raise RuntimeError(f"Only {len(peaks)} lattice-row peaks were detected")

    # The reference matrix spans two primitive repeats.  Choose the alternating
    # phase containing the already hand-verified cell center.
    if expected_row_count is None:
        parity = int(
            np.argmin(
                [np.min(abs(peaks[p::2] - phase_anchor_z)) for p in (0, 1)]
            )
        )
        rows = peaks[parity::2]
    else:
        # When the manufactured row count is known, retain a correlation peak
        # close to either scan end.  Removing those peaks before alternating-
        # phase selection can change parity: for the 17-row gyroid scan the
        # full primitive sequence has 33 peaks and the intended phase has 17
        # centers (Z ~= 13...909), whereas the old interior-only sequence
        # silently became the opposite 16-row phase (Z ~= 38...882).
        candidates = [all_peaks[p::2] for p in (0, 1)]
        candidates.extend(peaks[p::2] for p in (0, 1))
        near_expected = [
            candidate
            for candidate in candidates
            if abs(len(candidate) - expected_row_count) <= 1
        ]
        if near_expected:
            candidates = near_expected
        rows = min(
            candidates,
            key=lambda candidate: (
                np.min(abs(candidate - phase_anchor_z)),
                abs(len(candidate) - expected_row_count),
                -len(candidate),
            ),
        )
        # A manufactured edge cell can be too clipped for match_template to
        # produce a center peak.  Preserve the manually anchored phase and add
        # the missing nominal center on the nearer scan edge; downstream QC
        # will explicitly mark its truncated extraction instead of shifting
        # every interior cell to the opposite TPMS half-phase.
        rows = rows.astype(float)
        while len(rows) < expected_row_count and len(rows) >= 2:
            pitch = float(np.median(np.diff(rows)))
            raw_lower = rows[0] - pitch
            raw_upper = rows[-1] + pitch
            lower_overhang = max(0.0, -raw_lower)
            upper_overhang = max(
                0.0, raw_upper - (correlation_zx.shape[0] - 1)
            )
            lower = max(0.0, raw_lower)
            upper = min(float(correlation_zx.shape[0] - 1), raw_upper)
            if lower_overhang < upper_overhang:
                rows = np.insert(rows, 0, lower)
            else:
                rows = np.append(rows, upper)
    return rows.astype(float)


def _best_smooth_path(
    emissions: np.ndarray,
    x_min: int,
    x_max: int,
    smoothness: float = 0.0015,
) -> np.ndarray:
    """Dynamic-programming ridge tracker through a row-by-X score image."""

    states = np.arange(x_min, x_max + 1)
    scores = emissions[:, states]
    count, width = scores.shape
    dp = np.full((count, width), -np.inf, dtype=float)
    back = np.zeros((count, width), dtype=np.int16)
    dp[0] = scores[0]
    delta2 = (states[:, None] - states[None, :]) ** 2
    transition = -smoothness * delta2
    for row in range(1, count):
        candidates = dp[row - 1][:, None] + transition
        back[row] = np.argmax(candidates, axis=0)
        dp[row] = scores[row] + np.max(candidates, axis=0)
    path = np.empty(count, dtype=int)
    path[-1] = int(np.argmax(dp[-1]))
    for row in range(count - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return states[path]


def track_columns(
    correlation_zx: np.ndarray,
    row_centers: np.ndarray,
    template_x: int,
    column_count: int = 3,
    anchor_min_fraction: float = 0.26,
    anchor_max_fraction: float = 0.82,
) -> np.ndarray:
    height, width = correlation_zx.shape
    emissions = np.zeros((len(row_centers), width), dtype=float)
    for row_index, center in enumerate(row_centers):
        z = int(round(center))
        emissions[row_index] = np.max(
            correlation_zx[max(0, z - 4) : min(height, z + 5)], axis=0
        )
    half = max(2, int(np.ceil(template_x / 2)))
    usable_min, usable_max = half, width - half - 1
    anchors = np.linspace(
        anchor_min_fraction * width,
        anchor_max_fraction * width,
        column_count,
    )
    midpoints = (anchors[:-1] + anchors[1:]) / 2.0
    paths = []
    for column in range(column_count):
        low = usable_min if column == 0 else int(np.floor(midpoints[column - 1]))
        high = usable_max if column == column_count - 1 else int(np.ceil(midpoints[column]))
        paths.append(_best_smooth_path(emissions, low, high))
    return np.column_stack(paths).astype(float)


def track_columns_joint_lattice(
    correlation_zx: np.ndarray,
    row_centers: np.ndarray,
    column_count: int,
    start_range: tuple[int, int],
    pitch_range: tuple[int, int],
    candidates_per_row: int = 180,
) -> np.ndarray:
    """Jointly track a locally regular column lattice through warped rows."""

    height, width = correlation_zx.shape
    emissions = np.zeros((len(row_centers), width), dtype=float)
    for row_index, center in enumerate(row_centers):
        z = int(round(center))
        emissions[row_index] = np.max(
            correlation_zx[max(0, z - 4) : min(height, z + 5)], axis=0
        )
    starts = np.arange(start_range[0], start_range[1] + 1, dtype=int)
    pitches = np.arange(pitch_range[0], pitch_range[1] + 1, dtype=int)
    states = np.asarray([(start, pitch) for start in starts for pitch in pitches])
    positions = states[:, 0, None] + states[:, 1, None] * np.arange(column_count)
    valid = np.all((positions >= 0) & (positions < width), axis=1)
    states = states[valid]
    positions = positions[valid]
    row_candidates = []
    row_scores = []
    for row_index in range(len(row_centers)):
        scores = np.sum(emissions[row_index, positions], axis=1)
        keep_count = min(candidates_per_row, len(scores))
        keep = np.argpartition(scores, -keep_count)[-keep_count:]
        row_candidates.append(states[keep])
        row_scores.append(scores[keep])

    dp = [row_scores[0].copy()]
    back = []
    for row_index in range(1, len(row_centers)):
        previous = row_candidates[row_index - 1]
        current = row_candidates[row_index]
        start_change = previous[:, 0, None] - current[None, :, 0]
        pitch_change = previous[:, 1, None] - current[None, :, 1]
        transition = -0.0025 * start_change**2 - 0.018 * pitch_change**2
        candidates = dp[-1][:, None] + transition
        predecessor = np.argmax(candidates, axis=0)
        back.append(predecessor.astype(np.int16))
        dp.append(row_scores[row_index] + np.max(candidates, axis=0))
    state_path = np.empty(len(row_centers), dtype=int)
    state_path[-1] = int(np.argmax(dp[-1]))
    for row_index in range(len(row_centers) - 1, 0, -1):
        state_path[row_index - 1] = back[row_index - 1][state_path[row_index]]
    chosen = np.asarray(
        [row_candidates[row][state_path[row]] for row in range(len(row_centers))]
    )
    return (
        chosen[:, 0, None] + chosen[:, 1, None] * np.arange(column_count)
    ).astype(float)


def centers_to_bounds(centers: np.ndarray, limit: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    if len(centers) < 2:
        raise ValueError("At least two centers are required")
    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = (centers[:-1] + centers[1:]) / 2.0
    edges[0] = centers[0] - (centers[1] - centers[0]) / 2.0
    edges[-1] = centers[-1] + (centers[-1] - centers[-2]) / 2.0
    edges = np.clip(np.rint(edges).astype(int), 0, limit)
    return np.column_stack((edges[:-1], edges[1:]))


def segment_cell(block: np.ndarray) -> tuple[np.ndarray, float]:
    smooth = ndimage.gaussian_filter(block.astype(np.float32), 0.8)
    lo, hi = np.percentile(smooth, [0.5, 99.5])
    clipped = smooth[(smooth >= lo) & (smooth <= hi)]
    threshold = float(filters.threshold_otsu(clipped))
    mask = smooth >= threshold
    mask = morphology.binary_closing(mask, morphology.ball(1))
    mask = morphology.remove_small_objects(mask, min_size=18)
    return np.asarray(mask, dtype=bool), threshold


def mask_at_threshold(block: np.ndarray, threshold: float) -> np.ndarray:
    smooth = ndimage.gaussian_filter(block.astype(np.float32), 0.8)
    mask = smooth >= threshold
    mask = morphology.binary_closing(mask, morphology.ball(1))
    mask = morphology.remove_small_objects(mask, min_size=18)
    return np.asarray(mask, dtype=bool)


def surface_points(
    mask: np.ndarray,
    voxel_um: float,
    boundary_margin_voxels: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    if min(mask.shape) < 3 or not np.any(mask) or np.all(mask):
        return np.empty((0, 3)), np.empty((0, 3))
    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, _, normals, _ = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=(voxel_um, voxel_um, voxel_um),
        gradient_direction="descent",
        allow_degenerate=False,
    )
    vertices = vertices / voxel_um - 1.0
    keep = np.ones(len(vertices), dtype=bool)
    for axis, size in enumerate(mask.shape):
        keep &= vertices[:, axis] > boundary_margin_voxels
        keep &= vertices[:, axis] < size - 1 - boundary_margin_voxels
    vertices = vertices[keep]
    normals = normals[keep]
    center = (np.asarray(mask.shape, dtype=float) - 1.0) / 2.0
    return (vertices - center) * voxel_um, normals


def _subsample(points: np.ndarray, maximum: int = 6000) -> np.ndarray:
    if len(points) <= maximum:
        return np.arange(len(points))
    return np.linspace(0, len(points) - 1, maximum, dtype=int)


def _kabsch(source: np.ndarray, destination: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_center = np.mean(source, axis=0)
    destination_center = np.mean(destination, axis=0)
    covariance = (source - source_center).T @ (destination - destination_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = destination_center - source_center @ rotation.T
    return rotation, translation


def rigid_icp(
    source: np.ndarray,
    destination: np.ndarray,
    iterations: int = 24,
    keep_fraction: float = 0.65,
    robust_quantile: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    source_ids = _subsample(source)
    destination_ids = _subsample(destination)
    fixed = destination[destination_ids]
    moving_original = source[source_ids]
    moving = moving_original.copy()
    tree = cKDTree(fixed)
    rotation_total = np.eye(3)
    translation_total = np.zeros(3)
    if robust_quantile is not None:
        robust_quantile = float(np.clip(robust_quantile, 0.60, 0.98))
    for _ in range(iterations):
        distances, indices = tree.query(moving, workers=-1)
        cutoff = (
            np.quantile(distances, robust_quantile)
            if robust_quantile is not None
            else np.quantile(distances, keep_fraction)
        )
        keep = distances <= cutoff
        if np.count_nonzero(keep) < 12:
            break
        rotation, translation = _kabsch(moving[keep], fixed[indices[keep]])
        moving = moving @ rotation.T + translation
        rotation_total = rotation @ rotation_total
        translation_total = translation_total @ rotation.T + translation
        if np.linalg.norm(translation) < 0.01 and np.linalg.norm(rotation - np.eye(3)) < 1e-5:
            break
    return rotation_total, translation_total


def transformed_normals(
    normals: np.ndarray, scale: np.ndarray, rotation: np.ndarray
) -> np.ndarray:
    result = normals / scale[None, :]
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return result @ rotation.T


def signed_surface_distances(
    actual: np.ndarray,
    reference: np.ndarray,
    reference_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reference_tree = cKDTree(reference)
    distances, indices = reference_tree.query(actual, workers=-1)
    displacement = actual - reference[indices]
    orientation = np.einsum("ij,ij->i", displacement, reference_normals[indices])
    signs = np.where(orientation >= 0, 1.0, -1.0)
    signed = distances * signs
    reverse = cKDTree(actual).query(reference, workers=-1)[0]
    return signed, distances, reverse


def distance_statistics(values: np.ndarray) -> dict[str, float]:
    absolute = np.abs(values)
    return {
        "signed_mean": float(np.mean(values)),
        "signed_median": float(np.median(values)),
        "signed_std": float(np.std(values)),
        "mae": float(np.mean(absolute)),
        "rms": float(np.sqrt(np.mean(values**2))),
        "p95_abs": float(np.percentile(absolute, 95)),
        "p99_abs": float(np.percentile(absolute, 99)),
    }


def synthetic_resampling_floor(
    target: np.ndarray,
    comparison_shape: tuple[int, int, int],
    voxel_um: float,
) -> dict[str, float]:
    """Measure error produced by resampling/meshing a perfect reference only."""

    synthetic_mask = _resize_mask(target, comparison_shape) >= 0.5
    actual, _ = surface_points(synthetic_mask, voxel_um)
    reference, normals = surface_points(target, voxel_um)
    scale = np.asarray(comparison_shape, dtype=float) / np.asarray(target.shape, dtype=float)
    reference = reference * scale[None, :]
    rotation, translation = rigid_icp(reference, actual)
    reference = reference @ rotation.T + translation
    normals = transformed_normals(normals, scale, rotation)
    signed, _, reverse = signed_surface_distances(actual, reference, normals)
    statistics = distance_statistics(signed)
    statistics["coverage_92um"] = float(
        0.5
        * (
            np.mean(np.abs(signed) <= 2.0 * voxel_um)
            + np.mean(reverse <= 2.0 * voxel_um)
        )
    )
    return statistics


def classify_cell(
    correlation: float,
    material_fraction: float,
    coverage: float,
    surface_points_count: int,
    scale: np.ndarray,
) -> tuple[str, str]:
    reasons = []
    if surface_points_count < 250:
        reasons.append("too_few_surface_points")
    if not 0.045 <= material_fraction <= 0.50:
        reasons.append("implausible_material_fraction")
    if correlation < 0.16:
        reasons.append("weak_template_match")
    if coverage < 0.30:
        reasons.append("low_surface_coverage")
    if scale[0] < 0.50 or scale[0] > 0.95:
        reasons.append("implausible_longitudinal_pitch")
    if scale[2] < 0.50 or scale[2] > 0.95:
        reasons.append("implausible_transverse_pitch")
    if reasons:
        return "rejected", ";".join(reasons)
    if correlation < 0.30 or coverage < 0.52:
        return "review", "moderate_match_or_coverage"
    return "accepted", ""


def _resolve_final_accepted_ids(
    rows: list[dict[str, str]],
    output_root: Path,
) -> set[str]:
    """Resolve currently accepted geometry cells with backward-compatible fallback.

    When an acceptance manifest exists, keep reassessment-derived accepts and
    only keep ``original_accepted_anchor`` rows if they are still accepted in the
    current summary.
    """

    summary_accepted = {row["cell_id"] for row in rows if row["status"] == "accepted"}
    combined_path = output_root / "updated_all_accepted_cells.csv"
    summary_path = output_root / "unitcell_surface_deviation_summary.csv"
    if not _artifact_is_current(combined_path, summary_path):
        return summary_accepted

    resolved_ids: set[str] = set()
    try:
        with combined_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                cell_id = row.get("cell_id", "")
                if not cell_id:
                    continue
                source = row.get("acceptance_source", "")
                if source == "original_accepted_anchor":
                    if cell_id in summary_accepted:
                        resolved_ids.add(cell_id)
                else:
                    resolved_ids.add(cell_id)
    except OSError:
        # If the manifest is unreadable for any reason, fall back to current summary
        # accepted cells to keep the workflow alive.
        return summary_accepted
    return resolved_ids if resolved_ids else summary_accepted


def save_cell_figure(
    destination: Path,
    actual: np.ndarray,
    shape_reference: np.ndarray,
    deviations: np.ndarray,
    nominal_deviations: np.ndarray,
    result: CellResult,
    voxel_um: float,
) -> None:
    sample = _subsample(actual, 8000)
    points = actual[sample]
    colors = deviations[sample]
    limit = max(2.0 * voxel_um, float(np.percentile(np.abs(deviations), 95)))
    reference_sample = _subsample(shape_reference, 8000)
    reference_points = shape_reference[reference_sample]
    figure = plt.figure(figsize=(14, 10.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, width_ratios=(1.0, 1.0, 0.055))
    projections = ((2, 0, "scanner X (um)", "scanner Z (um)"),
                   (1, 0, "scanner Y (um)", "scanner Z (um)"),
                   (2, 1, "scanner X (um)", "scanner Y (um)"))
    scatter = None
    for plot_index, (x_axis, y_axis, x_label, y_label) in enumerate(projections, 1):
        grid_position = (0, plot_index - 1) if plot_index <= 2 else (1, 0)
        axis = figure.add_subplot(grid[grid_position])
        axis.scatter(
            reference_points[:, x_axis],
            reference_points[:, y_axis],
            s=4,
            color="#353535",
            alpha=0.30,
            linewidths=0,
            label="registered target",
        )
        scatter = axis.scatter(
            points[:, x_axis], points[:, y_axis], c=colors,
            s=3, cmap="coolwarm", vmin=-limit, vmax=limit, linewidths=0,
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title("Colored CT surface over gray registered target")
        if plot_index == 1:
            axis.legend(loc="lower right", markerscale=3, fontsize=8)
    histogram = figure.add_subplot(grid[1, 1])
    bins = np.linspace(
        min(np.percentile(deviations, 1), np.percentile(nominal_deviations, 1)),
        max(np.percentile(deviations, 99), np.percentile(nominal_deviations, 99)),
        55,
    )
    histogram.hist(deviations, bins=bins, alpha=0.65, label="shape-normalized")
    histogram.hist(nominal_deviations, bins=bins, alpha=0.50, label="nominal")
    histogram.axvline(0, color="black", linewidth=1)
    histogram.set_xlabel("Signed deviation (um): +excess, -deficit")
    histogram.set_ylabel("CT surface vertices")
    histogram.legend()
    histogram.set_title(
        f"{result.cell_id}: {result.status}; corr={result.template_correlation:.3f}\n"
        f"shape MAE={result.shape_mae_um:.1f} um, p95={result.shape_p95_abs_um:.1f} um; "
        f"nominal MAE={result.nominal_mae_um:.1f} um"
    )
    if scatter is not None:
        color_axis = figure.add_subplot(grid[:, 2])
        figure.colorbar(scatter, cax=color_axis, label="Shape-normalized deviation (um)")
    figure.suptitle(
        "Scale (scanner Z/Y/X) = "
        f"{result.scale_scanner_z:.3f}/{result.scale_scanner_y:.3f}/"
        f"{result.scale_scanner_x:.3f}",
        fontsize=14,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _set_equal_3d_limits(axis: plt.Axes, point_sets: tuple[np.ndarray, ...]) -> None:
    combined = np.vstack(point_sets)
    # Display coordinates are scanner X, Y, Z rather than stored Z, Y, X.
    displayed = combined[:, [2, 1, 0]]
    low = np.min(displayed, axis=0)
    high = np.max(displayed, axis=0)
    center = (low + high) / 2.0
    radius = max(1.0, 0.52 * float(np.max(high - low)))
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def save_isometric_figure(
    destination: Path,
    actual: np.ndarray,
    shape_reference: np.ndarray,
    nominal_reference: np.ndarray,
    shape_deviation: np.ndarray,
    nominal_deviation: np.ndarray,
    row: dict[str, str],
) -> None:
    """Render equal-scale 3-D verification views from saved point data."""

    actual_ids = _subsample(actual, 10000)
    shape_ids = _subsample(shape_reference, 10000)
    nominal_ids = _subsample(nominal_reference, 10000)
    actual_plot = actual[actual_ids]
    figure = plt.figure(figsize=(16, 8), constrained_layout=True)
    panels = (
        (
            shape_reference[shape_ids],
            shape_deviation[actual_ids],
            "Shape-normalized target overlay",
            float(row["shape_mae_um"]),
            float(row["shape_p95_abs_um"]),
        ),
        (
            nominal_reference[nominal_ids],
            nominal_deviation[actual_ids],
            "Nominal target overlay (shrinkage retained)",
            float(row["nominal_mae_um"]),
            float(row["nominal_p95_abs_um"]),
        ),
    )
    for panel_index, (reference, colors, title, mae, p95) in enumerate(panels, 1):
        axis = figure.add_subplot(1, 2, panel_index, projection="3d")
        limit = max(1.0, float(np.percentile(np.abs(colors), 95)))
        axis.scatter(
            reference[:, 2],
            reference[:, 1],
            reference[:, 0],
            s=4,
            color="#343434",
            alpha=0.18,
            linewidths=0,
            depthshade=False,
            label="registered target",
        )
        scatter = axis.scatter(
            actual_plot[:, 2],
            actual_plot[:, 1],
            actual_plot[:, 0],
            c=colors,
            s=5,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            linewidths=0,
            depthshade=False,
            label="CT surface",
        )
        _set_equal_3d_limits(axis, (actual_plot, reference))
        axis.view_init(elev=27, azim=-52)
        axis.set_xlabel("scanner X (um)", labelpad=8)
        axis.set_ylabel("scanner Y (um)", labelpad=8)
        axis.set_zlabel("scanner Z (um)", labelpad=8)
        axis.set_title(f"{title}\nMAE={mae:.1f} um; p95={p95:.1f} um", pad=18)
        axis.legend(loc="upper left", markerscale=3)
        figure.colorbar(
            scatter,
            ax=axis,
            shrink=0.66,
            pad=0.08,
            label="Signed deviation (um): +excess, -deficit",
        )
    figure.suptitle(
        f"{row['cell_id']} — {row['status']} — isometric surface verification",
        fontsize=16,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_isometric_figures(output_root: Path) -> list[Path]:
    """Regenerate 3-D views from point archives without rerunning CT analysis."""

    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    destination_root = output_root / "isometric_cell_figures"
    destination_root.mkdir(exist_ok=True)
    outputs = []
    cards = []
    for row in rows:
        archive = np.load(output_root / row["points_file"])
        destination = destination_root / f"{row['cell_id']}_isometric.png"
        save_isometric_figure(
            destination,
            archive["actual_surface_scanner_zyx_um"],
            archive["shape_reference_scanner_zyx_um"],
            archive["nominal_reference_scanner_zyx_um"],
            archive["shape_signed_deviation_um"],
            archive["nominal_signed_deviation_um"],
            row,
        )
        outputs.append(destination)
        relative = destination.relative_to(output_root).as_posix()
        url = quote(relative)
        cards.append(
            f"<figure class='{row['status']}'><a href='{url}' target='_blank'>"
            f"<img src='{url}' loading='lazy' alt='{html.escape(row['cell_id'])} isometric view'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b> &mdash; {row['status']}<br>"
            f"shape MAE {float(row['shape_mae_um']):.1f} um; "
            f"nominal MAE {float(row['nominal_mae_um']):.1f} um</figcaption></figure>"
        )
        print(f"Created isometric view for {row['cell_id']}")
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>CT unit-cell isometric verification</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:3px solid #555;border-radius:8px}}
figure.accepted{{border-color:#48ff72}}figure.review{{border-color:#ffd84d}}figure.rejected{{border-color:#ff4d5a}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px;line-height:1.4}}</style>
</head><body><h1>CT unit-cell isometric surface verification</h1>
<p>All axes use equal physical scaling. Colored points are the CT surface; gray points are the
registered target. Left panels remove local cell scale, while right panels retain nominal scale.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "isometric_gallery.html").write_text(document, encoding="utf-8")
    return outputs


def _closed_surface_mesh(
    mask: np.ndarray, voxel_um: float
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed display mesh, including flat caps at cell crop planes."""

    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=(voxel_um, voxel_um, voxel_um),
        gradient_direction="descent",
        allow_degenerate=False,
    )
    vertices = vertices / voxel_um - 1.0
    center = (np.asarray(mask.shape, dtype=float) - 1.0) / 2.0
    return (vertices - center) * voxel_um, faces


def _lit_mesh_colors(display_vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = display_vertices[faces]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(first, second)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.asarray((-0.45, -0.35, 0.82), dtype=float)
    light /= np.linalg.norm(light)
    illumination = 0.38 + 0.62 * np.abs(normals @ light)
    base = np.asarray((0.18, 0.62, 0.82))
    return np.clip(base[None, :] * illumination[:, None] + 0.10, 0, 1)


def save_ct_only_isometric_figure(
    destination: Path,
    mask: np.ndarray,
    row: dict[str, str],
    voxel_um: float,
) -> None:
    vertices, faces = _closed_surface_mesh(mask, voxel_um)
    displayed = vertices[:, [2, 1, 0]]
    face_colors = _lit_mesh_colors(displayed, faces)
    figure = plt.figure(figsize=(15, 7.5), constrained_layout=True)
    for panel, azimuth in enumerate((-45, 135), 1):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        collection = Poly3DCollection(
            displayed[faces],
            facecolors=face_colors,
            edgecolors="none",
            linewidths=0,
            alpha=1.0,
        )
        axis.add_collection3d(collection)
        _set_equal_3d_limits(axis, (vertices,))
        axis.set_proj_type("ortho")
        axis.view_init(elev=35.264, azim=azimuth)
        axis.set_xlabel("scanner X (um)", labelpad=8)
        axis.set_ylabel("scanner Y (um)", labelpad=8)
        axis.set_zlabel("scanner Z (um)", labelpad=8)
        axis.set_title("Front isometric" if panel == 1 else "Opposite isometric", pad=14)
        axis.grid(True, alpha=0.25)
    figure.suptitle(
        f"{row['cell_id']} — CT segmented unit cell only\n"
        f"crop Z[{row['z_start']}:{row['z_stop']}], "
        f"Y[{row['y_start']}:{row['y_stop']}], X[{row['x_start']}:{row['x_stop']}]",
        fontsize=16,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_accepted_ct_only_figures(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
) -> list[Path]:
    """Render only segmented CT geometry for cells passing the final gate."""

    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["status"] == "accepted"]
    ct, _ = load_inputs(ct_root)
    destination_root = output_root / "accepted_ct_only_isometric"
    destination_root.mkdir(exist_ok=True)
    outputs = []
    cards = []
    for row in rows:
        z0, z1 = int(row["z_start"]), int(row["z_stop"])
        y0, y1 = int(row["y_start"]), int(row["y_stop"])
        x0, x1 = int(row["x_start"]), int(row["x_stop"])
        mask, _ = segment_cell(ct[z0:z1, y0:y1, x0:x1])
        destination = destination_root / f"{row['cell_id']}_ct_only.png"
        save_ct_only_isometric_figure(destination, mask, row, voxel_um)
        outputs.append(destination)
        relative = destination.relative_to(output_root).as_posix()
        url = quote(relative)
        cards.append(
            f"<figure><a href='{url}' target='_blank'><img src='{url}' loading='lazy' "
            f"alt='{html.escape(row['cell_id'])} CT-only isometric view'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b></figcaption></figure>"
        )
        print(f"Created CT-only isometric view for {row['cell_id']}")
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Accepted CT cells only</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #48ff72;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px}}</style></head><body>
<h1>Accepted CT-scanned unit cells</h1>
<p>CT segmentation only: no target overlay and no deviation coloring. Each figure uses equal
physical axis scaling and shows two opposite orthographic isometric views.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "accepted_ct_only_gallery.html").write_text(document, encoding="utf-8")
    return outputs


def save_accepted_locations_on_raw_ct(
    destination: Path,
    ct: np.ndarray,
    rows: list[dict[str, str]],
) -> None:
    y_slices = (8, 20, 32, 44)
    figure, axes = plt.subplots(2, 2, figsize=(15, 18), constrained_layout=True)
    for axis, y in zip(axes.ravel(), y_slices):
        image = ct[:, y, :]
        low, high = np.percentile(image, (1.0, 99.5))
        axis.imshow(image, cmap="gray", aspect="auto", vmin=low, vmax=high)
        for row in rows:
            z0, z1 = int(row["z_start"]), int(row["z_stop"])
            x0, x1 = int(row["x_start"]), int(row["x_stop"])
            rectangle = plt.Rectangle(
                (x0, z0), x1 - x0, z1 - z0,
                fill=False, edgecolor="#39ff72", linewidth=2.0,
            )
            axis.add_patch(rectangle)
            axis.text(
                (x0 + x1) / 2,
                (z0 + z1) / 2,
                row["cell_id"].replace("cell_", ""),
                color="white",
                fontsize=7,
                ha="center",
                va="center",
                bbox={"facecolor": "#007a2f", "alpha": 0.70, "pad": 1.5, "edgecolor": "none"},
            )
        axis.set_title(f"Raw CT slice at scanner Y={y}; accepted cells in green")
        axis.set_xlabel("scanner X voxel")
        axis.set_ylabel("scanner Z voxel")
    figure.suptitle(
        "Accepted unit-cell locations in the unthresholded CT stack",
        fontsize=17,
    )
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_extraction_sensitivity_figure(
    destination: Path,
    block: np.ndarray,
    row: dict[str, str],
) -> None:
    selected_mask, selected_threshold = segment_cell(block)
    delta = 5.0
    lenient_mask = mask_at_threshold(block, selected_threshold - delta)
    strict_mask = mask_at_threshold(block, selected_threshold + delta)
    middle_y = block.shape[1] // 2
    raw_slice = block[:, middle_y, :]
    raw_projection = np.max(ndimage.gaussian_filter(block, 0.8), axis=1)
    low, high = np.percentile(block, (1.0, 99.7))

    figure, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    axes[0, 0].imshow(raw_slice, cmap="gray", aspect="auto", vmin=low, vmax=high)
    axes[0, 0].set_title(f"Unthresholded middle slice, local Y={middle_y}")
    axes[0, 1].imshow(raw_projection, cmap="gray", aspect="auto", vmin=low, vmax=high)
    axes[0, 1].set_title("Unthresholded maximum-intensity projection over Y")
    axes[0, 2].imshow(raw_projection, cmap="gray", aspect="auto", vmin=low, vmax=high)
    axes[0, 2].contour(
        np.max(selected_mask, axis=1).astype(float),
        levels=(0.5,), colors=("#00ffff",), linewidths=0.8,
    )
    axes[0, 2].set_title("Selected segmentation contour on raw projection")

    masks = (
        (lenient_mask, selected_threshold - delta, "Lenient"),
        (selected_mask, selected_threshold, "Selected"),
        (strict_mask, selected_threshold + delta, "Strict"),
    )
    for axis, (mask, threshold, label) in zip(axes[1], masks):
        axis.imshow(np.max(mask, axis=1), cmap="gray", aspect="auto", vmin=0, vmax=1)
        axis.set_title(
            f"{label}: threshold={threshold:.1f}\nmaterial fraction={np.mean(mask):.3f}"
        )
    for axis in axes.ravel():
        axis.set_xlabel("local scanner X voxel")
        axis.set_ylabel("local scanner Z voxel")
    figure.suptitle(
        f"{row['cell_id']} — raw CT versus segmentation sensitivity\n"
        "A feature visible in raw/lenient but absent in selected is probably a threshold artifact",
        fontsize=16,
    )
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def create_accepted_location_diagnostics(
    ct_root: Path,
    output_root: Path,
) -> list[Path]:
    """Locate accepted cells on raw CT and audit segmentation sensitivity."""

    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        all_rows = list(csv.DictReader(stream))
    accepted_ids = _resolve_final_accepted_ids(all_rows, output_root)
    rows = [row for row in all_rows if row["cell_id"] in accepted_ids]
    ct, _ = load_inputs(ct_root)
    overview = output_root / "accepted_cells_on_raw_ct.png"
    save_accepted_locations_on_raw_ct(overview, ct, rows)

    diagnostic_root = output_root / "accepted_extraction_diagnostics"
    diagnostic_root.mkdir(exist_ok=True)
    outputs = []
    cards = []
    sensitivity_rows = []
    for row in rows:
        z0, z1 = int(row["z_start"]), int(row["z_stop"])
        y0, y1 = int(row["y_start"]), int(row["y_stop"])
        x0, x1 = int(row["x_start"]), int(row["x_stop"])
        block = ct[z0:z1, y0:y1, x0:x1]
        selected_mask, selected_threshold = segment_cell(block)
        lenient_mask = mask_at_threshold(block, selected_threshold - 5.0)
        strict_mask = mask_at_threshold(block, selected_threshold + 5.0)

        def topology(mask: np.ndarray) -> tuple[int, float]:
            labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
            sizes = np.bincount(labels.ravel())[1:]
            largest_fraction = float(np.max(sizes) / np.sum(mask)) if len(sizes) else 0.0
            return int(count), largest_fraction

        lenient_components, lenient_largest = topology(lenient_mask)
        selected_components, selected_largest = topology(selected_mask)
        strict_components, strict_largest = topology(strict_mask)
        lenient_fraction = float(np.mean(lenient_mask))
        selected_fraction = float(np.mean(selected_mask))
        strict_fraction = float(np.mean(strict_mask))
        sensitivity_rows.append(
            {
                "cell_id": row["cell_id"],
                "selected_threshold_raw": selected_threshold,
                "lenient_material_fraction": lenient_fraction,
                "selected_material_fraction": selected_fraction,
                "strict_material_fraction": strict_fraction,
                "lenient_volume_gain_percent": 100.0 * (lenient_fraction / selected_fraction - 1.0),
                "strict_volume_loss_percent": 100.0 * (1.0 - strict_fraction / selected_fraction),
                "lenient_components": lenient_components,
                "selected_components": selected_components,
                "strict_components": strict_components,
                "lenient_largest_component_fraction": lenient_largest,
                "selected_largest_component_fraction": selected_largest,
                "strict_largest_component_fraction": strict_largest,
            }
        )
        destination = diagnostic_root / f"{row['cell_id']}_extraction_check.png"
        save_extraction_sensitivity_figure(destination, block, row)
        outputs.append(destination)
        url = quote(destination.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{url}' target='_blank'><img src='{url}' loading='lazy' "
            f"alt='{html.escape(row['cell_id'])} extraction diagnostic'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b></figcaption></figure>"
        )
        print(f"Created raw/threshold diagnostic for {row['cell_id']}")
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Accepted CT cell extraction audit</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #48ff72;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px}}a{{color:#8ab4f8}}</style>
</head><body><h1>Accepted-cell extraction audit</h1>
<p><a href='accepted_cells_on_raw_ct.png' target='_blank'>Open accepted-cell locations on raw CT</a>.</p>
<p>Each diagnostic compares unthresholded data with masks at selected threshold ±5 intensity
counts. A beam present in raw/lenient data but absent in the selected mask indicates threshold
sensitivity. Absence even in raw data can be a real print defect or a CT acquisition limitation;
this scan alone cannot separate those two causes.</p><div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "accepted_extraction_diagnostics_gallery.html").write_text(
        document, encoding="utf-8"
    )
    sensitivity_csv = output_root / "accepted_threshold_sensitivity.csv"
    with sensitivity_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sensitivity_rows[0]))
        writer.writeheader()
        writer.writerows(sensitivity_rows)
    return [overview, *outputs]


def translated_target_for_mask(
    target_mask: np.ndarray,
    measured_mask: np.ndarray,
    max_shift: int = 6,
    locked_axes: tuple[int, ...] = (),
    periodic_axes: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Align an already scaled target by a small integer translation only.

    Repeating unit cells are periodic along their in-plane lattice axes. A
    phase shift on those axes must wrap rather than delete features at one crop
    face; the through-thickness axis remains nonperiodic and may be locked.
    """

    periodic_axes = tuple(sorted(set(periodic_axes)))
    nonperiodic_axes = tuple(
        axis for axis in range(target_mask.ndim) if axis not in periodic_axes
    )
    if periodic_axes and all(axis in locked_axes for axis in nonperiodic_axes):
        # Circular phase correlation on periodic faces. Summing the circular
        # correlation over locked axes scores the complete 3-D overlap while
        # searching only the requested lattice directions.
        measured_fft = np.fft.fftn(
            measured_mask.astype(np.float32), axes=periodic_axes
        )
        target_fft = np.fft.fftn(
            target_mask.astype(np.float32), axes=periodic_axes
        )
        periodic_correlation = np.fft.ifftn(
            measured_fft * np.conj(target_fft), axes=periodic_axes
        ).real
        if nonperiodic_axes:
            periodic_correlation = np.sum(
                periodic_correlation, axis=nonperiodic_axes
            )
        candidate_shifts = [
            np.arange(-max_shift, max_shift + 1, dtype=int)
            for _ in periodic_axes
        ]
        wrapped_indices = [
            shifts % target_mask.shape[axis]
            for shifts, axis in zip(candidate_shifts, periodic_axes)
        ]
        local = periodic_correlation[np.ix_(*wrapped_indices)]
        peak = np.unravel_index(int(np.argmax(local)), local.shape)
        shift = np.zeros(target_mask.ndim, dtype=int)
        for position, axis in enumerate(periodic_axes):
            shift[axis] = int(candidate_shifts[position][peak[position]])
    else:
        correlation = signal.correlate(
            measured_mask.astype(np.float32),
            target_mask.astype(np.float32),
            mode="same",
            method="fft",
        )
        center = np.asarray(correlation.shape) // 2
        slices = tuple(
            slice(int(c), int(c + 1))
            if axis in locked_axes
            else slice(
                max(0, int(c - max_shift)),
                min(size, int(c + max_shift + 1)),
            )
            for axis, (c, size) in enumerate(zip(center, correlation.shape))
        )
        local = correlation[slices]
        local_peak = np.asarray(
            np.unravel_index(int(np.argmax(local)), local.shape)
        )
        origin = np.asarray([part.start for part in slices])
        shift = local_peak + origin - center
    aligned = target_mask.astype(bool, copy=True)
    for axis in periodic_axes:
        aligned = np.roll(aligned, int(shift[axis]), axis=axis)
    nonperiodic_shift = shift.copy()
    for axis in periodic_axes:
        nonperiodic_shift[axis] = 0
    if np.any(nonperiodic_shift):
        aligned = ndimage.shift(
            aligned.astype(np.uint8),
            shift=nonperiodic_shift,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).astype(bool)
    return aligned, shift.astype(int)


def binary_overlap_metrics(
    measured: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    intersection = int(np.count_nonzero(measured & reference))
    measured_count = int(np.count_nonzero(measured))
    reference_count = int(np.count_nonzero(reference))
    union = measured_count + reference_count - intersection
    precision = intersection / measured_count if measured_count else 0.0
    recall = intersection / reference_count if reference_count else 0.0
    dice = 2.0 * intersection / (measured_count + reference_count) if measured_count + reference_count else 0.0
    return {
        "precision": float(precision),
        "target_recall": float(recall),
        "dice": float(dice),
        "iou": float(intersection / union) if union else 0.0,
    }


def tolerant_binary_metrics(
    measured: np.ndarray,
    reference: np.ndarray,
    tolerance_voxels: float = 2.0,
) -> dict[str, float]:
    """Return bidirectional voxel coverage and F1 within a spatial tolerance."""

    measured_count = int(np.count_nonzero(measured))
    reference_count = int(np.count_nonzero(reference))
    if not measured_count or not reference_count:
        return {
            "tolerant_precision": 0.0,
            "tolerant_target_recall": 0.0,
            "tolerant_f1": 0.0,
        }
    distance_to_reference = ndimage.distance_transform_edt(~reference)
    distance_to_measured = ndimage.distance_transform_edt(~measured)
    precision = float(
        np.mean(distance_to_reference[measured] <= tolerance_voxels)
    )
    recall = float(np.mean(distance_to_measured[reference] <= tolerance_voxels))
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tolerant_precision": precision,
        "tolerant_target_recall": recall,
        "tolerant_f1": float(f1),
    }


def _half_thickness_models(target: np.ndarray) -> dict[str, np.ndarray]:
    """Construct full and two half-thickness hypotheses in the same frame."""

    midpoint = target.shape[1] // 2
    negative_half = target.copy()
    negative_half[:, midpoint:, :] = False
    positive_half = target.copy()
    positive_half[:, :midpoint, :] = False
    return {
        "full": target.copy(),
        "negative_half_only": negative_half,
        "positive_half_only": positive_half,
    }


def save_half_thickness_fit_figure(
    destination: Path,
    measured: np.ndarray,
    aligned_models: dict[str, np.ndarray],
    model_rows: dict[str, dict[str, float | int | str]],
    cell_id: str,
) -> None:
    """Visualize CT/model overlap in the longitudinal-thickness plane."""

    figure, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    names = ("full", "negative_half_only", "positive_half_only")
    measured_projection = np.max(measured, axis=2)
    for axis, name in zip(axes.ravel()[:3], names):
        reference_projection = np.max(aligned_models[name], axis=2)
        overlap = measured_projection & reference_projection
        image = np.zeros((*measured_projection.shape, 3), dtype=float)
        image[..., 2] = measured_projection * 0.95
        image[..., 0] = reference_projection * 0.95
        image[..., 1] = reference_projection * 0.32
        image[overlap] = (0.88, 0.95, 0.92)
        axis.imshow(image, origin="lower", aspect="auto")
        row = model_rows[name]
        axis.set_title(
            f"{name.replace('_', ' ')}\n"
            f"tolerant F1={float(row['tolerant_f1']):.3f}; "
            f"Dice={float(row['dice']):.3f}"
        )
        axis.set_xlabel("local through-thickness voxel")
        axis.set_ylabel("local longitudinal voxel")

    profile_axis = axes.ravel()[3]
    profile_axis.plot(
        np.mean(measured, axis=(0, 2)),
        color="#1677b8",
        linewidth=2.5,
        label="measured CT",
    )
    colors = {
        "full": "#222222",
        "negative_half_only": "#d95f02",
        "positive_half_only": "#1b9e77",
    }
    for name in names:
        profile_axis.plot(
            np.mean(aligned_models[name], axis=(0, 2)),
            color=colors[name],
            linewidth=1.7,
            label=name.replace("_", " "),
        )
    profile_axis.set_xlabel("local through-thickness voxel")
    profile_axis.set_ylabel("material fraction")
    profile_axis.grid(True, alpha=0.3)
    profile_axis.legend(fontsize=8)
    winner = max(names, key=lambda name: float(model_rows[name]["tolerant_f1"]))
    ordered = sorted(
        (float(model_rows[name]["tolerant_f1"]) for name in names), reverse=True
    )
    figure.suptitle(
        f"{cell_id}: winner={winner.replace('_', ' ')}; "
        f"margin={ordered[0] - ordered[1]:.3f}\n"
        "blue=CT, orange=model, pale=overlap; tape-contaminated Y excluded",
        fontsize=15,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_half_thickness_hypothesis_fit(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    valid_y_start: int = 6,
    valid_y_stop: int = 49,
    tolerance_voxels: float = 2.0,
) -> list[Path]:
    """Compare full-cell and half-cell target hypotheses across thresholds."""

    summary_path = output_root / "unitcell_surface_deviation_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    final_accepted_ids = _resolve_final_accepted_ids(rows, output_root)
    accepted = [row for row in rows if row["cell_id"] in final_accepted_ids]
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}
    best_thresholds: dict[str, float] = {}
    sweep_path = output_root / "accepted_threshold_sweep_summary.csv"
    if sweep_path.exists():
        with sweep_path.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }
    ct, target = load_inputs(ct_root)
    fit_root = output_root / "half_thickness_hypothesis_fits"
    fit_root.mkdir(exist_ok=True)
    threshold_offsets = (0.0, -10.0, -20.0)
    detailed_rows: list[dict[str, float | int | str]] = []
    summary_rows: list[dict[str, float | int | str]] = []
    outputs: list[Path] = []
    cards = []

    for row in accepted:
        center, basis, _ = _local_affine_frame(cell_grid, row)
        block, _ = _sample_local_affine_context(ct, center, basis, 0)
        if not 0 <= valid_y_start < valid_y_stop <= block.shape[1]:
            raise ValueError(
                "valid thickness interval must satisfy 0 <= start < stop <= "
                f"{block.shape[1]}, got [{valid_y_start}:{valid_y_stop}]"
            )
        scaled_target = _resize_mask(target, block.shape) >= 0.5
        model_templates = _half_thickness_models(scaled_target)
        for template in model_templates.values():
            template[:, :valid_y_start, :] = False
            template[:, valid_y_stop:, :] = False
        selected_threshold = best_thresholds.get(
            row["cell_id"], float(row["threshold_raw"])
        )
        selected_models: dict[str, np.ndarray] = {}
        selected_model_rows: dict[str, dict[str, float | int | str]] = {}

        for threshold_offset in threshold_offsets:
            measured = mask_at_threshold(block, selected_threshold + threshold_offset)
            measured[:, :valid_y_start, :] = False
            measured[:, valid_y_stop:, :] = False
            condition_rows = []
            condition_models = {}
            for model_name, template in model_templates.items():
                aligned, shift = translated_target_for_mask(
                    template, measured, max_shift=4
                )
                aligned[:, :valid_y_start, :] = False
                aligned[:, valid_y_stop:, :] = False
                metrics = binary_overlap_metrics(measured, aligned)
                tolerant = tolerant_binary_metrics(
                    measured, aligned, tolerance_voxels=tolerance_voxels
                )
                detail: dict[str, float | int | str] = {
                    "cell_id": row["cell_id"],
                    "threshold_offset_raw": threshold_offset,
                    "threshold_raw": selected_threshold + threshold_offset,
                    "model": model_name,
                    "valid_y_start": valid_y_start,
                    "valid_y_stop": valid_y_stop,
                    "tolerance_voxels": tolerance_voxels,
                    "translation_z": int(shift[0]),
                    "translation_y": int(shift[1]),
                    "translation_x": int(shift[2]),
                    "measured_fraction": float(
                        np.mean(measured[:, valid_y_start:valid_y_stop, :])
                    ),
                    "model_fraction": float(
                        np.mean(aligned[:, valid_y_start:valid_y_stop, :])
                    ),
                    **metrics,
                    **tolerant,
                }
                detailed_rows.append(detail)
                condition_rows.append(detail)
                condition_models[model_name] = aligned
            ordered = sorted(
                condition_rows,
                key=lambda item: float(item["tolerant_f1"]),
                reverse=True,
            )
            summary_rows.append(
                {
                    "cell_id": row["cell_id"],
                    "threshold_offset_raw": threshold_offset,
                    "winner": ordered[0]["model"],
                    "winner_tolerant_f1": ordered[0]["tolerant_f1"],
                    "runner_up": ordered[1]["model"],
                    "runner_up_tolerant_f1": ordered[1]["tolerant_f1"],
                    "winner_margin": float(ordered[0]["tolerant_f1"])
                    - float(ordered[1]["tolerant_f1"]),
                    "full_tolerant_f1": next(
                        item["tolerant_f1"]
                        for item in condition_rows
                        if item["model"] == "full"
                    ),
                    "negative_half_tolerant_f1": next(
                        item["tolerant_f1"]
                        for item in condition_rows
                        if item["model"] == "negative_half_only"
                    ),
                    "positive_half_tolerant_f1": next(
                        item["tolerant_f1"]
                        for item in condition_rows
                        if item["model"] == "positive_half_only"
                    ),
                }
            )
            if threshold_offset == 0.0:
                selected_models = condition_models
                selected_model_rows = {
                    str(item["model"]): item for item in condition_rows
                }
                selected_measured = measured

        destination = fit_root / f"{row['cell_id']}_half_thickness_fit.png"
        save_half_thickness_fit_figure(
            destination,
            selected_measured,
            selected_models,
            selected_model_rows,
            row["cell_id"],
        )
        outputs.append(destination)
        cell_summary = next(
            item
            for item in summary_rows
            if item["cell_id"] == row["cell_id"]
            and float(item["threshold_offset_raw"]) == 0.0
        )
        url = quote(destination.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{url}' target='_blank'><img src='{url}' loading='lazy'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b>: "
            f"{str(cell_summary['winner']).replace('_', ' ')}; margin "
            f"{float(cell_summary['winner_margin']):.3f}</figcaption></figure>"
        )
        print(
            f"{row['cell_id']}: selected-threshold winner={cell_summary['winner']}, "
            f"margin={float(cell_summary['winner_margin']):.3f}"
        )

    detailed_path = output_root / "half_thickness_fit_detailed.csv"
    with detailed_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detailed_rows[0]))
        writer.writeheader()
        writer.writerows(detailed_rows)
    summary_csv = output_root / "half_thickness_fit_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    winner_counts = {}
    for threshold_offset in threshold_offsets:
        subset = [
            item
            for item in summary_rows
            if float(item["threshold_offset_raw"]) == threshold_offset
        ]
        winner_counts[str(threshold_offset)] = {
            model: sum(item["winner"] == model for item in subset)
            for model in ("full", "negative_half_only", "positive_half_only")
        }
    (output_root / "half_thickness_fit_metadata.json").write_text(
        json.dumps(
            {
                "valid_scanner_y": [valid_y_start, valid_y_stop],
                "zeroed_beginning_scanner_y": [0, valid_y_start],
                "excluded_tape_scanner_y": [valid_y_stop, int(ct.shape[1])],
                "threshold_offsets_raw": list(threshold_offsets),
                "tolerance_voxels": tolerance_voxels,
                "tolerance_um": tolerance_voxels * voxel_um,
                "winner_counts": winner_counts,
                "interpretation_warning": (
                    "A half-model win can represent physical half geometry or CT signal loss "
                    "on that side. Threshold stability and raw-slice review are required."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    gallery = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Full versus half-thickness target fits</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(650px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #67b7ff;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px}}</style></head><body>
<h1>Full versus half-thickness target fits</h1>
<p>Models are fitted independently. Scores use a {tolerance_voxels:g}-voxel
({tolerance_voxels * voxel_um:.0f} um) tolerance. Both CT and target are zeroed outside
scanner Y[{valid_y_start}:{valid_y_stop}].</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "half_thickness_fit_gallery.html").write_text(
        gallery, encoding="utf-8"
    )
    return outputs


def create_beginning_thickness_cut_sweep(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    alignment_y_start: int = 6,
    valid_y_stop: int = 49,
    max_cut_voxels: int = 24,
    tolerance_voxels: float = 2.0,
) -> Path:
    """Measure fit quality while jointly zeroing CT/target from negative Y."""

    _assert_analysis_provenance(ct_root, output_root)
    summary_path = output_root / "unitcell_surface_deviation_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    accepted = [row for row in rows if row["status"] == "accepted"]
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}
    best_thresholds: dict[str, float] = {}
    sweep_path = output_root / "accepted_threshold_sweep_summary.csv"
    if _artifact_is_current(sweep_path, summary_path):
        with sweep_path.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }
    ct, target = load_inputs(ct_root)
    cut_rows: list[dict[str, float | int | str]] = []
    recommendations = []

    for row in accepted:
        center, basis, _ = _local_affine_frame(cell_grid, row)
        block, _ = _sample_local_affine_context(ct, center, basis, 0)
        measured_full = mask_at_threshold(
            block,
            best_thresholds.get(row["cell_id"], float(row["threshold_raw"])),
        )
        target_full = _resize_mask(target, block.shape) >= 0.5
        measured_for_alignment = measured_full.copy()
        target_for_alignment = target_full.copy()
        measured_for_alignment[:, :alignment_y_start, :] = False
        target_for_alignment[:, :alignment_y_start, :] = False
        measured_for_alignment[:, valid_y_stop:, :] = False
        target_for_alignment[:, valid_y_stop:, :] = False
        aligned_target, shift = translated_target_for_mask(
            target_for_alignment,
            measured_for_alignment,
            max_shift=UNIT_CELL_PHASE_SEARCH_VOXELS,
            locked_axes=(1,),
            periodic_axes=(0, 2),
        )
        aligned_target[:, valid_y_stop:, :] = False

        cell_rows = []
        maximum_cut = min(max_cut_voxels, valid_y_stop - 3)
        for cut in range(maximum_cut + 1):
            measured = measured_full.copy()
            reference = aligned_target.copy()
            measured[:, :cut, :] = False
            reference[:, :cut, :] = False
            measured[:, valid_y_stop:, :] = False
            reference[:, valid_y_stop:, :] = False
            exact = binary_overlap_metrics(measured, reference)
            tolerant = tolerant_binary_metrics(
                measured, reference, tolerance_voxels=tolerance_voxels
            )
            retained_fraction = (valid_y_stop - cut) / valid_y_stop
            penalized_score = float(tolerant["tolerant_f1"]) * np.sqrt(
                retained_fraction
            )
            result: dict[str, float | int | str] = {
                "cell_id": row["cell_id"],
                "beginning_cut_voxels": cut,
                "beginning_cut_um": cut * voxel_um,
                "valid_y_stop": valid_y_stop,
                "remaining_thickness_voxels": valid_y_stop - cut,
                "retained_thickness_fraction": retained_fraction,
                "translation_z": int(shift[0]),
                "translation_y": int(shift[1]),
                "translation_x": int(shift[2]),
                "penalized_score": penalized_score,
                **exact,
                **tolerant,
            }
            cut_rows.append(result)
            cell_rows.append(result)
        best_f1 = max(cell_rows, key=lambda item: float(item["tolerant_f1"]))
        best_penalized = max(
            cell_rows, key=lambda item: float(item["penalized_score"])
        )
        recommendations.append(
            {
                "cell_id": row["cell_id"],
                "best_fit_cut_voxels": int(best_f1["beginning_cut_voxels"]),
                "best_fit_cut_um": float(best_f1["beginning_cut_um"]),
                "best_fit_tolerant_f1": float(best_f1["tolerant_f1"]),
                "retention_penalized_cut_voxels": int(
                    best_penalized["beginning_cut_voxels"]
                ),
                "retention_penalized_cut_um": float(
                    best_penalized["beginning_cut_um"]
                ),
                "retention_penalized_score": float(
                    best_penalized["penalized_score"]
                ),
            }
        )
        print(
            f"{row['cell_id']}: best-fit beginning cut "
            f"{int(best_f1['beginning_cut_voxels'])} voxels; "
            f"retention-penalized={int(best_penalized['beginning_cut_voxels'])}"
        )

    detail_path = output_root / "beginning_thickness_cut_sweep.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cut_rows[0]))
        writer.writeheader()
        writer.writerows(cut_rows)
    recommendation_path = output_root / "beginning_thickness_cut_recommendations.csv"
    with recommendation_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(recommendations[0]))
        writer.writeheader()
        writer.writerows(recommendations)

    cuts = np.arange(min(max_cut_voxels, valid_y_stop - 3) + 1)
    figure, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    f1_matrix = []
    penalized_matrix = []
    for row in accepted:
        subset = [item for item in cut_rows if item["cell_id"] == row["cell_id"]]
        f1 = np.asarray([float(item["tolerant_f1"]) for item in subset])
        penalized = np.asarray([float(item["penalized_score"]) for item in subset])
        f1_matrix.append(f1)
        penalized_matrix.append(penalized)
        axes[0].plot(cuts, f1, color="#6aaed6", alpha=0.30, linewidth=1)
        axes[1].plot(cuts, penalized, color="#74c476", alpha=0.30, linewidth=1)
    mean_f1 = np.mean(np.vstack(f1_matrix), axis=0)
    mean_penalized = np.mean(np.vstack(penalized_matrix), axis=0)
    axes[0].plot(cuts, mean_f1, color="#08519c", linewidth=3, label="11-cell mean")
    axes[1].plot(
        cuts, mean_penalized, color="#006d2c", linewidth=3, label="11-cell mean"
    )
    axes[0].set_ylabel("2-voxel-tolerant F1")
    axes[1].set_ylabel("F1 × sqrt(retained thickness)")
    axes[1].set_xlabel("joint CT/target beginning-side cut (voxels)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    best_common_f1_cut = int(cuts[int(np.argmax(mean_f1))])
    best_common_penalized_cut = int(cuts[int(np.argmax(mean_penalized))])
    figure.suptitle(
        f"Beginning-side exclusion: best fit={best_common_f1_cut} voxels "
        f"({best_common_f1_cut * voxel_um:.0f} um); retention-penalized="
        f"{best_common_penalized_cut} voxels\n"
        f"Both CT and target are zeroed below the cut; Y>={valid_y_stop} remains excluded",
        fontsize=15,
    )
    destination = output_root / "beginning_thickness_cut_sweep.png"
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    (output_root / "beginning_thickness_cut_sweep_metadata.json").write_text(
        json.dumps(
            {
                "alignment_y_interval": [alignment_y_start, valid_y_stop],
                "tested_cut_voxels": cuts.tolist(),
                "common_best_fit_cut_voxels": best_common_f1_cut,
                "common_best_fit_cut_um": best_common_f1_cut * voxel_um,
                "common_retention_penalized_cut_voxels": best_common_penalized_cut,
                "common_retention_penalized_cut_um": best_common_penalized_cut
                * voxel_um,
                "score": "tolerant_f1 * sqrt(retained_thickness_fraction)",
                "warning": (
                    "The optimum is a data-quality exclusion boundary, not direct proof "
                    "that the physical print terminates at that plane."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return destination


def save_threshold_sweep_figure(
    destination: Path,
    block: np.ndarray,
    rows: list[dict[str, float | int]],
    selected_threshold: float,
    best_threshold: float,
    cell_id: str,
) -> None:
    figure, axes = plt.subplots(4, 5, figsize=(18, 14), constrained_layout=True)
    axes_flat = axes.ravel()
    smoothed = ndimage.gaussian_filter(block.astype(np.float32), 0.8)
    raw_projection = np.max(smoothed, axis=1)
    low, high = np.percentile(block, (1.0, 99.7))
    axes_flat[0].imshow(raw_projection, cmap="gray", aspect="auto", vmin=low, vmax=high)
    axes_flat[0].set_title("Raw maximum-intensity projection")

    for axis, sweep_row in zip(axes_flat[1:18], rows):
        threshold = float(sweep_row["threshold_raw"])
        mask = mask_at_threshold(block, threshold)
        axis.imshow(np.mean(mask, axis=1), cmap="gray", aspect="auto", vmin=0, vmax=1)
        color = "#18a84b" if np.isclose(threshold, best_threshold) else (
            "#1976d2" if np.isclose(threshold, selected_threshold) else "black"
        )
        for spine in axis.spines.values():
            spine.set_color(color)
            spine.set_linewidth(3 if color != "black" else 0.8)
        axis.set_title(
            f"T={threshold:.1f} ({float(sweep_row['offset_raw']):+.1f})\n"
            f"Dice={float(sweep_row['dice']):.3f}; recall={float(sweep_row['target_recall']):.3f}\n"
            f"precision={float(sweep_row['precision']):.3f}; volume={float(sweep_row['material_fraction']):.3f}",
            fontsize=9,
        )

    metric_axis = axes_flat[18]
    offsets = np.asarray([float(item["offset_raw"]) for item in rows])
    metric_axis.plot(offsets, [float(item["dice"]) for item in rows], "o-", label="Dice")
    metric_axis.plot(offsets, [float(item["target_recall"]) for item in rows], "o-", label="target recall")
    metric_axis.plot(offsets, [float(item["precision"]) for item in rows], "o-", label="precision")
    metric_axis.axvline(0, color="#1976d2", label="selected")
    metric_axis.axvline(best_threshold - selected_threshold, color="#18a84b", label="best Dice")
    metric_axis.set_xlabel("Threshold offset (raw intensity counts)")
    metric_axis.set_ylim(0, 1)
    metric_axis.grid(True, alpha=0.3)
    metric_axis.legend(fontsize=8)
    metric_axis.set_title("Balanced overlap metrics")

    text_axis = axes_flat[19]
    text_axis.axis("off")
    selected_row = min(rows, key=lambda item: abs(float(item["offset_raw"])))
    best_row = max(rows, key=lambda item: float(item["dice"]))
    text_axis.text(
        0.02,
        0.98,
        "Blue border: original Otsu threshold\n"
        "Green border: best balanced Dice\n\n"
        f"Selected T: {selected_threshold:.2f}\n"
        f"Selected Dice: {float(selected_row['dice']):.3f}\n"
        f"Selected recall: {float(selected_row['target_recall']):.3f}\n\n"
        f"Best T: {best_threshold:.2f}\n"
        f"Best Dice: {float(best_row['dice']):.3f}\n"
        f"Best recall: {float(best_row['target_recall']):.3f}\n\n"
        "Lower thresholds recover weak signal but\n"
        "also admit background. Dice balances both.",
        va="top",
        fontsize=11,
    )
    for axis in axes_flat[:18]:
        axis.set_xlabel("local scanner X voxel", fontsize=8)
        axis.set_ylabel("local scanner Z voxel", fontsize=8)
        axis.tick_params(labelsize=7)
    figure.suptitle(
        f"{cell_id} — direct 4-mini_vol_crop.tif threshold sweep",
        fontsize=17,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_accepted_threshold_sweep(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    offset_min: float = -20.0,
    offset_max: float = 20.0,
    offset_count: int = 17,
    include_review: bool = False,
) -> list[Path]:
    """Sweep lower and higher raw thresholds for every accepted unit cell."""

    _assert_analysis_provenance(ct_root, output_root)
    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        statuses = {"accepted"}
        if include_review:
            statuses.add("review")
        accepted = [
            row for row in csv.DictReader(stream) if row["status"] in statuses
        ]
    ct, target = load_inputs(ct_root)
    sweep_root = output_root / "accepted_threshold_sweeps"
    mesh_root = output_root / "accepted_ct_only_best_threshold"
    sweep_root.mkdir(exist_ok=True)
    mesh_root.mkdir(exist_ok=True)
    offsets = np.linspace(float(offset_min), float(offset_max), int(offset_count))
    detailed_rows: list[dict[str, float | int | str]] = []
    summary_rows: list[dict[str, float | str]] = []
    outputs = []
    cards = []
    for row in accepted:
        z0, z1 = int(row["z_start"]), int(row["z_stop"])
        y0, y1 = int(row["y_start"]), int(row["y_stop"])
        x0, x1 = int(row["x_start"]), int(row["x_stop"])
        block = ct[z0:z1, y0:y1, x0:x1]
        _, selected_threshold = segment_cell(block)
        scaled_target = _resize_mask(target, block.shape) >= 0.5
        cell_rows: list[dict[str, float | int]] = []
        for offset in offsets:
            threshold = float(selected_threshold + offset)
            mask = mask_at_threshold(block, threshold)
            aligned_target, shift = translated_target_for_mask(
                scaled_target,
                mask,
                max_shift=UNIT_CELL_PHASE_SEARCH_VOXELS,
                locked_axes=(1,),
                periodic_axes=(0, 2),
            )
            metrics = binary_overlap_metrics(mask, aligned_target)
            labels, components = ndimage.label(mask, structure=np.ones((3, 3, 3)))
            component_sizes = np.bincount(labels.ravel())[1:]
            largest = float(np.max(component_sizes) / np.sum(mask)) if len(component_sizes) else 0.0
            sweep_row: dict[str, float | int] = {
                "threshold_raw": threshold,
                "offset_raw": float(offset),
                "material_fraction": float(np.mean(mask)),
                "components": int(components),
                "largest_component_fraction": largest,
                "translation_scanner_z": int(shift[0]),
                "translation_scanner_y": int(shift[1]),
                "translation_scanner_x": int(shift[2]),
                **metrics,
            }
            cell_rows.append(sweep_row)
            detailed_rows.append({"cell_id": row["cell_id"], **sweep_row})
        selected = min(cell_rows, key=lambda item: abs(float(item["offset_raw"])))
        best = max(cell_rows, key=lambda item: float(item["dice"]))
        best_threshold = float(best["threshold_raw"])
        summary_rows.append(
            {
                "cell_id": row["cell_id"],
                "selected_threshold_raw": selected_threshold,
                "best_balanced_threshold_raw": best_threshold,
                "best_threshold_offset_raw": best_threshold - selected_threshold,
                "selected_dice": float(selected["dice"]),
                "best_dice": float(best["dice"]),
                "dice_improvement": float(best["dice"]) - float(selected["dice"]),
                "selected_target_recall": float(selected["target_recall"]),
                "best_target_recall": float(best["target_recall"]),
                "selected_precision": float(selected["precision"]),
                "best_precision": float(best["precision"]),
                "selected_material_fraction": float(selected["material_fraction"]),
                "best_material_fraction": float(best["material_fraction"]),
            }
        )
        sweep_figure = sweep_root / f"{row['cell_id']}_threshold_sweep.png"
        save_threshold_sweep_figure(
            sweep_figure,
            block,
            cell_rows,
            selected_threshold,
            best_threshold,
            row["cell_id"],
        )
        outputs.append(sweep_figure)
        best_mask = mask_at_threshold(block, best_threshold)
        mesh_figure = mesh_root / f"{row['cell_id']}_best_threshold_ct_only.png"
        display_row = dict(row)
        display_row["cell_id"] = f"{row['cell_id']} — best T={best_threshold:.1f}"
        save_ct_only_isometric_figure(mesh_figure, best_mask, display_row, voxel_um)
        sweep_url = quote(sweep_figure.relative_to(output_root).as_posix())
        mesh_url = quote(mesh_figure.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{sweep_url}' target='_blank'><img src='{sweep_url}' loading='lazy' "
            f"alt='{html.escape(row['cell_id'])} threshold sweep'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b>: selected {selected_threshold:.1f}, "
            f"best {best_threshold:.1f}; Dice {float(selected['dice']):.3f} → {float(best['dice']):.3f}. "
            f"<a href='{mesh_url}' target='_blank'>Open best-threshold CT-only isometric view</a>."
            f"</figcaption></figure>"
        )
        print(
            f"{row['cell_id']}: selected={selected_threshold:.1f}, best={best_threshold:.1f}, "
            f"Dice {float(selected['dice']):.3f}->{float(best['dice']):.3f}"
        )

    detailed_csv = output_root / "accepted_threshold_sweep_detailed.csv"
    with detailed_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detailed_rows[0]))
        writer.writeheader()
        writer.writerows(detailed_rows)
    summary_csv = output_root / "accepted_threshold_sweep_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Accepted CT threshold sweeps</title>
<style>body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(700px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #48ff72;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:9px 2px;line-height:1.45}}a{{color:#8ab4f8}}</style>
</head><body><h1>Direct raw-CT threshold sweeps for accepted cells</h1>
<p>Source: <code>4-mini_vol_crop.tif</code>. Each sweep covers the selected local Otsu threshold
from {float(offsets.min()):+.1f} to {float(offsets.max()):+.1f} raw intensity counts. Blue marks the original threshold and green marks maximum
balanced Dice overlap with the locally scaled target. Lower thresholds recover weak voxels but
can also admit background; no voxels are synthesized from the target.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "accepted_threshold_sweep_gallery.html").write_text(document, encoding="utf-8")
    return outputs


def _draw_3d_box(
    axis: plt.Axes,
    low_zyx: np.ndarray,
    high_zyx: np.ndarray,
    color: str = "#20d968",
) -> None:
    corners = np.asarray(
        [
            (z, y, x)
            for z in (low_zyx[0], high_zyx[0])
            for y in (low_zyx[1], high_zyx[1])
            for x in (low_zyx[2], high_zyx[2])
        ]
    )
    displayed = corners[:, [2, 1, 0]]
    for first in range(8):
        for second in range(first + 1, 8):
            # Box edges differ in exactly one binary corner coordinate.
            if bin(first ^ second).count("1") == 1:
                axis.plot(
                    displayed[[first, second], 0],
                    displayed[[first, second], 1],
                    displayed[[first, second], 2],
                    color=color,
                    linewidth=2.2,
                    alpha=0.95,
                )


def save_ct_context_isometric_figure(
    destination: Path,
    context_mask: np.ndarray,
    cell_slices: tuple[slice, slice, slice],
    row: dict[str, str],
    threshold: float,
    voxel_um: float,
    context_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> None:
    cell_mask = np.zeros_like(context_mask)
    cell_mask[cell_slices] = context_mask[cell_slices]
    context_vertices, context_faces = _closed_surface_mesh(context_mask, voxel_um)
    cell_vertices, cell_faces = _closed_surface_mesh(cell_mask, voxel_um)
    context_display = context_vertices[:, [2, 1, 0]]
    cell_display = cell_vertices[:, [2, 1, 0]]
    cell_colors = _lit_mesh_colors(cell_display, cell_faces)

    context_center = (np.asarray(context_mask.shape, dtype=float) - 1.0) / 2.0
    local_starts = np.asarray([part.start for part in cell_slices], dtype=float)
    local_stops = np.asarray([part.stop for part in cell_slices], dtype=float)
    box_low = (local_starts - 0.5 - context_center) * voxel_um
    box_high = (local_stops - 0.5 - context_center) * voxel_um

    figure = plt.figure(figsize=(15, 7.5), constrained_layout=True)
    for panel, azimuth in enumerate((-45, 135), 1):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        surrounding = Poly3DCollection(
            context_display[context_faces],
            facecolors="#5f646b",
            edgecolors="none",
            linewidths=0,
            alpha=0.44,
        )
        cell = Poly3DCollection(
            cell_display[cell_faces],
            facecolors=cell_colors,
            edgecolors="none",
            linewidths=0,
            alpha=1.0,
        )
        axis.add_collection3d(surrounding)
        axis.add_collection3d(cell)
        _draw_3d_box(axis, box_low, box_high)
        _set_equal_3d_limits(axis, (context_vertices,))
        axis.set_proj_type("ortho")
        axis.view_init(elev=35.264, azim=azimuth)
        axis.set_xlabel("scanner X (um)", labelpad=8)
        axis.set_ylabel("scanner Y (um)", labelpad=8)
        axis.set_zlabel("scanner Z (um)", labelpad=8)
        axis.set_title("Front isometric" if panel == 1 else "Opposite isometric", pad=14)
        axis.grid(True, alpha=0.25)
    bounds_text = ", ".join(
        f"{name}[{bounds[0]}:{bounds[1]}]"
        for name, bounds in zip(("Z", "Y", "X"), context_bounds)
    )
    figure.suptitle(
        f"{row['cell_id']} — blue detected cell within gray CT context\n"
        f"green=cell boundary; context {bounds_text}; threshold={threshold:.1f}",
        fontsize=15,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_accepted_context_isometric_figures(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    padding_voxels: int = 12,
) -> list[Path]:
    """Show accepted cells inside a larger directly segmented CT neighborhood."""

    cell_csv = output_root / "unitcell_surface_deviation_summary.csv"
    if not cell_csv.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {cell_csv}")
    with cell_csv.open(newline="", encoding="utf-8") as stream:
        accepted = [row for row in csv.DictReader(stream) if row["status"] == "accepted"]
    best_thresholds: dict[str, float] = {}
    sweep_csv = output_root / "accepted_threshold_sweep_summary.csv"
    if sweep_csv.exists():
        with sweep_csv.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }
    ct, _ = load_inputs(ct_root)
    destination_root = output_root / "accepted_ct_with_context_isometric"
    destination_root.mkdir(exist_ok=True)
    outputs = []
    cards = []
    for row in accepted:
        cell_start = np.asarray(
            [int(row["z_start"]), int(row["y_start"]), int(row["x_start"])]
        )
        cell_stop = np.asarray(
            [int(row["z_stop"]), int(row["y_stop"]), int(row["x_stop"])]
        )
        padding = np.asarray((padding_voxels, padding_voxels, padding_voxels))
        context_start = np.maximum(cell_start - padding, 0)
        context_stop = np.minimum(cell_stop + padding, np.asarray(ct.shape))
        context = ct[
            context_start[0] : context_stop[0],
            context_start[1] : context_stop[1],
            context_start[2] : context_stop[2],
        ]
        threshold = best_thresholds.get(row["cell_id"], float(row["threshold_raw"]))
        context_mask = mask_at_threshold(context, threshold)
        local_start = cell_start - context_start
        local_stop = cell_stop - context_start
        cell_slices = tuple(
            slice(int(start), int(stop)) for start, stop in zip(local_start, local_stop)
        )
        context_bounds = tuple(
            (int(start), int(stop)) for start, stop in zip(context_start, context_stop)
        )
        destination = destination_root / f"{row['cell_id']}_ct_context.png"
        save_ct_context_isometric_figure(
            destination,
            context_mask,
            cell_slices,
            row,
            threshold,
            voxel_um,
            context_bounds,
        )
        outputs.append(destination)
        url = quote(destination.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{url}' target='_blank'><img src='{url}' loading='lazy' "
            f"alt='{html.escape(row['cell_id'])} CT context isometric view'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b> &mdash; best raw threshold "
            f"{threshold:.1f}</figcaption></figure>"
        )
        print(f"Created padded CT context view for {row['cell_id']}")
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Accepted CT cells with context</title>
<style>body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(650px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #48ff72;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px}}</style></head><body>
<h1>Accepted CT unit cells with surrounding scan context</h1>
<p>Blue is the detected cell, translucent gray is directly thresholded neighboring CT, and the
green wireframe is the exact cell boundary. The context extends {padding_voxels} voxels
({padding_voxels * voxel_um:.0f} um) where the source scan permits. No target geometry is shown.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "accepted_ct_with_context_gallery.html").write_text(document, encoding="utf-8")
    return outputs


def _cell_center_from_bounds(row: dict[str, str]) -> np.ndarray:
    """Return the detected cell center in scanner Z/Y/X coordinates.

    The saved correlation peak carries the local Z/X lattice phase. The old
    implementation discarded it and returned the partition-box midpoint,
    shifting affine extractions away from the actual cell. Scanner Y remains
    tied to the crop midpoint because the print is only one cell thick and its
    negative-Y origin is handled explicitly by the best-cut analysis.
    """

    starts = np.asarray(
        [float(row["z_start"]), float(row["y_start"]), float(row["x_start"])]
    )
    stops = np.asarray(
        [float(row["z_stop"]), float(row["y_stop"]), float(row["x_stop"])]
    )
    center = (starts + stops - 1.0) / 2.0
    for axis, field in ((0, "center_scanner_z"), (2, "center_scanner_x")):
        value = row.get(field, "")
        if value not in (None, ""):
            detected = float(value)
            if np.isfinite(detected):
                center[axis] = detected
    return center


def _neighbor_vector(
    cell_grid: dict[tuple[int, int], dict[str, str]],
    row_index: int,
    column_index: int,
    grid_axis: int,
) -> np.ndarray:
    """Estimate a local cell-to-cell vector using centered or one-sided differences."""

    key = (row_index, column_index)
    before_key = (
        (row_index - 1, column_index)
        if grid_axis == 0
        else (row_index, column_index - 1)
    )
    after_key = (
        (row_index + 1, column_index)
        if grid_axis == 0
        else (row_index, column_index + 1)
    )
    center = _cell_center_from_bounds(cell_grid[key])
    before = cell_grid.get(before_key)
    after = cell_grid.get(after_key)
    if before is not None and after is not None:
        return (
            _cell_center_from_bounds(after) - _cell_center_from_bounds(before)
        ) / 2.0
    if after is not None:
        return _cell_center_from_bounds(after) - center
    if before is not None:
        return center - _cell_center_from_bounds(before)
    raise ValueError(f"Cannot estimate grid axis {grid_axis} at cell {key}")


def _local_affine_frame(
    cell_grid: dict[tuple[int, int], dict[str, str]],
    row: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Estimate the first-order local lattice transform in scanner Z/Y/X."""

    row_index = int(row["row"])
    column_index = int(row["column"])
    center = _cell_center_from_bounds(row)
    longitudinal = _neighbor_vector(cell_grid, row_index, column_index, 0)
    transverse = _neighbor_vector(cell_grid, row_index, column_index, 1)

    # Only one unit cell exists through scanner Y, so infer that axis as the
    # normal of the two measured in-plane lattice directions.
    normal = np.cross(longitudinal, transverse)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-8:
        raise ValueError(f"Degenerate local frame at {row['cell_id']}")
    if float(np.dot(normal, np.asarray((0.0, 1.0, 0.0)))) < 0.0:
        normal *= -1.0
    through_pitch = float(int(row["y_stop"]) - int(row["y_start"]))
    through = normal / normal_norm * through_pitch

    longitudinal_pitch = float(np.linalg.norm(longitudinal))
    transverse_pitch = float(np.linalg.norm(transverse))
    cosine = float(
        np.clip(
            np.dot(longitudinal, transverse)
            / (longitudinal_pitch * transverse_pitch),
            -1.0,
            1.0,
        )
    )
    included_angle = float(np.degrees(np.arccos(cosine)))
    metrics = {
        "longitudinal_pitch_voxels": longitudinal_pitch,
        "through_pitch_voxels": through_pitch,
        "transverse_pitch_voxels": transverse_pitch,
        "longitudinal_tilt_deg": float(
            np.degrees(np.arctan2(longitudinal[2], longitudinal[0]))
        ),
        "transverse_tilt_deg": float(
            np.degrees(np.arctan2(transverse[0], transverse[2]))
        ),
        "in_plane_angle_deg": included_angle,
        "in_plane_shear_from_90_deg": 90.0 - included_angle,
    }
    # Columns are the canonical longitudinal, through-thickness, and
    # transverse unit-cell axes, expressed in scanner Z/Y/X voxels.
    basis = np.column_stack((longitudinal, through, transverse))
    return center, basis, metrics


def _sample_local_affine_context(
    ct: np.ndarray,
    center_zyx: np.ndarray,
    basis_zyx: np.ndarray,
    padding_voxels: int,
    through_padding_voxels: int | None = None,
) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    """Resample CT in a cell-aligned affine frame, retaining padded context."""

    cell_shape = np.maximum(8, np.rint(np.linalg.norm(basis_zyx, axis=0)).astype(int))
    # The scan is only slightly thicker than one cell in Y, so modest Y
    # padding avoids sampling a large constant-valued slab outside the scan.
    through_padding = (
        min(3, padding_voxels)
        if through_padding_voxels is None
        else through_padding_voxels
    )
    if through_padding < 0:
        raise ValueError("through_padding_voxels cannot be negative")
    padding = np.asarray((padding_voxels, through_padding, padding_voxels))
    output_shape = cell_shape + 2 * padding
    local_coordinates = []
    for size, pad, count in zip(cell_shape, padding, output_shape):
        local_coordinates.append(
            (np.arange(count, dtype=float) - (pad + (size - 1.0) / 2.0)) / size
        )
    longitudinal, through, transverse = np.meshgrid(
        local_coordinates[0],
        local_coordinates[1],
        local_coordinates[2],
        indexing="ij",
    )
    scanner_coordinates = (
        center_zyx[:, None, None, None]
        + basis_zyx[:, 0, None, None, None] * longitudinal
        + basis_zyx[:, 1, None, None, None] * through
        + basis_zyx[:, 2, None, None, None] * transverse
    )
    sampled = ndimage.map_coordinates(
        ct.astype(np.float32, copy=False),
        scanner_coordinates,
        order=1,
        mode="constant",
        cval=float(np.min(ct)),
        prefilter=False,
    )
    cell_slices = tuple(
        slice(int(pad), int(pad + size)) for pad, size in zip(padding, cell_shape)
    )
    return sampled, cell_slices


def save_affine_context_isometric_figure(
    destination: Path,
    context_mask: np.ndarray,
    cell_slices: tuple[slice, slice, slice],
    row: dict[str, str],
    threshold: float,
    voxel_um: float,
    metrics: dict[str, float],
) -> None:
    """Render a locally affine-aligned cell and its surrounding raw CT context."""

    cell_mask = np.zeros_like(context_mask)
    cell_mask[cell_slices] = context_mask[cell_slices]
    context_vertices, context_faces = _closed_surface_mesh(context_mask, voxel_um)
    cell_vertices, cell_faces = _closed_surface_mesh(cell_mask, voxel_um)
    context_display = context_vertices[:, [2, 1, 0]]
    cell_display = cell_vertices[:, [2, 1, 0]]
    cell_colors = _lit_mesh_colors(cell_display, cell_faces)

    context_center = (np.asarray(context_mask.shape, dtype=float) - 1.0) / 2.0
    starts = np.asarray([part.start for part in cell_slices], dtype=float)
    stops = np.asarray([part.stop for part in cell_slices], dtype=float)
    box_low = (starts - 0.5 - context_center) * voxel_um
    box_high = (stops - 0.5 - context_center) * voxel_um

    figure = plt.figure(figsize=(15, 7.5), constrained_layout=True)
    for panel, azimuth in enumerate((-45, 135), 1):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        surrounding = Poly3DCollection(
            context_display[context_faces],
            facecolors="#555a61",
            edgecolors="none",
            linewidths=0,
            alpha=0.50,
        )
        cell = Poly3DCollection(
            cell_display[cell_faces],
            facecolors=cell_colors,
            edgecolors="none",
            linewidths=0,
            alpha=1.0,
        )
        axis.add_collection3d(surrounding)
        axis.add_collection3d(cell)
        _draw_3d_box(axis, box_low, box_high)
        _set_equal_3d_limits(axis, (context_vertices,))
        axis.set_proj_type("ortho")
        axis.view_init(elev=35.264, azim=azimuth)
        axis.set_xlabel("local transverse (um)", labelpad=8)
        axis.set_ylabel("local through-thickness (um)", labelpad=8)
        axis.set_zlabel("local longitudinal (um)", labelpad=8)
        axis.set_title("Front isometric" if panel == 1 else "Opposite isometric", pad=14)
        axis.grid(True, alpha=0.25)
    figure.suptitle(
        f"{row['cell_id']} - local affine-aligned extraction\n"
        f"green=cell boundary; dark gray=context; threshold={threshold:.1f}; "
        f"longitudinal tilt={metrics['longitudinal_tilt_deg']:+.2f} deg; "
        f"shear={metrics['in_plane_shear_from_90_deg']:+.2f} deg",
        fontsize=14,
    )
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_accepted_affine_context_figures(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    padding_voxels: int = 12,
) -> list[Path]:
    """Extract accepted cells in locally rotated/scaled/sheared lattice frames."""

    cell_csv = output_root / "unitcell_surface_deviation_summary.csv"
    if not cell_csv.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {cell_csv}")
    with cell_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    accepted = [
        row
        for row in rows
        if row["status"] == "accepted"
        or (include_review and row["status"] == "review")
    ]
    if not accepted:
        raise RuntimeError(
            "No cells matched the threshold-sweep inclusion criteria."
        )
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}

    best_thresholds: dict[str, float] = {}
    sweep_csv = output_root / "accepted_threshold_sweep_summary.csv"
    if sweep_csv.exists():
        with sweep_csv.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }

    ct, _ = load_inputs(ct_root)
    destination_root = output_root / "accepted_ct_affine_context_isometric"
    destination_root.mkdir(exist_ok=True)
    outputs: list[Path] = []
    transform_rows: list[dict[str, str | float | int]] = []
    cards = []
    for row in accepted:
        center, basis, metrics = _local_affine_frame(cell_grid, row)
        sampled, cell_slices = _sample_local_affine_context(
            ct, center, basis, padding_voxels
        )
        threshold = best_thresholds.get(row["cell_id"], float(row["threshold_raw"]))
        context_mask = mask_at_threshold(sampled, threshold)
        destination = destination_root / f"{row['cell_id']}_ct_affine_context.png"
        save_affine_context_isometric_figure(
            destination,
            context_mask,
            cell_slices,
            row,
            threshold,
            voxel_um,
            metrics,
        )
        outputs.append(destination)
        transform_row: dict[str, str | float | int] = {
            "cell_id": row["cell_id"],
            "row": int(row["row"]),
            "column": int(row["column"]),
            "center_scanner_z": center[0],
            "center_scanner_y": center[1],
            "center_scanner_x": center[2],
            "threshold_raw": threshold,
            **metrics,
        }
        for canonical_index, canonical_name in enumerate(
            ("longitudinal", "through", "transverse")
        ):
            for scanner_index, scanner_name in enumerate(("z", "y", "x")):
                transform_row[f"{canonical_name}_scanner_{scanner_name}"] = basis[
                    scanner_index, canonical_index
                ]
        transform_rows.append(transform_row)
        url = quote(destination.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{url}' target='_blank'><img src='{url}' loading='lazy' "
            f"alt='{html.escape(row['cell_id'])} affine CT context'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b> &mdash; longitudinal tilt "
            f"{metrics['longitudinal_tilt_deg']:+.2f}&deg;; shear "
            f"{metrics['in_plane_shear_from_90_deg']:+.2f}&deg;</figcaption></figure>"
        )
        print(f"Created local-affine CT context view for {row['cell_id']}")

    transform_csv = output_root / "accepted_local_affine_transforms.csv"
    if transform_rows:
        with transform_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(transform_rows[0]))
            writer.writeheader()
            writer.writerows(transform_rows)

    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Affine-aligned accepted CT cells</title>
<style>body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(650px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #48ff72;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px}}</style></head><body>
<h1>Accepted CT cells in local affine extraction frames</h1>
<p>Blue is the cell inside its locally aligned green boundary. Dark gray is directly thresholded
CT context extending {padding_voxels} voxels ({padding_voxels * voxel_um:.0f} um) in-plane.
The frame uses neighboring cell centers to estimate local rotation, pitch, and shear; it does not
synthesize missing geometry or remove non-affine deformation.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    (output_root / "accepted_ct_affine_context_gallery.html").write_text(
        document, encoding="utf-8"
    )
    return outputs


def _interactive_surface_mesh(
    mask: np.ndarray,
    voxel_um: float,
    step_size: int = 2,
) -> dict[str, list[float] | list[int]]:
    """Create a compact Plotly-compatible surface mesh for browser viewing."""

    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=(voxel_um, voxel_um, voxel_um),
        gradient_direction="descent",
        step_size=step_size,
        allow_degenerate=False,
    )
    vertices = vertices / voxel_um - 1.0
    center = (np.asarray(mask.shape, dtype=float) - 1.0) / 2.0
    vertices = (vertices - center) * voxel_um
    displayed = vertices[:, [2, 1, 0]]
    return {
        "x": np.round(displayed[:, 0], 1).tolist(),
        "y": np.round(displayed[:, 1], 1).tolist(),
        "z": np.round(displayed[:, 2], 1).tolist(),
        "i": faces[:, 0].astype(int).tolist(),
        "j": faces[:, 1].astype(int).tolist(),
        "k": faces[:, 2].astype(int).tolist(),
    }


def _interactive_box_trace(
    context_shape: tuple[int, ...],
    cell_slices: tuple[slice, slice, slice],
    voxel_um: float,
) -> dict[str, list[float | None]]:
    """Return disconnected Plotly line segments for the cell extraction box."""

    center = (np.asarray(context_shape, dtype=float) - 1.0) / 2.0
    starts = np.asarray([part.start for part in cell_slices], dtype=float)
    stops = np.asarray([part.stop for part in cell_slices], dtype=float)
    low = (starts - 0.5 - center) * voxel_um
    high = (stops - 0.5 - center) * voxel_um
    corners = np.asarray(
        [
            (z, y, x)
            for z in (low[0], high[0])
            for y in (low[1], high[1])
            for x in (low[2], high[2])
        ]
    )[:, [2, 1, 0]]
    coordinates: list[list[float | None]] = [[], [], []]
    for first in range(8):
        for second in range(first + 1, 8):
            if bin(first ^ second).count("1") == 1:
                for dimension in range(3):
                    coordinates[dimension].extend(
                        [
                            float(corners[first, dimension]),
                            float(corners[second, dimension]),
                            None,
                        ]
                    )
    return {"x": coordinates[0], "y": coordinates[1], "z": coordinates[2]}


def thickness_adaptive_score_volume(
    ct: np.ndarray,
    tape_start_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Correct scanner-Y shading and suppress the tape-dominated Y slab.

    Each pre-tape scanner-Y plane receives its own Otsu threshold. The
    threshold curve is smoothed along Y before subtraction, producing a signed
    local-contrast score. Tape voxels are invalidated rather than relabeled as
    part geometry.
    """

    if not 3 <= tape_start_y <= ct.shape[1]:
        raise ValueError(
            f"tape_start_y must be between 3 and {ct.shape[1]}, got {tape_start_y}"
        )
    smooth = ndimage.gaussian_filter(ct.astype(np.float32), 0.8)
    thresholds = []
    for y_index in range(tape_start_y):
        plane = smooth[:, y_index, :]
        low, high = np.percentile(plane, (0.5, 99.5))
        clipped = plane[(plane >= low) & (plane <= high)]
        thresholds.append(float(filters.threshold_otsu(clipped)))
    valid_thresholds = ndimage.gaussian_filter1d(
        np.asarray(thresholds, dtype=np.float32), 1.25
    )
    threshold_curve = np.empty(ct.shape[1], dtype=np.float32)
    threshold_curve[:tape_start_y] = valid_thresholds
    threshold_curve[tape_start_y:] = valid_thresholds[-1]
    score = smooth - threshold_curve[None, :, None]
    # Use a finite sentinel so affine interpolation stays stable.
    score[:, tape_start_y:, :] = -1000.0
    return score.astype(np.float32, copy=False), threshold_curve


def mask_adaptive_score(score: np.ndarray, offset: float = -2.0) -> np.ndarray:
    """Segment an adaptive contrast score with conservative 3-D cleanup."""

    mask = score >= offset
    mask = morphology.binary_closing(mask, morphology.ball(1))
    mask = morphology.remove_small_objects(mask, min_size=18)
    return np.asarray(mask, dtype=bool)


def write_binary_stl(
    destination: Path,
    vertices_xyz: np.ndarray,
    faces: np.ndarray,
    solid_name: str,
    chunk_faces: int = 250_000,
) -> None:
    """Write a triangle mesh as a memory-conscious binary STL."""

    if len(faces) > np.iinfo(np.uint32).max:
        raise ValueError("Binary STL cannot store more than 2^32-1 triangles")
    header = solid_name.encode("ascii", errors="replace")[:80].ljust(80, b" ")
    record_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    with destination.open("wb") as stream:
        stream.write(header)
        stream.write(np.asarray(len(faces), dtype="<u4").tobytes())
        for start in range(0, len(faces), chunk_faces):
            face_chunk = faces[start : start + chunk_faces]
            triangles = vertices_xyz[face_chunk].astype(np.float32, copy=False)
            first = triangles[:, 1] - triangles[:, 0]
            second = triangles[:, 2] - triangles[:, 0]
            normals = np.cross(first, second)
            normal_length = np.linalg.norm(normals, axis=1, keepdims=True)
            normals /= np.maximum(normal_length, np.finfo(np.float32).eps)
            records = np.zeros(len(face_chunk), dtype=record_dtype)
            records["normal"] = normals
            records["vertices"] = triangles
            records.tofile(stream)


def export_detected_ideal_target_stl(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    step_size: int = 1,
    repeats_zyx: tuple[int, int, int] | None = None,
) -> Path:
    """Tile the ideal unit cell to the detected grid and export a binary STL."""

    if step_size < 1:
        raise ValueError("STL marching-cubes step size must be at least 1")
    if repeats_zyx is None:
        summary_path = output_root / "unitcell_surface_deviation_summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Run CT detection first; missing {summary_path}")
        with summary_path.open(newline="", encoding="utf-8") as stream:
            detected = list(csv.DictReader(stream))
        row_count = len({int(row["row"]) for row in detected})
        column_count = len({int(row["column"]) for row in detected})
        through_count = 1
        repeats_zyx = (row_count, through_count, column_count)
        model_label = f"detected_{row_count}x{through_count}x{column_count}"
    else:
        if len(repeats_zyx) != 3 or any(count < 1 for count in repeats_zyx):
            raise ValueError("repeats_zyx must contain three positive integers")
        row_count, through_count, column_count = repeats_zyx
        model_label = (
            "single_cell"
            if repeats_zyx == (1, 1, 1)
            else f"custom_{row_count}x{through_count}x{column_count}"
        )

    _, target_path = resolve_input_paths(ct_root)
    unit_cell = np.load(target_path).astype(bool)
    tiled = np.tile(unit_cell, repeats_zyx)
    padded = np.pad(tiled.astype(np.uint8), 1)
    voxel_mm = voxel_um / 1000.0
    vertices_zyx, faces, _, _ = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=(voxel_mm, voxel_mm, voxel_mm),
        gradient_direction="descent",
        step_size=step_size,
        allow_degenerate=False,
    )
    vertices_zyx -= voxel_mm
    vertices_xyz = vertices_zyx[:, [2, 1, 0]]
    vertices_xyz -= np.min(vertices_xyz, axis=0, keepdims=True)

    quality = "full" if step_size == 1 else f"preview_step{step_size}"
    destination = output_root / f"ideal_target_{model_label}_{quality}.stl"
    write_binary_stl(
        destination,
        vertices_xyz,
        faces,
        solid_name=(
            f"ideal_target_{row_count}x{through_count}x{column_count}_"
            f"voxel_{voxel_um:g}um"
        ),
    )
    dimensions_mm = np.ptp(vertices_xyz, axis=0)
    metadata = {
        "stl": str(destination),
        "format": "binary STL",
        "coordinate_units": "millimeter",
        "source_unit_cell": str(target_path),
        "source_unit_cell_shape_zyx": list(unit_cell.shape),
        "detected_repeat_counts": {
            "local_longitudinal_rows": row_count,
            "local_through_thickness": through_count,
            "local_transverse_columns": column_count,
        },
        "numpy_tiling_repeats_zyx": list(repeats_zyx),
        "tiled_volume_shape_zyx": list(tiled.shape),
        "stl_axes_xyz": [
            "local transverse",
            "local through-thickness",
            "local longitudinal",
        ],
        "voxel_um": voxel_um,
        "marching_cubes_step_size": step_size,
        "vertices": int(len(vertices_xyz)),
        "triangles": int(len(faces)),
        "dimensions_xyz_mm": dimensions_mm.tolist(),
        "note": (
            "This is one nominal ideal target unit cell."
            if repeats_zyx == (1, 1, 1)
            else (
                f"This is the nominal ideal {row_count}x{through_count}x{column_count} "
                "target implied by all detected candidate positions, including cells "
                "later classified review/rejected."
            )
        ),
    }
    destination.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return destination


def create_accepted_interactive_3d_viewer(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    padding_voxels: int = 12,
    tape_corrected: bool = False,
    tape_start_y: int = 49,
    adaptive_offset: float = -2.0,
    slab_trimmed: bool = False,
    trusted_start_y: int = 6,
    one_sided_trim: bool = False,
    context_threshold_offset: float = -10.0,
) -> Path:
    """Build one browser-based interactive viewer for all accepted CT cells."""

    cell_csv = output_root / "unitcell_surface_deviation_summary.csv"
    if not cell_csv.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {cell_csv}")
    with cell_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    accepted = [row for row in rows if row["status"] == "accepted"]
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}

    best_thresholds: dict[str, float] = {}
    sweep_csv = output_root / "accepted_threshold_sweep_summary.csv"
    if sweep_csv.exists():
        with sweep_csv.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }

    ct, _ = load_inputs(ct_root)
    corrected_score = None
    threshold_curve = None
    corrected_root = None
    trimmed_root = None
    one_sided_root = None
    if tape_corrected:
        corrected_score, threshold_curve = thickness_adaptive_score_volume(
            ct, tape_start_y
        )
        corrected_root = output_root / "accepted_tape_corrected_cells"
        corrected_root.mkdir(exist_ok=True)
    if slab_trimmed:
        if not 0 <= trusted_start_y < tape_start_y <= ct.shape[1]:
            raise ValueError(
                "Trusted slab must satisfy 0 <= trusted_start_y < "
                f"tape_start_y <= {ct.shape[1]}"
            )
        trimmed_root = output_root / "accepted_trimmed_slab_cells"
        trimmed_root.mkdir(exist_ok=True)
    if one_sided_trim:
        if not 0 <= trusted_start_y < 52:
            raise ValueError("trusted_start_y must be between 0 and 51")
        if context_threshold_offset >= 0:
            raise ValueError("context_threshold_offset must be negative")
        one_sided_root = output_root / "accepted_one_sided_trim_cells"
        one_sided_root.mkdir(exist_ok=True)
    cells = []
    correction_rows = []
    trim_rows = []
    one_sided_rows = []
    for row in accepted:
        center, basis, metrics = _local_affine_frame(cell_grid, row)
        sampled, cell_slices = _sample_local_affine_context(
            corrected_score if corrected_score is not None else ct,
            center,
            basis,
            padding_voxels,
        )
        if tape_corrected:
            context_mask = mask_adaptive_score(sampled, adaptive_offset)
            threshold_label: str | float = f"adaptive {adaptive_offset:+.1f}"
        else:
            threshold = best_thresholds.get(
                row["cell_id"], float(row["threshold_raw"])
            )
            context_mask = mask_at_threshold(sampled, threshold)
            threshold_label = round(threshold, 1)
        relaxed_mask = None
        if one_sided_trim:
            relaxed_mask = mask_at_threshold(
                sampled, float(threshold) + context_threshold_offset
            )
        display_cell_slices = cell_slices
        if slab_trimmed:
            original_y = cell_slices[1]
            trusted_local_start = int(original_y.start + trusted_start_y)
            trusted_local_stop = int(
                original_y.start
                + min(tape_start_y, original_y.stop - original_y.start)
            )
            context_mask[:, :trusted_local_start, :] = False
            context_mask[:, trusted_local_stop:, :] = False
            display_cell_slices = (
                cell_slices[0],
                slice(trusted_local_start, trusted_local_stop),
                cell_slices[2],
            )
        elif one_sided_trim:
            original_y = cell_slices[1]
            display_cell_slices = (
                cell_slices[0],
                slice(int(original_y.start + trusted_start_y), int(original_y.stop)),
                cell_slices[2],
            )
        cell_mask = np.zeros_like(context_mask)
        cell_mask[display_cell_slices] = context_mask[display_cell_slices]
        if one_sided_trim and relaxed_mask is not None:
            # Gray includes all relaxed-threshold candidates not already blue,
            # including candidates inside the selected cell and trimmed slab.
            context_only_mask = relaxed_mask & ~cell_mask
        else:
            context_only_mask = context_mask.copy()
            context_only_mask[display_cell_slices] = False
        cell_only = cell_mask[display_cell_slices]
        if tape_corrected and corrected_root is not None:
            components, component_count = ndimage.label(
                cell_only, structure=np.ones((3, 3, 3), dtype=np.uint8)
            )
            component_sizes = np.bincount(components.ravel())[1:]
            largest_fraction = (
                float(np.max(component_sizes) / np.count_nonzero(cell_only))
                if len(component_sizes) and np.any(cell_only)
                else 0.0
            )
            negative_count = min(5, cell_only.shape[1])
            valid_stop = min(tape_start_y, cell_only.shape[1])
            positive_start = max(0, valid_stop - 5)
            correction_rows.append(
                {
                    "cell_id": row["cell_id"],
                    "tape_start_scanner_y": tape_start_y,
                    "adaptive_offset": adaptive_offset,
                    "material_fraction_valid_y": float(
                        np.mean(cell_only[:, :valid_stop, :])
                    ),
                    "negative_5_slice_fraction": float(
                        np.mean(cell_only[:, :negative_count, :])
                    ),
                    "positive_valid_5_slice_fraction": float(
                        np.mean(cell_only[:, positive_start:valid_stop, :])
                    ),
                    "components": int(component_count),
                    "largest_component_fraction": largest_fraction,
                }
            )
            np.savez_compressed(
                corrected_root / f"{row['cell_id']}_tape_corrected.npz",
                mask=cell_only.astype(np.uint8),
                center_scanner_zyx=center,
                basis_scanner_zyx=basis,
                voxel_um=np.asarray(voxel_um),
                tape_start_scanner_y=np.asarray(tape_start_y),
                adaptive_offset=np.asarray(adaptive_offset),
            )
        if slab_trimmed and trimmed_root is not None:
            components, component_count = ndimage.label(
                cell_only, structure=np.ones((3, 3, 3), dtype=np.uint8)
            )
            component_sizes = np.bincount(components.ravel())[1:]
            largest_fraction = (
                float(np.max(component_sizes) / np.count_nonzero(cell_only))
                if len(component_sizes) and np.any(cell_only)
                else 0.0
            )
            trim_rows.append(
                {
                    "cell_id": row["cell_id"],
                    "trusted_scanner_y_start": trusted_start_y,
                    "trusted_scanner_y_stop": tape_start_y,
                    "removed_negative_voxels": trusted_start_y,
                    "removed_positive_source_voxels": ct.shape[1] - tape_start_y,
                    "trusted_thickness_voxels": tape_start_y - trusted_start_y,
                    "trusted_thickness_um": (tape_start_y - trusted_start_y)
                    * voxel_um,
                    "threshold_raw": threshold_label,
                    "material_fraction": float(np.mean(cell_only)),
                    "components": int(component_count),
                    "largest_component_fraction": largest_fraction,
                }
            )
            np.savez_compressed(
                trimmed_root / f"{row['cell_id']}_trimmed_slab.npz",
                mask=cell_only.astype(np.uint8),
                center_scanner_zyx=center,
                basis_scanner_zyx=basis,
                voxel_um=np.asarray(voxel_um),
                trusted_scanner_y_start=np.asarray(trusted_start_y),
                trusted_scanner_y_stop=np.asarray(tape_start_y),
            )
        if one_sided_trim and one_sided_root is not None and relaxed_mask is not None:
            components, component_count = ndimage.label(
                cell_only, structure=np.ones((3, 3, 3), dtype=np.uint8)
            )
            component_sizes = np.bincount(components.ravel())[1:]
            largest_fraction = (
                float(np.max(component_sizes) / np.count_nonzero(cell_only))
                if len(component_sizes) and np.any(cell_only)
                else 0.0
            )
            original_y = cell_slices[1]
            problem_slices = (
                cell_slices[0],
                slice(
                    int(original_y.start),
                    int(original_y.start + trusted_start_y),
                ),
                cell_slices[2],
            )
            relaxed_additions = relaxed_mask & ~context_mask
            one_sided_rows.append(
                {
                    "cell_id": row["cell_id"],
                    "trusted_scanner_y_start": trusted_start_y,
                    "trusted_scanner_y_stop": int(
                        original_y.stop - original_y.start
                    ),
                    "removed_problematic_voxels": trusted_start_y,
                    "removed_nonproblematic_voxels": 0,
                    "trusted_thickness_voxels": cell_only.shape[1],
                    "trusted_thickness_um": cell_only.shape[1] * voxel_um,
                    "blue_threshold_raw": float(threshold),
                    "gray_context_threshold_raw": float(threshold)
                    + context_threshold_offset,
                    "problem_slab_blue_fraction": float(
                        np.mean(context_mask[problem_slices])
                    ),
                    "problem_slab_relaxed_fraction": float(
                        np.mean(relaxed_mask[problem_slices])
                    ),
                    "relaxed_additional_fraction_in_trusted_cell": float(
                        np.mean(relaxed_additions[display_cell_slices])
                    ),
                    "components": int(component_count),
                    "largest_component_fraction": largest_fraction,
                }
            )
            np.savez_compressed(
                one_sided_root / f"{row['cell_id']}_one_sided_trim.npz",
                mask=cell_only.astype(np.uint8),
                relaxed_additional_mask=relaxed_additions[cell_slices].astype(np.uint8),
                center_scanner_zyx=center,
                basis_scanner_zyx=basis,
                voxel_um=np.asarray(voxel_um),
                trusted_scanner_y_start=np.asarray(trusted_start_y),
                blue_threshold_raw=np.asarray(float(threshold)),
                gray_context_threshold_raw=np.asarray(
                    float(threshold) + context_threshold_offset
                ),
            )
        cells.append(
            {
                "id": row["cell_id"],
                "threshold": threshold_label,
                "context_threshold": (
                    round(float(threshold) + context_threshold_offset, 1)
                    if one_sided_trim
                    else None
                ),
                "tilt": round(metrics["longitudinal_tilt_deg"], 3),
                "shear": round(metrics["in_plane_shear_from_90_deg"], 3),
                "longitudinal_pitch": round(
                    metrics["longitudinal_pitch_voxels"] * voxel_um, 1
                ),
                "transverse_pitch": round(
                    metrics["transverse_pitch_voxels"] * voxel_um, 1
                ),
                "cell": _interactive_surface_mesh(cell_mask, voxel_um),
                "context": _interactive_surface_mesh(context_only_mask, voxel_um),
                "box": _interactive_box_trace(
                    context_mask.shape, display_cell_slices, voxel_um
                ),
            }
        )
        method = (
            "one-sided-trim with relaxed context"
            if one_sided_trim
            else "trimmed-slab"
            if slab_trimmed
            else "tape-corrected"
            if tape_corrected
            else "original"
        )
        print(f"Prepared {method} interactive 3-D mesh for {row['cell_id']}")

    if tape_corrected and correction_rows and threshold_curve is not None:
        correction_csv = output_root / "accepted_tape_correction_summary.csv"
        with correction_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(correction_rows[0]))
            writer.writeheader()
            writer.writerows(correction_rows)
        correction_metadata = {
            "source": str(resolve_input_paths(ct_root)[0]),
            "method": "per-scanner-Y Otsu curve smoothed with Gaussian sigma 1.25",
            "tape_start_scanner_y": tape_start_y,
            "adaptive_offset": adaptive_offset,
            "threshold_curve_raw_intensity": threshold_curve.tolist(),
            "important_limitation": (
                "Tape voxels are excluded and no missing geometry is synthesized. "
                "Features outside the source CT boundary cannot be recovered."
            ),
        }
        (output_root / "accepted_tape_correction_metadata.json").write_text(
            json.dumps(correction_metadata, indent=2), encoding="utf-8"
        )
    if slab_trimmed and trim_rows:
        trim_csv = output_root / "accepted_trimmed_slab_summary.csv"
        with trim_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trim_rows[0]))
            writer.writeheader()
            writer.writerows(trim_rows)
        trim_metadata = {
            "source": str(resolve_input_paths(ct_root)[0]),
            "method": "hard trusted-slab trim after original best-threshold segmentation",
            "trusted_scanner_y_interval": [trusted_start_y, tape_start_y],
            "removed_negative_voxels": trusted_start_y,
            "removed_positive_source_voxels": ct.shape[1] - tape_start_y,
            "trusted_thickness_voxels": tape_start_y - trusted_start_y,
            "trusted_thickness_um": (tape_start_y - trusted_start_y) * voxel_um,
            "important_limitation": (
                "The cut planes are visualization/extraction boundaries, not measured part "
                "surfaces, and must be excluded from surface-deviation statistics."
            ),
        }
        (output_root / "accepted_trimmed_slab_metadata.json").write_text(
            json.dumps(trim_metadata, indent=2), encoding="utf-8"
        )
    if one_sided_trim and one_sided_rows:
        one_sided_csv = output_root / "accepted_one_sided_relaxed_summary.csv"
        with one_sided_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(one_sided_rows[0]))
            writer.writeheader()
            writer.writerows(one_sided_rows)
        one_sided_metadata = {
            "source": str(resolve_input_paths(ct_root)[0]),
            "method": (
                "one-sided negative-Y trim at the original best threshold; "
                "relaxed threshold shown only as gray diagnostic context"
            ),
            "trusted_scanner_y_interval": [trusted_start_y, 52],
            "removed_problematic_negative_voxels": trusted_start_y,
            "removed_nonproblematic_positive_voxels": 0,
            "gray_context_threshold_offset_raw": context_threshold_offset,
            "important_limitation": (
                "Gray relaxed-threshold voxels are diagnostic candidates, not accepted "
                "measurement geometry. The negative cut plane is not a measured surface."
            ),
        }
        (output_root / "accepted_one_sided_relaxed_metadata.json").write_text(
            json.dumps(one_sided_metadata, indent=2), encoding="utf-8"
        )

    cell_json = json.dumps(cells, separators=(",", ":"))
    if one_sided_trim:
        destination = output_root / "accepted_ct_one_sided_relaxed_context_3d.html"
        viewer_heading = "One-sided-trim CT cells with relaxed context"
        viewer_note = (
            f"Blue: accepted threshold, Y[{trusted_start_y}:52]; gray: "
            f"threshold relaxed by {abs(context_threshold_offset):.1f} counts"
        )
        context_trace_name = "Relaxed-threshold candidates/context"
        context_control_label = "Gray relaxed candidates"
    elif slab_trimmed:
        destination = output_root / "accepted_ct_trimmed_slab_interactive_3d.html"
        viewer_heading = "Trusted-slab accepted CT cells"
        viewer_note = (
            f"Only scanner Y[{trusted_start_y}:{tape_start_y}] retained "
            f"({(tape_start_y - trusted_start_y) * voxel_um:.0f} um thick)"
        )
        context_trace_name = "CT context"
        context_control_label = "Dark-gray context"
    elif tape_corrected:
        destination = output_root / "accepted_ct_tape_corrected_interactive_3d.html"
        viewer_heading = "Tape-corrected accepted CT cells"
        viewer_note = (
            f"Scanner Y >= {tape_start_y} excluded as tape/unknown; "
            f"adaptive offset {adaptive_offset:+.1f}"
        )
        context_trace_name = "CT context"
        context_control_label = "Dark-gray context"
    else:
        destination = output_root / "accepted_ct_interactive_3d.html"
        viewer_heading = "Accepted CT cells - interactive local-affine view"
        viewer_note = "Original best-threshold segmentation"
        context_trace_name = "CT context"
        context_control_label = "Dark-gray context"
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interactive accepted CT unit cells</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{{height:100%;margin:0;background:#11151a;color:#edf2f7;font:15px Arial,sans-serif}}
body{{display:grid;grid-template-rows:auto 1fr;overflow:hidden}}
header{{display:flex;flex-wrap:wrap;align-items:center;gap:16px;padding:12px 18px;background:#20262d;
border-bottom:1px solid #46515d;box-shadow:0 2px 10px #0008;z-index:2}}
h1{{font-size:19px;margin:0 14px 0 0}}label{{display:flex;align-items:center;gap:6px}}
select{{background:#111820;color:#fff;border:1px solid #6a7784;border-radius:5px;padding:6px 10px}}
input{{accent-color:#24d976}}#meta{{margin-left:auto;color:#cbd5df;font-family:Consolas,monospace}}
input[type=range]{{width:110px}}#cellOpacityValue{{min-width:34px;color:#cbd5df}}
#viewer{{width:100%;height:100%}}.help{{color:#aebac5;font-size:13px}}
</style></head><body>
<header><h1>{html.escape(viewer_heading)}</h1>
<label>Cell <select id="cellSelect"></select></label>
<label><input id="showCell" type="checkbox" checked> Blue cell</label>
<label>Cell opacity <input id="cellOpacity" type="range" min="0.15" max="1" step="0.05" value="0.55">
<span id="cellOpacityValue">55%</span></label>
<label><input id="showContext" type="checkbox" checked> {html.escape(context_control_label)}</label>
<label>Gray opacity <input id="contextOpacity" type="range" min="0.05" max="0.8" step="0.05" value="0.35">
<span id="contextOpacityValue">35%</span></label>
<label><input id="showBox" type="checkbox" checked> Green boundary</label>
<span class="help">{html.escape(viewer_note)} | Drag: rotate · wheel: zoom · Shift+drag: pan</span>
<span id="meta"></span></header><div id="viewer"></div>
<script>
const cells={cell_json};
const selector=document.getElementById('cellSelect');
cells.forEach((cell,index)=>{{const option=document.createElement('option');option.value=index;
option.textContent=cell.id;selector.appendChild(option);}});
const mesh=(geometry,name,color,opacity)=>({{type:'mesh3d',...geometry,name,color,opacity,
flatshading:true,hoverinfo:'name',lighting:{{ambient:.55,diffuse:.75,specular:.25,roughness:.7}},
lightposition:{{x:-1000,y:-1500,z:2500}}}});
function render(){{
 const cell=cells[Number(selector.value)||0], traces=[];
 const cellOpacity=Number(document.getElementById('cellOpacity').value);
 const contextOpacity=Number(document.getElementById('contextOpacity').value);
 document.getElementById('cellOpacityValue').textContent=`${{Math.round(cellOpacity*100)}}%`;
 document.getElementById('contextOpacityValue').textContent=`${{Math.round(contextOpacity*100)}}%`;
 if(document.getElementById('showContext').checked) traces.push(mesh(cell.context,{json.dumps(context_trace_name)},'#59616a',contextOpacity));
 if(document.getElementById('showCell').checked) traces.push(mesh(cell.cell,'Selected CT cell','#208fbd',cellOpacity));
 if(document.getElementById('showBox').checked) traces.push({{type:'scatter3d',mode:'lines',...cell.box,
   name:'Affine extraction boundary',line:{{color:'#20e878',width:7}},hoverinfo:'skip'}});
 const thresholdText=cell.context_threshold===null ? `T ${{cell.threshold}}` : `blue T ${{cell.threshold}} · gray T ${{cell.context_threshold}}`;
 document.getElementById('meta').textContent=`${{thresholdText}} · tilt ${{cell.tilt>=0?'+':''}}${{cell.tilt}}° · shear ${{cell.shear>=0?'+':''}}${{cell.shear}}°`;
 const layout={{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#e7edf3'}},margin:{{l:0,r:0,t:8,b:0}},
   showlegend:true,legend:{{x:.01,y:.99,bgcolor:'#111820cc'}},uirevision:cell.id,
   scene:{{aspectmode:'data',dragmode:'orbit',camera:{{projection:{{type:'orthographic'}},eye:{{x:1.55,y:1.55,z:1.25}}}},
   xaxis:{{title:'local transverse (µm)',gridcolor:'#46515d',zerolinecolor:'#718096'}},
   yaxis:{{title:'local through-thickness (µm)',gridcolor:'#46515d',zerolinecolor:'#718096'}},
   zaxis:{{title:'local longitudinal (µm)',gridcolor:'#46515d',zerolinecolor:'#718096'}}}}}};
 Plotly.react('viewer',traces,layout,{{responsive:true,displaylogo:false,scrollZoom:true}});
}}
selector.addEventListener('change',render);
['showCell','showContext','showBox'].forEach(id=>document.getElementById(id).addEventListener('change',render));
document.getElementById('cellOpacity').addEventListener('input',render);
document.getElementById('contextOpacity').addEventListener('input',render);
render();
</script></body></html>"""
    destination.write_text(document, encoding="utf-8")
    return destination


def create_best_cut_fit_context_viewer(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    padding_voxels: int = 12,
    valid_y_stop: int = 49,
    tolerance_voxels: float = 2.0,
) -> Path:
    """Show each best-cut CT slab, its full-target fit, and four-face context.

    The context is padded only along the local longitudinal and transverse axes.
    The through-thickness axis receives no padding, so gray geometry cannot be
    mistaken for evidence beyond either thickness face.
    """

    _assert_analysis_provenance(ct_root, output_root)
    summary_path = output_root / "unitcell_surface_deviation_summary.csv"
    recommendation_path = output_root / "beginning_thickness_cut_recommendations.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run the CT analysis first; missing {summary_path}")
    if not recommendation_path.exists():
        raise FileNotFoundError(
            "Run --beginning-thickness-cut-sweep first; missing "
            f"{recommendation_path}"
        )
    if not _artifact_is_current(recommendation_path, summary_path):
        raise ValueError(
            f"{recommendation_path.name} predates the current cell extraction. "
            "Rerun --beginning-thickness-cut-sweep before building fit galleries."
        )
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    final_accepted_ids = _resolve_final_accepted_ids(rows, output_root)
    accepted = [row for row in rows if row["cell_id"] in final_accepted_ids]
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}
    with recommendation_path.open(newline="", encoding="utf-8") as stream:
        best_cuts = {
            row["cell_id"]: int(row["best_fit_cut_voxels"])
            for row in csv.DictReader(stream)
        }
    reassessment_path = output_root / "updated_best_cut_reassessment.csv"
    reassessment_rows: dict[str, dict[str, str]] = {}
    if _artifact_is_current(reassessment_path, summary_path):
        with reassessment_path.open(newline="", encoding="utf-8") as stream:
            reassessment_rows = {
                row["cell_id"]: row for row in csv.DictReader(stream)
            }
        best_cuts.update(
            {
                cell_id: int(float(row["best_cut_voxels"]))
                for cell_id, row in reassessment_rows.items()
                if cell_id in final_accepted_ids
            }
        )
    missing_cuts = [row["cell_id"] for row in accepted if row["cell_id"] not in best_cuts]
    if missing_cuts:
        raise ValueError(f"Missing best-cut recommendations for: {', '.join(missing_cuts)}")

    best_thresholds: dict[str, float] = {}
    sweep_path = output_root / "accepted_threshold_sweep_summary.csv"
    if _artifact_is_current(sweep_path, summary_path):
        with sweep_path.open(newline="", encoding="utf-8") as stream:
            best_thresholds = {
                row["cell_id"]: float(row["best_balanced_threshold_raw"])
                for row in csv.DictReader(stream)
            }
    best_thresholds.update(
        {
            cell_id: float(row["best_threshold_raw"])
            for cell_id, row in reassessment_rows.items()
            if cell_id in final_accepted_ids
        }
    )

    ct, target = load_inputs(ct_root)
    artifact_root = output_root / "best_cut_fit_context_cells"
    artifact_root.mkdir(parents=True, exist_ok=True)
    cells = []
    fit_rows: list[dict[str, float | int | str]] = []

    for row in accepted:
        cell_id = row["cell_id"]
        center, basis, frame_metrics = _local_affine_frame(cell_grid, row)
        sampled, cell_slices = _sample_local_affine_context(
            ct,
            center,
            basis,
            padding_voxels,
            through_padding_voxels=0,
        )
        threshold = best_thresholds.get(cell_id, float(row["threshold_raw"]))
        segmented = mask_at_threshold(sampled, threshold)
        unpadded_measured = segmented[cell_slices].copy()
        cut = best_cuts[cell_id]
        retained_stop = min(valid_y_stop, unpadded_measured.shape[1])
        if not 0 <= cut < retained_stop:
            raise ValueError(
                f"Invalid retained thickness for {cell_id}: cut={cut}, stop={retained_stop}"
            )

        measured_for_fit = unpadded_measured.copy()
        measured_for_fit[:, :cut, :] = False
        measured_for_fit[:, retained_stop:, :] = False
        target_for_fit = _resize_mask(target, unpadded_measured.shape) >= 0.5
        target_for_fit[:, :cut, :] = False
        target_for_fit[:, retained_stop:, :] = False
        aligned_target, shift = translated_target_for_mask(
            target_for_fit,
            measured_for_fit,
            max_shift=UNIT_CELL_PHASE_SEARCH_VOXELS,
            locked_axes=(1,),
            periodic_axes=(0, 2),
        )
        # Shifting must not repopulate either excluded thickness slab.
        aligned_target[:, :cut, :] = False
        aligned_target[:, retained_stop:, :] = False

        exact = binary_overlap_metrics(measured_for_fit, aligned_target)
        tolerant = tolerant_binary_metrics(
            measured_for_fit,
            aligned_target,
            tolerance_voxels=tolerance_voxels,
        )
        retained_slices = (
            cell_slices[0],
            slice(int(cell_slices[1].start + cut), int(cell_slices[1].start + retained_stop)),
            cell_slices[2],
        )
        cell_mask = np.zeros_like(segmented)
        cell_mask[retained_slices] = segmented[retained_slices]
        target_mask = np.zeros_like(segmented)
        target_mask[cell_slices] = aligned_target

        # Keep gray CT only beyond the +/-longitudinal and +/-transverse faces.
        # Its Y interval exactly matches the retained slab; there is deliberately
        # no gray context beyond either through-thickness face.
        context_mask = segmented.copy()
        context_mask[:, : retained_slices[1].start, :] = False
        context_mask[:, retained_slices[1].stop :, :] = False
        context_mask[retained_slices] = False

        fit_row: dict[str, float | int | str] = {
            "cell_id": cell_id,
            "best_cut_voxels": cut,
            "best_cut_um": cut * voxel_um,
            "retained_y_stop": retained_stop,
            "retained_thickness_voxels": retained_stop - cut,
            "retained_thickness_um": (retained_stop - cut) * voxel_um,
            "threshold_raw": threshold,
            "translation_longitudinal_voxels": int(shift[0]),
            "translation_through_thickness_voxels": int(shift[1]),
            "translation_transverse_voxels": int(shift[2]),
            **exact,
            **tolerant,
        }
        fit_rows.append(fit_row)
        np.savez_compressed(
            artifact_root / f"{cell_id}_best_cut_fit_context.npz",
            retained_ct_mask=cell_mask.astype(np.uint8),
            fitted_target_mask=target_mask.astype(np.uint8),
            four_face_context_mask=context_mask.astype(np.uint8),
            center_scanner_zyx=center,
            basis_scanner_zyx=basis,
            best_cut_voxels=np.asarray(cut),
            retained_y_stop=np.asarray(retained_stop),
            threshold_raw=np.asarray(threshold),
            translation_local_zyx=shift,
            voxel_um=np.asarray(voxel_um),
        )
        cells.append(
            {
                "id": cell_id,
                "cut": cut,
                "cut_um": round(cut * voxel_um, 1),
                "retained": retained_stop - cut,
                "retained_um": round((retained_stop - cut) * voxel_um, 1),
                "threshold": round(threshold, 1),
                "dice": round(float(exact["dice"]), 4),
                "f1": round(float(tolerant["tolerant_f1"]), 4),
                "shift": shift.astype(int).tolist(),
                "tilt": round(frame_metrics["longitudinal_tilt_deg"], 3),
                "shear": round(frame_metrics["in_plane_shear_from_90_deg"], 3),
                "cell": _interactive_surface_mesh(cell_mask, voxel_um),
                "target": _interactive_surface_mesh(target_mask, voxel_um),
                "context": _interactive_surface_mesh(context_mask, voxel_um),
                "box": _interactive_box_trace(segmented.shape, retained_slices, voxel_um),
            }
        )
        print(
            f"Prepared best-cut fit/context for {cell_id}: Y[{cut}:{retained_stop}], "
            f"tolerant F1={float(tolerant['tolerant_f1']):.3f}"
        )

    fit_csv = output_root / "best_cut_fit_context_summary.csv"
    with fit_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fit_rows[0]))
        writer.writeheader()
        writer.writerows(fit_rows)
    metadata = {
        "source": str(resolve_input_paths(ct_root)[0]),
        "target": str(resolve_input_paths(ct_root)[1]),
        "model_hypothesis": "full nominal unit cell cropped to the retained CT thickness slab",
        "cut_selection": (
            "Anchor cells use beginning_thickness_cut_recommendations.csv; "
            "newly accepted cells use updated_best_cut_reassessment.csv."
        ),
        "retained_local_through_thickness_interval_per_cell": "[best_fit_cut_voxels, valid_y_stop)",
        "valid_y_stop": valid_y_stop,
        "side_context_padding_voxels": padding_voxels,
        "side_context_padding_um": padding_voxels * voxel_um,
        "through_thickness_context_padding_voxels": 0,
        "context_faces": [
            "negative local longitudinal",
            "positive local longitudinal",
            "negative local transverse",
            "positive local transverse",
        ],
        "segmentation": "per-cell best balanced raw threshold",
        "fit": "integer translation after jointly removing CT and target outside the retained slab",
        "tolerant_fit_radius_voxels": tolerance_voxels,
        "tolerant_fit_radius_um": tolerance_voxels * voxel_um,
        "important_limitation": (
            "The two thickness cut planes are artificial data-selection boundaries, not "
            "measured surfaces. Gray side context diagnoses extraction-face truncation but "
            "is not included in the cell fit. Missing CT features cannot be synthesized."
        ),
    }
    (output_root / "best_cut_fit_context_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    cell_json = json.dumps(cells, separators=(",", ":"))
    destination = output_root / "best_cut_fit_context_interactive_3d.html"
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Best-cut CT unit-cell fits with four-face context</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
html,body{{height:100%;margin:0;background:#11151a;color:#edf2f7;font:15px Arial,sans-serif}}
body{{display:grid;grid-template-rows:auto 1fr;overflow:hidden}}
header{{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:11px 16px;background:#20262d;
border-bottom:1px solid #46515d;box-shadow:0 2px 10px #0008;z-index:2}}
h1{{font-size:18px;margin:0 12px 0 0}}label{{display:flex;align-items:center;gap:5px}}
select{{background:#111820;color:#fff;border:1px solid #6a7784;border-radius:5px;padding:6px 10px}}
input{{accent-color:#24d976}}input[type=range]{{width:90px}}.value{{min-width:34px;color:#cbd5df}}
#meta{{width:100%;color:#cbd5df;font-family:Consolas,monospace;font-size:13px}}
#viewer{{width:100%;height:100%}}.help{{color:#aebac5;font-size:13px}}
</style></head><body><header>
<h1>Best-cut CT fit + four-face context</h1>
<label>Cell <select id="cellSelect"></select></label>
<label><input id="showCell" type="checkbox" checked> Blue retained CT</label>
<label>blue <input id="cellOpacity" type="range" min="0.1" max="1" step="0.05" value="0.45"><span id="cellOpacityValue" class="value">45%</span></label>
<label><input id="showTarget" type="checkbox" checked> Orange fitted ideal</label>
<label>orange <input id="targetOpacity" type="range" min="0.1" max="1" step="0.05" value="0.35"><span id="targetOpacityValue" class="value">35%</span></label>
<label><input id="showContext" type="checkbox" checked> Gray four-face CT context</label>
<label>gray <input id="contextOpacity" type="range" min="0.05" max="0.8" step="0.05" value="0.28"><span id="contextOpacityValue" class="value">28%</span></label>
<label><input id="showBox" type="checkbox" checked> Green retained boundary</label>
<span class="help">Context: +/- longitudinal and +/- transverse only; none beyond thickness faces. Drag: rotate; wheel: zoom.</span>
<span id="meta"></span></header><div id="viewer"></div>
<script>
const cells={cell_json};
const selector=document.getElementById('cellSelect');
cells.forEach((cell,index)=>{{const option=document.createElement('option');option.value=index;option.textContent=cell.id;selector.appendChild(option);}});
const mesh=(geometry,name,color,opacity)=>({{type:'mesh3d',...geometry,name,color,opacity,flatshading:true,
 hoverinfo:'name',lighting:{{ambient:.55,diffuse:.75,specular:.25,roughness:.7}},lightposition:{{x:-1000,y:-1500,z:2500}}}});
function render(){{
 const cell=cells[Number(selector.value)||0],traces=[];
 const blue=Number(document.getElementById('cellOpacity').value);
 const orange=Number(document.getElementById('targetOpacity').value);
 const gray=Number(document.getElementById('contextOpacity').value);
 document.getElementById('cellOpacityValue').textContent=`${{Math.round(blue*100)}}%`;
 document.getElementById('targetOpacityValue').textContent=`${{Math.round(orange*100)}}%`;
 document.getElementById('contextOpacityValue').textContent=`${{Math.round(gray*100)}}%`;
 if(document.getElementById('showContext').checked) traces.push(mesh(cell.context,'CT beyond four side faces','#5c6670',gray));
 if(document.getElementById('showTarget').checked) traces.push(mesh(cell.target,'Fitted full ideal target (retained slab)','#f39c34',orange));
 if(document.getElementById('showCell').checked) traces.push(mesh(cell.cell,'Retained CT cell','#1597c5',blue));
 if(document.getElementById('showBox').checked) traces.push({{type:'scatter3d',mode:'lines',...cell.box,
   name:'Retained extraction boundary',line:{{color:'#25ee78',width:7}},hoverinfo:'skip'}});
 document.getElementById('meta').textContent=`${{cell.id}} | retained Y[${{cell.cut}}:${{cell.cut+cell.retained}}] = ${{cell.retained}} vox (${{cell.retained_um}} um) | T=${{cell.threshold}} | Dice=${{cell.dice}} | 2-vox F1=${{cell.f1}} | shift Z/Y/X=${{cell.shift.join('/')}}`;
 const layout={{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#e7edf3'}},margin:{{l:0,r:0,t:8,b:0}},
  showlegend:true,legend:{{x:.01,y:.99,bgcolor:'#111820cc'}},uirevision:cell.id,
  scene:{{aspectmode:'data',dragmode:'orbit',camera:{{projection:{{type:'orthographic'}},eye:{{x:1.55,y:1.55,z:1.25}}}},
  xaxis:{{title:'local transverse (um)',gridcolor:'#46515d',zerolinecolor:'#718096'}},
  yaxis:{{title:'local through-thickness (um)',gridcolor:'#46515d',zerolinecolor:'#718096'}},
  zaxis:{{title:'local longitudinal (um)',gridcolor:'#46515d',zerolinecolor:'#718096'}}}}}};
 Plotly.react('viewer',traces,layout,{{responsive:true,displaylogo:false,scrollZoom:true}});
}}
selector.addEventListener('change',render);
['showCell','showTarget','showContext','showBox'].forEach(id=>document.getElementById(id).addEventListener('change',render));
['cellOpacity','targetOpacity','contextOpacity'].forEach(id=>document.getElementById(id).addEventListener('input',render));
render();
</script></body></html>"""
    destination.write_text(document, encoding="utf-8")
    return destination


def create_best_cut_surface_deviation_distributions(
    output_root: Path,
    voxel_um: float,
    excluded_cell_ids: set[str] | None = None,
    signed_trim_quantile: float = 0.0,
) -> tuple[Path, Path, Path]:
    """Measure and plot surface deviation for the retained best-cut cell fits."""

    metadata_path = output_root / "best_cut_fit_context_metadata.json"
    fit_path = output_root / "best_cut_fit_context_summary.csv"
    artifact_root = output_root / "best_cut_fit_context_cells"
    if not metadata_path.exists() or not fit_path.exists() or not artifact_root.exists():
        raise FileNotFoundError(
            "Run --best-cut-fit-context-3d before computing best-cut deviations"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    side_padding = int(metadata["side_context_padding_voxels"])
    with fit_path.open(newline="", encoding="utf-8") as stream:
        fit_rows = list(csv.DictReader(stream))

    figure_root = output_root / "best_cut_surface_deviation_figures"
    sample_root = output_root / "best_cut_surface_deviation_samples"
    figure_root.mkdir(parents=True, exist_ok=True)
    sample_root.mkdir(parents=True, exist_ok=True)
    excluded_cell_ids = set() if excluded_cell_ids is None else set(excluded_cell_ids)
    summary_rows: list[dict[str, float | int | str]] = []
    distributions: list[np.ndarray] = []
    excluded_summary_rows: list[dict[str, float | int | str]] = []
    cards = []

    for fit_row in fit_rows:
        cell_id = fit_row["cell_id"]
        artifact_path = artifact_root / f"{cell_id}_best_cut_fit_context.npz"
        if not artifact_path.exists():
            raise FileNotFoundError(artifact_path)
        with np.load(artifact_path) as archive:
            ct_padded = archive["retained_ct_mask"].astype(bool)
            target_padded = archive["fitted_target_mask"].astype(bool)
            cut = int(archive["best_cut_voxels"])
            stop = int(archive["retained_y_stop"])

        z_slice = slice(side_padding, ct_padded.shape[0] - side_padding)
        x_slice = slice(side_padding, ct_padded.shape[2] - side_padding)
        retained = (z_slice, slice(cut, stop), x_slice)
        ct_mask = ct_padded[retained]
        target_mask = target_padded[retained]
        actual_points, _ = surface_points(ct_mask, voxel_um)
        target_points, target_normals = surface_points(target_mask, voxel_um)
        if len(actual_points) < 50 or len(target_points) < 50:
            raise RuntimeError(
                f"Too few internal surface vertices for {cell_id}: "
                f"CT={len(actual_points)}, target={len(target_points)}"
            )
        signed, absolute, reverse = signed_surface_distances(
            actual_points, target_points, target_normals
        )
        trimmed_signed = signed
        trimmed_retained_fraction = 1.0
        if signed_trim_quantile and 0.0 < float(signed_trim_quantile) < 0.5:
            q = float(signed_trim_quantile)
            lower_q, upper_q = np.percentile(
                signed, [100.0 * q, 100.0 * (1.0 - q)]
            )
            keep_mask = (signed >= lower_q) & (signed <= upper_q)
            kept = np.count_nonzero(keep_mask)
            if kept > max(200, 0.3 * len(signed)):
                trimmed_signed = signed[keep_mask]
                trimmed_retained_fraction = float(kept) / float(len(signed))
        actual_centroid = np.mean(actual_points, axis=0)
        actual_sst = float(np.sum((actual_points - actual_centroid) ** 2))
        ct_to_target_r2 = (
            1.0 - float(np.sum(absolute**2)) / actual_sst
            if actual_sst > 0
            else float("nan")
        )
        combined_centroid = (
            np.sum(actual_points, axis=0) + np.sum(target_points, axis=0)
        ) / (len(actual_points) + len(target_points))
        symmetric_sst = float(
            np.sum((actual_points - combined_centroid) ** 2)
            + np.sum((target_points - combined_centroid) ** 2)
        )
        symmetric_sse = float(np.sum(absolute**2) + np.sum(reverse**2))
        symmetric_r2 = (
            1.0 - symmetric_sse / symmetric_sst
            if symmetric_sst > 0
            else float("nan")
        )
        stats = distance_statistics(signed)
        trimmed_stats = distance_statistics(trimmed_signed)
        percentiles = np.percentile(signed, [1, 5, 10, 25, 50, 75, 90, 95, 99])
        row: dict[str, float | int | str] = {
            "cell_id": cell_id,
            "best_cut_voxels": cut,
            "retained_thickness_voxels": stop - cut,
            "ct_surface_vertices": len(actual_points),
            "target_surface_vertices": len(target_points),
            "symmetric_geometric_r2": symmetric_r2,
            "ct_to_target_geometric_r2": ct_to_target_r2,
            "signed_mean_um": stats["signed_mean"],
            "signed_median_um": stats["signed_median"],
            "signed_std_um": stats["signed_std"],
            "mae_um": stats["mae"],
            "rms_um": stats["rms"],
            "p95_absolute_um": stats["p95_abs"],
            "p99_absolute_um": stats["p99_abs"],
            "signed_p01_um": float(percentiles[0]),
            "signed_p05_um": float(percentiles[1]),
            "signed_p10_um": float(percentiles[2]),
            "signed_p25_um": float(percentiles[3]),
            "signed_p50_um": float(percentiles[4]),
            "signed_p75_um": float(percentiles[5]),
            "signed_p90_um": float(percentiles[6]),
            "signed_p95_um": float(percentiles[7]),
            "signed_p99_um": float(percentiles[8]),
            "fraction_negative_deficit": float(np.mean(signed < 0)),
            "fraction_positive_excess": float(np.mean(signed > 0)),
            "fraction_within_1_voxel": float(np.mean(absolute <= voxel_um)),
            "fraction_within_2_voxels": float(np.mean(absolute <= 2.0 * voxel_um)),
            "target_surface_within_2_voxels": float(
                np.mean(reverse <= 2.0 * voxel_um)
            ),
            "trim_quantile": float(signed_trim_quantile),
            "trimmed_signed_mean_um": trimmed_stats["signed_mean"],
            "trimmed_signed_median_um": trimmed_stats["signed_median"],
            "trimmed_signed_std_um": trimmed_stats["signed_std"],
            "trimmed_mae_um": trimmed_stats["mae"],
            "trimmed_rms_um": trimmed_stats["rms"],
            "trimmed_p95_absolute_um": trimmed_stats["p95_abs"],
            "trimmed_fraction_retained": trimmed_retained_fraction,
            "analysis_included_in_aggregate": cell_id not in excluded_cell_ids,
        }
        if row["analysis_included_in_aggregate"]:
            summary_rows.append(row)
            distributions.append(trimmed_signed)
        else:
            excluded_summary_rows.append(row)
        np.savez_compressed(
            sample_root / f"{cell_id}_surface_deviation.npz",
            actual_surface_local_zyx_um=actual_points.astype(np.float32),
            fitted_target_surface_local_zyx_um=target_points.astype(np.float32),
            signed_deviation_um=signed.astype(np.float32),
            absolute_deviation_um=absolute.astype(np.float32),
            target_to_ct_unsigned_deviation_um=reverse.astype(np.float32),
            sign_convention=np.asarray(
                "positive=CT outside target/excess; negative=CT inside target/deficit"
            ),
        )

        lower = float(np.percentile(trimmed_signed, 0.5))
        upper = float(np.percentile(trimmed_signed, 99.5))
        if upper <= lower:
            lower, upper = -voxel_um, voxel_um
        bins = np.linspace(lower, upper, 56)
        figure, axes = plt.subplots(
            1, 2, figsize=(12, 4.8), constrained_layout=True
        )
        axes[0].hist(
            trimmed_signed,
            bins=bins,
            density=True,
            color="#287fb8",
            alpha=0.82,
            edgecolor="white",
            linewidth=0.35,
        )
        axes[0].axvline(0, color="#222222", linewidth=1.4, label="zero")
        axes[0].axvline(
            trimmed_stats["signed_mean"], color="#d62728", linewidth=2.2, label="mean"
        )
        axes[0].axvline(
            trimmed_stats["signed_median"],
            color="#2ca02c",
            linewidth=2.0,
            linestyle="--",
            label="median",
        )
        axes[0].set_xlabel("Signed surface deviation (um)")
        axes[0].set_ylabel("Probability density")
        axes[0].set_title("Distribution (+ excess, - deficit)")
        axes[0].legend()
        axes[0].grid(alpha=0.22)

        ordered = np.sort(trimmed_signed)
        cumulative = np.arange(1, len(ordered) + 1) / len(ordered)
        axes[1].plot(ordered, cumulative, color="#6a3d9a", linewidth=2.2)
        axes[1].axvline(0, color="#222222", linewidth=1.2)
        axes[1].axhline(0.5, color="#777777", linewidth=1.0, linestyle=":")
        axes[1].set_xlabel("Signed surface deviation (um)")
        axes[1].set_ylabel("Cumulative fraction")
        axes[1].set_ylim(0, 1)
        axes[1].set_title("Empirical cumulative distribution")
        axes[1].grid(alpha=0.22)
        figure.suptitle(
            f"{cell_id} best-cut surface deviation | mean={trimmed_stats['signed_mean']:.1f} um, "
            f"median={trimmed_stats['signed_median']:.1f} um, MAE={trimmed_stats['mae']:.1f} um, "
            f"p95 abs={trimmed_stats['p95_abs']:.1f} um, symmetric geometric R2={symmetric_r2:.4f}\n"
            f"retained Y[{cut}:{stop}], artificial cut faces excluded",
            fontsize=13,
        )
        figure_path = figure_root / f"{cell_id}_surface_deviation_distribution.png"
        figure.savefig(figure_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        figure_url = quote(figure_path.relative_to(output_root).as_posix())
        cards.append(
            f"<figure><a href='{figure_url}' target='_blank'><img src='{figure_url}' "
            f"loading='lazy' alt='{html.escape(cell_id)} deviation distribution'></a>"
            f"<figcaption><b>{html.escape(cell_id)}</b>: signed mean "
            f"{trimmed_stats['signed_mean']:.1f} um; median {trimmed_stats['signed_median']:.1f} um; "
            f"MAE {trimmed_stats['mae']:.1f} um; p95 absolute {trimmed_stats['p95_abs']:.1f} um"
            f"; symmetric geometric R2 {symmetric_r2:.4f}"
            f"</figcaption></figure>"
        )
        print(
            f"{cell_id}: signed mean={trimmed_stats['signed_mean']:.1f} um, "
            f"MAE={trimmed_stats['mae']:.1f} um, p95 abs={trimmed_stats['p95_abs']:.1f} um, "
            f"symmetric R2={symmetric_r2:.4f}"
        )

    summary_path = output_root / "best_cut_surface_deviation_summary.csv"
    if not summary_rows:
        raise RuntimeError(
            "No cells remained for aggregate best-cut deviation summary; "
            "check excluded-cell filters"
        )
    if excluded_summary_rows:
        excluded_summary_path = (
            output_root / "best_cut_surface_deviation_excluded_summary.csv"
        )
        with excluded_summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(excluded_summary_rows[0])
            )
            writer.writeheader()
            writer.writerows(excluded_summary_rows)
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    labels = [str(row["cell_id"]) for row in summary_rows]
    figure, (axis, r2_axis) = plt.subplots(
        1,
        2,
        figsize=(15, max(6.5, len(labels) * 0.57)),
        gridspec_kw={"width_ratios": (3.2, 1.15)},
        constrained_layout=True,
    )
    positions = np.arange(1, len(labels) + 1)
    violin = axis.violinplot(
        distributions,
        positions=positions,
        vert=False,
        widths=0.82,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for body in violin["bodies"]:
        body.set_facecolor("#4c9ed9")
        body.set_edgecolor("#175a86")
        body.set_alpha(0.72)
    violin["cmedians"].set_color("#2ca02c")
    violin["cmedians"].set_linewidth(2)
    means = [float(row["signed_mean_um"]) for row in summary_rows]
    axis.scatter(means, positions, color="#d62728", marker="D", s=32, label="signed mean", zorder=3)
    axis.axvline(0, color="#222222", linewidth=1.5)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Signed surface deviation (um): +excess, -deficit")
    axis.set_title(
        "Best-cut CT surface-deviation distributions\n"
        "Full ideal target; through-thickness origin locked; artificial extraction faces excluded"
    )
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")
    r2_values = [float(row["symmetric_geometric_r2"]) for row in summary_rows]
    r2_axis.barh(positions, r2_values, color="#6a3d9a", alpha=0.78)
    r2_axis.set_yticks(positions, [])
    r2_axis.invert_yaxis()
    r2_axis.set_xlim(min(0.0, min(r2_values) - 0.02), 1.0)
    r2_axis.set_xlabel("Symmetric geometric R2")
    r2_axis.set_title("Surface-fit R2")
    r2_axis.grid(axis="x", alpha=0.25)
    for position, value in zip(positions, r2_values):
        r2_axis.text(
            value - 0.008,
            position,
            f"{value:.4f}",
            ha="right",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )
    overview_path = output_root / "best_cut_surface_deviation_overview.png"
    figure.savefig(overview_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    gallery_path = output_root / "best_cut_surface_deviation_gallery.html"
    gallery = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Best-cut surface-deviation distributions</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(570px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:2px solid #4c9ed9;border-radius:8px}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px;line-height:1.45}}a{{color:#8ab4f8}}</style>
</head><body><h1>Best-cut surface-deviation distributions</h1>
<p><a href='{quote(overview_path.name)}' target='_blank'>Open the all-cell distribution overview</a> | 
<a href='{quote(summary_path.name)}' target='_blank'>Open the numerical summary CSV</a>.</p>
<p>Distances are signed from each measured CT surface vertex to the nearest fitted ideal-target surface. 
Positive is excess material and negative is deficit. The best per-cell beginning cut is used, the 
through-thickness origin is locked, and surface vertices near all artificial extraction faces are excluded.
Tail trimming removes a symmetric fraction of signed-distance values from each end only when requested
for the aggregate statistics; excluded cells remain listed in
<code>best_cut_surface_deviation_excluded_summary.csv</code>. The reported R2 is a symmetric geometric
coefficient: one minus bidirectional nearest-surface squared error divided by the combined
CT/target surface-position variance.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    gallery_path.write_text(gallery, encoding="utf-8")
    deviation_metadata = {
        "source_masks": str(artifact_root),
        "measurement": "CT surface vertex to nearest fitted ideal-target surface",
        "excluded_cell_ids_for_aggregate": sorted(
            [row["cell_id"] for row in excluded_summary_rows]
        )
        if excluded_summary_rows
        else [],
        "trim_quantile": float(signed_trim_quantile),
        "summary_sample_count": int(len(summary_rows)),
        "aggregate_retained_fraction_mean": float(
            np.mean([float(row["trimmed_fraction_retained"]) for row in summary_rows])
        )
        if summary_rows
        else 1.0,
        "sign_convention": {
            "positive": "CT outside target; material excess",
            "negative": "CT inside target; material deficit",
        },
        "unit": "um",
        "voxel_um": voxel_um,
        "surface_boundary_margin_voxels": 1.25,
        "boundary_handling": (
            "Masks are cropped to the retained unit-cell slab before meshing. The existing "
            "1.25-voxel surface margin removes vertices caused by all six artificial crop faces."
        ),
        "distribution_weighting": "one sample per retained CT marching-cubes surface vertex",
        "primary_r2": (
            "symmetric_geometric_r2 = 1 - [sum(CT-to-target nearest distance squared) + "
            "sum(target-to-CT nearest distance squared)] / [combined CT and target "
            "surface-position sum of squares about their pooled centroid]"
        ),
        "secondary_r2": (
            "ct_to_target_geometric_r2 uses CT-to-target residuals only and normalizes "
            "by CT surface-position variance about the CT centroid"
        ),
    }
    (output_root / "best_cut_surface_deviation_metadata.json").write_text(
        json.dumps(deviation_metadata, indent=2), encoding="utf-8"
    )
    return gallery_path, summary_path, overview_path


def create_updated_all_cell_reassessment(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    valid_y_stop: int = 49,
    threshold_offset_min: float = -20.0,
    threshold_offset_max: float = 20.0,
    threshold_offset_count: int = 9,
    prune_mask_component_fraction: float = 0.0,
) -> tuple[Path, Path]:
    """Reassess nonaccepted cells using the locked-origin best-cut method."""

    _assert_analysis_provenance(ct_root, output_root)
    source_csv = output_root / "unitcell_surface_deviation_summary.csv"
    anchor_csv = output_root / "best_cut_fit_context_summary.csv"
    if not source_csv.exists() or not anchor_csv.exists():
        raise FileNotFoundError(
            "Run the original analysis and --best-cut-fit-context-3d first"
        )
    if not _artifact_is_current(anchor_csv, source_csv):
        raise ValueError(
            f"{anchor_csv.name} predates the current cell extraction. Rerun the "
            "threshold/cut calibration and --best-cut-fit-context-3d first."
        )
    with source_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    final_accepted_ids = _resolve_final_accepted_ids(rows, output_root)
    with anchor_csv.open(newline="", encoding="utf-8") as stream:
        all_anchor_rows = list(csv.DictReader(stream))
    recommendation_path = output_root / "beginning_thickness_cut_recommendations.csv"
    if not recommendation_path.exists():
        raise FileNotFoundError(recommendation_path)
    if not _artifact_is_current(recommendation_path, source_csv):
        raise ValueError(
            f"{recommendation_path.name} predates the current cell extraction. "
            "Rerun --beginning-thickness-cut-sweep first."
        )
    with recommendation_path.open(newline="", encoding="utf-8") as stream:
        anchor_cut_values = [
            int(row["best_fit_cut_voxels"]) for row in csv.DictReader(stream)
        ]
    minimum_anchor_thickness = max(12, int(np.ceil(0.45 * valid_y_stop)))
    anchor_rows = [
        row
        for row in all_anchor_rows
        if row["cell_id"] in final_accepted_ids
        and int(float(row["retained_thickness_voxels"])) >= minimum_anchor_thickness
    ]
    if len(anchor_rows) < 3:
        raise ValueError(
            "Fewer than three stable calibration anchors remain after extraction QC. "
            "Review the base grid/thresholds instead of relaxing the reassessment gate."
        )
    anchor_ids = {row["cell_id"] for row in anchor_rows}
    cell_grid = {(int(row["row"]), int(row["column"])): row for row in rows}

    def calibrated_floor(field: str) -> float:
        values = np.asarray([float(row[field]) for row in anchor_rows])
        return float(np.quantile(values, 0.10)) if len(values) >= 5 else float(np.min(values))

    limits = {
        "dice": calibrated_floor("dice"),
        "tolerant_precision": calibrated_floor("tolerant_precision"),
        "tolerant_target_recall": calibrated_floor("tolerant_target_recall"),
        "tolerant_f1": calibrated_floor("tolerant_f1"),
    }
    deviation_csv = output_root / "best_cut_surface_deviation_summary.csv"
    anchor_deviation: list[dict[str, str]] = []
    if _artifact_is_current(deviation_csv, anchor_csv):
        with deviation_csv.open(newline="", encoding="utf-8") as stream:
            anchor_deviation = [
                row
                for row in csv.DictReader(stream)
                if row["cell_id"] in anchor_ids
            ]
        limits["symmetric_geometric_r2"] = (
            float(
                np.quantile(
                    [
                        float(row["symmetric_geometric_r2"])
                        for row in anchor_deviation
                    ],
                    0.10,
                )
            )
            if anchor_deviation
            else 0.93
        )
    else:
        limits["symmetric_geometric_r2"] = 0.93

    ct, target = load_inputs(ct_root)
    figure_root = output_root / "updated_reassessment_figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    result_rows: list[dict[str, float | int | str]] = []
    cards = []
    cut_candidates = range(0, max(anchor_cut_values) + 1)
    threshold_offsets = np.linspace(
        float(threshold_offset_min), float(threshold_offset_max), int(threshold_offset_count)
    )

    for row in rows:
        cell_id = row["cell_id"]
        if cell_id in anchor_ids:
            continue
        center, basis, frame_metrics = _local_affine_frame(cell_grid, row)
        context_padding = 8
        context_block, cell_slices = _sample_local_affine_context(
            ct, center, basis, context_padding, through_padding_voxels=0
        )
        block = context_block[cell_slices]
        selected_mask, selected_threshold = segment_cell(block)
        if prune_mask_component_fraction > 0:
            selected_mask = _keep_dominant_mask_component(
                selected_mask, min_fraction=prune_mask_component_fraction
            )
            if np.any(selected_mask):
                selected_threshold = float(np.percentile(block[selected_mask], 50))
        target_full = _resize_mask(target, block.shape) >= 0.5
        threshold_trials = []
        threshold_cut = min(
            int(round(float(np.median(anchor_cut_values)))),
            valid_y_stop - 3,
        )
        for offset in threshold_offsets:
            threshold = float(selected_threshold + offset)
            measured = mask_at_threshold(block, threshold)
            if prune_mask_component_fraction > 0:
                measured = _keep_dominant_mask_component(
                    measured, min_fraction=prune_mask_component_fraction
                )
            measured[:, :threshold_cut, :] = False
            measured[:, valid_y_stop:, :] = False
            reference = target_full.copy()
            reference[:, :threshold_cut, :] = False
            reference[:, valid_y_stop:, :] = False
            aligned, _ = translated_target_for_mask(
                reference,
                measured,
                max_shift=UNIT_CELL_PHASE_SEARCH_VOXELS,
                locked_axes=(1,),
                periodic_axes=(0, 2),
            )
            aligned[:, :threshold_cut, :] = False
            aligned[:, valid_y_stop:, :] = False
            exact = binary_overlap_metrics(measured, aligned)
            threshold_trials.append((float(exact["dice"]), threshold, measured))
        _, best_threshold, best_mask_full = max(
            threshold_trials, key=lambda item: item[0]
        )

        cut_trials = []
        for cut in cut_candidates:
            measured = best_mask_full.copy()
            measured[:, :cut, :] = False
            measured[:, valid_y_stop:, :] = False
            if prune_mask_component_fraction > 0:
                measured = _keep_dominant_mask_component(
                    measured, min_fraction=prune_mask_component_fraction
                )
            reference = target_full.copy()
            reference[:, :cut, :] = False
            reference[:, valid_y_stop:, :] = False
            aligned, shift = translated_target_for_mask(
                reference,
                measured,
                max_shift=UNIT_CELL_PHASE_SEARCH_VOXELS,
                locked_axes=(1,),
                periodic_axes=(0, 2),
            )
            aligned[:, :cut, :] = False
            aligned[:, valid_y_stop:, :] = False
            exact = binary_overlap_metrics(measured, aligned)
            tolerant = tolerant_binary_metrics(measured, aligned, tolerance_voxels=2.0)
            cut_trials.append(
                (
                    float(tolerant["tolerant_f1"]),
                    cut,
                    measured,
                    aligned,
                    shift,
                    exact,
                    tolerant,
                )
            )
        _, cut, measured, aligned, shift, exact, tolerant = max(
            cut_trials, key=lambda item: item[0]
        )

        measured_crop = measured[:, cut:valid_y_stop, :]
        aligned_crop = aligned[:, cut:valid_y_stop, :]
        actual_points, _ = surface_points(measured_crop, voxel_um)
        target_points, target_normals = surface_points(aligned_crop, voxel_um)
        symmetric_r2 = float("nan")
        signed_mean = float("nan")
        mae = float("nan")
        p95_abs = float("nan")
        signed = np.empty(0)
        if len(actual_points) >= 50 and len(target_points) >= 50:
            signed, absolute, reverse = signed_surface_distances(
                actual_points, target_points, target_normals
            )
            combined_centroid = (
                np.sum(actual_points, axis=0) + np.sum(target_points, axis=0)
            ) / (len(actual_points) + len(target_points))
            symmetric_sst = float(
                np.sum((actual_points - combined_centroid) ** 2)
                + np.sum((target_points - combined_centroid) ** 2)
            )
            symmetric_r2 = 1.0 - float(
                np.sum(absolute**2) + np.sum(reverse**2)
            ) / symmetric_sst
            distance_stats = distance_statistics(signed)
            signed_mean = distance_stats["signed_mean"]
            mae = distance_stats["mae"]
            p95_abs = distance_stats["p95_abs"]

        labels, component_count = ndimage.label(
            measured_crop, structure=np.ones((3, 3, 3), dtype=np.uint8)
        )
        component_sizes = np.bincount(labels.ravel())[1:]
        largest_component_fraction = (
            float(np.max(component_sizes) / np.count_nonzero(measured_crop))
            if len(component_sizes) and np.any(measured_crop)
            else 0.0
        )
        material_fraction = float(np.mean(measured_crop))
        hard_failures = []
        if float(row["template_correlation"]) < 0.16:
            hard_failures.append("weak_original_template_anchor")
        scale_z = float(row["scale_scanner_z"])
        scale_x = float(row["scale_scanner_x"])
        if not 0.50 <= scale_z <= 0.95:
            hard_failures.append("implausible_longitudinal_pitch")
        if not 0.50 <= scale_x <= 0.95:
            hard_failures.append("implausible_transverse_pitch")
        if not 0.045 <= material_fraction <= 0.50:
            hard_failures.append("implausible_retained_material_fraction")
        if len(actual_points) < 250:
            hard_failures.append("too_few_internal_surface_points")
        retained_thickness = valid_y_stop - cut
        if retained_thickness < minimum_anchor_thickness:
            hard_failures.append("insufficient_retained_thickness_for_metrology")
        phase_shift_at_search_edge = bool(
            abs(int(shift[0])) >= UNIT_CELL_PHASE_SEARCH_VOXELS
            or abs(int(shift[2])) >= UNIT_CELL_PHASE_SEARCH_VOXELS
        )
        geometry_failures = [
            name
            for name, value in (
                ("dice", float(exact["dice"])),
                ("tolerant_precision", float(tolerant["tolerant_precision"])),
                (
                    "tolerant_target_recall",
                    float(tolerant["tolerant_target_recall"]),
                ),
                ("tolerant_f1", float(tolerant["tolerant_f1"])),
                ("symmetric_geometric_r2", symmetric_r2),
            )
            if not np.isfinite(value) or value < limits[name]
        ]
        if not hard_failures and not geometry_failures:
            updated_status = "newly_accepted"
        elif hard_failures or len(geometry_failures) >= 3:
            updated_status = "rejected"
        else:
            updated_status = "review"
        reasons = ";".join(hard_failures + geometry_failures)
        result: dict[str, float | int | str] = {
            "cell_id": cell_id,
            "original_status": row["status"],
            "updated_status": updated_status,
            "updated_failure_reasons": reasons,
            "original_template_correlation": float(row["template_correlation"]),
            "selected_threshold_raw": selected_threshold,
            "best_threshold_raw": best_threshold,
            "best_threshold_offset_raw": best_threshold - selected_threshold,
            "best_cut_voxels": cut,
            "retained_thickness_voxels": retained_thickness,
            "retained_material_fraction": material_fraction,
            "components": int(component_count),
            "largest_component_fraction": largest_component_fraction,
            "extraction_center_scanner_z": float(center[0]),
            "extraction_center_scanner_y": float(center[1]),
            "extraction_center_scanner_x": float(center[2]),
            "extraction_longitudinal_pitch_voxels": float(
                frame_metrics["longitudinal_pitch_voxels"]
            ),
            "extraction_transverse_pitch_voxels": float(
                frame_metrics["transverse_pitch_voxels"]
            ),
            "periodic_phase_shift_at_search_edge": int(
                phase_shift_at_search_edge
            ),
            "translation_longitudinal_voxels": int(shift[0]),
            "translation_through_thickness_voxels": int(shift[1]),
            "translation_transverse_voxels": int(shift[2]),
            **exact,
            **tolerant,
            "symmetric_geometric_r2": symmetric_r2,
            "signed_mean_um": signed_mean,
            "mae_um": mae,
            "p95_absolute_um": p95_abs,
        }
        result_rows.append(result)

        projections = (
            (1, "through-thickness projection"),
            (0, "longitudinal projection"),
            (2, "transverse projection"),
        )
        figure, axes = plt.subplots(1, 5, figsize=(19, 4.0), constrained_layout=True)
        context_mask = mask_at_threshold(context_block, best_threshold)
        context_projection = np.max(context_mask, axis=1)
        axes[0].imshow(
            context_projection,
            origin="lower",
            cmap="gray",
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        z0, z1 = int(cell_slices[0].start), int(cell_slices[0].stop)
        x0, x1 = int(cell_slices[2].start), int(cell_slices[2].stop)
        axes[0].plot(
            [x0, x1, x1, x0, x0],
            [z0, z0, z1, z1, z0],
            color="#35f06f",
            linewidth=2.0,
        )
        axes[0].set_title("raw CT extraction context")
        axes[0].set_xticks([])
        axes[0].set_yticks([])
        for axis, (projection_axis, title) in zip(axes[1:4], projections):
            ct_projection = np.max(measured_crop, axis=projection_axis)
            target_projection = np.max(aligned_crop, axis=projection_axis)
            rgb = np.zeros((*ct_projection.shape, 3), dtype=float)
            rgb[..., 0] = target_projection * 0.95
            rgb[..., 1] = np.maximum(ct_projection * 0.72, target_projection * 0.48)
            rgb[..., 2] = ct_projection * 0.95
            axis.imshow(rgb, origin="lower", interpolation="nearest")
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
        if len(signed):
            histogram_range = np.percentile(signed, [0.5, 99.5])
            axes[4].hist(
                signed,
                bins=np.linspace(histogram_range[0], histogram_range[1], 45),
                color="#4c9ed9",
                alpha=0.82,
            )
            axes[4].axvline(0, color="black", linewidth=1.2)
            axes[4].axvline(signed_mean, color="#d62728", linewidth=2)
        axes[4].set_title("signed deviation")
        axes[4].set_xlabel("um")
        axes[4].set_ylabel("surface vertices")
        figure.suptitle(
            f"{cell_id}: {row['status']} -> {updated_status} | cut={cut}, "
            f"F1={float(tolerant['tolerant_f1']):.3f}, Dice={float(exact['dice']):.3f}, "
            f"R2={symmetric_r2:.4f}\ncyan=CT, orange=target, pale overlap; {reasons or 'passes accepted-cell envelope'}",
            fontsize=12,
        )
        figure_path = figure_root / f"{cell_id}_updated_reassessment.png"
        figure.savefig(figure_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        figure_url = quote(figure_path.relative_to(output_root).as_posix())
        cards.append(
            f"<figure class='{updated_status}'><a href='{figure_url}' target='_blank'>"
            f"<img src='{figure_url}' loading='lazy' alt='{html.escape(cell_id)} reassessment'></a>"
            f"<figcaption><b>{html.escape(cell_id)}</b>: {html.escape(row['status'])} &rarr; "
            f"{html.escape(updated_status)}; cut {cut}; F1 {float(tolerant['tolerant_f1']):.3f}; "
            f"Dice {float(exact['dice']):.3f}; R2 {symmetric_r2:.4f}<br>"
            f"{html.escape(reasons or 'passes all calibrated criteria')}</figcaption></figure>"
        )
        print(
            f"{cell_id}: {row['status']} -> {updated_status}; cut={cut}; "
            f"F1={float(tolerant['tolerant_f1']):.3f}; R2={symmetric_r2:.4f}"
        )

    result_path = output_root / "updated_best_cut_reassessment.csv"
    with result_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    newly_accepted = [
        row for row in result_rows if row["updated_status"] == "newly_accepted"
    ]
    newly_path = output_root / "updated_newly_accepted_cells.csv"
    with newly_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(newly_accepted)
    anchor_deviation_by_id = {
        row["cell_id"]: row for row in anchor_deviation
    } if deviation_csv.exists() else {}
    combined_accepted = []
    for row in anchor_rows:
        if row["cell_id"] not in anchor_ids:
            continue
        deviation_row = anchor_deviation_by_id.get(row["cell_id"], {})
        combined_accepted.append(
            {
                "cell_id": row["cell_id"],
                "acceptance_source": "original_accepted_anchor",
                "best_cut_voxels": int(float(row["best_cut_voxels"])),
                "retained_thickness_voxels": int(
                    float(row["retained_thickness_voxels"])
                ),
                "dice": float(row["dice"]),
                "tolerant_precision": float(row["tolerant_precision"]),
                "tolerant_target_recall": float(row["tolerant_target_recall"]),
                "tolerant_f1": float(row["tolerant_f1"]),
                "symmetric_geometric_r2": float(
                    deviation_row.get("symmetric_geometric_r2", "nan")
                ),
                "signed_mean_um": float(
                    deviation_row.get("signed_mean_um", "nan")
                ),
                "mae_um": float(deviation_row.get("mae_um", "nan")),
                "p95_absolute_um": float(
                    deviation_row.get("p95_absolute_um", "nan")
                ),
            }
        )
    for row in newly_accepted:
        combined_accepted.append(
            {
                "cell_id": row["cell_id"],
                "acceptance_source": "updated_best_cut_reassessment",
                "best_cut_voxels": row["best_cut_voxels"],
                "retained_thickness_voxels": row["retained_thickness_voxels"],
                "dice": row["dice"],
                "tolerant_precision": row["tolerant_precision"],
                "tolerant_target_recall": row["tolerant_target_recall"],
                "tolerant_f1": row["tolerant_f1"],
                "symmetric_geometric_r2": row["symmetric_geometric_r2"],
                "signed_mean_um": row["signed_mean_um"],
                "mae_um": row["mae_um"],
                "p95_absolute_um": row["p95_absolute_um"],
            }
        )
    combined_path = output_root / "updated_all_accepted_cells.csv"
    with combined_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined_accepted[0]))
        writer.writeheader()
        writer.writerows(combined_accepted)
    limit_text = ", ".join(f"{key}>={value:.4f}" for key, value in limits.items())
    gallery_path = output_root / "updated_best_cut_reassessment_gallery.html"
    gallery = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Updated all-cell reassessment</title><style>
body{{max-width:1900px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(700px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:3px solid #ff4d5a;border-radius:8px}}
figure.newly_accepted{{border-color:#48ff72}}figure.review{{border-color:#ffd84d}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px;line-height:1.4}}a{{color:#8ab4f8}}</style>
</head><body><h1>Updated best-cut reassessment of previously nonaccepted cells</h1>
<p>Green=newly accepted, yellow=review, red=rejected. The {len(anchor_ids)} current accepted cells are calibration anchors and are not repeated. 
Thresholds are swept from {float(threshold_offsets.min()):+.1f} to {float(threshold_offsets.max()):+.1f} raw counts; cuts are tested from 0 to {max(anchor_cut_values)} voxels; thickness translation is locked to zero. 
The first panel is padded raw-CT context; its green rectangle is the extraction boundary. Longitudinal/transverse target translations are wrapped periodic phase shifts and do not remove features at crop faces. Acceptance requires plausible grid pitch/material/surface count and all updated fit metrics to meet the calibrated accepted-anchor envelope: {html.escape(limit_text)}.</p>
<p>Metrology also requires at least {minimum_anchor_thickness} of {valid_y_stop} usable through-thickness voxels ({100.0 * minimum_anchor_thickness / valid_y_stop:.0f}%); thinner best-cut slabs remain visible but are rejected because a single surviving branch can inflate R2.</p>
<p><a href='{quote(result_path.name)}'>All reassessment metrics</a> | <a href='{quote(newly_path.name)}'>Newly accepted only</a> | 
<a href='{quote(combined_path.name)}'>Combined updated accepted-cell manifest</a></p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    gallery_path.write_text(gallery, encoding="utf-8")
    (output_root / "updated_best_cut_reassessment_metadata.json").write_text(
        json.dumps(
            {
                "calibration_anchor_cells": sorted(anchor_ids),
                "acceptance_limits": limits,
                "threshold_offsets_raw": threshold_offsets.tolist(),
                "tested_cut_voxels": list(cut_candidates),
                "through_thickness_translation_locked": True,
                "in_plane_context_padding_voxels": 8,
                "translation_search_limit_voxels": UNIT_CELL_PHASE_SEARCH_VOXELS,
                "in_plane_target_phase_is_periodic": True,
                "periodic_phase_shift_at_search_edge_is_extraction_failure": False,
                "minimum_retained_thickness_voxels": minimum_anchor_thickness,
                "minimum_retained_thickness_fraction": minimum_anchor_thickness
                / valid_y_stop,
                "note": (
                    "This is a conservative computational reassessment. Newly accepted cells "
                    "should still be visually checked in the linked gallery before metrology use."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return gallery_path, newly_path


def create_global_center_deformation_analysis(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
) -> tuple[Path, Path, Path]:
    """Estimate global in-plane shrinkage, stretch, and warp from cell centers."""

    center_path = output_root / "unitcell_surface_deviation_summary.csv"
    accepted_path = output_root / "updated_all_accepted_cells.csv"
    if not center_path.exists() or not accepted_path.exists():
        raise FileNotFoundError(
            "Run the original analysis and --reassess-all-best-cut first"
        )
    with center_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    geometry_accepted_ids = _resolve_final_accepted_ids(rows, output_root)
    target = np.load(resolve_input_paths(ct_root)[1])
    nominal_longitudinal = float(target.shape[0])
    nominal_transverse = float(target.shape[2])

    indices = np.asarray(
        [[float(row["row"]), float(row["column"])] for row in rows]
    )
    measured = np.asarray(
        [
            [float(row["center_scanner_z"]), float(row["center_scanner_x"])]
            for row in rows
        ]
    )
    correlations = np.asarray([float(row["template_correlation"]) for row in rows])
    plausible_pitch = np.asarray(
        [
            0.50 <= float(row["scale_scanner_z"]) <= 0.95
            and 0.50 <= float(row["scale_scanner_x"]) <= 0.95
            for row in rows
        ]
    )
    geometry_accepted = np.asarray(
        [row["cell_id"] in geometry_accepted_ids for row in rows]
    )
    center_candidate = plausible_pitch & ((correlations >= 0.20) | geometry_accepted)
    design = np.column_stack((np.ones(len(rows)), indices))
    weights = np.clip(correlations, 0.15, None)
    weights *= np.where(geometry_accepted, 1.25, 1.0)

    def weighted_fit(
        fit_design: np.ndarray,
        values: np.ndarray,
        fit_weights: np.ndarray,
    ) -> np.ndarray:
        root_weight = np.sqrt(fit_weights)[:, None]
        return np.linalg.lstsq(
            fit_design * root_weight,
            values * root_weight,
            rcond=None,
        )[0]

    included = center_candidate.copy()
    for _ in range(6):
        coefficients = weighted_fit(design[included], measured[included], weights[included])
        predicted_all = design @ coefficients
        residual_all = np.linalg.norm(measured - predicted_all, axis=1)
        residual_seed = residual_all[included]
        median = float(np.median(residual_seed))
        mad = float(np.median(np.abs(residual_seed - median)))
        outlier_limit = max(8.0, median + 4.0 * 1.4826 * mad)
        updated = center_candidate & (residual_all <= outlier_limit)
        if np.array_equal(updated, included):
            break
        included = updated
    coefficients = weighted_fit(design[included], measured[included], weights[included])
    predicted = design @ coefficients
    residual = measured - predicted
    residual_magnitude = np.linalg.norm(residual, axis=1)

    longitudinal_vector = coefficients[1]
    transverse_vector = coefficients[2]
    longitudinal_pitch = float(np.linalg.norm(longitudinal_vector))
    transverse_pitch = float(np.linalg.norm(transverse_vector))
    longitudinal_ratio = longitudinal_pitch / nominal_longitudinal
    transverse_ratio = transverse_pitch / nominal_transverse
    determinant = float(
        abs(
            longitudinal_vector[0] * transverse_vector[1]
            - longitudinal_vector[1] * transverse_vector[0]
        )
    )
    area_ratio = determinant / (nominal_longitudinal * nominal_transverse)
    equivalent_linear_ratio = float(np.sqrt(area_ratio))
    included_angle = float(
        np.degrees(
            np.arccos(
                np.clip(
                    np.dot(longitudinal_vector, transverse_vector)
                    / (longitudinal_pitch * transverse_pitch),
                    -1.0,
                    1.0,
                )
            )
        )
    )
    longitudinal_rotation = float(
        np.degrees(np.arctan2(longitudinal_vector[1], longitudinal_vector[0]))
    )

    def cohort_affine_metrics(mask: np.ndarray) -> dict[str, float | int]:
        fit = weighted_fit(design[mask], measured[mask], weights[mask])
        long_vector = fit[1]
        trans_vector = fit[2]
        long_pitch = float(np.linalg.norm(long_vector))
        trans_pitch = float(np.linalg.norm(trans_vector))
        det = float(
            abs(
                long_vector[0] * trans_vector[1]
                - long_vector[1] * trans_vector[0]
            )
        )
        predictions = design[mask] @ fit
        cohort_residual = np.linalg.norm(measured[mask] - predictions, axis=1)
        return {
            "centers": int(np.count_nonzero(mask)),
            "longitudinal_shrinkage_percent": (1.0 - long_pitch / nominal_longitudinal) * 100.0,
            "transverse_shrinkage_percent": (1.0 - trans_pitch / nominal_transverse) * 100.0,
            "in_plane_area_shrinkage_percent": (
                1.0 - det / (nominal_longitudinal * nominal_transverse)
            )
            * 100.0,
            "equivalent_in_plane_linear_shrinkage_percent": (
                1.0 - np.sqrt(det / (nominal_longitudinal * nominal_transverse))
            )
            * 100.0,
            "affine_residual_rms_um": float(np.sqrt(np.mean(cohort_residual**2)))
            * voxel_um,
        }

    high_confidence = included & (geometry_accepted | (correlations >= 0.30))
    accepted_geometry_only = included & geometry_accepted
    cohort_sensitivity = {
        "all_qc_centers": cohort_affine_metrics(included),
        "high_confidence_centers": cohort_affine_metrics(high_confidence),
        "accepted_geometry_centers_only": cohort_affine_metrics(accepted_geometry_only),
    }

    # A quadratic field measures coherent low-order bowing after global affine
    # scale/rotation/shear have been removed.
    centered_indices = indices - np.mean(indices[included], axis=0)
    q_design = np.column_stack(
        (
            centered_indices[:, 0] ** 2,
            centered_indices[:, 0] * centered_indices[:, 1],
            centered_indices[:, 1] ** 2,
        )
    )
    q_design -= np.average(q_design[included], axis=0, weights=weights[included])
    q_coefficients = weighted_fit(
        q_design[included], residual[included], weights[included]
    )
    coherent_warp = q_design @ q_coefficients
    after_quadratic = residual - coherent_warp
    affine_sse = float(np.sum(residual[included] ** 2))
    quadratic_sse = float(np.sum(after_quadratic[included] ** 2))
    quadratic_explained = 1.0 - quadratic_sse / affine_sse if affine_sse else 0.0

    def included_stats(values: np.ndarray) -> tuple[float, float, float]:
        selected = values[included]
        return (
            float(np.sqrt(np.mean(selected**2))),
            float(np.percentile(selected, 95)),
            float(np.max(selected)),
        )

    residual_rms, residual_p95, residual_max = included_stats(residual_magnitude)
    coherent_magnitude = np.linalg.norm(coherent_warp, axis=1)
    coherent_rms, coherent_p95, coherent_max = included_stats(coherent_magnitude)

    # Local neighbor spacings expose nonuniform stretch that the global affine
    # pitch averages away.
    local_longitudinal = []
    local_transverse = []
    by_grid = {
        (int(row["row"]), int(row["column"])): i for i, row in enumerate(rows)
    }
    for (row_index, column_index), first in by_grid.items():
        second = by_grid.get((row_index + 1, column_index))
        if second is not None and included[first] and included[second]:
            pitch = float(np.linalg.norm(measured[second] - measured[first]))
            local_longitudinal.append(
                (row_index + 0.5, column_index, pitch, pitch / nominal_longitudinal - 1.0)
            )
        second = by_grid.get((row_index, column_index + 1))
        if second is not None and included[first] and included[second]:
            pitch = float(np.linalg.norm(measured[second] - measured[first]))
            local_transverse.append(
                (row_index, column_index + 0.5, pitch, pitch / nominal_transverse - 1.0)
            )

    def strain_range(records: list[tuple[float, float, float, float]]) -> tuple[float, float, float]:
        values = np.asarray([record[3] for record in records]) * 100.0
        return (
            float(np.median(values)),
            float(np.percentile(values, 5)),
            float(np.percentile(values, 95)),
        )

    longitudinal_local_median, longitudinal_local_p05, longitudinal_local_p95 = strain_range(
        local_longitudinal
    )
    transverse_local_median, transverse_local_p05, transverse_local_p95 = strain_range(
        local_transverse
    )

    # Bootstrap center resampling provides uncertainty from the available center
    # population; it does not include voxel-size calibration uncertainty.
    rng = np.random.default_rng(20260902)
    included_ids = np.flatnonzero(included)
    bootstrap = []
    for _ in range(1000):
        sample = rng.choice(included_ids, size=len(included_ids), replace=True)
        if np.linalg.matrix_rank(design[sample]) < 3:
            continue
        fit = weighted_fit(design[sample], measured[sample], weights[sample])
        long_vector = fit[1]
        trans_vector = fit[2]
        long_pitch = np.linalg.norm(long_vector)
        trans_pitch = np.linalg.norm(trans_vector)
        det = abs(long_vector[0] * trans_vector[1] - long_vector[1] * trans_vector[0])
        bootstrap.append(
            (
                long_pitch / nominal_longitudinal - 1.0,
                trans_pitch / nominal_transverse - 1.0,
                det / (nominal_longitudinal * nominal_transverse) - 1.0,
            )
        )
    bootstrap = np.asarray(bootstrap) * 100.0
    confidence_intervals = np.percentile(bootstrap, [2.5, 97.5], axis=0)

    center_rows = []
    for index, row in enumerate(rows):
        exclusion_reasons = []
        if not plausible_pitch[index]:
            exclusion_reasons.append("implausible_neighbor_pitch")
        if correlations[index] < 0.20 and not geometry_accepted[index]:
            exclusion_reasons.append("template_correlation_below_0.20")
        if center_candidate[index] and not included[index]:
            exclusion_reasons.append("robust_affine_center_outlier")
        if included[index]:
            quality = "high" if geometry_accepted[index] or correlations[index] >= 0.30 else "moderate"
        else:
            quality = "excluded"
        center_rows.append(
            {
                "cell_id": row["cell_id"],
                "geometry_status": (
                    "accepted" if geometry_accepted[index] else row["status"]
                ),
                "center_qc": quality,
                "center_qc_reasons": ";".join(exclusion_reasons),
                "template_correlation": correlations[index],
                "row": int(row["row"]),
                "column": int(row["column"]),
                "measured_scanner_z_voxels": measured[index, 0],
                "measured_scanner_x_voxels": measured[index, 1],
                "affine_predicted_scanner_z_voxels": predicted[index, 0],
                "affine_predicted_scanner_x_voxels": predicted[index, 1],
                "residual_scanner_z_um": residual[index, 0] * voxel_um,
                "residual_scanner_x_um": residual[index, 1] * voxel_um,
                "residual_magnitude_um": residual_magnitude[index] * voxel_um,
                "quadratic_coherent_warp_z_um": coherent_warp[index, 0] * voxel_um,
                "quadratic_coherent_warp_x_um": coherent_warp[index, 1] * voxel_um,
                "quadratic_coherent_warp_magnitude_um": coherent_magnitude[index] * voxel_um,
            }
        )
    center_qc_path = output_root / "global_center_deformation_qc.csv"
    with center_qc_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(center_rows[0]))
        writer.writeheader()
        writer.writerows(center_rows)

    summary = {
        "nominal_target_pitch_longitudinal_voxels": nominal_longitudinal,
        "nominal_target_pitch_transverse_voxels": nominal_transverse,
        "fitted_longitudinal_vector_scanner_zx_voxels_per_cell": longitudinal_vector.tolist(),
        "fitted_transverse_vector_scanner_zx_voxels_per_cell": transverse_vector.tolist(),
        "fitted_longitudinal_pitch_voxels": longitudinal_pitch,
        "fitted_transverse_pitch_voxels": transverse_pitch,
        "global_longitudinal_strain_percent": (longitudinal_ratio - 1.0) * 100.0,
        "global_longitudinal_shrinkage_percent": (1.0 - longitudinal_ratio) * 100.0,
        "global_longitudinal_strain_95ci_percent": confidence_intervals[:, 0].tolist(),
        "global_transverse_strain_percent": (transverse_ratio - 1.0) * 100.0,
        "global_transverse_shrinkage_percent": (1.0 - transverse_ratio) * 100.0,
        "global_transverse_strain_95ci_percent": confidence_intervals[:, 1].tolist(),
        "global_in_plane_area_strain_percent": (area_ratio - 1.0) * 100.0,
        "global_in_plane_area_shrinkage_percent": (1.0 - area_ratio) * 100.0,
        "global_area_strain_95ci_percent": confidence_intervals[:, 2].tolist(),
        "equivalent_in_plane_linear_shrinkage_percent": (1.0 - equivalent_linear_ratio) * 100.0,
        "included_angle_deg": included_angle,
        "affine_shear_from_90_deg": 90.0 - included_angle,
        "global_rotation_longitudinal_from_scanner_z_deg": longitudinal_rotation,
        "local_longitudinal_strain_median_percent": longitudinal_local_median,
        "local_longitudinal_strain_p05_percent": longitudinal_local_p05,
        "local_longitudinal_strain_p95_percent": longitudinal_local_p95,
        "local_transverse_strain_median_percent": transverse_local_median,
        "local_transverse_strain_p05_percent": transverse_local_p05,
        "local_transverse_strain_p95_percent": transverse_local_p95,
        "affine_residual_warp_rms_um": residual_rms * voxel_um,
        "affine_residual_warp_p95_um": residual_p95 * voxel_um,
        "affine_residual_warp_max_um": residual_max * voxel_um,
        "quadratic_coherent_warp_rms_um": coherent_rms * voxel_um,
        "quadratic_coherent_warp_p95_um": coherent_p95 * voxel_um,
        "quadratic_coherent_warp_max_um": coherent_max * voxel_um,
        "quadratic_fraction_of_affine_residual_variance_explained": quadratic_explained,
        "center_candidates_total": len(rows),
        "center_qc_included": int(np.count_nonzero(included)),
        "center_qc_high": int(
            sum(row["center_qc"] == "high" for row in center_rows)
        ),
        "center_qc_moderate": int(
            sum(row["center_qc"] == "moderate" for row in center_rows)
        ),
        "center_qc_excluded": int(np.count_nonzero(~included)),
        "robust_center_outlier_limit_voxels": outlier_limit,
        "qc_cohort_sensitivity": cohort_sensitivity,
        "voxel_um": voxel_um,
        "thickness_limitation": (
            "Only one unit cell exists through thickness and its negative side is incomplete; "
            "through-thickness and volumetric shrinkage are not identifiable from center spacing."
        ),
    }
    summary_path = output_root / "global_lattice_deformation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(2, 2, figsize=(15, 13), constrained_layout=True)
    map_axis = axes[0, 0]
    map_axis.scatter(
        measured[~included, 1], measured[~included, 0],
        marker="x", color="#9e9e9e", s=45, label="excluded center",
    )
    scatter = map_axis.scatter(
        measured[included, 1], measured[included, 0],
        c=residual_magnitude[included] * voxel_um,
        cmap="viridis", s=58, edgecolor="black", linewidth=0.35,
        label="QC-included center",
    )
    arrow_scale = 5.0
    map_axis.quiver(
        predicted[included, 1], predicted[included, 0],
        residual[included, 1] * arrow_scale, residual[included, 0] * arrow_scale,
        angles="xy", scale_units="xy", scale=1, color="#d62728", width=0.004,
        label=f"affine residual x{arrow_scale:g}",
    )
    for index in np.flatnonzero(included):
        map_axis.text(
            measured[index, 1] + 1.5,
            measured[index, 0],
            f"{int(indices[index,0]):02d},{int(indices[index,1]):02d}",
            fontsize=6,
        )
    map_axis.invert_yaxis()
    map_axis.set_aspect("equal", adjustable="box")
    map_axis.set_xlabel("scanner X voxel")
    map_axis.set_ylabel("scanner Z voxel")
    map_axis.set_title("Global center map and residual warp vectors")
    map_axis.legend(fontsize=8)
    figure.colorbar(scatter, ax=map_axis, label="affine residual magnitude (um)")

    qc_axis = axes[0, 1]
    colors = np.where(geometry_accepted, "#29a354", np.where(included, "#e6ab02", "#8c8c8c"))
    qc_axis.scatter(correlations, residual_magnitude * voxel_um, c=colors, s=48, alpha=0.85)
    qc_axis.axvline(0.20, color="black", linestyle="--", linewidth=1, label="correlation QC")
    qc_axis.axhline(outlier_limit * voxel_um, color="#d62728", linestyle="--", linewidth=1, label="robust outlier limit")
    qc_axis.set_xlabel("original 3-D template correlation")
    qc_axis.set_ylabel("affine center residual (um)")
    qc_axis.set_title("Center-localization QC\ngreen=geometry accepted, gold=additional center only")
    qc_axis.grid(alpha=0.25)
    qc_axis.legend(fontsize=8)

    long_axis = axes[1, 0]
    for row_mid, column, _, strain in local_longitudinal:
        long_axis.scatter(row_mid, strain * 100.0, color=plt.cm.tab10(int(column) % 10), s=34)
    long_axis.axhline((longitudinal_ratio - 1.0) * 100.0, color="black", linewidth=2, label="global affine")
    long_axis.set_xlabel("longitudinal row position")
    long_axis.set_ylabel("local longitudinal strain (%)")
    long_axis.set_title("Adjacent-center longitudinal stretch variation")
    long_axis.grid(alpha=0.25)
    long_axis.legend()

    trans_axis = axes[1, 1]
    for row_index, boundary, _, strain in local_transverse:
        trans_axis.scatter(row_index, strain * 100.0, color=plt.cm.Set1(int(boundary * 2) % 9), s=34)
    trans_axis.axhline((transverse_ratio - 1.0) * 100.0, color="black", linewidth=2, label="global affine")
    trans_axis.set_xlabel("longitudinal row")
    trans_axis.set_ylabel("local transverse strain (%)")
    trans_axis.set_title("Adjacent-center transverse stretch variation")
    trans_axis.grid(alpha=0.25)
    trans_axis.legend()
    figure.suptitle(
        f"Global in-plane lattice deformation from {np.count_nonzero(included)}/{len(rows)} QC centers\n"
        f"longitudinal shrinkage={(1-longitudinal_ratio)*100:.2f}%, transverse shrinkage={(1-transverse_ratio)*100:.2f}%, "
        f"equivalent in-plane linear shrinkage={(1-equivalent_linear_ratio)*100:.2f}%",
        fontsize=15,
    )
    figure_path = output_root / "global_center_deformation_qc.png"
    figure.savefig(figure_path, dpi=210, bbox_inches="tight")
    plt.close(figure)

    report_path = output_root / "global_lattice_deformation_report.html"
    report = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Global lattice deformation</title><style>
body{{max-width:1500px;margin:auto;padding:24px;background:#15171a;color:#eee;font:16px Arial;line-height:1.5}}
img{{width:100%;height:auto;background:white}}table{{border-collapse:collapse;margin:18px 0}}td,th{{border:1px solid #65717d;padding:7px 11px}}
th{{background:#29333d}}a{{color:#8ab4f8}}.warning{{color:#ffd166}}</style></head><body>
<h1>Global in-plane shrinkage, stretching, and warping</h1>
<table><tr><th>Quantity</th><th>Estimate</th><th>95% center-bootstrap CI</th></tr>
<tr><td>Longitudinal shrinkage</td><td>{(1-longitudinal_ratio)*100:.2f}%</td><td>{-confidence_intervals[1,0]:.2f}% to {-confidence_intervals[0,0]:.2f}%</td></tr>
<tr><td>Transverse shrinkage</td><td>{(1-transverse_ratio)*100:.2f}%</td><td>{-confidence_intervals[1,1]:.2f}% to {-confidence_intervals[0,1]:.2f}%</td></tr>
<tr><td>In-plane area shrinkage</td><td>{(1-area_ratio)*100:.2f}%</td><td>{-confidence_intervals[1,2]:.2f}% to {-confidence_intervals[0,2]:.2f}%</td></tr>
<tr><td>Equivalent in-plane linear shrinkage</td><td>{(1-equivalent_linear_ratio)*100:.2f}%</td><td>derived from area ratio</td></tr>
<tr><td>Affine residual warp</td><td>RMS {residual_rms*voxel_um:.1f} um</td><td>p95 {residual_p95*voxel_um:.1f} um; max {residual_max*voxel_um:.1f} um</td></tr>
<tr><td>Low-order coherent warp</td><td>RMS {coherent_rms*voxel_um:.1f} um</td><td>quadratic field explains {quadratic_explained*100:.1f}% of residual variance</td></tr></table>
<p>Affine rotation={longitudinal_rotation:.3f} degrees; included lattice-vector angle={included_angle:.3f} degrees; shear from 90 degrees={90-included_angle:.3f} degrees.</p>
<p>Center QC included {np.count_nonzero(included)}/{len(rows)} candidates: {summary['center_qc_high']} high-confidence and {summary['center_qc_moderate']} moderate-confidence center-only observations. Geometry acceptance is stricter than center acceptance: incomplete beams can fail geometry QC while a strong, grid-consistent center remains useful.</p>
<h2>QC sensitivity</h2><table><tr><th>Cohort</th><th>Centers</th><th>Longitudinal shrinkage</th><th>Transverse shrinkage</th><th>Equivalent linear shrinkage</th><th>Affine residual RMS</th></tr>
{''.join(f"<tr><td>{html.escape(name.replace('_', ' '))}</td><td>{values['centers']}</td><td>{values['longitudinal_shrinkage_percent']:.2f}%</td><td>{values['transverse_shrinkage_percent']:.2f}%</td><td>{values['equivalent_in_plane_linear_shrinkage_percent']:.2f}%</td><td>{values['affine_residual_rms_um']:.1f} um</td></tr>" for name, values in cohort_sensitivity.items())}</table>
<p class='warning'><b>Limitation:</b> {html.escape(summary['thickness_limitation'])} Residual center motion combines real part warping with center-localization uncertainty and should be interpreted at the 46 um voxel scale.</p>
<p><a href='{quote(center_qc_path.name)}'>Download per-center QC and displacement table</a> | <a href='{quote(summary_path.name)}'>Download numerical summary JSON</a></p>
<a href='{quote(figure_path.name)}' target='_blank'><img src='{quote(figure_path.name)}' alt='global center deformation QC'></a>
</body></html>"""
    report_path.write_text(report, encoding="utf-8")
    return report_path, figure_path, center_qc_path


def create_global_deformation_visuals(
    output_root: Path,
    voxel_um: float,
) -> tuple[Path, Path]:
    """Create clear static and interactive whole-lattice deformation overlays."""

    summary_path = output_root / "global_lattice_deformation_summary.json"
    qc_path = output_root / "global_center_deformation_qc.csv"
    if not summary_path.exists() or not qc_path.exists():
        raise FileNotFoundError("Run --global-center-deformation first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with qc_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    long_vector = np.asarray(
        summary["fitted_longitudinal_vector_scanner_zx_voxels_per_cell"],
        dtype=float,
    )
    trans_vector = np.asarray(
        summary["fitted_transverse_vector_scanner_zx_voxels_per_cell"],
        dtype=float,
    )
    long_unit = long_vector / np.linalg.norm(long_vector)
    trans_unit = np.asarray((-long_unit[1], long_unit[0]))
    if np.dot(trans_unit, trans_vector) < 0:
        trans_unit *= -1.0
    nominal_long = float(summary["nominal_target_pitch_longitudinal_voxels"])
    nominal_trans = float(summary["nominal_target_pitch_transverse_voxels"])
    row_count = max(int(row["row"]) for row in rows) + 1
    column_count = max(int(row["column"]) for row in rows) + 1
    by_grid = {
        (int(row["row"]), int(row["column"])): row for row in rows
    }
    first_prediction = np.asarray(
        (
            float(by_grid[(0, 0)]["affine_predicted_scanner_z_voxels"]),
            float(by_grid[(0, 0)]["affine_predicted_scanner_x_voxels"]),
        )
    )
    origin = first_prediction - 0.5 * long_vector - 0.5 * trans_vector

    def to_local_mm(points_zx: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points_zx)
        relative = points - origin
        return (
            np.column_stack((relative @ long_unit, relative @ trans_unit))
            * voxel_um
            / 1000.0
        )

    def vector_to_local_mm(vectors_zx: np.ndarray) -> np.ndarray:
        vectors = np.atleast_2d(vectors_zx)
        return (
            np.column_stack((vectors @ long_unit, vectors @ trans_unit))
            * voxel_um
            / 1000.0
        )

    def affine_point(row_coordinate: float, column_coordinate: float) -> np.ndarray:
        return first_prediction + row_coordinate * long_vector + column_coordinate * trans_vector

    def ideal_point(row_edge: float, column_edge: float) -> np.ndarray:
        return (
            origin
            + (row_edge + 0.5) * nominal_long * long_unit
            + (column_edge + 0.5) * nominal_trans * trans_unit
        )

    def grid_segments(point_function) -> tuple[list[float | None], list[float | None]]:
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        for row_edge in np.arange(-0.5, row_count, 1.0):
            endpoints = to_local_mm(
                np.asarray(
                    [
                        point_function(row_edge, -0.5),
                        point_function(row_edge, column_count - 0.5),
                    ]
                )
            )
            x_values.extend((float(endpoints[0, 0]), float(endpoints[1, 0]), None))
            y_values.extend((float(endpoints[0, 1]), float(endpoints[1, 1]), None))
        for column_edge in np.arange(-0.5, column_count, 1.0):
            endpoints = to_local_mm(
                np.asarray(
                    [
                        point_function(-0.5, column_edge),
                        point_function(row_count - 0.5, column_edge),
                    ]
                )
            )
            x_values.extend((float(endpoints[0, 0]), float(endpoints[1, 0]), None))
            y_values.extend((float(endpoints[0, 1]), float(endpoints[1, 1]), None))
        return x_values, y_values

    ideal_x, ideal_y = grid_segments(ideal_point)
    affine_x, affine_y = grid_segments(affine_point)
    measured_zx = np.asarray(
        [
            (float(row["measured_scanner_z_voxels"]), float(row["measured_scanner_x_voxels"]))
            for row in rows
        ]
    )
    predicted_zx = np.asarray(
        [
            (
                float(row["affine_predicted_scanner_z_voxels"]),
                float(row["affine_predicted_scanner_x_voxels"]),
            )
            for row in rows
        ]
    )
    coherent_zx = np.asarray(
        [
            (
                float(row["quadratic_coherent_warp_z_um"]) / voxel_um,
                float(row["quadratic_coherent_warp_x_um"]) / voxel_um,
            )
            for row in rows
        ]
    )
    residual_zx = measured_zx - predicted_zx
    measured_local = to_local_mm(measured_zx)
    predicted_local = to_local_mm(predicted_zx)
    coherent_local_vectors = vector_to_local_mm(coherent_zx)
    residual_local_vectors = vector_to_local_mm(residual_zx)
    included = np.asarray([row["center_qc"] != "excluded" for row in rows])
    high = np.asarray([row["center_qc"] == "high" for row in rows])
    residual_um = np.asarray([float(row["residual_magnitude_um"]) for row in rows])

    nominal_length_mm = row_count * nominal_long * voxel_um / 1000.0
    nominal_width_mm = column_count * nominal_trans * voxel_um / 1000.0
    affine_length_mm = row_count * np.linalg.norm(long_vector) * voxel_um / 1000.0
    affine_width_mm = column_count * np.linalg.norm(trans_vector) * voxel_um / 1000.0
    figure, axes = plt.subplots(2, 1, figsize=(18, 10.5), constrained_layout=True)
    shrink_axis, warp_axis = axes
    shrink_axis.plot(ideal_x, ideal_y, color="#6f7881", linestyle="--", linewidth=1.4, label="nominal ideal grid")
    shrink_axis.plot(affine_x, affine_y, color="#f28e2b", linewidth=2.0, label="globally shrunk affine grid")
    shrink_axis.scatter([0], [0], color="#1b9e77", s=60, marker="s", zorder=4, label="shared beginning edge")
    shrink_axis.set_aspect("equal", adjustable="box")
    shrink_axis.set_xlabel("local longitudinal distance (mm)")
    shrink_axis.set_ylabel("local transverse distance (mm)")
    shrink_axis.set_title(
        "Anisotropic shrinkage, aligned at the beginning-side corner\n"
        f"length {nominal_length_mm:.2f} -> {affine_length_mm:.2f} mm ({summary['global_longitudinal_shrinkage_percent']:.2f}% shrink); "
        f"width {nominal_width_mm:.2f} -> {affine_width_mm:.2f} mm ({summary['global_transverse_shrinkage_percent']:.2f}% shrink)"
    )
    shrink_axis.grid(alpha=0.20)
    shrink_axis.legend(loc="upper right")

    warp_factor = 4.0
    warp_axis.plot(affine_x, affine_y, color="#f28e2b", linewidth=1.4, alpha=0.72, label="global affine grid")
    warped_local = predicted_local + warp_factor * coherent_local_vectors
    for row_index in range(row_count):
        ids = [rows.index(by_grid[(row_index, column)]) for column in range(column_count)]
        warp_axis.plot(warped_local[ids, 0], warped_local[ids, 1], color="#1879b5", linewidth=2.0)
    for column in range(column_count):
        ids = [rows.index(by_grid[(row_index, column)]) for row_index in range(row_count)]
        warp_axis.plot(warped_local[ids, 0], warped_local[ids, 1], color="#1879b5", linewidth=2.0)
    scatter = warp_axis.scatter(
        measured_local[included, 0],
        measured_local[included, 1],
        c=residual_um[included],
        cmap="viridis",
        s=np.where(high[included], 58, 38),
        edgecolor="black",
        linewidth=0.35,
        zorder=4,
        label="measured QC centers (true position)",
    )
    warp_axis.quiver(
        predicted_local[included, 0],
        predicted_local[included, 1],
        residual_local_vectors[included, 0] * warp_factor,
        residual_local_vectors[included, 1] * warp_factor,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#d62728",
        width=0.0032,
        alpha=0.75,
        label=f"measured residual direction x{warp_factor:g}",
    )
    arrow_endpoints = predicted_local[included] + warp_factor * residual_local_vectors[included]
    warp_extent = np.vstack(
        (predicted_local, warped_local, measured_local[included], arrow_endpoints)
    )
    warp_low = np.min(warp_extent, axis=0)
    warp_high = np.max(warp_extent, axis=0)
    warp_margin = np.maximum(0.45, 0.04 * (warp_high - warp_low))
    warp_axis.set_xlim(warp_low[0] - warp_margin[0], warp_high[0] + warp_margin[0])
    warp_axis.set_ylim(warp_low[1] - warp_margin[1], warp_high[1] + warp_margin[1])
    warp_axis.set_aspect("equal", adjustable="box")
    warp_axis.set_xlabel("local longitudinal distance (mm)")
    warp_axis.set_ylabel("local transverse distance (mm)")
    warp_axis.set_title(
        f"Whole-structure in-plane warping after global shrinkage is removed (deformation x{warp_factor:g})\n"
        f"high-confidence residual RMS {summary['qc_cohort_sensitivity']['high_confidence_centers']['affine_residual_rms_um']:.1f} um; "
        f"quadratic coherent warp RMS {summary['quadratic_coherent_warp_rms_um']:.1f} um"
    )
    warp_axis.grid(alpha=0.20)
    warp_axis.legend(loc="upper right")
    figure.colorbar(scatter, ax=warp_axis, label="true affine-residual magnitude (um)")
    figure.suptitle(
        "CT global deformation: nominal -> anisotropically shrunk -> warped",
        fontsize=17,
    )
    figure_path = output_root / "global_shrinkage_and_warping_visual.png"
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    cell_data = []
    for index, row in enumerate(rows):
        cell_data.append(
            {
                "id": row["cell_id"],
                "row": int(row["row"]),
                "column": int(row["column"]),
                "qc": row["center_qc"],
                "measured": np.round(measured_local[index], 5).tolist(),
                "affine": np.round(predicted_local[index], 5).tolist(),
                "coherent": np.round(coherent_local_vectors[index], 5).tolist(),
                "residual": np.round(residual_local_vectors[index], 5).tolist(),
                "residual_um": round(residual_um[index], 1),
            }
        )
    html_path = output_root / "global_structure_deformation_interactive.html"
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Whole-structure deformation</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>
html,body{{height:100%;margin:0;background:#11151a;color:#edf2f7;font:15px Arial}}body{{display:grid;grid-template-rows:auto 1fr;overflow:hidden}}
header{{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:12px 17px;background:#20262d;border-bottom:1px solid #46515d}}
h1{{font-size:19px;margin:0 12px 0 0}}label{{display:flex;gap:5px;align-items:center}}input{{accent-color:#26d978}}input[type=range]{{width:150px}}
#meta{{width:100%;color:#c7d0d9;font-size:13px}}#viewer{{height:100%;width:100%}}</style></head><body><header>
<h1>Whole-structure shrinkage and in-plane warping</h1>
<label><input id="ideal" type="checkbox" checked> Nominal ideal</label><label><input id="affine" type="checkbox" checked> Global shrunk</label>
<label><input id="warp" type="checkbox" checked> Coherent warped grid</label><label><input id="measured" type="checkbox" checked> Measured QC centers</label>
<label><input id="arrows" type="checkbox" checked> Residual vectors</label><label><input id="excluded" type="checkbox"> Excluded centers</label>
<label>Warp exaggeration <input id="factor" type="range" min="1" max="12" step="1" value="5"><span id="factorValue">5x</span></label>
<span id="meta">Nominal and affine grids share their beginning-side corner. Warping is in-plane; thickness deformation is not measured.</span>
</header><div id="viewer"></div><script>
const cells={json.dumps(cell_data, separators=(',', ':'))};
const idealGrid={{x:{json.dumps(ideal_x)},y:{json.dumps(ideal_y)}}};const affineGrid={{x:{json.dumps(affine_x)},y:{json.dumps(affine_y)}}};
const rows={row_count},cols={column_count};const byKey=new Map(cells.map(c=>[`${{c.row}},${{c.column}}`,c]));
const line=(xy,name,color,dash='solid',width=2)=>({{type:'scatter',mode:'lines',x:xy.x,y:xy.y,name,line:{{color,dash,width}},hoverinfo:'name'}});
function network(factor){{const x=[],y=[];for(let r=0;r<rows;r++){{for(let c=0;c<cols;c++){{const p=byKey.get(`${{r}},${{c}}`);x.push(p.affine[0]+factor*p.coherent[0]);y.push(p.affine[1]+factor*p.coherent[1]);}}x.push(null);y.push(null);}}for(let c=0;c<cols;c++){{for(let r=0;r<rows;r++){{const p=byKey.get(`${{r}},${{c}}`);x.push(p.affine[0]+factor*p.coherent[0]);y.push(p.affine[1]+factor*p.coherent[1]);}}x.push(null);y.push(null);}}return {{x,y}};}}
function residualLines(factor){{const x=[],y=[];cells.filter(c=>c.qc!=='excluded').forEach(c=>{{x.push(c.affine[0],c.affine[0]+factor*c.residual[0],null);y.push(c.affine[1],c.affine[1]+factor*c.residual[1],null);}});return {{x,y}};}}
function markers(selected,name,symbol,opacity){{return {{type:'scatter',mode:'markers',x:selected.map(c=>c.measured[0]),y:selected.map(c=>c.measured[1]),name,
 text:selected.map(c=>`${{c.id}}<br>QC: ${{c.qc}}<br>residual: ${{c.residual_um}} um`),hoverinfo:'text',opacity,
 marker:{{size:selected.map(c=>c.qc==='high'?10:7),symbol,color:selected.map(c=>c.residual_um),colorscale:'Viridis',showscale:name.includes('QC'),
 colorbar:{{title:'residual<br>(um)'}},line:{{color:'#111',width:1}}}}}};}}
function render(){{const factor=Number(document.getElementById('factor').value),traces=[];document.getElementById('factorValue').textContent=`${{factor}}x`;
 if(document.getElementById('ideal').checked)traces.push(line(idealGrid,'Nominal ideal grid','#aab2ba','dash',2));
 if(document.getElementById('affine').checked)traces.push(line(affineGrid,'Global anisotropically shrunk grid','#f28e2b','solid',2.5));
 if(document.getElementById('warp').checked)traces.push(line(network(factor),`Coherent warp (${{factor}}x)`,'#1f9bd1','solid',3));
 if(document.getElementById('arrows').checked)traces.push(line(residualLines(factor),`Center residuals (${{factor}}x)`,'#e33b36','solid',2));
 if(document.getElementById('measured').checked)traces.push(markers(cells.filter(c=>c.qc!=='excluded'),'Measured QC centers','circle',1));
 if(document.getElementById('excluded').checked)traces.push(markers(cells.filter(c=>c.qc==='excluded'),'Excluded centers','x',.55));
 const layout={{paper_bgcolor:'#11151a',plot_bgcolor:'#11151a',font:{{color:'#edf2f7'}},margin:{{l:70,r:30,t:35,b:65}},hovermode:'closest',
 legend:{{x:.01,y:.99,bgcolor:'#111820dd'}},xaxis:{{title:'local longitudinal distance (mm)',gridcolor:'#3a4652',zerolinecolor:'#697786'}},
 yaxis:{{title:'local transverse distance (mm)',gridcolor:'#3a4652',zerolinecolor:'#697786',scaleanchor:'x',scaleratio:1}},
 annotations:[{{xref:'paper',yref:'paper',x:.99,y:.01,xanchor:'right',text:'Longitudinal shrinkage {summary['global_longitudinal_shrinkage_percent']:.2f}% | transverse {summary['global_transverse_shrinkage_percent']:.2f}% | true high-QC residual RMS {summary['qc_cohort_sensitivity']['high_confidence_centers']['affine_residual_rms_um']:.1f} um',showarrow:false,font:{{color:'#cbd5df'}}}}]}};
 Plotly.react('viewer',traces,layout,{{responsive:true,displaylogo:false,scrollZoom:true}});}}
['ideal','affine','warp','measured','arrows','excluded'].forEach(id=>document.getElementById(id).addEventListener('change',render));document.getElementById('factor').addEventListener('input',render);render();
</script></body></html>"""
    html_path.write_text(document, encoding="utf-8")
    return figure_path, html_path


def save_grid_figure(
    destination: Path,
    correlation_zx: np.ndarray,
    results: list[CellResult],
) -> None:
    figure, axis = plt.subplots(figsize=(10, 16))
    image = axis.imshow(correlation_zx, cmap="magma", aspect="auto", vmin=0, vmax=0.65)
    colors = {"accepted": "#48ff72", "review": "#ffd84d", "rejected": "#ff4d5a"}
    for result in results:
        rectangle = plt.Rectangle(
            (result.x_start, result.z_start),
            result.x_stop - result.x_start,
            result.z_stop - result.z_start,
            fill=False,
            edgecolor=colors[result.status],
            linewidth=1.4,
        )
        axis.add_patch(rectangle)
        axis.text(
            result.center_scanner_x,
            result.center_scanner_z,
            f"{result.row:02d},{result.column:02d}",
            color="white",
            fontsize=6,
            ha="center",
            va="center",
            bbox={"facecolor": colors[result.status], "alpha": 0.55, "pad": 1, "edgecolor": "none"},
        )
    axis.set_xlabel("scanner X voxel")
    axis.set_ylabel("scanner Z voxel")
    axis.set_title("Detected conventional unit cells\ngreen=accepted, yellow=review, red=rejected")
    figure.colorbar(image, ax=axis, label="3-D template correlation")
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def write_gallery(output_root: Path, results: list[CellResult]) -> Path:
    cards = []
    for result in results:
        figure_url = quote(result.figure.replace("\\", "/"))
        cards.append(
            f"<figure class='{result.status}'><a href='{figure_url}' target='_blank'>"
            f"<img src='{figure_url}' loading='lazy' alt='{html.escape(result.cell_id)}'></a>"
            f"<figcaption><b>{html.escape(result.cell_id)}</b> &mdash; {result.status}<br>"
            f"shape MAE {result.shape_mae_um:.1f} um; p95 {result.shape_p95_abs_um:.1f} um; "
            f"corr {result.template_correlation:.3f}</figcaption></figure>"
        )
    document = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>CT surface-deviation review</title><style>
body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(390px,1fr));gap:18px}}
figure{{margin:0;padding:10px;background:#25282d;border:3px solid #555;border-radius:8px}}
figure.accepted{{border-color:#48ff72}}figure.review{{border-color:#ffd84d}}figure.rejected{{border-color:#ff4d5a}}
img{{display:block;width:100%;height:auto}}figcaption{{padding:8px 2px;line-height:1.4}}
a{{color:#8ab4f8}}code{{color:#ddd}}</style></head><body>
<h1>CT unit-cell surface-deviation review</h1>
<p>Click a card for the full-resolution map. Positive signed deviation means material outside
the registered reference; negative means the CT surface lies inside it. Shape-normalized values
remove local cell scale; nominal values retain shrinkage. One CT voxel is 46 um.</p>
<p><a href='grid_detection.png' target='_blank'>Open full-resolution detected-cell grid</a></p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    destination = output_root / "review_gallery.html"
    destination.write_text(document, encoding="utf-8")
    return destination


def reclassify_existing_results(
    ct_root: Path,
    output_root: Path,
    accept_correlation: float,
    accept_coverage: float,
    reject_correlation: float = 0.16,
    reject_coverage: float = 0.30,
) -> tuple[Path, Path]:
    """Apply explicit dataset-calibrated QC gates without repeating registration."""

    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not rows or not fieldnames:
        raise RuntimeError(f"No existing cell results in {csv_path}")
    for row in rows:
        hard_failures = []
        point_count = int(float(row["actual_surface_points"]))
        material_fraction = float(row["material_fraction"])
        scale_z = float(row["scale_scanner_z"])
        scale_x = float(row["scale_scanner_x"])
        correlation = float(row["template_correlation"])
        coverage = float(row["shape_coverage_92um"])
        if point_count < 250:
            hard_failures.append("too_few_surface_points")
        if not 0.045 <= material_fraction <= 0.50:
            hard_failures.append("implausible_material_fraction")
        if not 0.50 <= scale_z <= 0.95:
            hard_failures.append("implausible_longitudinal_pitch")
        if not 0.50 <= scale_x <= 0.95:
            hard_failures.append("implausible_transverse_pitch")
        if correlation < reject_correlation:
            hard_failures.append("weak_template_match")
        if coverage < reject_coverage:
            hard_failures.append("low_surface_coverage")
        if hard_failures:
            row["status"] = "rejected"
            row["rejection_reason"] = ";".join(hard_failures)
        elif correlation >= accept_correlation and coverage >= accept_coverage:
            row["status"] = "accepted"
            row["rejection_reason"] = ""
        else:
            row["status"] = "review"
            row["rejection_reason"] = "moderate_match_or_coverage"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = output_root / "analysis_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("accepted", "review", "rejected")
    }
    metadata.update(
        {
            "accepted_cells": counts["accepted"],
            "review_cells": counts["review"],
            "rejected_cells": counts["rejected"],
            "reclassification_thresholds": {
                "accept_template_correlation_min": accept_correlation,
                "accept_shape_coverage_92um_min": accept_coverage,
                "reject_template_correlation_below": reject_correlation,
                "reject_shape_coverage_92um_below": reject_coverage,
                "purpose": (
                    "Topology-calibrated anchor selection; subsequent threshold/cut fit "
                    "and all-cell reassessment remain required for final acceptance."
                ),
            },
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    colors = {"accepted": "#48ff72", "review": "#ffd84d", "rejected": "#ff4d5a"}
    ct, _ = load_inputs(ct_root)
    projection = np.max(ct, axis=1)
    low, high = np.percentile(projection, (1.0, 99.7))
    figure, axis = plt.subplots(figsize=(10, 16), constrained_layout=True)
    axis.imshow(projection, cmap="gray", aspect="auto", vmin=low, vmax=high)
    cards = []
    for row in rows:
        status = row["status"]
        z0, z1 = float(row["z_start"]), float(row["z_stop"])
        x0, x1 = float(row["x_start"]), float(row["x_stop"])
        axis.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False,
                                     edgecolor=colors[status], linewidth=1.3))
        axis.text(float(row["center_scanner_x"]), float(row["center_scanner_z"]),
                  f"{int(row['row']):02d},{int(row['column']):02d}", color="white", fontsize=5,
                  ha="center", va="center", bbox={"facecolor":colors[status],"alpha":0.6,"pad":0.8,"edgecolor":"none"})
        image_url = quote(row["figure"].replace("\\", "/"))
        cards.append(
            f"<figure class='{status}'><a href='{image_url}' target='_blank'><img src='{image_url}' loading='lazy'></a>"
            f"<figcaption><b>{html.escape(row['cell_id'])}</b> &mdash; {status}<br>"
            f"corr {float(row['template_correlation']):.3f}; coverage {float(row['shape_coverage_92um']):.3f}</figcaption></figure>"
        )
    axis.set_xlabel("scanner X voxel")
    axis.set_ylabel("scanner Z voxel")
    axis.set_title("Topology-calibrated cell QC: green=anchor, yellow=review, red=rejected")
    grid_path = output_root / "reclassified_grid_detection.png"
    figure.savefig(grid_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    gallery = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Topology-calibrated CT anchor review</title><style>body{{max-width:1800px;margin:auto;padding:24px;background:#15171a;color:#eee;font:15px Arial}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(390px,1fr));gap:18px}}figure{{margin:0;padding:10px;background:#25282d;border:3px solid #555;border-radius:8px}}
figure.accepted{{border-color:#48ff72}}figure.review{{border-color:#ffd84d}}figure.rejected{{border-color:#ff4d5a}}img{{width:100%;height:auto}}a{{color:#8ab4f8}}</style></head><body>
<h1>Topology-calibrated CT anchor review</h1><p>These strict green cells seed threshold and thickness-cut calibration. Final acceptance is determined after the calibrated all-cell reassessment.</p>
<p>Acceptance: correlation &gt;= {accept_correlation:.3f} and 92-um coverage &gt;= {accept_coverage:.3f}. <a href='{grid_path.name}'>Open location map</a>.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    gallery_path = output_root / "reclassified_review_gallery.html"
    gallery_path.write_text(gallery, encoding="utf-8")
    return grid_path, gallery_path


def analyze(
    ct_root: Path,
    output_root: Path,
    voxel_um: float,
    template_scale: float,
    y_stop: int,
    phase_anchor_z: float,
    column_count: int,
    expected_row_count: int | None = None,
    column_anchor_min_fraction: float = 0.26,
    column_anchor_max_fraction: float = 0.82,
    joint_column_tracking: bool = False,
    joint_column_start_range: tuple[int, int] = (45, 115),
    joint_column_pitch_range: tuple[int, int] = (38, 55),
    robust_icp_quantile: float = 0.0,
    prune_mask_component_fraction: float = 0.0,
) -> list[CellResult]:
    output_root.mkdir(parents=True, exist_ok=True)
    figure_root = output_root / "cell_figures"
    points_root = output_root / "surface_points"
    figure_root.mkdir(exist_ok=True)
    points_root.mkdir(exist_ok=True)

    ct, target = load_inputs(ct_root)
    y_stop = min(int(y_stop), ct.shape[1])
    correlation, template = correlation_volume(ct[:, :y_stop], target, template_scale)
    correlation_zx = np.max(correlation, axis=1)
    row_centers = detect_conventional_rows(
        correlation_zx,
        template.shape[0],
        phase_anchor_z,
        expected_row_count=expected_row_count,
    )
    if joint_column_tracking:
        column_paths = track_columns_joint_lattice(
            correlation_zx,
            row_centers,
            column_count,
            joint_column_start_range,
            joint_column_pitch_range,
        )
    else:
        column_paths = track_columns(
            correlation_zx,
            row_centers,
            template.shape[2],
            column_count,
            anchor_min_fraction=column_anchor_min_fraction,
            anchor_max_fraction=column_anchor_max_fraction,
        )
    z_bounds = centers_to_bounds(row_centers, ct.shape[0])

    target_points, target_normals = surface_points(target, voxel_um)
    if len(target_points) < 250:
        raise RuntimeError("Reference target did not yield enough internal surface points")
    numerical_floor = synthetic_resampling_floor(target, template.shape, voxel_um)

    results: list[CellResult] = []
    for row in range(len(row_centers)):
        x_bounds = centers_to_bounds(column_paths[row], ct.shape[2])
        for column in range(column_count):
            z0, z1 = map(int, z_bounds[row])
            x0, x1 = map(int, x_bounds[column])
            cell_id = f"cell_r{row:02d}_c{column:02d}"
            # Refine the match center inside a small neighborhood without moving
            # the cell partition itself.
            z_guess = int(round(row_centers[row]))
            x_guess = int(round(column_paths[row, column]))
            local = correlation[
                max(0, z_guess - 4) : min(correlation.shape[0], z_guess + 5),
                :,
                max(0, x_guess - 4) : min(correlation.shape[2], x_guess + 5),
            ]
            local_index = np.unravel_index(int(np.argmax(local)), local.shape)
            center_z = max(0, z_guess - 4) + local_index[0]
            center_y = local_index[1]
            center_x = max(0, x_guess - 4) + local_index[2]
            corr_score = float(local[local_index])

            block = ct[z0:z1, :y_stop, x0:x1]
            mask, threshold = segment_cell(block)
            if prune_mask_component_fraction > 0:
                mask = _keep_dominant_mask_component(
                    mask, min_fraction=prune_mask_component_fraction
                )
            actual_points, _ = surface_points(mask, voxel_um)
            material_fraction = float(np.mean(mask))

            scale = np.asarray(block.shape, dtype=float) / np.asarray(target.shape, dtype=float)
            scaled_target_points = target_points * scale[None, :]
            robust_quantile = None if robust_icp_quantile <= 0.0 else robust_icp_quantile
            rotation, translation = rigid_icp(
                scaled_target_points,
                actual_points,
                robust_quantile=robust_quantile,
            )
            shape_reference = scaled_target_points @ rotation.T + translation
            shape_normals = transformed_normals(target_normals, scale, rotation)
            nominal_reference = target_points @ rotation.T + translation
            nominal_normals = target_normals @ rotation.T

            shape_signed, _, shape_reverse = signed_surface_distances(
                actual_points, shape_reference, shape_normals
            )
            nominal_signed, _, nominal_reverse = signed_surface_distances(
                actual_points, nominal_reference, nominal_normals
            )
            tolerance = 2.0 * voxel_um
            shape_coverage = float(
                0.5
                * (
                    np.mean(np.abs(shape_signed) <= tolerance)
                    + np.mean(shape_reverse <= tolerance)
                )
            )
            nominal_coverage = float(
                0.5
                * (
                    np.mean(np.abs(nominal_signed) <= tolerance)
                    + np.mean(nominal_reverse <= tolerance)
                )
            )
            shape_stats = distance_statistics(shape_signed)
            nominal_stats = distance_statistics(nominal_signed)
            status, reason = classify_cell(
                corr_score, material_fraction, shape_coverage, len(actual_points), scale
            )

            figure_relative = Path("cell_figures") / f"{cell_id}.png"
            points_relative = Path("surface_points") / f"{cell_id}.npz"
            result = CellResult(
                row=row,
                column=column,
                cell_id=cell_id,
                status=status,
                rejection_reason=reason,
                center_scanner_z=float(center_z),
                center_scanner_y=float(center_y),
                center_scanner_x=float(center_x),
                z_start=z0,
                z_stop=z1,
                y_start=0,
                y_stop=y_stop,
                x_start=x0,
                x_stop=x1,
                threshold_raw=threshold,
                material_fraction=material_fraction,
                template_correlation=corr_score,
                scale_scanner_z=float(scale[0]),
                scale_scanner_y=float(scale[1]),
                scale_scanner_x=float(scale[2]),
                shrinkage_scanner_z_percent=float(100.0 * (scale[0] - 1.0)),
                shrinkage_scanner_y_percent=float(100.0 * (scale[1] - 1.0)),
                shrinkage_scanner_x_percent=float(100.0 * (scale[2] - 1.0)),
                actual_surface_points=len(actual_points),
                target_surface_points=len(target_points),
                shape_coverage_92um=shape_coverage,
                nominal_coverage_92um=nominal_coverage,
                shape_signed_mean_um=shape_stats["signed_mean"],
                shape_signed_median_um=shape_stats["signed_median"],
                shape_signed_std_um=shape_stats["signed_std"],
                shape_mae_um=shape_stats["mae"],
                shape_rms_um=shape_stats["rms"],
                shape_p95_abs_um=shape_stats["p95_abs"],
                shape_p99_abs_um=shape_stats["p99_abs"],
                nominal_signed_mean_um=nominal_stats["signed_mean"],
                nominal_signed_median_um=nominal_stats["signed_median"],
                nominal_signed_std_um=nominal_stats["signed_std"],
                nominal_mae_um=nominal_stats["mae"],
                nominal_rms_um=nominal_stats["rms"],
                nominal_p95_abs_um=nominal_stats["p95_abs"],
                nominal_p99_abs_um=nominal_stats["p99_abs"],
                figure=figure_relative.as_posix(),
                points_file=points_relative.as_posix(),
            )
            results.append(result)
            np.savez_compressed(
                output_root / points_relative,
                actual_surface_scanner_zyx_um=actual_points.astype(np.float32),
                shape_reference_scanner_zyx_um=shape_reference.astype(np.float32),
                nominal_reference_scanner_zyx_um=nominal_reference.astype(np.float32),
                shape_signed_deviation_um=shape_signed.astype(np.float32),
                nominal_signed_deviation_um=nominal_signed.astype(np.float32),
                rotation_target_to_ct=rotation.astype(np.float32),
                translation_target_to_ct_um=translation.astype(np.float32),
                local_scale_zyx=scale.astype(np.float32),
            )
            save_cell_figure(
                output_root / figure_relative,
                actual_points,
                shape_reference,
                shape_signed,
                nominal_signed,
                result,
                voxel_um,
            )
            print(
                f"{cell_id}: {status:8s} corr={corr_score:.3f} "
                f"coverage={shape_coverage:.3f} shape_MAE={shape_stats['mae']:.1f} um"
            )

    csv_path = output_root / "unitcell_surface_deviation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)

    accepted = [item for item in results if item.status == "accepted"]
    review = [item for item in results if item.status == "review"]
    metadata = {
        "dataset": resolve_dataset_root(ct_root).name,
        "ct_path": str(resolve_input_paths(ct_root)[0]),
        "target_path": str(resolve_input_paths(ct_root)[1]),
        "ct_shape_scanner_zyx": list(ct.shape),
        "target_shape": list(target.shape),
        "voxel_um": voxel_um,
        "calibration_source": "registration_volumebased_unitcell.py: ct_voxel_spacing=0.0046 cm",
        "template_scale_for_detection": template_scale,
        "through_thickness_y_stop_excluding_bright_substrate": y_stop,
        "phase_anchor_scanner_z": phase_anchor_z,
        "grid_detection": {
            "row_count": int(len(row_centers)),
            "column_count": int(column_count),
            "joint_column_tracking": bool(joint_column_tracking),
            "joint_column_start_range": list(joint_column_start_range),
            "joint_column_pitch_range": list(joint_column_pitch_range),
            "median_longitudinal_pitch_voxels": float(
                np.median(np.diff(row_centers))
            ),
            "median_transverse_pitch_voxels": float(
                np.median(np.diff(column_paths, axis=1))
            ),
        },
        "synthetic_resampling_numerical_floor": numerical_floor,
        "candidate_cells": len(results),
        "accepted_cells": len(accepted),
        "review_cells": len(review),
        "rejected_cells": len(results) - len(accepted) - len(review),
        "interpretation": {
            "positive_signed_deviation": "CT surface outside reference (material excess)",
            "negative_signed_deviation": "CT surface inside reference (material deficit)",
            "nominal": "retains shrinkage and warping",
            "shape_normalized": "target locally scaled, then rigid ICP; shrinkage removed",
            "resolution_warning": "46 um voxels; sub-voxel output is numerical, not metrology accuracy",
        },
    }
    for label, subset in (("accepted", accepted), ("accepted_plus_review", accepted + review)):
        if subset:
            metadata[label] = {
                "count": len(subset),
                "shape_mae_median_um": float(np.median([x.shape_mae_um for x in subset])),
                "shape_p95_abs_median_um": float(np.median([x.shape_p95_abs_um for x in subset])),
                "nominal_mae_median_um": float(np.median([x.nominal_mae_um for x in subset])),
                "scale_zyx_median": [
                    float(np.median([x.scale_scanner_z for x in subset])),
                    float(np.median([x.scale_scanner_y for x in subset])),
                    float(np.median([x.scale_scanner_x for x in subset])),
                ],
            }
    (output_root / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_grid_figure(output_root / "grid_detection.png", correlation_zx, results)
    write_gallery(output_root, results)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct-root", type=Path, default=DEFAULT_CT_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="analysis output directory; defaults to a geometry-specific folder",
    )
    parser.add_argument("--voxel-um", type=float, default=DEFAULT_VOXEL_UM)
    parser.add_argument("--template-scale", type=float, default=0.79)
    parser.add_argument("--y-stop", type=int, default=DEFAULT_Y_STOP)
    parser.add_argument("--phase-anchor-z", type=float, default=DEFAULT_PHASE_ANCHOR_Z)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument(
        "--input-diagnostic",
        action="store_true",
        help="only save raw projections, dimensions, and scanner-Y intensity profiles",
    )
    parser.add_argument(
        "--grid-diagnostic",
        action="store_true",
        help="only detect and plot the candidate unit-cell grid for calibration",
    )
    parser.add_argument(
        "--reclassify-results",
        action="store_true",
        help="reapply explicit topology-calibrated QC gates to existing cell results",
    )
    parser.add_argument("--accept-correlation", type=float, default=0.30)
    parser.add_argument("--accept-coverage", type=float, default=0.52)
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=None,
        help="expected conventional-cell rows; used to choose TPMS correlation phase",
    )
    parser.add_argument("--column-anchor-min-fraction", type=float, default=0.26)
    parser.add_argument("--column-anchor-max-fraction", type=float, default=0.82)
    parser.add_argument("--joint-column-tracking", action="store_true")
    parser.add_argument(
        "--manual-grid-settings",
        action="store_true",
        help=(
            "disable the verified dataset-specific row/column profile and use "
            "the explicit grid arguments exactly as supplied"
        ),
    )
    parser.add_argument("--joint-column-start-min", type=int, default=45)
    parser.add_argument("--joint-column-start-max", type=int, default=115)
    parser.add_argument("--joint-column-pitch-min", type=int, default=38)
    parser.add_argument("--joint-column-pitch-max", type=int, default=55)
    parser.add_argument(
        "--isometric-from-results",
        action="store_true",
        help="only build 3-D isometric figures from existing CSV/NPZ results",
    )
    parser.add_argument(
        "--accepted-ct-only",
        action="store_true",
        help="only render CT geometry for cells marked accepted",
    )
    parser.add_argument(
        "--accepted-location-diagnostics",
        action="store_true",
        help="locate accepted cells on raw CT and test threshold sensitivity",
    )
    parser.add_argument(
        "--accepted-threshold-sweep",
        action="store_true",
        help="sweep raw thresholds below/above Otsu for accepted cells",
    )
    parser.add_argument(
        "--accepted-threshold-offset-min",
        type=float,
        default=-20.0,
        help="minimum raw intensity offset added to selected threshold",
    )
    parser.add_argument(
        "--accepted-threshold-offset-max",
        type=float,
        default=20.0,
        help="maximum raw intensity offset added to selected threshold",
    )
    parser.add_argument(
        "--accepted-threshold-offset-count",
        type=int,
        default=17,
        help="number of threshold offsets sampled between min and max",
    )
    parser.add_argument(
        "--accepted-threshold-include-review",
        action="store_true",
        help="include cells currently marked review in accepted-threshold-sweep",
    )
    parser.add_argument(
        "--robust-icp-quantile",
        type=float,
        default=0.0,
        help="ICP inlier quantile (0 disables), e.g. 0.90 for outlier rejection",
    )
    parser.add_argument(
        "--prune-mask-component-fraction",
        type=float,
        default=0.0,
        help="optional keep-dominant-component fraction for masks (0 disables)",
    )
    parser.add_argument(
        "--accepted-context-isometric",
        action="store_true",
        help="render accepted cells with padded surrounding CT context",
    )
    parser.add_argument(
        "--accepted-affine-context",
        action="store_true",
        help="render accepted cells in locally rotated/scaled/sheared extraction frames",
    )
    parser.add_argument(
        "--accepted-interactive-3d",
        action="store_true",
        help="build an interactive browser viewer for accepted affine CT cells",
    )
    parser.add_argument(
        "--accepted-tape-corrected-3d",
        action="store_true",
        help="build a tape-masked, thickness-adaptive interactive CT viewer",
    )
    parser.add_argument(
        "--accepted-trimmed-slab-3d",
        action="store_true",
        help="build an interactive viewer retaining only a trusted Y slab",
    )
    parser.add_argument(
        "--accepted-one-sided-relaxed-3d",
        action="store_true",
        help="trim only negative Y and show relaxed-threshold candidates in gray",
    )
    parser.add_argument(
        "--export-ideal-stl",
        action="store_true",
        help="export the ideal unit cell tiled to the full detected grid",
    )
    parser.add_argument(
        "--export-ideal-single-cell-stl",
        action="store_true",
        help="export one ideal target unit cell as STL",
    )
    parser.add_argument(
        "--half-thickness-fit",
        action="store_true",
        help="compare full, negative-half, and positive-half target hypotheses",
    )
    parser.add_argument(
        "--beginning-thickness-cut-sweep",
        action="store_true",
        help="jointly zero CT/target over a sweep of beginning-side Y depths",
    )
    parser.add_argument(
        "--best-cut-fit-context-3d",
        action="store_true",
        help="view best-cut full-target fits with context beyond four side faces",
    )
    parser.add_argument(
        "--best-cut-surface-deviation",
        action="store_true",
        help="measure per-cell deviation distributions from best-cut fit masks",
    )
    parser.add_argument(
        "--best-cut-excluded-cell-ids",
        type=str,
        default="",
        help="comma-separated list of cell IDs to exclude from aggregate statistics",
    )
    parser.add_argument(
        "--best-cut-signed-trim-quantile",
        type=float,
        default=0.0,
        help="symmetric quantile per cell to trim tail signed distances before aggregation",
    )
    parser.add_argument(
        "--reassess-all-best-cut",
        action="store_true",
        help="reassess nonaccepted cells using calibrated locked-origin best-cut fits",
    )
    parser.add_argument(
        "--reassessment-threshold-offset-min",
        type=float,
        default=-20.0,
        help="minimum raw intensity offset added to selected thresholds during reassessment",
    )
    parser.add_argument(
        "--reassessment-threshold-offset-max",
        type=float,
        default=20.0,
        help="maximum raw intensity offset added to selected thresholds during reassessment",
    )
    parser.add_argument(
        "--reassessment-threshold-offset-count",
        type=int,
        default=9,
        help="number of reassessment threshold offsets sampled between min and max",
    )
    parser.add_argument(
        "--global-center-deformation",
        action="store_true",
        help="estimate in-plane shrinkage and warp from QC-filtered cell centers",
    )
    parser.add_argument(
        "--global-deformation-visuals",
        action="store_true",
        help="create clear static and interactive whole-structure deformation views",
    )
    parser.add_argument(
        "--stl-step-size",
        type=int,
        default=1,
        help="marching-cubes step: 1 full voxel resolution, 2 lighter preview",
    )
    parser.add_argument(
        "--trusted-start-y",
        type=int,
        default=6,
        help="first retained scanner-Y slice for trusted-slab extraction",
    )
    parser.add_argument(
        "--tape-start-y",
        type=int,
        default=49,
        help="first scanner-Y slice treated as tape/unknown",
    )
    parser.add_argument(
        "--adaptive-offset",
        type=float,
        default=-2.0,
        help="offset applied to the per-Y adaptive material threshold",
    )
    parser.add_argument(
        "--context-threshold-offset",
        type=float,
        default=-10.0,
        help="negative raw-count offset for relaxed diagnostic context",
    )
    parser.add_argument(
        "--context-padding-voxels",
        type=int,
        default=12,
        help="padding around accepted cell for context renderings",
    )
    parser.add_argument(
        "--max-cut-voxels",
        type=int,
        default=24,
        help="maximum beginning-side thickness cutoff tested",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root = _coerce_output_root(args.ct_root, args.output_root)
    _apply_known_grid_profile(args)
    if args.input_diagnostic:
        figure, summary = create_input_diagnostic(args.ct_root, args.output_root)
        print(f"Created raw input diagnostic: {figure}")
        print(f"Created raw input summary: {summary}")
        return
    if args.grid_diagnostic:
        figure, summary = create_grid_calibration_diagnostic(
            args.ct_root,
            args.output_root,
            args.template_scale,
            args.y_stop,
            args.phase_anchor_z,
            args.columns,
            args.expected_rows,
            args.joint_column_tracking,
            (args.joint_column_start_min, args.joint_column_start_max),
            (args.joint_column_pitch_min, args.joint_column_pitch_max),
            args.column_anchor_min_fraction,
            args.column_anchor_max_fraction,
        )
        print(f"Created grid calibration diagnostic: {figure}")
        print(f"Created grid calibration summary: {summary}")
        return
    if args.reclassify_results:
        grid, gallery = reclassify_existing_results(
            args.ct_root,
            args.output_root,
            args.accept_correlation,
            args.accept_coverage,
        )
        print(f"Created reclassified grid: {grid}")
        print(f"Created reclassified gallery: {gallery}")
        return
    if args.global_deformation_visuals:
        figure, interactive = create_global_deformation_visuals(
            args.output_root,
            args.voxel_um,
        )
        print(f"Created global shrinkage/warping visual: {figure}")
        print(f"Created interactive whole-structure deformation view: {interactive}")
        return
    if args.global_center_deformation:
        report, figure, center_qc = create_global_center_deformation_analysis(
            args.ct_root,
            args.output_root,
            args.voxel_um,
        )
        print(f"Created global deformation report: {report}")
        print(f"Created global deformation figure: {figure}")
        print(f"Created center QC table: {center_qc}")
        return
    if args.reassess_all_best_cut:
        gallery, newly_accepted = create_updated_all_cell_reassessment(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            valid_y_stop=args.tape_start_y,
            threshold_offset_min=args.reassessment_threshold_offset_min,
            threshold_offset_max=args.reassessment_threshold_offset_max,
            threshold_offset_count=args.reassessment_threshold_offset_count,
            prune_mask_component_fraction=args.prune_mask_component_fraction,
        )
        print(f"Created updated reassessment gallery: {gallery}")
        print(f"Created newly accepted-cell table: {newly_accepted}")
        return
    if args.best_cut_surface_deviation:
        gallery, summary, overview = create_best_cut_surface_deviation_distributions(
            args.output_root,
            args.voxel_um,
            excluded_cell_ids=_parse_cell_id_csv(args.best_cut_excluded_cell_ids),
            signed_trim_quantile=args.best_cut_signed_trim_quantile,
        )
        print(f"Created best-cut deviation gallery: {gallery}")
        print(f"Created best-cut deviation summary: {summary}")
        print(f"Created best-cut deviation overview: {overview}")
        return
    if args.best_cut_fit_context_3d:
        destination = create_best_cut_fit_context_viewer(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
            valid_y_stop=args.tape_start_y,
        )
        print(f"Created best-cut fit/context 3-D viewer: {destination}")
        return
    if args.beginning_thickness_cut_sweep:
        destination = create_beginning_thickness_cut_sweep(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            alignment_y_start=args.trusted_start_y,
            valid_y_stop=args.tape_start_y,
            max_cut_voxels=args.max_cut_voxels,
        )
        print(f"Created beginning-thickness cut sweep: {destination}")
        return
    if args.half_thickness_fit:
        outputs = create_half_thickness_hypothesis_fit(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            valid_y_start=args.trusted_start_y,
            valid_y_stop=args.tape_start_y,
        )
        print(f"Created {len(outputs)} half-thickness hypothesis-fit figures")
        return
    if args.export_ideal_single_cell_stl:
        destination = export_detected_ideal_target_stl(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            step_size=args.stl_step_size,
            repeats_zyx=(1, 1, 1),
        )
        print(f"Created ideal single-cell STL: {destination}")
        return
    if args.export_ideal_stl:
        destination = export_detected_ideal_target_stl(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            step_size=args.stl_step_size,
        )
        print(f"Created detected-grid ideal STL: {destination}")
        return
    if args.accepted_one_sided_relaxed_3d:
        destination = create_accepted_interactive_3d_viewer(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
            one_sided_trim=True,
            trusted_start_y=args.trusted_start_y,
            context_threshold_offset=args.context_threshold_offset,
        )
        print(f"Created one-sided relaxed-context 3-D viewer: {destination}")
        return
    if args.accepted_trimmed_slab_3d:
        destination = create_accepted_interactive_3d_viewer(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
            tape_start_y=args.tape_start_y,
            slab_trimmed=True,
            trusted_start_y=args.trusted_start_y,
        )
        print(f"Created trusted-slab interactive 3-D viewer: {destination}")
        return
    if args.accepted_tape_corrected_3d:
        destination = create_accepted_interactive_3d_viewer(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
            tape_corrected=True,
            tape_start_y=args.tape_start_y,
            adaptive_offset=args.adaptive_offset,
        )
        print(f"Created tape-corrected interactive 3-D viewer: {destination}")
        return
    if args.accepted_interactive_3d:
        destination = create_accepted_interactive_3d_viewer(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
        )
        print(f"Created interactive 3-D viewer: {destination}")
        return
    if args.accepted_affine_context:
        outputs = create_accepted_affine_context_figures(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
        )
        print(f"Created {len(outputs)} accepted-cell local-affine context views")
        return
    if args.accepted_context_isometric:
        outputs = create_accepted_context_isometric_figures(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            padding_voxels=args.context_padding_voxels,
        )
        print(f"Created {len(outputs)} accepted-cell context views")
        return
    if args.accepted_threshold_sweep:
        outputs = create_accepted_threshold_sweep(
            args.ct_root,
            args.output_root,
            args.voxel_um,
            offset_min=args.accepted_threshold_offset_min,
            offset_max=args.accepted_threshold_offset_max,
            offset_count=args.accepted_threshold_offset_count,
            include_review=args.accepted_threshold_include_review,
        )
        print(f"Created {len(outputs)} accepted-cell threshold sweeps")
        return
    if args.accepted_location_diagnostics:
        outputs = create_accepted_location_diagnostics(args.ct_root, args.output_root)
        print(f"Created {len(outputs)} raw-CT location/diagnostic figures")
        return
    if args.accepted_ct_only:
        outputs = create_accepted_ct_only_figures(
            args.ct_root, args.output_root, args.voxel_um
        )
        print(f"Created {len(outputs)} accepted CT-only figures in {args.output_root}")
        return
    if args.isometric_from_results:
        outputs = create_isometric_figures(args.output_root)
        print(f"Created {len(outputs)} isometric figures in {args.output_root}")
        return
    results = analyze(
        args.ct_root,
        args.output_root,
        args.voxel_um,
        args.template_scale,
        args.y_stop,
        args.phase_anchor_z,
        args.columns,
        expected_row_count=args.expected_rows,
        column_anchor_min_fraction=args.column_anchor_min_fraction,
        column_anchor_max_fraction=args.column_anchor_max_fraction,
        joint_column_tracking=args.joint_column_tracking,
        joint_column_start_range=(
            args.joint_column_start_min,
            args.joint_column_start_max,
        ),
        joint_column_pitch_range=(
            args.joint_column_pitch_min,
            args.joint_column_pitch_max,
        ),
        robust_icp_quantile=args.robust_icp_quantile,
        prune_mask_component_fraction=args.prune_mask_component_fraction,
    )
    counts = {status: sum(item.status == status for item in results) for status in ("accepted", "review", "rejected")}
    print(f"Finished {len(results)} cells: {counts}")
    outputs = create_isometric_figures(args.output_root)
    print(f"Created {len(outputs)} isometric verification figures")
    print(f"Results: {args.output_root}")


if __name__ == "__main__":
    main()
