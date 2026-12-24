
from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import (
    correlate,
    gaussian_filter,
    map_coordinates,
    zoom,
    shift as ndi_shift,
    distance_transform_edt,
    label as ndi_label,
    binary_fill_holes,
)
from scipy.stats import spearmanr


@dataclass
class Config:
    data_root: str = "/kaggle/input"
    case_id: str = "A_001"
    output_root: str = "/kaggle/working/trackrad_of_deformation_validation_A_001"

    # Chronological protocol.
    fit_fraction: float = 0.35
    calibration_fraction: float = 0.15
    reference_frame_index: int = 0

    # TrackRAD released image grid: 1 x 1 mm in-plane.
    grid_mm: float = 1.0

    # ROI defined from first target only.
    roi_margin_mm: float = 60.0

    # Frozen fitting-only intensity normalization.
    intensity_low_percentile: float = 1.0
    intensity_high_percentile: float = 99.0

    # Corrected pyramidal Horn-Schunck.
    hs_alpha_candidates: Tuple[float, ...] = (
        0.05, 0.10, 0.20, 0.50, 1.00, 2.00
    )
    hs_iterations: int = 80
    hs_tolerance: float = 1e-4
    pyramid_levels: int = 4
    pyramid_scale: float = 0.5
    warps_per_level: int = 3

    # Reference-only synthetic pass/fail gate.
    synthetic_shifts_mm: Tuple[Tuple[float, float], ...] = (
        (3.0, 0.0),
        (0.0, 3.0),
        (6.0, 4.0),
        (10.0, 0.0),
    )
    synthetic_median_error_limit_mm: float = 2.0
    synthetic_max_error_limit_mm: float = 4.0

    # Real fit-image alpha selection. No future labels are used.
    n_fit_frames_for_alpha: int = 5
    max_fit_fold_fraction: float = 0.005
    max_fit_extreme_jacobian_fraction: float = 0.10
    jacobian_low: float = 0.25
    jacobian_high: float = 4.0

    # Calibration-stage acceptance before POD can be considered.
    min_calibration_dice_gain_over_repeat: float = 0.01

    # Cache expensive flow pairs.
    use_cache: bool = True


# ---------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------

def discover_case_dir(root: Path, case_id: str) -> Path:
    root = Path(root)
    frame_name = f"{case_id}_frames.mha"
    candidates = []

    for frame_path in root.rglob(frame_name):
        if frame_path.parent.name != "images":
            continue

        case_dir = frame_path.parent.parent

        if (
            (case_dir / "targets" / f"{case_id}_first_label.mha").exists()
            and (case_dir / "targets" / f"{case_id}_labels.mha").exists()
            and (case_dir / "frame-rate.json").exists()
        ):
            candidates.append(case_dir)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find complete labeled TrackRAD case {case_id!r} under {root}."
        )

    if len(candidates) > 1:
        print("Multiple case folders found; using:", candidates[0])

    return candidates[0]


def read_mha(path: Path):
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    array = np.asarray(sitk.GetArrayFromImage(image))

    metadata = {
        "sitk_size": tuple(int(v) for v in image.GetSize()),
        "sitk_spacing": tuple(float(v) for v in image.GetSpacing()),
        "sitk_origin": tuple(float(v) for v in image.GetOrigin()),
        "sitk_direction": tuple(float(v) for v in image.GetDirection()),
    }

    return array, metadata


def read_json_numeric(path: Path) -> float:
    obj = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(obj, (int, float)):
        return float(obj)

    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, (int, float)):
                return float(value)

    raise ValueError(f"No numeric scalar found in {path}")


def coerce_to_thw(array, expected_spatial, expected_T=None):
    x = np.squeeze(np.asarray(array))

    if x.ndim == 2:
        return x[None]

    if x.ndim != 3:
        raise ValueError(f"Expected 2-D/3-D array, got {x.shape}")

    expected_spatial = tuple(int(v) for v in expected_spatial)
    candidates = []

    for time_axis in range(3):
        spatial_axes = [a for a in range(3) if a != time_axis]
        spatial_shape = tuple(int(x.shape[a]) for a in spatial_axes)

        if spatial_shape == expected_spatial:
            candidates.append(time_axis)

    if expected_T is not None:
        candidates = [
            a for a in candidates
            if int(x.shape[a]) == int(expected_T)
        ]

    if len(candidates) != 1:
        raise ValueError(
            f"Could not uniquely infer time axis for raw shape {x.shape}; "
            f"expected_spatial={expected_spatial}, expected_T={expected_T}, "
            f"candidates={candidates}"
        )

    return np.moveaxis(x, candidates[0], 0)


def load_case(cfg: Config) -> Dict:
    case_dir = discover_case_dir(Path(cfg.data_root), cfg.case_id)

    first_raw, first_meta = read_mha(
        case_dir / "targets" / f"{cfg.case_id}_first_label.mha"
    )

    first_label = np.squeeze(first_raw).astype(bool)

    if first_label.ndim != 2:
        raise ValueError(
            f"First target must resolve to a 2-D mask; got {first_label.shape}"
        )

    spatial_shape = first_label.shape

    frames_raw, frame_meta = read_mha(
        case_dir / "images" / f"{cfg.case_id}_frames.mha"
    )

    labels_raw, label_meta = read_mha(
        case_dir / "targets" / f"{cfg.case_id}_labels.mha"
    )

    frames = coerce_to_thw(
        frames_raw,
        expected_spatial=spatial_shape,
    ).astype(np.float32)

    labels = coerce_to_thw(
        labels_raw,
        expected_spatial=spatial_shape,
        expected_T=frames.shape[0],
    ).astype(bool)

    if frames.shape != labels.shape:
        raise ValueError(
            f"Frames/labels mismatch after temporal-axis normalization: "
            f"{frames.shape} vs {labels.shape}"
        )

    fps = read_json_numeric(case_dir / "frame-rate.json")

    return {
        "case_dir": case_dir,
        "frames_raw": frames,
        "labels_eval_only": labels,
        "first_label": first_label,
        "fps": fps,
        "dt_s": 1.0 / fps,
        "frame_meta": frame_meta,
        "label_meta": label_meta,
        "first_meta": first_meta,
        "raw_shapes": {
            "frames": tuple(int(v) for v in np.asarray(frames_raw).shape),
            "labels": tuple(int(v) for v in np.asarray(labels_raw).shape),
            "first_label": tuple(int(v) for v in np.asarray(first_raw).shape),
        },
    }


def chronological_split(T, fit_fraction, calibration_fraction):
    fit_end = int(np.floor(T * fit_fraction))
    cal_end = int(np.floor(T * (fit_fraction + calibration_fraction)))

    if not (3 <= fit_end < cal_end < T):
        raise ValueError(
            f"Invalid split: T={T}, fit_end={fit_end}, cal_end={cal_end}"
        )

    return {
        "fit": np.arange(0, fit_end, dtype=int),
        "cal": np.arange(fit_end, cal_end, dtype=int),
        "test": np.arange(cal_end, T, dtype=int),
    }


# ---------------------------------------------------------------------
# Leakage-safe preprocessing
# ---------------------------------------------------------------------

def roi_from_reference_mask(reference_mask, margin_mm, grid_mm):
    ys, xs = np.where(reference_mask)

    if len(xs) == 0:
        raise ValueError("Reference target is empty.")

    margin_cells = int(np.ceil(margin_mm / grid_mm))

    y0 = max(0, int(ys.min()) - margin_cells)
    y1 = min(reference_mask.shape[0], int(ys.max()) + 1 + margin_cells)
    x0 = max(0, int(xs.min()) - margin_cells)
    x1 = min(reference_mask.shape[1], int(xs.max()) + 1 + margin_cells)

    return (slice(y0, y1), slice(x0, x1))


def fit_frozen_intensity_transform(
    frames,
    fit_indices,
    roi,
    low_percentile,
    high_percentile,
):
    values = frames[
        fit_indices,
        roi[0],
        roi[1],
    ].reshape(-1)

    lo = float(np.percentile(values, low_percentile))
    hi = float(np.percentile(values, high_percentile))

    if not hi > lo:
        raise ValueError("Frozen intensity transform has zero range.")

    return {"lo": lo, "hi": hi}


def apply_frozen_intensity_transform(frames, transform):
    lo = transform["lo"]
    hi = transform["hi"]

    normalized = (
        frames.astype(np.float32) - lo
    ) / (hi - lo)

    return np.clip(
        normalized,
        0.0,
        1.0,
    )


def embed_roi_mask(mask_roi, full_shape, roi):
    full = np.zeros(full_shape, dtype=bool)
    full[roi[0], roi[1]] = mask_roi
    return full


# ---------------------------------------------------------------------
# Correct pyramidal Horn-Schunck
# ---------------------------------------------------------------------

def hs_small_increment(I1, I2, alpha, iterations, tolerance):
    """
    Flow F from I1 to I2 satisfying approximately:
        I2(x + F(x)) ~= I1(x).

    Derivative stencils are applied using correlate(), preserving the
    intended sign.
    """
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)

    kx = 0.25 * np.array([
        [-1.0, 1.0],
        [-1.0, 1.0],
    ])

    ky = 0.25 * np.array([
        [-1.0, -1.0],
        [ 1.0,  1.0],
    ])

    kt = 0.25 * np.ones((2, 2), dtype=float)

    Ix = (
        correlate(I1, kx, mode="nearest")
        + correlate(I2, kx, mode="nearest")
    )

    Iy = (
        correlate(I1, ky, mode="nearest")
        + correlate(I2, ky, mode="nearest")
    )

    It = (
        correlate(I2, kt, mode="nearest")
        - correlate(I1, kt, mode="nearest")
    )

    average_kernel = np.array([
        [1/12, 1/6, 1/12],
        [1/6,  0.0, 1/6],
        [1/12, 1/6, 1/12],
    ], dtype=float)

    u = np.zeros_like(I1)
    v = np.zeros_like(I1)

    denominator = (
        alpha**2
        + Ix**2
        + Iy**2
        + 1e-12
    )

    for _ in range(int(iterations)):
        u_bar = correlate(
            u,
            average_kernel,
            mode="nearest",
        )

        v_bar = correlate(
            v,
            average_kernel,
            mode="nearest",
        )

        residual = (
            Ix * u_bar
            + Iy * v_bar
            + It
        )

        u_new = (
            u_bar
            - Ix * residual / denominator
        )

        v_new = (
            v_bar
            - Iy * residual / denominator
        )

        delta = max(
            float(np.max(np.abs(u_new - u))),
            float(np.max(np.abs(v_new - v))),
        )

        u, v = u_new, v_new

        if delta < tolerance:
            break

    return np.stack([u, v], axis=-1)


def warp_second_to_first(I2, flow_grid):
    H, W = I2.shape

    yy, xx = np.meshgrid(
        np.arange(H, dtype=float),
        np.arange(W, dtype=float),
        indexing="ij",
    )

    return map_coordinates(
        I2,
        [
            yy + flow_grid[..., 1],
            xx + flow_grid[..., 0],
        ],
        order=1,
        mode="nearest",
    )


def build_pyramid(image, levels, scale):
    pyramid = [np.asarray(image, dtype=float)]

    for _ in range(1, int(levels)):
        previous = pyramid[-1]

        if min(previous.shape) < 32:
            break

        smaller = zoom(
            gaussian_filter(previous, sigma=1.0),
            zoom=(scale, scale),
            order=1,
        )

        if min(smaller.shape) < 16:
            break

        pyramid.append(smaller)

    return pyramid


def resize_flow(flow, target_shape):
    h, w = flow.shape[:2]
    H, W = target_shape

    sy = H / h
    sx = W / w

    u = zoom(
        flow[..., 0],
        zoom=(sy, sx),
        order=1,
    ) * sx

    v = zoom(
        flow[..., 1],
        zoom=(sy, sx),
        order=1,
    ) * sy

    u = u[:H, :W]
    v = v[:H, :W]

    if u.shape != (H, W):
        uu = np.zeros((H, W), dtype=float)
        vv = np.zeros((H, W), dtype=float)

        hh = min(H, u.shape[0])
        ww = min(W, u.shape[1])

        uu[:hh, :ww] = u[:hh, :ww]
        vv[:hh, :ww] = v[:hh, :ww]

        u, v = uu, vv

    return np.stack([u, v], axis=-1)


def pyramidal_hs_forward(I1, I2, alpha, cfg: Config):
    p1 = build_pyramid(
        I1,
        cfg.pyramid_levels,
        cfg.pyramid_scale,
    )

    p2 = build_pyramid(
        I2,
        cfg.pyramid_levels,
        cfg.pyramid_scale,
    )

    L = min(len(p1), len(p2))
    p1 = p1[:L]
    p2 = p2[:L]

    flow = np.zeros(
        (*p1[-1].shape, 2),
        dtype=float,
    )

    for level in range(L - 1, -1, -1):
        A = p1[level]
        B = p2[level]

        if flow.shape[:2] != A.shape:
            flow = resize_flow(
                flow,
                A.shape,
            )

        for _ in range(cfg.warps_per_level):
            B_warped = warp_second_to_first(
                B,
                flow,
            )

            increment = hs_small_increment(
                A,
                B_warped,
                alpha=alpha,
                iterations=cfg.hs_iterations,
                tolerance=cfg.hs_tolerance,
            )

            flow = flow + increment

    return flow


def flow_pair(reference, current, alpha, cfg: Config):
    """
    F: reference -> current, on reference grid:
        current(x + F(x)) ~= reference(x)

    B: current -> reference, on current grid:
        reference(y + B(y)) ~= current(y)

    For mask pullback:
        D = -B * grid_mm
        current mask prediction(y) = reference_mask(y - D/grid_mm)
                                   = reference_mask(y + B(y))
    """
    F = pyramidal_hs_forward(
        reference,
        current,
        alpha,
        cfg,
    )

    B = pyramidal_hs_forward(
        current,
        reference,
        alpha,
        cfg,
    )

    return F, B


def alpha_tag(alpha):
    return (
        f"{float(alpha):.4f}"
        .replace(".", "p")
    )


def cached_flow_pair(
    reference,
    current,
    alpha,
    frame_index,
    cache_root,
    cfg,
):
    cache_root = Path(cache_root)
    cache_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        cache_root
        / f"alpha_{alpha_tag(alpha)}_frame_{int(frame_index):04d}.npz"
    )

    if cfg.use_cache and path.exists():
        data = np.load(path)
        return (
            data["F"],
            data["B"],
        )

    F, B = flow_pair(
        reference,
        current,
        alpha,
        cfg,
    )

    if cfg.use_cache:
        np.savez_compressed(
            path,
            F=F.astype(np.float32),
            B=B.astype(np.float32),
        )

    return F, B


# ---------------------------------------------------------------------
# Continuous SDF propagation and legacy binary warp
# ---------------------------------------------------------------------

def signed_distance_mm(mask, grid_mm):
    """
    Negative inside, positive outside.
    """
    mask = np.asarray(mask, bool)

    outside = distance_transform_edt(
        ~mask,
        sampling=(grid_mm, grid_mm),
    )

    inside = distance_transform_edt(
        mask,
        sampling=(grid_mm, grid_mm),
    )

    return outside - inside


def backward_source_coordinates(B_grid):
    """
    Current-grid coordinate y maps to reference y + B(y).
    """
    H, W = B_grid.shape[:2]

    yy, xx = np.meshgrid(
        np.arange(H, dtype=float),
        np.arange(W, dtype=float),
        indexing="ij",
    )

    source_y = yy + B_grid[..., 1]
    source_x = xx + B_grid[..., 0]

    valid = (
        (source_x >= 0)
        & (source_x <= W - 1)
        & (source_y >= 0)
        & (source_y <= H - 1)
    )

    return source_y, source_x, valid


def warp_binary_nearest(reference_mask, B_grid):
    source_y, source_x, _ = backward_source_coordinates(
        B_grid
    )

    warped = map_coordinates(
        reference_mask.astype(float),
        [source_y, source_x],
        order=0,
        mode="constant",
        cval=0.0,
    )

    return warped >= 0.5


def warp_sdf(reference_sdf_mm, B_grid):
    source_y, source_x, _ = backward_source_coordinates(
        B_grid
    )

    cval = float(
        np.nanmax(
            np.abs(reference_sdf_mm)
        )
        + 10.0
    )

    warped_sdf = map_coordinates(
        reference_sdf_mm,
        [source_y, source_x],
        order=1,
        mode="constant",
        cval=cval,
    )

    return warped_sdf <= 0.0


def warp_reference_image(reference, B_grid):
    source_y, source_x, valid = backward_source_coordinates(
        B_grid
    )

    warped = map_coordinates(
        reference,
        [source_y, source_x],
        order=1,
        mode="nearest",
    )

    return warped, valid


# ---------------------------------------------------------------------
# Flow validity: photometric, forward-backward, Jacobian
# ---------------------------------------------------------------------

def sample_flow_at(flow, sample_y, sample_x):
    u = map_coordinates(
        flow[..., 0],
        [sample_y, sample_x],
        order=1,
        mode="nearest",
    )

    v = map_coordinates(
        flow[..., 1],
        [sample_y, sample_x],
        order=1,
        mode="nearest",
    )

    return np.stack([u, v], axis=-1)


def forward_backward_consistency_mm(
    F_grid,
    B_grid,
    grid_mm,
):
    H, W = F_grid.shape[:2]

    yy, xx = np.meshgrid(
        np.arange(H, dtype=float),
        np.arange(W, dtype=float),
        indexing="ij",
    )

    current_y = yy + F_grid[..., 1]
    current_x = xx + F_grid[..., 0]

    valid = (
        (current_x >= 0)
        & (current_x <= W - 1)
        & (current_y >= 0)
        & (current_y <= H - 1)
    )

    B_at_forward = sample_flow_at(
        B_grid,
        current_y,
        current_x,
    )

    residual_grid = (
        F_grid
        + B_at_forward
    )

    residual_mm = (
        np.linalg.norm(
            residual_grid,
            axis=-1,
        )
        * grid_mm
    )

    motion_mm = (
        np.linalg.norm(
            F_grid,
            axis=-1,
        )
        * grid_mm
    )

    values = residual_mm[valid]
    motion_values = motion_mm[valid]

    if len(values) == 0:
        return {
            "fb_median_mm": np.nan,
            "fb_p95_mm": np.nan,
            "forward_motion_median_mm": np.nan,
            "fb_relative": np.nan,
        }

    median_fb = float(
        np.median(values)
    )

    median_motion = float(
        np.median(motion_values)
    )

    return {
        "fb_median_mm": median_fb,
        "fb_p95_mm": float(
            np.percentile(
                values,
                95,
            )
        ),
        "forward_motion_median_mm": median_motion,
        "fb_relative": float(
            median_fb
            / max(
                median_motion,
                grid_mm,
            )
        ),
    }


def jacobian_determinant_flow(
    flow_grid,
    grid_mm,
):
    """
    Jacobian determinant of physical map:
        phi(x) = x + flow(x).

    flow_grid is in grid steps; convert to mm first. Derivatives are
    taken with respect to mm, so the result is dimensionless.
    """
    u_mm = flow_grid[..., 0] * grid_mm
    v_mm = flow_grid[..., 1] * grid_mm

    du_dy, du_dx = np.gradient(
        u_mm,
        grid_mm,
        grid_mm,
    )

    dv_dy, dv_dx = np.gradient(
        v_mm,
        grid_mm,
        grid_mm,
    )

    return (
        (1.0 + du_dx)
        * (1.0 + dv_dy)
        - du_dy * dv_dx
    )


def jacobian_summary(
    J,
    low,
    high,
):
    finite = np.isfinite(J)
    values = J[finite]

    if len(values) == 0:
        return {
            "fold_fraction": np.nan,
            "extreme_fraction": np.nan,
            "median_abs_log_jacobian": np.nan,
            "jacobian_median": np.nan,
            "jacobian_p05": np.nan,
            "jacobian_p95": np.nan,
        }

    positive = values[values > 0]

    if len(positive):
        log_term = float(
            np.median(
                np.abs(
                    np.log(
                        np.clip(
                            positive,
                            1e-6,
                            1e6,
                        )
                    )
                )
            )
        )
    else:
        log_term = np.inf

    return {
        "fold_fraction": float(
            np.mean(values <= 0.0)
        ),
        "extreme_fraction": float(
            np.mean(
                (values < low)
                | (values > high)
            )
        ),
        "median_abs_log_jacobian": log_term,
        "jacobian_median": float(
            np.median(values)
        ),
        "jacobian_p05": float(
            np.percentile(values, 5)
        ),
        "jacobian_p95": float(
            np.percentile(values, 95)
        ),
    }


def pair_diagnostics(
    reference,
    current,
    F_grid,
    B_grid,
    cfg,
):
    warped_reference, valid = warp_reference_image(
        reference,
        B_grid,
    )

    if np.any(valid):
        photo_mae = float(
            np.mean(
                np.abs(
                    current[valid]
                    - warped_reference[valid]
                )
            )
        )

        unwarped_mae = float(
            np.mean(
                np.abs(
                    current[valid]
                    - reference[valid]
                )
            )
        )
    else:
        photo_mae = np.nan
        unwarped_mae = np.nan

    photo_ratio = float(
        photo_mae
        / max(
            unwarped_mae,
            1e-8,
        )
    )

    fb = forward_backward_consistency_mm(
        F_grid,
        B_grid,
        cfg.grid_mm,
    )

    JF = jacobian_determinant_flow(
        F_grid,
        cfg.grid_mm,
    )

    JB = jacobian_determinant_flow(
        B_grid,
        cfg.grid_mm,
    )

    jf = jacobian_summary(
        JF,
        cfg.jacobian_low,
        cfg.jacobian_high,
    )

    jb = jacobian_summary(
        JB,
        cfg.jacobian_low,
        cfg.jacobian_high,
    )

    return {
        "photometric_mae": photo_mae,
        "unwarped_photometric_mae": unwarped_mae,
        "photometric_ratio": photo_ratio,
        **fb,
        "forward_fold_fraction": jf["fold_fraction"],
        "forward_extreme_fraction": jf["extreme_fraction"],
        "forward_median_abs_log_jacobian": jf[
            "median_abs_log_jacobian"
        ],
        "forward_jacobian_median": jf["jacobian_median"],
        "forward_jacobian_p05": jf["jacobian_p05"],
        "forward_jacobian_p95": jf["jacobian_p95"],
        "backward_fold_fraction": jb["fold_fraction"],
        "backward_extreme_fraction": jb["extreme_fraction"],
        "backward_median_abs_log_jacobian": jb[
            "median_abs_log_jacobian"
        ],
        "backward_jacobian_median": jb["jacobian_median"],
        "backward_jacobian_p05": jb["jacobian_p05"],
        "backward_jacobian_p95": jb["jacobian_p95"],
        "worst_fold_fraction": max(
            jf["fold_fraction"],
            jb["fold_fraction"],
        ),
        "worst_extreme_fraction": max(
            jf["extreme_fraction"],
            jb["extreme_fraction"],
        ),
        "mean_log_jacobian_penalty": float(
            0.5
            * (
                jf["median_abs_log_jacobian"]
                + jb["median_abs_log_jacobian"]
            )
        ),
    }


# ---------------------------------------------------------------------
# Synthetic translation validation
# ---------------------------------------------------------------------

def centroid_mm(mask, grid_mm):
    pts = np.argwhere(
        np.asarray(mask, bool)
    )

    if len(pts) == 0:
        return np.array([
            np.nan,
            np.nan,
        ])

    y, x = pts.mean(axis=0)

    return np.array([
        x * grid_mm,
        y * grid_mm,
    ])


def synthetic_validation_for_alpha(
    reference,
    reference_mask,
    alpha,
    cfg,
):
    rows = []

    for true_u_mm, true_v_mm in cfg.synthetic_shifts_mm:
        shift_y = true_v_mm / cfg.grid_mm
        shift_x = true_u_mm / cfg.grid_mm

        current = ndi_shift(
            reference,
            shift=(shift_y, shift_x),
            order=1,
            mode="nearest",
        )

        current_mask = ndi_shift(
            reference_mask.astype(float),
            shift=(shift_y, shift_x),
            order=0,
            mode="constant",
            cval=0.0,
        ) >= 0.5

        F, B = flow_pair(
            reference,
            current,
            alpha,
            cfg,
        )

        D_mm = (
            -B
            * cfg.grid_mm
        )

        values = D_mm[
            current_mask
        ]

        u_hat = float(
            np.median(
                values[:, 0]
            )
        )

        v_hat = float(
            np.median(
                values[:, 1]
            )
        )

        vector_error = float(
            np.hypot(
                u_hat - true_u_mm,
                v_hat - true_v_mm,
            )
        )

        sdf = signed_distance_mm(
            reference_mask,
            cfg.grid_mm,
        )

        predicted_sdf = warp_sdf(
            sdf,
            B,
        )

        centroid_error = float(
            np.linalg.norm(
                centroid_mm(
                    predicted_sdf,
                    cfg.grid_mm,
                )
                - centroid_mm(
                    current_mask,
                    cfg.grid_mm,
                )
            )
        )

        rows.append({
            "hs_alpha": float(alpha),
            "true_u_mm": true_u_mm,
            "true_v_mm": true_v_mm,
            "estimated_u_mm": u_hat,
            "estimated_v_mm": v_hat,
            "flow_vector_error_mm": vector_error,
            "sdf_centroid_error_mm": centroid_error,
        })

    table = pd.DataFrame(
        rows
    )

    median_error = float(
        table[
            "flow_vector_error_mm"
        ].median()
    )

    max_error = float(
        table[
            "flow_vector_error_mm"
        ].max()
    )

    return table, {
        "hs_alpha": float(alpha),
        "synthetic_median_vector_error_mm": median_error,
        "synthetic_max_vector_error_mm": max_error,
        "synthetic_pass": bool(
            median_error
            <= cfg.synthetic_median_error_limit_mm
            and max_error
            <= cfg.synthetic_max_error_limit_mm
        ),
    }


# ---------------------------------------------------------------------
# Alpha selection on real fit images
# ---------------------------------------------------------------------

def choose_fit_sample_indices(fit_indices, n):
    candidates = fit_indices[
        fit_indices != fit_indices[0]
    ]

    if len(candidates) <= n:
        return candidates

    positions = np.linspace(
        0,
        len(candidates) - 1,
        n,
        dtype=int,
    )

    return candidates[positions]


def score_alpha_on_fit_images(
    reference,
    frames_roi,
    fit_indices,
    alpha,
    cache_root,
    cfg,
):
    rows = []

    for frame_idx in fit_indices:
        current = frames_roi[
            frame_idx
        ]

        F, B = cached_flow_pair(
            reference,
            current,
            alpha,
            frame_idx,
            cache_root,
            cfg,
        )

        diagnostics = pair_diagnostics(
            reference,
            current,
            F,
            B,
            cfg,
        )

        rows.append({
            "frame": int(frame_idx),
            **diagnostics,
        })

    table = pd.DataFrame(rows)

    summary = {
        "fit_photometric_ratio": float(
            table[
                "photometric_ratio"
            ].median()
        ),
        "fit_fb_relative": float(
            table[
                "fb_relative"
            ].median()
        ),
        "fit_worst_fold_fraction": float(
            table[
                "worst_fold_fraction"
            ].median()
        ),
        "fit_worst_extreme_fraction": float(
            table[
                "worst_extreme_fraction"
            ].median()
        ),
        "fit_log_jacobian_penalty": float(
            table[
                "mean_log_jacobian_penalty"
            ].median()
        ),
    }

    summary["fit_deformation_feasible"] = bool(
        summary[
            "fit_worst_fold_fraction"
        ] <= cfg.max_fit_fold_fraction
        and summary[
            "fit_worst_extreme_fraction"
        ] <= cfg.max_fit_extreme_jacobian_fraction
    )

    summary["fit_unsupervised_score"] = float(
        summary["fit_photometric_ratio"]
        + summary["fit_fb_relative"]
        + summary["fit_log_jacobian_penalty"]
    )

    return table, summary


def select_alpha(
    reference,
    reference_mask,
    frames_roi,
    split,
    cache_root,
    cfg,
):
    fit_sample = choose_fit_sample_indices(
        split["fit"],
        cfg.n_fit_frames_for_alpha,
    )

    summary_rows = []
    synthetic_tables = []
    fit_tables = []

    for alpha in cfg.hs_alpha_candidates:
        print(
            f"Alpha {alpha:g}: synthetic validation...",
            flush=True,
        )

        synthetic_table, synthetic_summary = (
            synthetic_validation_for_alpha(
                reference,
                reference_mask,
                alpha,
                cfg,
            )
        )

        synthetic_tables.append(
            synthetic_table
        )

        if synthetic_summary["synthetic_pass"]:
            print(
                f"Alpha {alpha:g}: fit-image deformation audit...",
                flush=True,
            )

            fit_table, fit_summary = (
                score_alpha_on_fit_images(
                    reference,
                    frames_roi,
                    fit_sample,
                    alpha,
                    Path(cache_root)
                    / "alpha_selection",
                    cfg,
                )
            )

            fit_table[
                "hs_alpha"
            ] = float(alpha)

            fit_tables.append(
                fit_table
            )
        else:
            fit_summary = {
                "fit_photometric_ratio": np.nan,
                "fit_fb_relative": np.nan,
                "fit_worst_fold_fraction": np.nan,
                "fit_worst_extreme_fraction": np.nan,
                "fit_log_jacobian_penalty": np.nan,
                "fit_deformation_feasible": False,
                "fit_unsupervised_score": np.inf,
            }

        summary_rows.append({
            **synthetic_summary,
            **fit_summary,
        })

    summary = pd.DataFrame(
        summary_rows
    )

    eligible = summary[
        summary[
            "synthetic_pass"
        ]
        & summary[
            "fit_deformation_feasible"
        ]
    ].copy()

    if len(eligible) == 0:
        raise RuntimeError(
            "No Horn-Schunck alpha passed both the known-translation "
            "and real fit-image deformation-regularity gates. "
            "Inspect alpha_selection.csv and Jacobian diagnostics before continuing."
        )

    chosen = (
        eligible
        .sort_values(
            [
                "fit_unsupervised_score",
                "synthetic_median_vector_error_mm",
            ],
            ascending=True,
        )
        .iloc[0]
    )

    chosen_alpha = float(
        chosen[
            "hs_alpha"
        ]
    )

    all_synthetic = pd.concat(
        synthetic_tables,
        ignore_index=True,
    )

    all_fit = (
        pd.concat(
            fit_tables,
            ignore_index=True,
        )
        if len(fit_tables)
        else pd.DataFrame()
    )

    return (
        chosen_alpha,
        summary,
        all_synthetic,
        all_fit,
        fit_sample,
    )


# ---------------------------------------------------------------------
# Segmentation/topology metrics
# ---------------------------------------------------------------------

def dice_score(pred, truth):
    pred = np.asarray(pred, bool)
    truth = np.asarray(truth, bool)

    denominator = (
        pred.sum()
        + truth.sum()
    )

    if denominator == 0:
        return 1.0

    return float(
        2.0
        * np.logical_and(
            pred,
            truth,
        ).sum()
        / denominator
    )


def boundary(mask):
    mask = np.asarray(mask, bool)

    if not np.any(mask):
        return mask

    up = np.zeros_like(mask)
    down = np.zeros_like(mask)
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)

    up[1:] = mask[:-1]
    down[:-1] = mask[1:]
    left[:, 1:] = mask[:, :-1]
    right[:, :-1] = mask[:, 1:]

    interior = (
        mask
        & up
        & down
        & left
        & right
    )

    return mask & ~interior


def surface_distances_mm(
    pred,
    truth,
    grid_mm,
):
    pb = boundary(pred)
    tb = boundary(truth)

    if not np.any(pb) or not np.any(tb):
        return np.asarray([], dtype=float)

    dt_truth = distance_transform_edt(
        ~tb,
        sampling=(
            grid_mm,
            grid_mm,
        ),
    )

    dt_pred = distance_transform_edt(
        ~pb,
        sampling=(
            grid_mm,
            grid_mm,
        ),
    )

    return np.concatenate([
        dt_truth[pb],
        dt_pred[tb],
    ])


def hd95_mm(pred, truth, grid_mm):
    d = surface_distances_mm(
        pred,
        truth,
        grid_mm,
    )

    if len(d) == 0:
        return np.nan

    return float(
        np.percentile(
            d,
            95,
        )
    )


def masd_mm(pred, truth, grid_mm):
    d = surface_distances_mm(
        pred,
        truth,
        grid_mm,
    )

    if len(d) == 0:
        return np.nan

    return float(
        np.mean(d)
    )


def center_distance_mm(
    pred,
    truth,
    grid_mm,
):
    a = centroid_mm(
        pred,
        grid_mm,
    )

    b = centroid_mm(
        truth,
        grid_mm,
    )

    if (
        not np.all(
            np.isfinite(a)
        )
        or not np.all(
            np.isfinite(b)
        )
    ):
        return np.nan

    return float(
        np.linalg.norm(
            a - b
        )
    )


def topology_metrics(mask, reference_area_mm2, grid_mm):
    mask = np.asarray(mask, bool)

    structure = np.ones(
        (3, 3),
        dtype=int,
    )

    _, n_components = ndi_label(
        mask,
        structure=structure,
    )

    filled = binary_fill_holes(
        mask
    )

    holes = (
        filled
        & ~mask
    )

    _, n_holes = ndi_label(
        holes,
        structure=structure,
    )

    area_mm2 = float(
        mask.sum()
        * grid_mm**2
    )

    return {
        "area_mm2": area_mm2,
        "area_ratio_to_reference": float(
            area_mm2
            / max(
                reference_area_mm2,
                1e-8,
            )
        ),
        "n_connected_components": int(
            n_components
        ),
        "n_holes": int(
            n_holes
        ),
    }


def evaluate_prediction(
    method,
    pred,
    truth,
    reference_area_mm2,
    grid_mm,
):
    topo = topology_metrics(
        pred,
        reference_area_mm2,
        grid_mm,
    )

    return {
        "method": method,
        "dice": dice_score(
            pred,
            truth,
        ),
        "hd95_mm": hd95_mm(
            pred,
            truth,
            grid_mm,
        ),
        "masd_mm": masd_mm(
            pred,
            truth,
            grid_mm,
        ),
        "center_distance_mm": center_distance_mm(
            pred,
            truth,
            grid_mm,
        ),
        **topo,
    }


# ---------------------------------------------------------------------
# Sequence processing
# ---------------------------------------------------------------------

def compute_sequence_flows(
    reference,
    frames_roi,
    indices,
    alpha,
    cache_root,
    cfg,
    stage_name,
):
    rows = []
    pairs = {}

    stage_cache = (
        Path(cache_root)
        / stage_name
    )

    for j, frame_idx in enumerate(
        indices,
        start=1,
    ):
        current = frames_roi[
            frame_idx
        ]

        F, B = cached_flow_pair(
            reference,
            current,
            alpha,
            frame_idx,
            stage_cache,
            cfg,
        )

        diagnostics = pair_diagnostics(
            reference,
            current,
            F,
            B,
            cfg,
        )

        rows.append({
            "frame": int(frame_idx),
            **diagnostics,
        })

        pairs[int(frame_idx)] = {
            "F": F,
            "B": B,
        }

        if (
            j % 5 == 0
            or j == len(indices)
        ):
            print(
                f"{stage_name}: flow pair {j}/{len(indices)}",
                end="\r",
            )

    print()

    return (
        pairs,
        pd.DataFrame(rows),
    )


def build_predictions_for_indices(
    case,
    indices,
    pairs,
    roi,
    reference_mask_roi,
    reference_sdf_mm,
    cfg,
):
    full_shape = case[
        "first_label"
    ].shape

    reference_area_mm2 = float(
        case[
            "first_label"
        ].sum()
        * cfg.grid_mm**2
    )

    rows = []

    masks = {
        "Repeat first target": [],
        "HS + binary nearest": [],
        "HS + signed-distance warp": [],
    }

    for frame_idx in indices:
        truth = case[
            "labels_eval_only"
        ][frame_idx]

        B = pairs[
            int(frame_idx)
        ]["B"]

        repeat_full = case[
            "first_label"
        ].copy()

        binary_roi = warp_binary_nearest(
            reference_mask_roi,
            B,
        )

        sdf_roi = warp_sdf(
            reference_sdf_mm,
            B,
        )

        binary_full = embed_roi_mask(
            binary_roi,
            full_shape,
            roi,
        )

        sdf_full = embed_roi_mask(
            sdf_roi,
            full_shape,
            roi,
        )

        frame_methods = {
            "Repeat first target": repeat_full,
            "HS + binary nearest": binary_full,
            "HS + signed-distance warp": sdf_full,
        }

        for method, pred in frame_methods.items():
            metric_row = evaluate_prediction(
                method,
                pred,
                truth,
                reference_area_mm2,
                cfg.grid_mm,
            )

            truth_topo = topology_metrics(
                truth,
                reference_area_mm2,
                cfg.grid_mm,
            )

            metric_row.update({
                "frame": int(frame_idx),
                "time_s": float(
                    frame_idx
                    / case["fps"]
                ),
                "manual_area_ratio_to_reference": truth_topo[
                    "area_ratio_to_reference"
                ],
                "manual_n_connected_components": truth_topo[
                    "n_connected_components"
                ],
                "manual_n_holes": truth_topo[
                    "n_holes"
                ],
                "manual_displacement_amplitude_mm": float(
                    np.linalg.norm(
                        centroid_mm(
                            truth,
                            cfg.grid_mm,
                        )
                        - centroid_mm(
                            case[
                                "first_label"
                            ],
                            cfg.grid_mm,
                        )
                    )
                ),
                "predicted_displacement_amplitude_mm": float(
                    np.linalg.norm(
                        centroid_mm(
                            pred,
                            cfg.grid_mm,
                        )
                        - centroid_mm(
                            case[
                                "first_label"
                            ],
                            cfg.grid_mm,
                        )
                    )
                ),
            })

            rows.append(
                metric_row
            )

            masks[
                method
            ].append(
                pred
            )

    for method in masks:
        masks[method] = np.asarray(
            masks[method]
        )

    return (
        pd.DataFrame(rows),
        masks,
    )


def summarize_methods(table):
    return (
        table
        .groupby(
            "method",
            as_index=False,
        )
        .agg(
            mean_dice=(
                "dice",
                "mean",
            ),
            median_dice=(
                "dice",
                "median",
            ),
            median_hd95_mm=(
                "hd95_mm",
                "median",
            ),
            median_masd_mm=(
                "masd_mm",
                "median",
            ),
            median_center_distance_mm=(
                "center_distance_mm",
                "median",
            ),
            median_area_ratio_to_reference=(
                "area_ratio_to_reference",
                "median",
            ),
            median_n_connected_components=(
                "n_connected_components",
                "median",
            ),
            median_n_holes=(
                "n_holes",
                "median",
            ),
        )
    )


def select_propagation_method(calibration_summary):
    eligible = calibration_summary[
        calibration_summary[
            "method"
        ].isin([
            "HS + binary nearest",
            "HS + signed-distance warp",
        ])
    ].copy()

    eligible = eligible.sort_values(
        [
            "median_dice",
            "median_hd95_mm",
            "median_center_distance_mm",
        ],
        ascending=[
            False,
            True,
            True,
        ],
    )

    return str(
        eligible.iloc[0][
            "method"
        ]
    )


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def clean_axes(ax):
    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )


def save_figure(
    fig,
    directory,
    stem,
):
    directory = Path(directory)
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    png = (
        directory
        / f"{stem}.png"
    )

    pdf = (
        directory
        / f"{stem}.pdf"
    )

    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        fig
    )

    return (
        png,
        pdf,
    )


def plot_alpha_selection(
    alpha_table,
    chosen_alpha,
    directory,
):
    table = alpha_table.sort_values(
        "hs_alpha"
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
    )

    ax = axes[0,0]

    ax.plot(
        table[
            "hs_alpha"
        ],
        table[
            "synthetic_median_vector_error_mm"
        ],
        marker="o",
        label="Median",
    )

    ax.plot(
        table[
            "hs_alpha"
        ],
        table[
            "synthetic_max_vector_error_mm"
        ],
        marker="x",
        label="Maximum",
    )

    ax.axvline(
        chosen_alpha,
        linestyle="--",
        linewidth=1,
        label=f"Chosen alpha = {chosen_alpha:g}",
    )

    ax.set_xscale(
        "log"
    )

    ax.set_xlabel(
        "Horn-Schunck alpha"
    )

    ax.set_ylabel(
        "Known-translation error (mm)"
    )

    ax.set_title(
        "A. Synthetic physical validation"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    ax = axes[0,1]

    ax.plot(
        table[
            "hs_alpha"
        ],
        table[
            "fit_photometric_ratio"
        ],
        marker="o",
        label="Photometric ratio",
    )

    ax.plot(
        table[
            "hs_alpha"
        ],
        table[
            "fit_fb_relative"
        ],
        marker="x",
        label="Forward-backward relative error",
    )

    ax.set_xscale(
        "log"
    )

    ax.axvline(
        chosen_alpha,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Horn-Schunck alpha"
    )

    ax.set_ylabel(
        "Dimensionless fit-image criterion"
    )

    ax.set_title(
        "B. Registration consistency"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    ax = axes[1,0]

    ax.plot(
        table[
            "hs_alpha"
        ],
        100.0
        * table[
            "fit_worst_fold_fraction"
        ],
        marker="o",
        label="Folding",
    )

    ax.plot(
        table[
            "hs_alpha"
        ],
        100.0
        * table[
            "fit_worst_extreme_fraction"
        ],
        marker="x",
        label="Extreme Jacobian",
    )

    ax.set_xscale(
        "log"
    )

    ax.axvline(
        chosen_alpha,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Horn-Schunck alpha"
    )

    ax.set_ylabel(
        "Affected ROI (%)"
    )

    ax.set_title(
        "C. Deformation regularity"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    ax = axes[1,1]

    feasible = table[
        "fit_deformation_feasible"
    ].fillna(
        False
    ).to_numpy(
        bool
    )

    ax.scatter(
        table.loc[
            feasible,
            "hs_alpha",
        ],
        table.loc[
            feasible,
            "fit_unsupervised_score",
        ],
        label="Feasible",
    )

    if np.any(
        ~feasible
    ):
        ax.scatter(
            table.loc[
                ~feasible,
                "hs_alpha",
            ],
            table.loc[
                ~feasible,
                "fit_unsupervised_score",
            ],
            marker="x",
            label="Rejected",
        )

    ax.axvline(
        chosen_alpha,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xscale(
        "log"
    )

    ax.set_xlabel(
        "Horn-Schunck alpha"
    )

    ax.set_ylabel(
        "Unsupervised fit score"
    )

    ax.set_title(
        "D. Frozen alpha selection"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Horn-Schunck calibration without future target labels"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_1_Alpha_Selection_and_Deformation_Regularity",
    )


def plot_calibration_method_selection(
    summary,
    chosen_method,
    directory,
):
    methods = list(
        summary[
            "method"
        ]
    )

    x = np.arange(
        len(methods)
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.2),
    )

    ax = axes[0]

    ax.bar(
        x,
        summary[
            "median_dice"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median calibration Dice"
    )

    ax.set_title(
        "A. Target overlap"
    )

    clean_axes(
        ax
    )

    ax = axes[1]

    ax.bar(
        x,
        summary[
            "median_hd95_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median HD95 (mm)"
    )

    ax.set_title(
        "B. Boundary error"
    )

    clean_axes(
        ax
    )

    ax = axes[2]

    ax.bar(
        x,
        summary[
            "median_center_distance_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median center distance (mm)"
    )

    ax.set_title(
        "C. Target-position error"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        f"Calibration-stage propagation choice: {chosen_method}"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_2_Calibration_Propagation_Selection",
    )


def plot_test_temporal_diagnostics(
    test_table,
    selected_method,
    flow_diagnostics,
    directory,
):
    methods = [
        "Repeat first target",
        "HS + binary nearest",
        "HS + signed-distance warp",
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(10.5, 10.5),
        sharex=True,
    )

    for method in methods:
        sub = (
            test_table[
                test_table[
                    "method"
                ] == method
            ]
            .sort_values(
                "frame"
            )
        )

        if method == "Repeat first target":
            continue

        axes[0].plot(
            sub[
                "time_s"
            ],
            sub[
                "predicted_displacement_amplitude_mm"
            ],
            linewidth=1.2,
            label=method,
        )

    manual = (
        test_table[
            test_table[
                "method"
            ] == "Repeat first target"
        ]
        .sort_values(
            "frame"
        )
    )

    axes[0].plot(
        manual[
            "time_s"
        ],
        manual[
            "manual_displacement_amplitude_mm"
        ],
        linewidth=2.0,
        label="Manual target",
    )

    axes[0].set_ylabel(
        "Displacement amplitude (mm)"
    )

    axes[0].set_title(
        "A. Target motion"
    )

    axes[0].legend(
        frameon=False,
        ncol=2,
    )

    clean_axes(
        axes[0]
    )

    for method in methods:
        sub = (
            test_table[
                test_table[
                    "method"
                ] == method
            ]
            .sort_values(
                "frame"
            )
        )

        axes[1].plot(
            sub[
                "time_s"
            ],
            sub[
                "center_distance_mm"
            ],
            linewidth=1.2,
            label=method,
        )

    axes[1].set_ylabel(
        "Center distance (mm)"
    )

    axes[1].set_title(
        "B. Target-position error"
    )

    clean_axes(
        axes[1]
    )

    selected = (
        test_table[
            test_table[
                "method"
            ] == selected_method
        ]
        .sort_values(
            "frame"
        )
    )

    axes[2].plot(
        selected[
            "time_s"
        ],
        selected[
            "area_ratio_to_reference"
        ],
        linewidth=1.2,
        label="Predicted",
    )

    axes[2].plot(
        selected[
            "time_s"
        ],
        selected[
            "manual_area_ratio_to_reference"
        ],
        linewidth=1.2,
        label="Manual",
    )

    axes[2].axhline(
        1.0,
        linestyle=":",
        linewidth=1,
    )

    axes[2].set_ylabel(
        "Area / reference area"
    )

    axes[2].set_title(
        f"C. Area preservation — {selected_method}"
    )

    axes[2].legend(
        frameon=False
    )

    clean_axes(
        axes[2]
    )

    fd = flow_diagnostics.sort_values(
        "frame"
    )

    axes[3].plot(
        fd[
            "frame"
        ]
        / (
            fd[
                "frame"
            ].iloc[0]
            / selected[
                "time_s"
            ].iloc[0]
        ),
        100.0
        * fd[
            "backward_fold_fraction"
        ],
        linewidth=1.2,
        label="Folded area",
    )

    axes[3].plot(
        fd[
            "frame"
        ]
        / (
            fd[
                "frame"
            ].iloc[0]
            / selected[
                "time_s"
            ].iloc[0]
        ),
        100.0
        * fd[
            "backward_extreme_fraction"
        ],
        linewidth=1.2,
        label="Extreme Jacobian area",
    )

    axes[3].set_ylabel(
        "ROI affected (%)"
    )

    axes[3].set_xlabel(
        "Time (s)"
    )

    axes[3].set_title(
        "D. Backward deformation regularity"
    )

    axes[3].legend(
        frameon=False
    )

    clean_axes(
        axes[3]
    )

    fig.suptitle(
        "Held-out optical-flow deformation diagnostics"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_3_Test_Temporal_Deformation_Diagnostics",
    )


def plot_jacobian_maps(
    case,
    frames,
    roi,
    test_indices,
    pairs,
    masks,
    test_table,
    cfg,
    directory,
):
    fd_rows = []

    for frame_idx in test_indices:
        B = pairs[
            int(frame_idx)
        ]["B"]

        JB = jacobian_determinant_flow(
            B,
            cfg.grid_mm,
        )

        fd_rows.append({
            "frame": int(frame_idx),
            "fold_fraction": float(
                np.mean(
                    JB <= 0
                )
            ),
            "extreme_fraction": float(
                np.mean(
                    (JB < cfg.jacobian_low)
                    | (JB > cfg.jacobian_high)
                )
            ),
        })

    fd = pd.DataFrame(
        fd_rows
    )

    selected_positions = [
        0,
        len(test_indices)//2,
        int(
            np.argmax(
                fd[
                    "fold_fraction"
                ].to_numpy()
            )
        ),
        int(
            np.argmax(
                fd[
                    "extreme_fraction"
                ].to_numpy()
            )
        ),
    ]

    selected_positions = list(
        dict.fromkeys(
            selected_positions
        )
    )

    while len(
        selected_positions
    ) < 4:
        for p in np.linspace(
            0,
            len(test_indices)-1,
            6,
            dtype=int,
        ):
            if int(p) not in selected_positions:
                selected_positions.append(
                    int(p)
                )

            if len(
                selected_positions
            ) == 4:
                break

    selected_positions = sorted(
        selected_positions[:4]
    )

    selected_method = str(
        test_table.attrs.get(
            "selected_method",
            "HS + signed-distance warp",
        )
    )

    selected_masks = masks[
        selected_method
    ]

    fig, axes = plt.subplots(
        2,
        len(selected_positions),
        figsize=(
            3.3
            * len(selected_positions),
            6.2,
        ),
        squeeze=False,
    )

    jac_maps = []

    for pos in selected_positions:
        frame_idx = int(
            test_indices[
                pos
            ]
        )

        B = pairs[
            frame_idx
        ]["B"]

        jac_maps.append(
            jacobian_determinant_flow(
                B,
                cfg.grid_mm,
            )
        )

    finite_values = np.concatenate([
        J[
            np.isfinite(J)
        ]
        for J in jac_maps
    ])

    vmax = float(
        np.percentile(
            finite_values,
            99,
        )
    )

    vmax = max(
        vmax,
        1.5,
    )

    vmin = min(
        0.0,
        float(
            np.percentile(
                finite_values,
                1,
            )
        ),
    )

    full_extent = [
        0,
        frames.shape[2]
        * cfg.grid_mm,
        frames.shape[1]
        * cfg.grid_mm,
        0,
    ]

    roi_extent = [
        roi[1].start
        * cfg.grid_mm,
        roi[1].stop
        * cfg.grid_mm,
        roi[0].stop
        * cfg.grid_mm,
        roi[0].start
        * cfg.grid_mm,
    ]

    im = None

    for c, pos in enumerate(
        selected_positions
    ):
        frame_idx = int(
            test_indices[
                pos
            ]
        )

        ax = axes[0,c]

        ax.imshow(
            frames[
                frame_idx
            ],
            cmap="gray",
            extent=full_extent,
        )

        H, W = frames[
            frame_idx
        ].shape

        xs = np.arange(
            W
        ) * cfg.grid_mm

        ys = np.arange(
            H
        ) * cfg.grid_mm

        ax.contour(
            xs,
            ys,
            case[
                "labels_eval_only"
            ][frame_idx].astype(
                float
            ),
            levels=[0.5],
            linewidths=1.7,
            linestyles="-",
        )

        ax.contour(
            xs,
            ys,
            selected_masks[
                pos
            ].astype(
                float
            ),
            levels=[0.5],
            linewidths=1.3,
            linestyles="--",
        )

        ax.set_title(
            f"Frame {frame_idx}\ntracking"
        )

        ax.set_xlabel(
            "x (mm)"
        )

        if c == 0:
            ax.set_ylabel(
                "y (mm)"
            )

        ax = axes[1,c]

        J = jac_maps[c]

        im = ax.imshow(
            J,
            vmin=vmin,
            vmax=vmax,
            extent=roi_extent,
        )

        ax.axhline(
            roi[
                0
            ].start
            * cfg.grid_mm,
            linewidth=0,
        )

        ax.set_title(
            "Jacobian determinant"
        )

        ax.set_xlabel(
            "x (mm)"
        )

        if c == 0:
            ax.set_ylabel(
                "y (mm)"
            )

    cbar = fig.colorbar(
        im,
        ax=axes[
            1,:
        ].ravel().tolist(),
        fraction=0.025,
        pad=0.02,
    )

    cbar.set_label(
        "det(J), dimensionless"
    )

    fig.suptitle(
        f"Selected test deformations — {selected_method}"
    )

    fig.subplots_adjust(
        top=0.88,
        wspace=0.12,
        hspace=0.20,
    )

    return save_figure(
        fig,
        directory,
        "Figure_4_Selected_Tracking_and_Jacobian_Maps",
    )


def plot_test_method_summary(
    summary,
    directory,
):
    methods = list(
        summary[
            "method"
        ]
    )

    x = np.arange(
        len(methods)
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.2),
    )

    ax = axes[0]

    ax.bar(
        x,
        summary[
            "median_dice"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median held-out Dice"
    )

    ax.set_title(
        "A. Target overlap"
    )

    clean_axes(
        ax
    )

    ax = axes[1]

    ax.bar(
        x,
        summary[
            "median_hd95_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median HD95 (mm)"
    )

    ax.set_title(
        "B. Boundary error"
    )

    clean_axes(
        ax
    )

    ax = axes[2]

    ax.bar(
        x,
        summary[
            "median_center_distance_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Median center distance (mm)"
    )

    ax.set_title(
        "C. Target-position error"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Held-out optical-flow propagation comparison"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_5_Test_Method_Comparison",
    )


# ---------------------------------------------------------------------
# End-to-end runner
# ---------------------------------------------------------------------

def run_deformation_validation(
    cfg: Config,
    make_figures=True,
):
    root = Path(
        cfg.output_root
    )

    table_dir = (
        root
        / "tables"
    )

    figure_dir = (
        root
        / "figures"
    )

    cache_dir = (
        root
        / "cache"
    )

    for directory in [
        root,
        table_dir,
        figure_dir,
        cache_dir,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    case = load_case(
        cfg
    )

    split = chronological_split(
        case[
            "frames_raw"
        ].shape[0],
        cfg.fit_fraction,
        cfg.calibration_fraction,
    )

    roi = roi_from_reference_mask(
        case[
            "first_label"
        ],
        cfg.roi_margin_mm,
        cfg.grid_mm,
    )

    intensity_transform = (
        fit_frozen_intensity_transform(
            case[
                "frames_raw"
            ],
            split[
                "fit"
            ],
            roi,
            cfg.intensity_low_percentile,
            cfg.intensity_high_percentile,
        )
    )

    frames = (
        apply_frozen_intensity_transform(
            case[
                "frames_raw"
            ],
            intensity_transform,
        )
    )

    frames_roi = frames[
        :,
        roi[0],
        roi[1],
    ]

    reference = frames_roi[
        cfg.reference_frame_index
    ]

    reference_mask_roi = (
        case[
            "first_label"
        ][
            roi
        ]
    )

    reference_sdf_mm = (
        signed_distance_mm(
            reference_mask_roi,
            cfg.grid_mm,
        )
    )

    print(
        "Selecting alpha from synthetic + real fitting-image deformation criteria..."
    )

    (
        chosen_alpha,
        alpha_table,
        synthetic_table,
        fit_alpha_table,
        fit_sample,
    ) = select_alpha(
        reference,
        reference_mask_roi,
        frames_roi,
        split,
        cache_dir,
        cfg,
    )

    print(
        "Chosen alpha:",
        chosen_alpha,
    )

    alpha_table.to_csv(
        table_dir
        / "alpha_selection.csv",
        index=False,
    )

    synthetic_table.to_csv(
        table_dir
        / "synthetic_translation_validation.csv",
        index=False,
    )

    fit_alpha_table.to_csv(
        table_dir
        / "fit_alpha_frame_diagnostics.csv",
        index=False,
    )

    if make_figures:
        plot_alpha_selection(
            alpha_table,
            chosen_alpha,
            figure_dir,
        )

    # -------------------------------------------------------------
    # Calibration flows: labels may be used for propagation choice.
    # -------------------------------------------------------------
    print(
        "\nComputing frozen-alpha calibration flows..."
    )

    cal_pairs, cal_flow_diag = (
        compute_sequence_flows(
            reference,
            frames_roi,
            split[
                "cal"
            ],
            chosen_alpha,
            cache_dir,
            cfg,
            "calibration",
        )
    )

    cal_flow_diag[
        "time_s"
    ] = (
        cal_flow_diag[
            "frame"
        ]
        / case[
            "fps"
        ]
    )

    cal_flow_diag.to_csv(
        table_dir
        / "calibration_flow_diagnostics.csv",
        index=False,
    )

    (
        cal_metrics,
        cal_masks,
    ) = build_predictions_for_indices(
        case,
        split[
            "cal"
        ],
        cal_pairs,
        roi,
        reference_mask_roi,
        reference_sdf_mm,
        cfg,
    )

    cal_summary = summarize_methods(
        cal_metrics
    )

    chosen_propagation = (
        select_propagation_method(
            cal_summary
        )
    )

    print(
        "Chosen propagation method from calibration:",
        chosen_propagation,
    )

    cal_metrics.to_csv(
        table_dir
        / "calibration_method_frame_metrics.csv",
        index=False,
    )

    cal_summary.to_csv(
        table_dir
        / "calibration_method_summary.csv",
        index=False,
    )

    if make_figures:
        plot_calibration_method_selection(
            cal_summary,
            chosen_propagation,
            figure_dir,
        )

    # Calibration-only gate against repeat baseline.
    cal_by_method = (
        cal_summary
        .set_index(
            "method"
        )
    )

    repeat_cal = cal_by_method.loc[
        "Repeat first target"
    ]

    selected_cal = cal_by_method.loc[
        chosen_propagation
    ]

    tracking_gain_ok = bool(
        selected_cal[
            "median_dice"
        ]
        >= (
            repeat_cal[
                "median_dice"
            ]
            + cfg.min_calibration_dice_gain_over_repeat
        )
        and selected_cal[
            "median_center_distance_mm"
        ]
        < repeat_cal[
            "median_center_distance_mm"
        ]
    )

    cal_topology_ok = bool(
        cal_flow_diag[
            "worst_fold_fraction"
        ].median()
        <= cfg.max_fit_fold_fraction
        and cal_flow_diag[
            "worst_extreme_fraction"
        ].median()
        <= cfg.max_fit_extreme_jacobian_fraction
    )

    # -------------------------------------------------------------
    # Held-out test: protocol is fully frozen now.
    # -------------------------------------------------------------
    print(
        "\nComputing held-out test flows with frozen alpha and propagation choice..."
    )

    test_pairs, test_flow_diag = (
        compute_sequence_flows(
            reference,
            frames_roi,
            split[
                "test"
            ],
            chosen_alpha,
            cache_dir,
            cfg,
            "test",
        )
    )

    test_flow_diag[
        "time_s"
    ] = (
        test_flow_diag[
            "frame"
        ]
        / case[
            "fps"
        ]
    )

    test_flow_diag.to_csv(
        table_dir
        / "test_flow_diagnostics.csv",
        index=False,
    )

    (
        test_metrics,
        test_masks,
    ) = build_predictions_for_indices(
        case,
        split[
            "test"
        ],
        test_pairs,
        roi,
        reference_mask_roi,
        reference_sdf_mm,
        cfg,
    )

    test_metrics.attrs[
        "selected_method"
    ] = chosen_propagation

    test_summary = summarize_methods(
        test_metrics
    )

    test_metrics.to_csv(
        table_dir
        / "heldout_method_frame_metrics.csv",
        index=False,
    )

    test_summary.to_csv(
        table_dir
        / "heldout_method_summary.csv",
        index=False,
    )

    # Motion sanity for frozen selected propagation.
    selected_test = (
        test_metrics[
            test_metrics[
                "method"
            ] == chosen_propagation
        ]
        .sort_values(
            "frame"
        )
    )

    motion_rho = spearmanr(
        selected_test[
            "manual_displacement_amplitude_mm"
        ],
        selected_test[
            "predicted_displacement_amplitude_mm"
        ],
        nan_policy="omit",
    )

    pod_ready = bool(
        tracking_gain_ok
        and cal_topology_ok
    )

    decision = {
        "case_id": cfg.case_id,
        "chosen_hs_alpha": chosen_alpha,
        "alpha_selection_used_future_labels": False,
        "propagation_method_selected_on": "calibration masks only",
        "chosen_propagation_method": chosen_propagation,
        "repeat_first_baseline_included": True,
        "signed_distance_propagation_evaluated": True,
        "calibration_tracking_gain_over_repeat_ok": tracking_gain_ok,
        "calibration_deformation_topology_ok": cal_topology_ok,
        "pod_ready": pod_ready,
        "pod_ready_uses_heldout_test_labels": False,
        "heldout_motion_spearman_rho": float(
            motion_rho.statistic
        ),
        "heldout_motion_spearman_p": float(
            motion_rho.pvalue
        ),
        "heldout_selected_median_dice": float(
            selected_test[
                "dice"
            ].median()
        ),
        "heldout_selected_median_hd95_mm": float(
            selected_test[
                "hd95_mm"
            ].median()
        ),
        "heldout_selected_median_center_distance_mm": float(
            selected_test[
                "center_distance_mm"
            ].median()
        ),
        "note": (
            "POD_READY is determined only from fit/synthetic alpha validation "
            "and calibration-stage tracking/topology checks. Held-out test "
            "metrics are reported for evaluation but are not used in the gate."
        ),
    }

    (
        table_dir
        / "deformation_validation_decision.json"
    ).write_text(
        json.dumps(
            decision,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        root
        / "final_protocol.json"
    ).write_text(
        json.dumps(
            {
                **asdict(
                    cfg
                ),
                "chosen_hs_alpha": chosen_alpha,
                "chosen_propagation_method": chosen_propagation,
                "fit_sample_frames_for_alpha": [
                    int(v)
                    for v in fit_sample
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if make_figures:
        plot_test_temporal_diagnostics(
            test_metrics,
            chosen_propagation,
            test_flow_diag,
            figure_dir,
        )

        plot_jacobian_maps(
            case,
            frames,
            roi,
            split[
                "test"
            ],
            test_pairs,
            test_masks,
            test_metrics,
            cfg,
            figure_dir,
        )

        plot_test_method_summary(
            test_summary,
            figure_dir,
        )

    archive = Path(
        shutil.make_archive(
            str(root),
            "zip",
            root_dir=root,
        )
    )

    return {
        "cfg": cfg,
        "case": case,
        "split": split,
        "roi": roi,
        "frames": frames,
        "chosen_alpha": chosen_alpha,
        "alpha_selection": alpha_table,
        "synthetic_validation": synthetic_table,
        "fit_alpha_frame_diagnostics": fit_alpha_table,
        "calibration_flow_diagnostics": cal_flow_diag,
        "calibration_metrics": cal_metrics,
        "calibration_summary": cal_summary,
        "chosen_propagation_method": chosen_propagation,
        "test_flow_diagnostics": test_flow_diag,
        "test_metrics": test_metrics,
        "test_summary": test_summary,
        "test_masks": test_masks,
        "decision": decision,
        "zip_path": archive,
        "output_root": root,
    }


# ---------------------------------------------------------------------
# Generic self-tests: no TrackRAD/SimpleITK required
# ---------------------------------------------------------------------

def run_self_tests():
    H = W = 96

    yy, xx = np.meshgrid(
        np.arange(H),
        np.arange(W),
        indexing="ij",
    )

    reference = (
        np.exp(
            -(
                (xx - 47)**2
                + (yy - 45)**2
            )
            / (
                2 * 9**2
            )
        )
        + 0.55
        * np.exp(
            -(
                (xx - 30)**2
                + (yy - 34)**2
            )
            / (
                2 * 5**2
            )
        )
    )

    reference_mask = (
        (
            (xx - 47)**2
            + (yy - 45)**2
        )
        <= 10**2
    )

    cfg = Config(
        hs_alpha_candidates=(0.2,),
        hs_iterations=100,
        pyramid_levels=4,
        warps_per_level=3,
        synthetic_shifts_mm=(
            (5.0, 3.0),
        ),
    )

    current = ndi_shift(
        reference,
        shift=(3.0, 5.0),
        order=1,
        mode="nearest",
    )

    current_mask = ndi_shift(
        reference_mask.astype(float),
        shift=(3.0, 5.0),
        order=0,
        mode="constant",
        cval=0.0,
    ) >= 0.5

    F, B = flow_pair(
        reference,
        current,
        0.2,
        cfg,
    )

    D_mm = -B

    values = D_mm[
        current_mask
    ]

    u_hat = float(
        np.median(
            values[:, 0]
        )
    )

    v_hat = float(
        np.median(
            values[:, 1]
        )
    )

    vector_error = float(
        np.hypot(
            u_hat - 5.0,
            v_hat - 3.0,
        )
    )

    if vector_error > 1.5:
        raise AssertionError(
            f"Translation recovery failed: estimated "
            f"({u_hat:.3f},{v_hat:.3f}) mm, error={vector_error:.3f} mm"
        )

    sdf = signed_distance_mm(
        reference_mask,
        1.0,
    )

    pred_sdf = warp_sdf(
        sdf,
        B,
    )

    pred_binary = warp_binary_nearest(
        reference_mask,
        B,
    )

    sdf_centroid_error = float(
        np.linalg.norm(
            centroid_mm(
                pred_sdf,
                1.0,
            )
            - centroid_mm(
                current_mask,
                1.0,
            )
        )
    )

    if sdf_centroid_error > 1.5:
        raise AssertionError(
            f"SDF propagation failed: {sdf_centroid_error:.3f} mm"
        )

    JF = jacobian_determinant_flow(
        F,
        1.0,
    )

    JB = jacobian_determinant_flow(
        B,
        1.0,
    )

    if np.mean(
        JF <= 0
    ) > 0.01:
        raise AssertionError(
            "Unexpected forward folding in rigid translation test."
        )

    if np.mean(
        JB <= 0
    ) > 0.01:
        raise AssertionError(
            "Unexpected backward folding in rigid translation test."
        )

    fb = forward_backward_consistency_mm(
        F,
        B,
        1.0,
    )

    return {
        "translation_recovery": "PASS",
        "estimated_translation_mm": [
            u_hat,
            v_hat,
        ],
        "translation_vector_error_mm": vector_error,
        "sdf_propagation": "PASS",
        "sdf_centroid_error_mm": sdf_centroid_error,
        "binary_centroid_error_mm": float(
            np.linalg.norm(
                centroid_mm(
                    pred_binary,
                    1.0,
                )
                - centroid_mm(
                    current_mask,
                    1.0,
                )
            )
        ),
        "forward_fold_fraction": float(
            np.mean(
                JF <= 0
            )
        ),
        "backward_fold_fraction": float(
            np.mean(
                JB <= 0
            )
        ),
        "fb_median_mm": fb[
            "fb_median_mm"
        ],
    }




# =====================================================================
# Target-regularized optical-flow stage
# =====================================================================

@dataclass
class TargetRegularizationConfig:
    alpha_candidates: Tuple[float, ...] = (
        0.20, 0.50, 1.00
    )
    beta_candidates: Tuple[float, ...] = (
        0.00, 0.25, 0.50, 0.75, 1.00
    )

    max_fold_fraction: float = 0.005
    max_extreme_fraction: float = 0.10

    min_mean_dice_gain_over_repeat: float = 0.01

    # Calibration selection is lexicographic:
    # mean Dice descending, then mean HD95 and center distance ascending.
    use_signed_distance_warp: bool = True


def robust_target_translation_grid(
    forward_flow_grid,
    reference_mask_roi,
):
    """
    Robust target translation from the forward reference->current field.

    The reference target is the only segmentation needed online.
    """
    values = np.asarray(
        forward_flow_grid[
            reference_mask_roi
        ],
        dtype=float,
    )

    if len(values) == 0:
        raise ValueError(
            "Reference target contains no pixels for target-translation estimation."
        )

    return np.median(
        values,
        axis=0,
    )


def regularize_backward_field_toward_translation(
    forward_flow_grid,
    backward_flow_grid,
    reference_mask_roi,
    beta,
):
    """
    Target-regularized backward field.

    Let t be the robust forward tumor translation. For a pure translation,
    the current->reference backward flow is -t.

    We shrink the dense backward residual toward that rigid translation:

        B_beta(y) = -t + beta * (B(y) + t)

    beta = 0 -> rigid target translation only
    beta = 1 -> original dense Horn-Schunck backward field

    Intermediate beta retains some non-rigid deformation while suppressing
    local shape distortion.
    """
    beta = float(beta)

    translation = robust_target_translation_grid(
        forward_flow_grid,
        reference_mask_roi,
    )

    rigid_backward = np.zeros_like(
        backward_flow_grid,
        dtype=float,
    )

    rigid_backward[..., 0] = (
        -translation[0]
    )

    rigid_backward[..., 1] = (
        -translation[1]
    )

    regularized = (
        rigid_backward
        + beta
        * (
            backward_flow_grid
            - rigid_backward
        )
    )

    return (
        regularized,
        translation,
    )


def target_regularization_candidate_metrics(
    case,
    indices,
    pairs,
    roi,
    reference_mask_roi,
    reference_sdf_mm,
    beta,
    cfg,
):
    full_shape = case[
        "first_label"
    ].shape

    reference_area_mm2 = float(
        case[
            "first_label"
        ].sum()
        * cfg.grid_mm**2
    )

    rows = []
    masks = []
    fields = []

    for frame_idx in indices:
        truth = case[
            "labels_eval_only"
        ][frame_idx]

        F = pairs[
            int(frame_idx)
        ]["F"]

        B = pairs[
            int(frame_idx)
        ]["B"]

        B_reg, translation_grid = (
            regularize_backward_field_toward_translation(
                F,
                B,
                reference_mask_roi,
                beta,
            )
        )

        pred_roi = warp_sdf(
            reference_sdf_mm,
            B_reg,
        )

        pred = embed_roi_mask(
            pred_roi,
            full_shape,
            roi,
        )

        metric = evaluate_prediction(
            f"Target-regularized HS beta={float(beta):g}",
            pred,
            truth,
            reference_area_mm2,
            cfg.grid_mm,
        )

        truth_topology = topology_metrics(
            truth,
            reference_area_mm2,
            cfg.grid_mm,
        )

        JB = jacobian_determinant_flow(
            B_reg,
            cfg.grid_mm,
        )

        jac = jacobian_summary(
            JB,
            cfg.jacobian_low,
            cfg.jacobian_high,
        )

        metric.update({
            "frame": int(frame_idx),
            "time_s": float(
                frame_idx
                / case[
                    "fps"
                ]
            ),
            "beta": float(beta),
            "translation_u_mm": float(
                translation_grid[0]
                * cfg.grid_mm
            ),
            "translation_v_mm": float(
                translation_grid[1]
                * cfg.grid_mm
            ),
            "translation_amplitude_mm": float(
                np.linalg.norm(
                    translation_grid
                )
                * cfg.grid_mm
            ),
            "regularized_fold_fraction": jac[
                "fold_fraction"
            ],
            "regularized_extreme_fraction": jac[
                "extreme_fraction"
            ],
            "regularized_median_abs_log_jacobian": jac[
                "median_abs_log_jacobian"
            ],
            "manual_area_ratio_to_reference": truth_topology[
                "area_ratio_to_reference"
            ],
            "manual_displacement_amplitude_mm": float(
                np.linalg.norm(
                    centroid_mm(
                        truth,
                        cfg.grid_mm,
                    )
                    - centroid_mm(
                        case[
                            "first_label"
                        ],
                        cfg.grid_mm,
                    )
                )
            ),
            "predicted_displacement_amplitude_mm": float(
                np.linalg.norm(
                    centroid_mm(
                        pred,
                        cfg.grid_mm,
                    )
                    - centroid_mm(
                        case[
                            "first_label"
                        ],
                        cfg.grid_mm,
                    )
                )
            ),
        })

        rows.append(
            metric
        )

        masks.append(
            pred
        )

        fields.append(
            B_reg
        )

    return {
        "table": pd.DataFrame(
            rows
        ),
        "masks": np.asarray(
            masks
        ),
        "backward_fields_grid": np.asarray(
            fields
        ),
    }


def repeat_first_metrics_for_indices(
    case,
    indices,
    cfg,
):
    reference = case[
        "first_label"
    ]

    reference_area_mm2 = float(
        reference.sum()
        * cfg.grid_mm**2
    )

    rows = []

    for frame_idx in indices:
        truth = case[
            "labels_eval_only"
        ][frame_idx]

        metric = evaluate_prediction(
            "Repeat first target",
            reference,
            truth,
            reference_area_mm2,
            cfg.grid_mm,
        )

        metric.update({
            "frame": int(
                frame_idx
            ),
            "time_s": float(
                frame_idx
                / case[
                    "fps"
                ]
            ),
        })

        rows.append(
            metric
        )

    return pd.DataFrame(
        rows
    )


def summarize_target_regularization_candidate(
    table,
    alpha,
    beta,
    cfg,
    reg_cfg,
):
    area_error = np.abs(
        table[
            "area_ratio_to_reference"
        ]
        - table[
            "manual_area_ratio_to_reference"
        ]
    )

    return {
        "hs_alpha": float(alpha),
        "beta": float(beta),

        "mean_dice": float(
            table[
                "dice"
            ].mean()
        ),

        "median_dice": float(
            table[
                "dice"
            ].median()
        ),

        "mean_hd95_mm": float(
            table[
                "hd95_mm"
            ].mean()
        ),

        "median_hd95_mm": float(
            table[
                "hd95_mm"
            ].median()
        ),

        "mean_center_distance_mm": float(
            table[
                "center_distance_mm"
            ].mean()
        ),

        "median_center_distance_mm": float(
            table[
                "center_distance_mm"
            ].median()
        ),

        "mean_absolute_area_ratio_error": float(
            np.mean(
                area_error
            )
        ),

        "median_absolute_area_ratio_error": float(
            np.median(
                area_error
            )
        ),

        "median_predicted_area_ratio": float(
            table[
                "area_ratio_to_reference"
            ].median()
        ),

        "median_manual_area_ratio": float(
            table[
                "manual_area_ratio_to_reference"
            ].median()
        ),

        "max_fold_fraction": float(
            table[
                "regularized_fold_fraction"
            ].max()
        ),

        "median_fold_fraction": float(
            table[
                "regularized_fold_fraction"
            ].median()
        ),

        "max_extreme_fraction": float(
            table[
                "regularized_extreme_fraction"
            ].max()
        ),

        "median_extreme_fraction": float(
            table[
                "regularized_extreme_fraction"
            ].median()
        ),

        "median_components": float(
            table[
                "n_connected_components"
            ].median()
        ),

        "median_holes": float(
            table[
                "n_holes"
            ].median()
        ),

        "deformation_feasible": bool(
            table[
                "regularized_fold_fraction"
            ].max()
            <= reg_cfg.max_fold_fraction
            and table[
                "regularized_extreme_fraction"
            ].max()
            <= reg_cfg.max_extreme_fraction
            and table[
                "n_connected_components"
            ].median()
            <= 1.0
            and table[
                "n_holes"
            ].median()
            <= 0.0
        ),
    }


def alpha_passes_synthetic_gate(
    reference,
    reference_mask_roi,
    alpha,
    cfg,
):
    table, summary = (
        synthetic_validation_for_alpha(
            reference,
            reference_mask_roi,
            alpha,
            cfg,
        )
    )

    return (
        bool(
            summary[
                "synthetic_pass"
            ]
        ),
        table,
        summary,
    )


def select_alpha_beta_on_calibration(
    case,
    frames_roi,
    split,
    roi,
    reference_mask_roi,
    reference_sdf_mm,
    cache_root,
    cfg,
    reg_cfg,
):
    reference = frames_roi[
        cfg.reference_frame_index
    ]

    candidate_rows = []
    frame_tables = []
    synthetic_rows = []

    pairs_by_alpha = {}

    for alpha in reg_cfg.alpha_candidates:
        print(
            f"alpha={alpha:g}: checking synthetic translation gate...",
            flush=True,
        )

        (
            synthetic_pass,
            synthetic_table,
            synthetic_summary,
        ) = alpha_passes_synthetic_gate(
            reference,
            reference_mask_roi,
            alpha,
            cfg,
        )

        synthetic_table[
            "stage2_alpha"
        ] = float(
            alpha
        )

        synthetic_rows.append(
            synthetic_table
        )

        if not synthetic_pass:
            print(
                f"  rejected: synthetic gate failed",
                flush=True,
            )
            continue

        print(
            f"alpha={alpha:g}: computing calibration flow pairs...",
            flush=True,
        )

        pairs, flow_diag = compute_sequence_flows(
            reference,
            frames_roi,
            split[
                "cal"
            ],
            alpha,
            Path(
                cache_root
            )
            / "joint_alpha_beta",
            cfg,
            f"alpha_{alpha_tag(alpha)}",
        )

        pairs_by_alpha[
            float(alpha)
        ] = pairs

        for beta in reg_cfg.beta_candidates:
            result = (
                target_regularization_candidate_metrics(
                    case,
                    split[
                        "cal"
                    ],
                    pairs,
                    roi,
                    reference_mask_roi,
                    reference_sdf_mm,
                    beta,
                    cfg,
                )
            )

            table = result[
                "table"
            ].copy()

            table[
                "hs_alpha"
            ] = float(
                alpha
            )

            table[
                "beta"
            ] = float(
                beta
            )

            frame_tables.append(
                table
            )

            candidate_rows.append(
                summarize_target_regularization_candidate(
                    table,
                    alpha,
                    beta,
                    cfg,
                    reg_cfg,
                )
            )

    if not candidate_rows:
        raise RuntimeError(
            "No alpha passed the stage-2 synthetic translation gate."
        )

    candidate_summary = pd.DataFrame(
        candidate_rows
    )

    feasible = candidate_summary[
        candidate_summary[
            "deformation_feasible"
        ]
    ].copy()

    if len(
        feasible
    ) == 0:
        raise RuntimeError(
            "No alpha/beta candidate passed the calibration deformation-regularity gate."
        )

    chosen = (
        feasible
        .sort_values(
            [
                "mean_dice",
                "mean_hd95_mm",
                "mean_center_distance_mm",
                "mean_absolute_area_ratio_error",
            ],
            ascending=[
                False,
                True,
                True,
                True,
            ],
        )
        .iloc[0]
    )

    chosen_alpha = float(
        chosen[
            "hs_alpha"
        ]
    )

    chosen_beta = float(
        chosen[
            "beta"
        ]
    )

    all_frames = pd.concat(
        frame_tables,
        ignore_index=True,
    )

    all_synthetic = pd.concat(
        synthetic_rows,
        ignore_index=True,
    )

    return {
        "chosen_alpha": chosen_alpha,
        "chosen_beta": chosen_beta,
        "candidate_summary": candidate_summary,
        "candidate_frame_metrics": all_frames,
        "synthetic_validation": all_synthetic,
        "chosen_calibration_pairs": pairs_by_alpha[
            chosen_alpha
        ],
    }


def test_frozen_alpha_beta(
    case,
    frames_roi,
    split,
    roi,
    reference_mask_roi,
    reference_sdf_mm,
    chosen_alpha,
    chosen_beta,
    cache_root,
    cfg,
):
    reference = frames_roi[
        cfg.reference_frame_index
    ]

    pairs, flow_diag = compute_sequence_flows(
        reference,
        frames_roi,
        split[
            "test"
        ],
        chosen_alpha,
        Path(
            cache_root
        )
        / "joint_alpha_beta_test",
        cfg,
        f"alpha_{alpha_tag(chosen_alpha)}",
    )

    selected = (
        target_regularization_candidate_metrics(
            case,
            split[
                "test"
            ],
            pairs,
            roi,
            reference_mask_roi,
            reference_sdf_mm,
            chosen_beta,
            cfg,
        )
    )

    # Also evaluate dense beta=1 at the same frozen alpha.
    dense = (
        target_regularization_candidate_metrics(
            case,
            split[
                "test"
            ],
            pairs,
            roi,
            reference_mask_roi,
            reference_sdf_mm,
            1.0,
            cfg,
        )
    )

    repeat = repeat_first_metrics_for_indices(
        case,
        split[
            "test"
        ],
        cfg,
    )

    selected_table = selected[
        "table"
    ].copy()

    selected_table[
        "method"
    ] = (
        f"Target-regularized HS "
        f"(alpha={chosen_alpha:g}, beta={chosen_beta:g})"
    )

    dense_table = dense[
        "table"
    ].copy()

    dense_table[
        "method"
    ] = (
        f"Dense HS "
        f"(alpha={chosen_alpha:g}, beta=1)"
    )

    combined = pd.concat(
        [
            repeat,
            dense_table,
            selected_table,
        ],
        ignore_index=True,
    )

    summary = (
        combined
        .groupby(
            "method",
            as_index=False,
        )
        .agg(
            mean_dice=(
                "dice",
                "mean",
            ),
            median_dice=(
                "dice",
                "median",
            ),
            mean_hd95_mm=(
                "hd95_mm",
                "mean",
            ),
            median_hd95_mm=(
                "hd95_mm",
                "median",
            ),
            mean_center_distance_mm=(
                "center_distance_mm",
                "mean",
            ),
            median_center_distance_mm=(
                "center_distance_mm",
                "median",
            ),
            median_area_ratio_to_reference=(
                "area_ratio_to_reference",
                "median",
            ),
        )
    )

    return {
        "pairs": pairs,
        "flow_diagnostics": flow_diag,
        "selected": selected,
        "dense": dense,
        "repeat": repeat,
        "combined": combined,
        "summary": summary,
    }


def plot_alpha_beta_calibration_landscape(
    candidate_summary,
    chosen_alpha,
    chosen_beta,
    directory,
):
    alphas = sorted(
        candidate_summary[
            "hs_alpha"
        ].unique()
    )

    betas = sorted(
        candidate_summary[
            "beta"
        ].unique()
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            11,
            8,
        ),
    )

    ax = axes[
        0,
        0,
    ]

    for alpha in alphas:
        sub = (
            candidate_summary[
                candidate_summary[
                    "hs_alpha"
                ] == alpha
            ]
            .sort_values(
                "beta"
            )
        )

        ax.plot(
            sub[
                "beta"
            ],
            sub[
                "mean_dice"
            ],
            marker="o",
            label=f"alpha={alpha:g}",
        )

    ax.scatter(
        [
            chosen_beta
        ],
        [
            candidate_summary[
                (
                    candidate_summary[
                        "hs_alpha"
                    ] == chosen_alpha
                )
                & (
                    candidate_summary[
                        "beta"
                    ] == chosen_beta
                )
            ][
                "mean_dice"
            ].iloc[
                0
            ]
        ],
        marker="*",
        s=130,
        label="Chosen",
        zorder=5,
    )

    ax.set_xlabel(
        "Residual deformation weight beta"
    )

    ax.set_ylabel(
        "Mean calibration Dice"
    )

    ax.set_title(
        "A. Target overlap"
    )

    ax.legend(
        frameon=False,
        ncol=2,
    )

    clean_axes(
        ax
    )

    ax = axes[
        0,
        1,
    ]

    for alpha in alphas:
        sub = (
            candidate_summary[
                candidate_summary[
                    "hs_alpha"
                ] == alpha
            ]
            .sort_values(
                "beta"
            )
        )

        ax.plot(
            sub[
                "beta"
            ],
            sub[
                "mean_center_distance_mm"
            ],
            marker="o",
            label=f"alpha={alpha:g}",
        )

    ax.set_xlabel(
        "Residual deformation weight beta"
    )

    ax.set_ylabel(
        "Mean center distance (mm)"
    )

    ax.set_title(
        "B. Target-position error"
    )

    clean_axes(
        ax
    )

    ax = axes[
        1,
        0,
    ]

    for alpha in alphas:
        sub = (
            candidate_summary[
                candidate_summary[
                    "hs_alpha"
                ] == alpha
            ]
            .sort_values(
                "beta"
            )
        )

        ax.plot(
            sub[
                "beta"
            ],
            sub[
                "mean_absolute_area_ratio_error"
            ],
            marker="o",
            label=f"alpha={alpha:g}",
        )

    ax.set_xlabel(
        "Residual deformation weight beta"
    )

    ax.set_ylabel(
        "Mean absolute area-ratio error"
    )

    ax.set_title(
        "C. Target area distortion"
    )

    clean_axes(
        ax
    )

    ax = axes[
        1,
        1,
    ]

    for alpha in alphas:
        sub = (
            candidate_summary[
                candidate_summary[
                    "hs_alpha"
                ] == alpha
            ]
            .sort_values(
                "beta"
            )
        )

        ax.plot(
            sub[
                "beta"
            ],
            100.0
            * sub[
                "max_fold_fraction"
            ],
            marker="o",
            label=f"alpha={alpha:g}",
        )

    ax.set_xlabel(
        "Residual deformation weight beta"
    )

    ax.set_ylabel(
        "Maximum folded ROI (%)"
    )

    ax.set_title(
        "D. Deformation topology"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Calibration selection of target-regularized optical flow"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_1_TargetRegularization_Calibration_Landscape",
    )


def plot_frozen_test_comparison(
    test_result,
    selected_method_name,
    directory,
):
    combined = test_result[
        "combined"
    ]

    methods = list(
        combined[
            "method"
        ].unique()
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(
            10.5,
            10.8,
        ),
        sharex=True,
    )

    manual_source = (
        combined[
            combined[
                "method"
            ] == "Repeat first target"
        ]
        .sort_values(
            "frame"
        )
    )

    axes[
        0
    ].plot(
        manual_source[
            "time_s"
        ],
        manual_source[
            "manual_displacement_amplitude_mm"
        ]
        if "manual_displacement_amplitude_mm"
        in manual_source.columns
        else np.nan,
        linewidth=2.0,
        label="Manual target",
    )

    for method in methods:
        if method == "Repeat first target":
            continue

        sub = (
            combined[
                combined[
                    "method"
                ] == method
            ]
            .sort_values(
                "frame"
            )
        )

        axes[
            0
        ].plot(
            sub[
                "time_s"
            ],
            sub[
                "predicted_displacement_amplitude_mm"
            ],
            linewidth=1.2,
            label=method,
        )

    axes[
        0
    ].set_ylabel(
        "Displacement amplitude (mm)"
    )

    axes[
        0
    ].set_title(
        "A. Target motion"
    )

    axes[
        0
    ].legend(
        frameon=False,
        ncol=2,
    )

    clean_axes(
        axes[
            0
        ]
    )

    for method in methods:
        sub = (
            combined[
                combined[
                    "method"
                ] == method
            ]
            .sort_values(
                "frame"
            )
        )

        axes[
            1
        ].plot(
            sub[
                "time_s"
            ],
            sub[
                "center_distance_mm"
            ],
            linewidth=1.2,
            label=method,
        )

    axes[
        1
    ].set_ylabel(
        "Center distance (mm)"
    )

    axes[
        1
    ].set_title(
        "B. Target-position error"
    )

    clean_axes(
        axes[
            1
        ]
    )

    for method in methods:
        sub = (
            combined[
                combined[
                    "method"
                ] == method
            ]
            .sort_values(
                "frame"
            )
        )

        axes[
            2
        ].plot(
            sub[
                "time_s"
            ],
            sub[
                "dice"
            ],
            linewidth=1.2,
            label=method,
        )

    axes[
        2
    ].set_ylabel(
        "Dice coefficient"
    )

    axes[
        2
    ].set_ylim(
        0,
        1.02,
    )

    axes[
        2
    ].set_title(
        "C. Target overlap"
    )

    clean_axes(
        axes[
            2
        ]
    )

    selected = (
        combined[
            combined[
                "method"
            ] == selected_method_name
        ]
        .sort_values(
            "frame"
        )
    )

    axes[
        3
    ].plot(
        selected[
            "time_s"
        ],
        selected[
            "area_ratio_to_reference"
        ],
        linewidth=1.2,
        label="Predicted",
    )

    if (
        "manual_area_ratio_to_reference"
        in selected.columns
    ):
        axes[
            3
        ].plot(
            selected[
                "time_s"
            ],
            selected[
                "manual_area_ratio_to_reference"
            ],
            linewidth=1.2,
            label="Manual",
        )

    axes[
        3
    ].axhline(
        1.0,
        linestyle=":",
        linewidth=1,
    )

    axes[
        3
    ].set_ylabel(
        "Area / reference area"
    )

    axes[
        3
    ].set_xlabel(
        "Time (s)"
    )

    axes[
        3
    ].set_title(
        "D. Target area behavior"
    )

    axes[
        3
    ].legend(
        frameon=False
    )

    clean_axes(
        axes[
            3
        ]
    )

    fig.suptitle(
        "Frozen held-out evaluation of target-regularized optical flow"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_2_TargetRegularization_Heldout_Comparison",
    )


def run_target_regularization_stage(
    cfg: Config,
    reg_cfg: TargetRegularizationConfig,
):
    root = Path(
        cfg.output_root
    )

    stage_root = (
        root
        / "target_regularization"
    )

    table_dir = (
        stage_root
        / "tables"
    )

    figure_dir = (
        stage_root
        / "figures"
    )

    cache_dir = (
        stage_root
        / "cache"
    )

    for directory in [
        stage_root,
        table_dir,
        figure_dir,
        cache_dir,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    case = load_case(
        cfg
    )

    split = chronological_split(
        case[
            "frames_raw"
        ].shape[
            0
        ],
        cfg.fit_fraction,
        cfg.calibration_fraction,
    )

    roi = roi_from_reference_mask(
        case[
            "first_label"
        ],
        cfg.roi_margin_mm,
        cfg.grid_mm,
    )

    intensity_transform = (
        fit_frozen_intensity_transform(
            case[
                "frames_raw"
            ],
            split[
                "fit"
            ],
            roi,
            cfg.intensity_low_percentile,
            cfg.intensity_high_percentile,
        )
    )

    frames = (
        apply_frozen_intensity_transform(
            case[
                "frames_raw"
            ],
            intensity_transform,
        )
    )

    frames_roi = frames[
        :,
        roi[
            0
        ],
        roi[
            1
        ],
    ]

    reference_mask_roi = (
        case[
            "first_label"
        ][
            roi
        ]
    )

    reference_sdf_mm = (
        signed_distance_mm(
            reference_mask_roi,
            cfg.grid_mm,
        )
    )

    selection = (
        select_alpha_beta_on_calibration(
            case,
            frames_roi,
            split,
            roi,
            reference_mask_roi,
            reference_sdf_mm,
            cache_dir,
            cfg,
            reg_cfg,
        )
    )

    chosen_alpha = selection[
        "chosen_alpha"
    ]

    chosen_beta = selection[
        "chosen_beta"
    ]

    print(
        "Chosen alpha:",
        chosen_alpha,
    )

    print(
        "Chosen beta:",
        chosen_beta,
    )

    selection[
        "candidate_summary"
    ].to_csv(
        table_dir
        / "calibration_alpha_beta_summary.csv",
        index=False,
    )

    selection[
        "candidate_frame_metrics"
    ].to_csv(
        table_dir
        / "calibration_alpha_beta_frame_metrics.csv",
        index=False,
    )

    selection[
        "synthetic_validation"
    ].to_csv(
        table_dir
        / "stage2_synthetic_validation.csv",
        index=False,
    )

    plot_alpha_beta_calibration_landscape(
        selection[
            "candidate_summary"
        ],
        chosen_alpha,
        chosen_beta,
        figure_dir,
    )

    # Repeat-first calibration baseline.
    repeat_cal = repeat_first_metrics_for_indices(
        case,
        split[
            "cal"
        ],
        cfg,
    )

    repeat_cal_mean_dice = float(
        repeat_cal[
            "dice"
        ].mean()
    )

    repeat_cal_mean_cd = float(
        repeat_cal[
            "center_distance_mm"
        ].mean()
    )

    selected_cal = (
        selection[
            "candidate_frame_metrics"
        ][
            (
                selection[
                    "candidate_frame_metrics"
                ][
                    "hs_alpha"
                ] == chosen_alpha
            )
            & (
                selection[
                    "candidate_frame_metrics"
                ][
                    "beta"
                ] == chosen_beta
            )
        ]
        .copy()
    )

    selected_cal_mean_dice = float(
        selected_cal[
            "dice"
        ].mean()
    )

    selected_cal_mean_cd = float(
        selected_cal[
            "center_distance_mm"
        ].mean()
    )

    selected_cal_max_fold = float(
        selected_cal[
            "regularized_fold_fraction"
        ].max()
    )

    selected_cal_max_extreme = float(
        selected_cal[
            "regularized_extreme_fraction"
        ].max()
    )

    calibration_gate = bool(
        selected_cal_mean_dice
        >= (
            repeat_cal_mean_dice
            + reg_cfg.min_mean_dice_gain_over_repeat
        )
        and selected_cal_mean_cd
        < repeat_cal_mean_cd
        and selected_cal_max_fold
        <= reg_cfg.max_fold_fraction
        and selected_cal_max_extreme
        <= reg_cfg.max_extreme_fraction
    )

    test_result = test_frozen_alpha_beta(
        case,
        frames_roi,
        split,
        roi,
        reference_mask_roi,
        reference_sdf_mm,
        chosen_alpha,
        chosen_beta,
        cache_dir,
        cfg,
    )

    test_result[
        "summary"
    ].to_csv(
        table_dir
        / "heldout_target_regularization_summary.csv",
        index=False,
    )

    test_result[
        "combined"
    ].to_csv(
        table_dir
        / "heldout_target_regularization_frame_metrics.csv",
        index=False,
    )

    selected_method_name = (
        f"Target-regularized HS "
        f"(alpha={chosen_alpha:g}, beta={chosen_beta:g})"
    )

    plot_frozen_test_comparison(
        test_result,
        selected_method_name,
        figure_dir,
    )

    selected_test = (
        test_result[
            "combined"
        ][
            test_result[
                "combined"
            ][
                "method"
            ] == selected_method_name
        ]
        .sort_values(
            "frame"
        )
    )

    test_motion_rho = spearmanr(
        selected_test[
            "manual_displacement_amplitude_mm"
        ],
        selected_test[
            "predicted_displacement_amplitude_mm"
        ],
        nan_policy="omit",
    )

    decision = {
        "case_id": cfg.case_id,

        "chosen_alpha": chosen_alpha,
        "chosen_beta": chosen_beta,

        "beta_interpretation": (
            "0 = rigid HS target translation only; "
            "1 = full dense HS deformation"
        ),

        "alpha_beta_selected_using": (
            "calibration masks only, after synthetic physical validation"
        ),

        "heldout_test_labels_used_for_selection": False,

        "calibration_repeat_mean_dice": repeat_cal_mean_dice,
        "calibration_selected_mean_dice": selected_cal_mean_dice,
        "calibration_mean_dice_gain": (
            selected_cal_mean_dice
            - repeat_cal_mean_dice
        ),

        "calibration_repeat_mean_center_distance_mm": repeat_cal_mean_cd,
        "calibration_selected_mean_center_distance_mm": selected_cal_mean_cd,

        "calibration_max_fold_fraction": selected_cal_max_fold,
        "calibration_max_extreme_fraction": selected_cal_max_extreme,

        "pod_ready": calibration_gate,
        "pod_ready_uses_heldout_test_labels": False,

        "heldout_selected_motion_spearman_rho": float(
            test_motion_rho.statistic
        ),

        "heldout_selected_motion_spearman_p": float(
            test_motion_rho.pvalue
        ),

        "note": (
            "If pod_ready is true, the regularized current-grid displacement "
            "for future POD is D_reg_mm = -B_reg * grid_mm. "
            "The selected beta is frozen from calibration."
        ),
    }

    (
        table_dir
        / "target_regularization_decision.json"
    ).write_text(
        json.dumps(
            decision,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        stage_root
        / "target_regularization_protocol.json"
    ).write_text(
        json.dumps(
            {
                "base_config": asdict(
                    cfg
                ),
                "target_regularization_config": asdict(
                    reg_cfg
                ),
                "chosen_alpha": chosen_alpha,
                "chosen_beta": chosen_beta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    archive = Path(
        shutil.make_archive(
            str(
                stage_root
            ),
            "zip",
            root_dir=stage_root,
        )
    )

    return {
        "case": case,
        "split": split,
        "roi": roi,
        "frames": frames,
        "selection": selection,
        "chosen_alpha": chosen_alpha,
        "chosen_beta": chosen_beta,
        "test_result": test_result,
        "decision": decision,
        "output_root": stage_root,
        "zip_path": archive,
    }


def run_target_regularization_self_test():
    """
    Algebraic test: beta=0 must exactly remove deformation gradients
    and preserve a translated reference target's shape.
    """
    H = W = 80

    yy, xx = np.meshgrid(
        np.arange(H),
        np.arange(W),
        indexing="ij",
    )

    mask = (
        (
            (xx - 36)**2
            + (yy - 41)**2
        )
        <= 9**2
    )

    F = np.zeros(
        (H, W, 2),
        dtype=float,
    )

    F[..., 0] = 5.0
    F[..., 1] = -3.0

    # Add harmful local deformation away from exact translation.
    F[..., 0] += (
        0.05
        * (
            xx - 36
        )
    )

    B = np.zeros_like(
        F
    )

    B[..., 0] = -5.0
    B[..., 1] = 3.0

    B[..., 0] += (
        -0.05
        * (
            xx - 36
        )
    )

    B0, t = (
        regularize_backward_field_toward_translation(
            F,
            B,
            mask,
            beta=0.0,
        )
    )

    if not np.allclose(
        B0[..., 0],
        -t[0],
    ):
        raise AssertionError(
            "beta=0 did not produce a constant backward translation."
        )

    if not np.allclose(
        B0[..., 1],
        -t[1],
    ):
        raise AssertionError(
            "beta=0 did not produce a constant backward translation."
        )

    J0 = jacobian_determinant_flow(
        B0,
        1.0,
    )

    if not np.allclose(
        J0,
        1.0,
        atol=1e-10,
    ):
        raise AssertionError(
            "beta=0 rigid translation must have Jacobian determinant 1."
        )

    return {
        "beta0_rigid_translation": "PASS",
        "estimated_translation_grid": [
            float(
                t[0]
            ),
            float(
                t[1]
            ),
        ],
        "beta0_jacobian_min": float(
            np.min(
                J0
            )
        ),
        "beta0_jacobian_max": float(
            np.max(
                J0
            )
        ),
    }
