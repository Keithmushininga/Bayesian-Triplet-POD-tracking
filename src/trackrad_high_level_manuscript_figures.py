
from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.ndimage import distance_transform_edt
from scipy.stats import chi2, spearmanr

import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr
import trackrad_bayesian_triplet_pod_final as btp
import trackrad_dva_state_space_ablation as abl


# =====================================================================
# Configuration
# =====================================================================

@dataclass
class ManuscriptFigureConfig:
    figure_dpi: int = 600
    easy_motion_quantile: float = 0.50
    difficult_motion_quantile: float = 0.75
    overlay_padding_px: int = 18
    error_crop_padding_px: int = 24

    acceleration_alpha: float = 0.01
    nis_alpha: float = 0.05
    acceleration_covariance_shrinkage: float = 0.10
    acceleration_covariance_floor: float = 1e-8
    acceleration_ridge: float = 1e-3
    merge_gap_frames: int = 1

    main_methods: tuple = (
        "Classical POD",
        "Enriched Triplet-POD",
        "Bayesian Triplet-POD (Gaussian)",
    )


# =====================================================================
# Generic utilities
# =====================================================================

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, label):
    ax.text(
        -0.10,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def save_figure_all_formats(fig, output_dir, stem, dpi=600):
    output_dir = ensure_dir(output_dir)

    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    tiff = output_dir / f"{stem}.tiff"

    fig.savefig(
        png,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        tiff,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    return {
        "png": str(png),
        "pdf": str(pdf),
        "tiff": str(tiff),
    }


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


def actual_boundary_error_map(pred, truth, grid_mm=1.0):
    """
    Retrospective observed boundary mismatch.

    Values exist only on predicted/manual target boundaries.
    This is NOT a model uncertainty map.
    """
    pred_b = boundary(pred)
    truth_b = boundary(truth)

    out = np.full(
        pred.shape,
        np.nan,
        dtype=float,
    )

    if (
        not np.any(pred_b)
        or not np.any(truth_b)
    ):
        return out

    dt_truth = distance_transform_edt(
        ~truth_b,
        sampling=(grid_mm, grid_mm),
    )

    dt_pred = distance_transform_edt(
        ~pred_b,
        sampling=(grid_mm, grid_mm),
    )

    out[pred_b] = dt_truth[pred_b]

    existing = np.nan_to_num(
        out[truth_b],
        nan=0.0,
    )

    out[truth_b] = np.maximum(
        existing,
        dt_pred[truth_b],
    )

    return out


def crop_box_from_masks(masks, pad=18):
    union = np.zeros_like(
        np.asarray(masks[0], bool),
        dtype=bool,
    )

    for mask in masks:
        union |= np.asarray(mask, bool)

    yy, xx = np.where(union)

    if len(yy) == 0:
        H, W = union.shape
        return 0, H, 0, W

    y0 = max(int(yy.min()) - pad, 0)
    y1 = min(int(yy.max()) + pad + 1, union.shape[0])
    x0 = max(int(xx.min()) - pad, 0)
    x1 = min(int(xx.max()) + pad + 1, union.shape[1])

    return y0, y1, x0, x1


def gaussian_nis_inflation_from_model(model, K):
    """
    Gaussian calibration records store innovation + S.
    Reconstruct the calibration NIS rather than using Student-t B_raw.
    """
    records = model["gaussian_calibration"]["records"]

    values = np.asarray([
        btp.mahalanobis_sq(
            rec["innovation"],
            rec["S"],
        )
        for rec in records
    ], dtype=float)

    if len(values) == 0:
        raise RuntimeError(
            "Gaussian calibration contains no records."
        )

    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            "Non-finite Gaussian calibration NIS values."
        )

    return max(
        float(np.mean(values) / K),
        1e-12,
    )


# =====================================================================
# Exact Gaussian online DVA run with mapped posterior variance
# =====================================================================

def run_gaussian_filter_with_variance(
    Z_test,
    model,
    case,
    test_indices,
    reference_sdf_mm,
    full_shape,
    roi,
    cfg_base,
    cfg_bayes,
    method_name,
):
    K = cfg_bayes.rank
    I = np.eye(K)

    cal_last = model[
        "gaussian_calibration"
    ][
        "records"
    ][
        -1
    ]

    m = cal_last["m"].copy()
    P = cal_last["P"].copy()

    y_test = btp.project_representation(
        Z_test,
        model["pod"],
    )

    nis_inflation = gaussian_nis_inflation_from_model(
        model,
        K,
    )

    nis_threshold = float(
        chi2.ppf(
            1.0 - cfg_bayes.alpha_gate,
            K,
        )
    )

    rows = []
    masks = []
    fields = []
    variances = []

    for j, frame_idx in enumerate(test_indices):
        y = y_test[j]

        m_pred = (
            model["A"]
            @ m
        )

        P_pred = btp.floor_covariance(
            model["A"]
            @ P
            @ model["A"].T
            + model["Q"],
            cfg_bayes.covariance_floor,
        )

        innovation = (
            y
            - m_pred
        )

        S = btp.floor_covariance(
            P_pred
            + model["R"],
            cfg_bayes.covariance_floor,
        )

        B_raw = btp.mahalanobis_sq(
            innovation,
            S,
        )

        gain = np.linalg.solve(
            S.T,
            P_pred.T,
        ).T

        m = (
            m_pred
            + gain
            @ innovation
        )

        P = btp.floor_covariance(
            (I - gain)
            @ P_pred
            @ (I - gain).T
            + gain
            @ model["R"]
            @ gain.T,
            cfg_bayes.covariance_floor,
        )

        D_hat = btp.reconstruct_displacement_mm(
            m,
            model["pod"],
            model["flow_shape"],
        )

        variance_mm2 = btp.mapped_displacement_variance_mm2(
            P,
            model["pod"],
            model["flow_shape"],
            model["residual_variance_mm2"],
        )

        mask_roi = tpr.propagate_sdf_from_D(
            reference_sdf_mm,
            D_hat,
            cfg_base.grid_mm,
        )

        pred = tro.embed_roi_mask(
            mask_roi,
            full_shape,
            roi,
        )

        truth = case[
            "labels_eval_only"
        ][
            int(frame_idx)
        ]

        rows.append({
            "method": method_name,
            "frame": int(frame_idx),
            "time_s": float(frame_idx / case["fps"]),
            "dice": tro.dice_score(
                pred,
                truth,
            ),
            "hd95_mm": tro.hd95_mm(
                pred,
                truth,
                cfg_base.grid_mm,
            ),
            "masd_mm": tro.masd_mm(
                pred,
                truth,
                cfg_base.grid_mm,
            ),
            "center_distance_mm": tro.center_distance_mm(
                pred,
                truth,
                cfg_base.grid_mm,
            ),
            "manual_displacement_amplitude_mm": float(
                np.linalg.norm(
                    tro.centroid_mm(
                        truth,
                        cfg_base.grid_mm,
                    )
                    - tro.centroid_mm(
                        case["first_label"],
                        cfg_base.grid_mm,
                    )
                )
            ),
            "predicted_displacement_amplitude_mm": float(
                np.linalg.norm(
                    tro.centroid_mm(
                        pred,
                        cfg_base.grid_mm,
                    )
                    - tro.centroid_mm(
                        case["first_label"],
                        cfg_base.grid_mm,
                    )
                )
            ),
            "innovation_statistic_raw": float(B_raw),
            "gaussian_nis_inflation": float(nis_inflation),
            "nis_calibrated": float(B_raw / nis_inflation),
            "nis_threshold": float(nis_threshold),
            "nis_normalized": float(
                (B_raw / nis_inflation)
                / nis_threshold
            ),
            "nis_warning": bool(
                (B_raw / nis_inflation)
                > nis_threshold
            ),
            "mean_posterior_displacement_sd_mm": float(
                np.mean(
                    np.sqrt(
                        np.maximum(
                            variance_mm2,
                            0.0,
                        )
                    )
                )
            ),
        })

        masks.append(pred)
        fields.append(D_hat)
        variances.append(variance_mm2)

    return {
        "table": pd.DataFrame(rows),
        "masks": np.asarray(masks),
        "fields_mm": np.asarray(fields),
        "variance_mm2": np.asarray(variances),
        "nis_inflation": float(nis_inflation),
        "nis_threshold": float(nis_threshold),
    }


# =====================================================================
# Build the final manuscript analysis from ONE corrected backbone run
# =====================================================================

def build_analysis(
    final_result,
    cfg_base,
    field_cfg,
    cfg_bayes,
    cfg_ablation,
):
    case = final_result["case"]
    split = final_result["split"]
    roi = final_result["roi"]

    test_indices = np.asarray(
        split["test"],
        dtype=int,
    )

    reference_mask_roi = (
        case["first_label"][roi]
    )

    reference_sdf_mm = tro.signed_distance_mm(
        reference_mask_roi,
        cfg_base.grid_mm,
    )

    D_all = final_result["D_all_mm"]
    V_all = final_result["V_all_mm_per_s"]
    A_all = final_result["A_all_mm_per_s2"]

    lambda1_s = final_result["lambda1_s"]
    lambda2_s2 = final_result["lambda2_s2"]

    models = final_result["models"]

    Z_all = {}

    for mode in ("D", "DV", "DA", "DVA"):
        Z_all[mode] = tpr.representation_matrix(
            D_all,
            V_all,
            A_all,
            lambda1_s,
            lambda2_s2,
            mode,
        )

    # ------------------------------------------------------------
    # Main manuscript methods.
    # ------------------------------------------------------------
    classical_masks = final_result[
        "comparison_masks"
    ][
        "Classical POD-D"
    ]

    classical_table = final_result[
        "comparison_tables"
    ][
        "Classical POD-D"
    ].copy()

    classical_table[
        "method"
    ] = "Classical POD"

    projection = abl.dva_projection_without_filter(
        Z_all["DVA"][test_indices],
        models["DVA"],
        reference_sdf_mm,
        case["first_label"].shape,
        roi,
        cfg_base,
    )

    projection_table = abl.evaluate_masks(
        "Enriched Triplet-POD",
        projection["masks"],
        case,
        test_indices,
        cfg_base,
    )

    gaussian_dva = run_gaussian_filter_with_variance(
        Z_all["DVA"][test_indices],
        models["DVA"],
        case,
        test_indices,
        reference_sdf_mm,
        case["first_label"].shape,
        roi,
        cfg_base,
        cfg_bayes,
        "Bayesian Triplet-POD (Gaussian)",
    )

    methods = {
        "Classical POD": {
            "table": classical_table,
            "masks": classical_masks,
        },
        "Enriched Triplet-POD": {
            "table": projection_table,
            "masks": projection["masks"],
            "fields_mm": projection["fields_mm"],
        },
        "Bayesian Triplet-POD (Gaussian)": gaussian_dva,
    }

    # ------------------------------------------------------------
    # Validated OF reference.
    # ------------------------------------------------------------
    of_reference = {
        "table": final_result[
            "comparison_tables"
        ][
            "Validated target-preserving OF"
        ].copy(),
        "masks": final_result[
            "comparison_masks"
        ][
            "Validated target-preserving OF"
        ],
    }

    # ------------------------------------------------------------
    # Gaussian-only representation ablation.
    # ------------------------------------------------------------
    gaussian_modes = {}

    for mode in ("D", "DV", "DA", "DVA"):
        if mode == "DVA":
            result = gaussian_dva
        else:
            result = abl.run_dva_filter(
                Z_all[mode][test_indices],
                models[mode],
                case,
                test_indices,
                reference_sdf_mm,
                case["first_label"].shape,
                roi,
                cfg_base,
                cfg_bayes,
                initialization="gaussian",
                online_update="gaussian",
                method_name=f"Gaussian {mode}",
            )

        gaussian_modes[mode] = result

    # Check our variance-enabled DVA recursion against the standard
    # Gaussian ablation implementation.
    standard_dva = abl.run_dva_filter(
        Z_all["DVA"][test_indices],
        models["DVA"],
        case,
        test_indices,
        reference_sdf_mm,
        case["first_label"].shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="gaussian",
        online_update="gaussian",
        method_name="Gaussian DVA check",
    )

    if not np.array_equal(
        gaussian_dva["masks"],
        standard_dva["masks"],
    ):
        raise AssertionError(
            "Variance-enabled Gaussian DVA masks do not match "
            "the standard Gaussian recursion."
        )

    # ------------------------------------------------------------
    # Student-t mechanistic comparator for supplementary analysis.
    # ------------------------------------------------------------
    student_dva = abl.run_dva_filter(
        Z_all["DVA"][test_indices],
        models["DVA"],
        case,
        test_indices,
        reference_sdf_mm,
        case["first_label"].shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="student",
        online_update="student",
        method_name="Student-t robust DVA",
    )

    return {
        "case": case,
        "split": split,
        "roi": roi,
        "test_indices": test_indices,
        "D_all": D_all,
        "V_all": V_all,
        "A_all": A_all,
        "lambda1_s": lambda1_s,
        "lambda2_s2": lambda2_s2,
        "Z_all": Z_all,
        "models": models,
        "reference_sdf_mm": reference_sdf_mm,
        "methods": methods,
        "validated_of": of_reference,
        "gaussian_modes": gaussian_modes,
        "student_dva": student_dva,
        "rank_table": final_result["rank_table"].copy(),
        "frames_display": final_result["frames"],
        "fields_all": final_result["fields_all"],
    }


# =====================================================================
# Frame selection
# =====================================================================

def select_overlay_frames(analysis, cfg_fig):
    """
    Select easy / intermediate / difficult frames from the FINAL Gaussian DVA
    table using transparent deterministic rules.

    Easy:
      lower-half motion, highest Gaussian Dice.

    Difficult:
      upper-quartile motion, lowest Gaussian Dice.

    Intermediate:
      remaining frame closest jointly to median Dice and median motion.
    """
    table = (
        analysis["methods"][
            "Bayesian Triplet-POD (Gaussian)"
        ]["table"]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    motion = table[
        "manual_displacement_amplitude_mm"
    ]

    q50_motion = float(
        motion.quantile(
            cfg_fig.easy_motion_quantile
        )
    )

    q75_motion = float(
        motion.quantile(
            cfg_fig.difficult_motion_quantile
        )
    )

    easy_pool = table[
        motion
        <= q50_motion
    ]

    easy = int(
        easy_pool.loc[
            easy_pool["dice"].idxmax(),
            "frame",
        ]
    )

    difficult_pool = table[
        motion
        >= q75_motion
    ]

    difficult = int(
        difficult_pool.loc[
            difficult_pool["dice"].idxmin(),
            "frame",
        ]
    )

    remaining = table[
        ~table["frame"].isin(
            [easy, difficult]
        )
    ].copy()

    dice_med = float(
        remaining["dice"].median()
    )
    motion_med = float(
        remaining[
            "manual_displacement_amplitude_mm"
        ].median()
    )

    dice_scale = max(
        float(
            remaining["dice"].std(
                ddof=0
            )
        ),
        1e-8,
    )

    motion_scale = max(
        float(
            remaining[
                "manual_displacement_amplitude_mm"
            ].std(
                ddof=0
            )
        ),
        1e-8,
    )

    score = (
        np.abs(
            remaining["dice"]
            - dice_med
        )
        / dice_scale
        + np.abs(
            remaining[
                "manual_displacement_amplitude_mm"
            ]
            - motion_med
        )
        / motion_scale
    )

    intermediate = int(
        remaining.loc[
            score.idxmin(),
            "frame",
        ]
    )

    return {
        "easy": easy,
        "intermediate": intermediate,
        "difficult": difficult,
        "easy_motion_cutoff_mm": q50_motion,
        "difficult_motion_cutoff_mm": q75_motion,
    }


def select_challenging_frames(analysis, n=3):
    table = (
        analysis["methods"][
            "Bayesian Triplet-POD (Gaussian)"
        ]["table"]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    candidates = [
        int(
            table.loc[
                table["dice"].idxmin(),
                "frame",
            ]
        ),
        int(
            table.loc[
                table[
                    "manual_displacement_amplitude_mm"
                ].idxmax(),
                "frame",
            ]
        ),
        int(
            table.loc[
                table[
                    "nis_normalized"
                ].idxmax(),
                "frame",
            ]
        ),
    ]

    chosen = []

    for frame in candidates:
        if frame not in chosen:
            chosen.append(frame)

    if len(chosen) < n:
        tmp = table.copy()

        difficulty = (
            (1.0 - tmp["dice"]).rank(
                pct=True
            )
            + tmp[
                "center_distance_mm"
            ].rank(
                pct=True
            )
            + tmp[
                "nis_normalized"
            ].rank(
                pct=True
            )
        )

        for idx in np.argsort(
            -difficulty.to_numpy()
        ):
            frame = int(
                tmp.iloc[idx][
                    "frame"
                ]
            )

            if frame not in chosen:
                chosen.append(frame)

            if len(chosen) >= n:
                break

    return chosen[:n]


# =====================================================================
# Main Figure 1
# =====================================================================


def figure1_temporal(
    analysis,
    selected_overlay_frames,
    output_dir,
    cfg_fig,
):
    methods = analysis["methods"]

    gaussian = (
        methods[
            "Bayesian Triplet-POD (Gaussian)"
        ]["table"]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    time_s = gaussian[
        "time_s"
    ].to_numpy()

    case = analysis["case"]
    test_indices = analysis["test_indices"]

    manual_amp = np.asarray([
        np.linalg.norm(
            tro.centroid_mm(
                case["labels_eval_only"][int(frame)],
                1.0,
            )
            - tro.centroid_mm(
                case["first_label"],
                1.0,
            )
        )
        for frame in test_indices
    ])

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(10.6, 11.4),
        sharex=True,
    )

    # A — L2 motion amplitude
    ax = axes[0]

    ax.plot(
        time_s,
        manual_amp,
        linewidth=2.2,
        label="Manual target",
    )

    for name, method in methods.items():
        table = (
            method["table"]
            .sort_values("frame")
        )

        ax.plot(
            table["time_s"],
            table[
                "predicted_displacement_amplitude_mm"
            ],
            linewidth=1.45,
            label=name,
        )

    ax.set_ylabel(
        "Tumor-centroid displacement\namplitude (mm)"
    )

    ax.set_title(
        "Tumor displacement amplitude"
    )

    ax.legend(
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )

    clean_axes(ax)
    panel_label(ax, "A")

    # B — target-level endpoint error
    ax = axes[1]

    for name, method in methods.items():
        table = (
            method["table"]
            .sort_values("frame")
        )

        ax.plot(
            table["time_s"],
            table["center_distance_mm"],
            linewidth=1.45,
            label=name,
        )

    ax.set_ylabel(
        "Tumor-centroid endpoint\nerror (mm)"
    )

    ax.set_title(
        "Target-level endpoint error"
    )

    ax.legend(
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )

    clean_axes(ax)
    panel_label(ax, "B")

    # C — model-mismatch / reliability
    ax = axes[2]

    ax.plot(
        gaussian["time_s"],
        gaussian["nis_normalized"],
        linewidth=1.4,
        marker="o",
        markersize=3,
        label="Gaussian-DVA normalized innovation",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.1,
        label="Calibration-frozen reference threshold",
    )

    ax.set_ylabel(
        "Normalized innovation"
    )

    ax.set_title(
        "Bayesian model-mismatch / reliability signal"
    )

    ax.legend(
        frameon=False,
        fontsize=8.5,
    )

    clean_axes(ax)
    panel_label(ax, "C")

    # D — observed overlap error
    ax = axes[3]

    for name, method in methods.items():
        table = (
            method["table"]
            .sort_values("frame")
        )

        ax.plot(
            table["time_s"],
            1.0 - table["dice"],
            linewidth=1.45,
            label=name,
        )

    ax.axhline(
        0.20,
        linestyle=":",
        linewidth=1.0,
        label="Operational level: Dice < 0.80",
    )

    ax.set_ylabel(
        "Held-out error\n1 − Dice"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_title(
        "Observed target-overlap error"
    )

    ax.legend(
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )

    clean_axes(ax)
    panel_label(ax, "D")

    fig.suptitle(
        "A_001: motion amplitude, endpoint error, and Bayesian reliability",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure_all_formats(
        fig,
        output_dir,
        "Figure_1_Main_Temporal_Amplitude_EPE_Reliability",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Main Figure 2: MRI + tracked ROI + zoom inset
# =====================================================================


def _default_contour_colors():
    cycle = plt.rcParams[
        "axes.prop_cycle"
    ].by_key().get(
        "color",
        []
    )

    if len(cycle) >= 2:
        return (
            cycle[0],
            cycle[1],
        )

    return (
        None,
        None,
    )


def draw_overlay_panel(
    ax,
    image,
    truth,
    pred,
    metric_text,
    pad,
):
    truth_color, pred_color = _default_contour_colors()

    ax.imshow(
        image,
        cmap="gray",
    )

    truth_kwargs = {
        "levels": [0.5],
        "linewidths": 2.2,
        "linestyles": "solid",
    }

    pred_kwargs = {
        "levels": [0.5],
        "linewidths": 1.8,
        "linestyles": "dashed",
    }

    if truth_color is not None:
        truth_kwargs[
            "colors"
        ] = [
            truth_color
        ]

    if pred_color is not None:
        pred_kwargs[
            "colors"
        ] = [
            pred_color
        ]

    ax.contour(
        truth.astype(float),
        **truth_kwargs,
    )

    ax.contour(
        pred.astype(float),
        **pred_kwargs,
    )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.text(
        0.02,
        0.98,
        metric_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "alpha": 0.82,
            "edgecolor": "none",
        },
    )

    y0, y1, x0, x1 = crop_box_from_masks(
        [truth, pred],
        pad=pad,
    )

    # Indicate the zoom source region directly in the main image.
    from matplotlib.patches import Rectangle

    rect = Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        fill=False,
        linewidth=0.8,
        linestyle=":",
    )

    ax.add_patch(
        rect
    )

    axins = inset_axes(
        ax,
        width="43%",
        height="43%",
        loc="lower right",
        borderpad=0.9,
    )

    axins.imshow(
        image,
        cmap="gray",
    )

    axins.contour(
        truth.astype(float),
        **truth_kwargs,
    )

    axins.contour(
        pred.astype(float),
        **pred_kwargs,
    )

    axins.set_xlim(
        x0,
        x1,
    )

    axins.set_ylim(
        y1,
        y0,
    )

    axins.set_xticks([])
    axins.set_yticks([])

    for spine in axins.spines.values():
        spine.set_linewidth(
            0.8
        )


def figure2_overlays(
    analysis,
    selected,
    output_dir,
    cfg_fig,
):
    case = analysis["case"]
    frames = analysis["frames_display"]
    test_indices = analysis["test_indices"]

    frame_to_local = {
        int(frame): i
        for i, frame in enumerate(
            test_indices
        )
    }

    column_specs = [
        ("Easy", selected["easy"]),
        ("Intermediate", selected["intermediate"]),
        ("Difficult", selected["difficult"]),
    ]

    method_names = list(
        cfg_fig.main_methods
    )

    fig, axes = plt.subplots(
        len(method_names),
        len(column_specs),
        figsize=(12.0, 9.9),
    )

    for row_i, method_name in enumerate(method_names):
        method = analysis[
            "methods"
        ][
            method_name
        ]

        table = (
            method["table"]
            .set_index("frame")
        )

        for col_i, (difficulty, frame) in enumerate(
            column_specs
        ):
            local = frame_to_local[
                int(frame)
            ]

            image = frames[
                int(frame)
            ]

            truth = case[
                "labels_eval_only"
            ][
                int(frame)
            ]

            pred = method[
                "masks"
            ][
                local
            ]

            row = table.loc[
                int(frame)
            ]

            metric_text = (
                f"Dice {float(row['dice']):.3f}\n"
                f"CD {float(row['center_distance_mm']):.2f} mm"
            )

            draw_overlay_panel(
                axes[row_i, col_i],
                image,
                truth,
                pred,
                metric_text,
                cfg_fig.overlay_padding_px,
            )

            if row_i == 0:
                manual_amp = float(
                    row[
                        "manual_displacement_amplitude_mm"
                    ]
                )

                axes[
                    row_i,
                    col_i
                ].set_title(
                    f"{difficulty} • frame {int(frame)}\n"
                    f"manual motion {manual_amp:.1f} mm",
                    fontsize=10,
                )

            if col_i == 0:
                axes[
                    row_i,
                    col_i
                ].set_ylabel(
                    method_name,
                    fontsize=10,
                )

    truth_color, pred_color = _default_contour_colors()

    legend_handles = [
        Line2D(
            [0],
            [0],
            linewidth=2.2,
            linestyle="solid",
            color=truth_color,
            label="Manual ground truth",
        ),
        Line2D(
            [0],
            [0],
            linewidth=1.8,
            linestyle="dashed",
            color=pred_color,
            label="Tracked ROI",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )

    fig.suptitle(
        "A_001 qualitative tracking comparison with tumor-centered zoom insets",
        fontsize=14,
    )

    fig.tight_layout(
        rect=(0, 0.055, 1, 0.955)
    )

    return save_figure_all_formats(
        fig,
        output_dir,
        "Figure_2_Main_Tracked_ROI_Overlays_With_Zoom",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Main Figure 3: observed boundary error + Bayesian uncertainty
# =====================================================================

def embed_roi_scalar(
    scalar_roi,
    full_shape,
    roi,
):
    out = np.full(
        full_shape,
        np.nan,
        dtype=float,
    )
    out[roi] = scalar_roi
    return out



def figure3_error_uncertainty(
    analysis,
    challenging_frames,
    output_dir,
    cfg_fig,
):
    case = analysis["case"]
    frames = analysis["frames_display"]
    test_indices = analysis["test_indices"]
    roi = analysis["roi"]

    frame_to_local = {
        int(frame): i
        for i, frame in enumerate(
            test_indices
        )
    }

    method_names = list(
        cfg_fig.main_methods
    )

    error_maps = {}
    crops = {}
    error_vmax = 0.0

    for frame in challenging_frames:
        local = frame_to_local[
            int(frame)
        ]

        truth = case[
            "labels_eval_only"
        ][
            int(frame)
        ]

        masks_here = [
            truth
        ]

        for name in method_names:
            pred = analysis[
                "methods"
            ][
                name
            ][
                "masks"
            ][
                local
            ]

            masks_here.append(
                pred
            )

            emap = actual_boundary_error_map(
                pred,
                truth,
                grid_mm=1.0,
            )

            error_maps[
                (
                    name,
                    int(frame),
                )
            ] = emap

            finite = np.isfinite(
                emap
            )

            if np.any(
                finite
            ):
                error_vmax = max(
                    error_vmax,
                    float(
                        np.nanmax(
                            emap
                        )
                    ),
                )

        crops[
            int(frame)
        ] = crop_box_from_masks(
            masks_here,
            pad=cfg_fig.error_crop_padding_px,
        )

    gaussian = analysis[
        "methods"
    ][
        "Bayesian Triplet-POD (Gaussian)"
    ]

    sd_maps = {}
    sd_vmax = 0.0

    for frame in challenging_frames:
        local = frame_to_local[
            int(frame)
        ]

        variance = gaussian[
            "variance_mm2"
        ][
            local
        ]

        scalar_sd_roi = np.sqrt(
            np.mean(
                np.maximum(
                    variance,
                    0.0,
                ),
                axis=-1,
            )
        )

        scalar_sd = embed_roi_scalar(
            scalar_sd_roi,
            case[
                "first_label"
            ].shape,
            roi,
        )

        sd_maps[
            int(frame)
        ] = scalar_sd

        sd_vmax = max(
            sd_vmax,
            float(
                np.nanmax(
                    scalar_sd_roi
                )
            ),
        )

    # 4 image rows + 1 narrow dedicated colorbar column.
    fig = plt.figure(
        figsize=(12.5, 10.8)
    )

    gs = fig.add_gridspec(
        4,
        4,
        width_ratios=[
            1.0,
            1.0,
            1.0,
            0.055,
        ],
        wspace=0.18,
        hspace=0.08,
    )

    axes = np.empty(
        (
            4,
            len(
                challenging_frames
            ),
        ),
        dtype=object,
    )

    error_handle = None
    sd_handle = None

    for col_i, frame in enumerate(
        challenging_frames
    ):
        local = frame_to_local[
            int(frame)
        ]

        truth = case[
            "labels_eval_only"
        ][
            int(frame)
        ]

        image = frames[
            int(frame)
        ]

        y0, y1, x0, x1 = crops[
            int(frame)
        ]

        for row_i, name in enumerate(
            method_names
        ):
            ax = fig.add_subplot(
                gs[
                    row_i,
                    col_i
                ]
            )

            axes[
                row_i,
                col_i
            ] = ax

            pred = analysis[
                "methods"
            ][
                name
            ][
                "masks"
            ][
                local
            ]

            emap = error_maps[
                (
                    name,
                    int(frame),
                )
            ]

            ax.imshow(
                image,
                cmap="gray",
            )

            alpha = np.where(
                np.isfinite(
                    emap
                ),
                0.94,
                0.0,
            )

            error_handle = ax.imshow(
                emap,
                alpha=alpha,
                vmin=0.0,
                vmax=max(
                    error_vmax,
                    1e-6,
                ),
            )

            ax.contour(
                truth.astype(float),
                levels=[0.5],
                linewidths=1.25,
                linestyles="solid",
            )

            ax.contour(
                pred.astype(float),
                levels=[0.5],
                linewidths=1.0,
                linestyles="dashed",
            )

            ax.set_xlim(
                x0,
                x1,
            )

            ax.set_ylim(
                y1,
                y0,
            )

            ax.set_xticks([])
            ax.set_yticks([])

            if col_i == 0:
                ax.set_ylabel(
                    name,
                    fontsize=9,
                )

            if row_i == 0:
                ax.set_title(
                    f"Frame {int(frame)}",
                    fontsize=10,
                )

        ax = fig.add_subplot(
            gs[
                3,
                col_i
            ]
        )

        axes[
            3,
            col_i
        ] = ax

        sd_map = sd_maps[
            int(frame)
        ]

        ax.imshow(
            image,
            cmap="gray",
        )

        alpha = np.where(
            np.isfinite(
                sd_map
            ),
            0.90,
            0.0,
        )

        sd_handle = ax.imshow(
            sd_map,
            alpha=alpha,
            vmin=0.0,
            vmax=max(
                sd_vmax,
                1e-6,
            ),
        )

        ax.contour(
            truth.astype(float),
            levels=[0.5],
            linewidths=1.25,
            linestyles="solid",
        )

        ax.set_xlim(
            x0,
            x1,
        )

        ax.set_ylim(
            y1,
            y0,
        )

        ax.set_xticks([])
        ax.set_yticks([])

        if col_i == 0:
            ax.set_ylabel(
                "Bayesian posterior\nSD (mm)",
                fontsize=9,
            )

    # Dedicated, non-overlapping colorbars.
    cax_error = fig.add_subplot(
        gs[
            0:3,
            3
        ]
    )

    cax_sd = fig.add_subplot(
        gs[
            3,
            3
        ]
    )

    if error_handle is not None:
        cbar1 = fig.colorbar(
            error_handle,
            cax=cax_error,
        )

        cbar1.set_label(
            "Observed boundary mismatch (mm)",
            fontsize=9,
        )

        cbar1.ax.tick_params(
            labelsize=8
        )

    if sd_handle is not None:
        cbar2 = fig.colorbar(
            sd_handle,
            cax=cax_sd,
        )

        cbar2.set_label(
            "Posterior displacement SD (mm)",
            fontsize=9,
        )

        cbar2.ax.tick_params(
            labelsize=8
        )

    fig.suptitle(
        "A_001 spatial tracking disagreement and Bayesian displacement uncertainty",
        fontsize=14,
        y=0.985,
    )

    fig.text(
        0.47,
        0.014,
        "Observed boundary mismatch is retrospective and uses held-out contours; "
        "posterior SD is model-based and is not ground-truth error.",
        ha="center",
        fontsize=8.5,
        fontstyle="italic",
    )

    return save_figure_all_formats(
        fig,
        output_dir,
        "Figure_3_Main_Spatial_Error_and_Bayesian_Uncertainty",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Main Figure 4: Gaussian-only representation ablation
# =====================================================================

def summarize_gaussian_modes(
    analysis,
    cfg_ablation,
):
    ref = analysis[
        "gaussian_modes"
    ][
        "DVA"
    ][
        "table"
    ]

    high_threshold = float(
        np.quantile(
            ref[
                "manual_displacement_amplitude_mm"
            ],
            cfg_ablation.high_motion_quantile,
        )
    )

    rows = []

    for mode in ("D", "DV", "DA", "DVA"):
        table = analysis[
            "gaussian_modes"
        ][
            mode
        ][
            "table"
        ]

        high = (
            table[
                "manual_displacement_amplitude_mm"
            ]
            >= high_threshold
        )

        rows.append({
            "mode": mode,
            "mean_dice": float(
                table["dice"].mean()
            ),
            "median_dice": float(
                table["dice"].median()
            ),
            "median_hd95_mm": float(
                table["hd95_mm"].median()
            ),
            "median_masd_mm": float(
                table["masd_mm"].median()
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
            "high_motion_threshold_mm": high_threshold,
            "high_motion_mean_dice": float(
                table.loc[
                    high,
                    "dice",
                ].mean()
            ),
        })

    summary = pd.DataFrame(rows)

    bootstrap_rows = []

    baseline = analysis[
        "gaussian_modes"
    ][
        "D"
    ][
        "table"
    ][
        "dice"
    ].to_numpy()

    for mode in ("DV", "DA", "DVA"):
        current = analysis[
            "gaussian_modes"
        ][
            mode
        ][
            "table"
        ][
            "dice"
        ].to_numpy()

        bs = abl.paired_moving_block_bootstrap(
            current,
            baseline,
            cfg_ablation.block_length,
            cfg_ablation.bootstrap_replicates,
            cfg_ablation.random_seed,
        )

        bootstrap_rows.append({
            "comparison": f"Gaussian {mode} - Gaussian D",
            "mean_difference": float(
                bs["mean_difference"]
            ),
            "ci_low": float(
                bs["ci_low"]
            ),
            "ci_high": float(
                bs["ci_high"]
            ),
        })

    bootstrap = pd.DataFrame(
        bootstrap_rows
    )

    return summary, bootstrap



def figure4_representation_ablation(
    analysis,
    summary,
    output_dir,
    cfg_fig,
):
    order = [
        "D",
        "DV",
        "DA",
        "DVA",
    ]

    s = (
        summary
        .set_index("mode")
        .loc[order]
        .reset_index()
    )

    rank_table = (
        analysis["rank_table"]
        .set_index("mode")
        .loc[order]
        .reset_index()
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.0, 7.5),
    )

    # A
    ax = axes[0, 0]

    ax.bar(
        s["mode"],
        s["mean_dice"],
    )

    ymin = max(
        0.0,
        float(
            s["mean_dice"].min()
        )
        - 0.025,
    )

    ymax = min(
        1.0,
        float(
            s["mean_dice"].max()
        )
        + 0.012,
    )

    ax.set_ylim(
        ymin,
        ymax,
    )

    ax.set_ylabel(
        "Mean Dice"
    )

    ax.set_title(
        "Gaussian representation accuracy"
    )

    clean_axes(ax)
    panel_label(ax, "A")

    # B
    ax = axes[0, 1]

    ax.bar(
        s["mode"],
        s[
            "median_center_distance_mm"
        ],
    )

    ax.set_ylabel(
        "Median center distance (mm)"
    )

    ax.set_title(
        "Positional tracking error"
    )

    clean_axes(ax)
    panel_label(ax, "B")

    # C
    ax = axes[1, 0]

    ax.bar(
        rank_table["mode"],
        rank_table[
            "K_99pct_energy"
        ],
    )

    ax.axhline(
        12,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "K for 99% fit energy"
    )

    ax.set_title(
        "Fit-only representation compactness"
    )

    ax.text(
        0.02,
        1.02,
        "Dashed line: common retained rank K = 12",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )

    clean_axes(ax)
    panel_label(ax, "C")

    # D
    ax = axes[1, 1]

    vals = s[
        "high_motion_mean_dice"
    ].to_numpy()

    ax.bar(
        s["mode"],
        vals,
    )

    pad = max(
        0.012,
        0.12
        * float(
            vals.max()
            - vals.min()
        ),
    )

    ax.set_ylim(
        max(
            0.0,
            float(
                vals.min()
            )
            - pad,
        ),
        min(
            1.0,
            float(
                vals.max()
            )
            + pad,
        ),
    )

    ax.set_ylabel(
        "High-motion mean Dice"
    )

    ax.set_title(
        "Upper-quartile-motion performance"
    )

    clean_axes(ax)
    panel_label(ax, "D")

    fig.suptitle(
        "A_001 Gaussian-only D / DV / DA / DVA representation ablation",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure_all_formats(
        fig,
        output_dir,
        "Figure_4_Main_Gaussian_Representation_Ablation",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Supplement S1: paired bootstrap forest
# =====================================================================

def supplement_bootstrap_forest(
    bootstrap,
    analysis,
    output_dir,
    cfg_ablation,
    cfg_fig,
):
    gaussian = analysis[
        "methods"
    ][
        "Bayesian Triplet-POD (Gaussian)"
    ][
        "table"
    ]

    student = analysis[
        "student_dva"
    ][
        "table"
    ]

    student_bs = abl.paired_moving_block_bootstrap(
        student["dice"].to_numpy(),
        gaussian["dice"].to_numpy(),
        cfg_ablation.block_length,
        cfg_ablation.bootstrap_replicates,
        cfg_ablation.random_seed,
    )

    extra = pd.DataFrame([{
        "comparison": "Student-t DVA - Gaussian DVA",
        "mean_difference": float(
            student_bs["mean_difference"]
        ),
        "ci_low": float(
            student_bs["ci_low"]
        ),
        "ci_high": float(
            student_bs["ci_high"]
        ),
    }])

    table = pd.concat(
        [
            bootstrap,
            extra,
        ],
        ignore_index=True,
    )

    fig, ax = plt.subplots(
        figsize=(8.8, 5.2)
    )

    y = np.arange(
        len(table)
    )

    mean = table[
        "mean_difference"
    ].to_numpy()

    lo = table[
        "ci_low"
    ].to_numpy()

    hi = table[
        "ci_high"
    ].to_numpy()

    ax.errorbar(
        mean,
        y,
        xerr=np.vstack([
            mean - lo,
            hi - mean,
        ]),
        fmt="o",
        capsize=4,
    )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        table[
            "comparison"
        ]
    )

    ax.set_xlabel(
        "Paired mean Dice difference"
    )

    ax.set_title(
        "Moving-block bootstrap 95% confidence intervals"
    )

    clean_axes(ax)
    fig.tight_layout()

    paths = save_figure_all_formats(
        fig,
        output_dir,
        "Supplementary_Figure_S1_Bootstrap_Comparisons",
        cfg_fig.figure_dpi,
    )

    return table, paths


# =====================================================================
# Supplement S2: Student-t mechanism
# =====================================================================

def supplement_student_mechanism(
    analysis,
    output_dir,
    cfg_fig,
):
    gaussian = (
        analysis["methods"][
            "Bayesian Triplet-POD (Gaussian)"
        ][
            "table"
        ]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    student = (
        analysis["student_dva"][
            "table"
        ]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    if not np.array_equal(
        gaussian["frame"].to_numpy(),
        student["frame"].to_numpy(),
    ):
        raise AssertionError(
            "Gaussian and Student-t tables are not frame-aligned."
        )

    time = gaussian[
        "time_s"
    ].to_numpy()

    advantage = (
        gaussian["dice"].to_numpy()
        - student["dice"].to_numpy()
    )

    weight = student[
        "student_t_update_weight"
    ].to_numpy()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.4, 8.6),
        sharex=True,
    )

    ax = axes[0]

    ax.plot(
        time,
        gaussian[
            "manual_displacement_amplitude_mm"
        ],
        linewidth=1.8,
        label="Manual target motion",
    )

    ax.plot(
        time,
        gaussian[
            "predicted_displacement_amplitude_mm"
        ],
        linewidth=1.4,
        label="Gaussian DVA",
    )

    ax.plot(
        time,
        student[
            "predicted_displacement_amplitude_mm"
        ],
        linewidth=1.4,
        label="Student-t DVA",
    )

    ax.set_ylabel(
        "Displacement amplitude (mm)"
    )
    ax.set_title(
        "Late rapid-motion response"
    )
    ax.legend(
        frameon=False,
        ncol=3,
        fontsize=8.5,
    )
    clean_axes(ax)
    panel_label(ax, "A")

    ax = axes[1]

    ax.plot(
        time,
        weight,
        linewidth=1.5,
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Student-t update weight"
    )

    ax.set_title(
        "Robust update downweighting"
    )

    clean_axes(ax)
    panel_label(ax, "B")

    ax = axes[2]

    ax.plot(
        time,
        advantage,
        linewidth=1.5,
    )

    ax.axhline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Gaussian − Student Dice"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_title(
        "Tracking cost of Student-t robustification"
    )

    clean_axes(ax)
    panel_label(ax, "C")

    fig.suptitle(
        "A_001 mechanism of Student-t degradation",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure_all_formats(
        fig,
        output_dir,
        "Supplementary_Figure_S2_StudentT_Mechanism",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Supplement S3: acceleration-surprise / spontaneous-motion candidates
# =====================================================================

def floor_covariance_2d(cov, floor=1e-8):
    cov = np.asarray(
        cov,
        dtype=float,
    )

    cov = 0.5 * (
        cov
        + cov.T
    )

    vals, vecs = np.linalg.eigh(
        cov
    )

    vals = np.maximum(
        vals,
        floor,
    )

    return (
        vecs
        * vals
    ) @ vecs.T


def fit_ridge_multioutput(
    X,
    Y,
    ridge=1e-3,
):
    X = np.asarray(
        X,
        dtype=float,
    )

    Y = np.asarray(
        Y,
        dtype=float,
    )

    p = X.shape[1]

    penalty = (
        np.eye(p)
        * ridge
    )

    penalty[-1, -1] = 0.0

    return np.linalg.solve(
        X.T
        @ X
        + penalty,
        X.T
        @ Y,
    )


def fit_acceleration_surprise(
    analysis,
    cfg_fig,
):
    diagnostics = (
        analysis["fields_all"][
            "diagnostics"
        ]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    translation = diagnostics[
        [
            "translation_u_mm",
            "translation_v_mm",
        ]
    ].to_numpy()

    case = analysis["case"]
    split = analysis["split"]

    velocity, acceleration = tpr.causal_derivatives(
        translation,
        case["dt_s"],
        5,
        2,
    )

    fit_indices = np.asarray(
        split["fit"],
        dtype=int,
    )

    usable = fit_indices[
        fit_indices
        >= 2
    ]

    X = np.column_stack([
        translation[
            usable - 1,
            0
        ],
        translation[
            usable - 1,
            1
        ],
        velocity[
            usable - 1,
            0
        ],
        velocity[
            usable - 1,
            1
        ],
        np.ones(
            len(usable)
        ),
    ])

    Y = acceleration[
        usable
    ]

    B = fit_ridge_multioutput(
        X,
        Y,
        cfg_fig.acceleration_ridge,
    )

    fit_residual = (
        Y
        - X @ B
    )

    cov = np.cov(
        fit_residual,
        rowvar=False,
        ddof=1,
    )

    target = (
        np.trace(cov)
        / 2.0
    ) * np.eye(2)

    cov = (
        (1.0 - cfg_fig.acceleration_covariance_shrinkage)
        * cov
        + cfg_fig.acceleration_covariance_shrinkage
        * target
    )

    cov = floor_covariance_2d(
        cov,
        cfg_fig.acceleration_covariance_floor,
    )

    expected = np.full_like(
        acceleration,
        np.nan,
        dtype=float,
    )

    raw = np.full(
        len(acceleration),
        np.nan,
        dtype=float,
    )

    for t in range(
        2,
        len(acceleration),
    ):
        x = np.array([
            translation[
                t - 1,
                0
            ],
            translation[
                t - 1,
                1
            ],
            velocity[
                t - 1,
                0
            ],
            velocity[
                t - 1,
                1
            ],
            1.0,
        ])

        expected[t] = (
            x @ B
        )

        residual = (
            acceleration[t]
            - expected[t]
        )

        raw[t] = float(
            residual
            @ np.linalg.solve(
                cov,
                residual,
            )
        )

    cal_indices = np.asarray(
        split["cal"],
        dtype=int,
    )

    cal_vals = raw[
        cal_indices
    ]

    cal_vals = cal_vals[
        np.isfinite(
            cal_vals
        )
    ]

    scale = max(
        float(
            np.mean(
                cal_vals
            )
            / 2.0
        ),
        1e-12,
    )

    calibrated = (
        raw
        / scale
    )

    threshold = float(
        chi2.ppf(
            1.0 - cfg_fig.acceleration_alpha,
            2,
        )
    )

    normalized = (
        calibrated
        / threshold
    )

    return {
        "translation_mm": translation,
        "velocity_mm_s": velocity,
        "acceleration_mm_s2": acceleration,
        "expected_acceleration_mm_s2": expected,
        "raw_score": raw,
        "calibrated_score": calibrated,
        "threshold": threshold,
        "normalized": normalized,
        "scale": scale,
        "B": B,
        "covariance": cov,
    }


def group_events(
    frame_table,
    max_gap=1,
):
    flagged = frame_table.loc[
        frame_table[
            "spontaneous_motion_candidate"
        ],
        "frame",
    ].astype(int).tolist()

    if not flagged:
        return pd.DataFrame(
            columns=[
                "event_id",
                "start_frame",
                "end_frame",
                "n_flagged_frames",
                "peak_smi",
                "minimum_dice",
                "maximum_center_distance_mm",
                "maximum_manual_displacement_mm",
            ]
        )

    groups = [
        [flagged[0]]
    ]

    for frame in flagged[1:]:
        if (
            frame
            - groups[-1][-1]
            <= max_gap + 1
        ):
            groups[-1].append(
                frame
            )
        else:
            groups.append(
                [frame]
            )

    rows = []

    for i, group in enumerate(
        groups,
        start=1,
    ):
        lo = min(group)
        hi = max(group)

        sub = frame_table[
            (
                frame_table["frame"]
                >= lo
            )
            & (
                frame_table["frame"]
                <= hi
            )
        ]

        rows.append({
            "event_id": i,
            "start_frame": lo,
            "end_frame": hi,
            "n_flagged_frames": len(group),
            "peak_smi": float(
                sub[
                    "spontaneous_motion_index"
                ].max()
            ),
            "minimum_dice": float(
                sub["dice"].min()
            ),
            "maximum_center_distance_mm": float(
                sub[
                    "center_distance_mm"
                ].max()
            ),
            "maximum_manual_displacement_mm": float(
                sub[
                    "manual_displacement_amplitude_mm"
                ].max()
            ),
        })

    return pd.DataFrame(rows)


def spontaneous_motion_table(
    analysis,
    cfg_fig,
):
    accel = fit_acceleration_surprise(
        analysis,
        cfg_fig,
    )

    gaussian = (
        analysis["methods"][
            "Bayesian Triplet-POD (Gaussian)"
        ][
            "table"
        ]
        .sort_values("frame")
        .reset_index(drop=True)
    )

    rows = []

    for _, row in gaussian.iterrows():
        frame = int(
            row["frame"]
        )

        A_star = float(
            accel["normalized"][
                frame
            ]
        )

        N_star = float(
            row["nis_normalized"]
        )

        SMI = float(
            min(
                A_star,
                N_star,
            )
        )

        a = accel[
            "acceleration_mm_s2"
        ][
            frame
        ]

        rows.append({
            **row.to_dict(),
            "acceleration_u_mm_s2": float(
                a[0]
            ),
            "acceleration_v_mm_s2": float(
                a[1]
            ),
            "acceleration_amplitude_mm_s2": float(
                np.linalg.norm(a)
            ),
            "acceleration_normalized": A_star,
            "nis_normalized_for_smi": N_star,
            "spontaneous_motion_index": SMI,
            "spontaneous_motion_candidate": bool(
                SMI > 1.0
            ),
        })

    table = pd.DataFrame(rows)

    events = group_events(
        table,
        cfg_fig.merge_gap_frames,
    )

    return table, events, accel


def supplement_spontaneous_motion(
    table,
    events,
    output_dir,
    cfg_fig,
):
    time = table[
        "time_s"
    ].to_numpy()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(10.6, 11.0),
        sharex=True,
    )

    ax = axes[0]

    ax.plot(
        time,
        table[
            "manual_displacement_amplitude_mm"
        ],
        linewidth=1.8,
        label="Manual target motion",
    )

    ax.plot(
        time,
        table[
            "predicted_displacement_amplitude_mm"
        ],
        linewidth=1.4,
        label="Gaussian DVA motion",
    )

    ax.set_ylabel(
        "Displacement (mm)"
    )

    ax.set_title(
        "Motion amplitude"
    )

    ax.legend(
        frameon=False,
    )

    clean_axes(ax)
    panel_label(ax, "A")

    ax = axes[1]

    ax.plot(
        time,
        table[
            "acceleration_amplitude_mm_s2"
        ],
        linewidth=1.5,
    )

    ax.set_ylabel(
        "Acceleration magnitude (mm/s²)"
    )

    ax.set_title(
        "Causal target acceleration"
    )

    clean_axes(ax)
    panel_label(ax, "B")

    ax = axes[2]

    ax.plot(
        time,
        table[
            "acceleration_normalized"
        ],
        linewidth=1.4,
        marker="o",
        markersize=3,
        label="Acceleration surprise A*_t",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Normalized A*_t"
    )

    ax.set_title(
        "Unexpected-acceleration statistic"
    )

    clean_axes(ax)
    panel_label(ax, "C")

    ax = axes[3]

    ax.plot(
        time,
        table[
            "nis_normalized_for_smi"
        ],
        linewidth=1.3,
        label="Gaussian innovation N*_t",
    )

    ax.plot(
        time,
        table[
            "spontaneous_motion_index"
        ],
        linewidth=1.7,
        label="SMI_t = min(A*_t, N*_t)",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.0,
        label="Candidate-event threshold",
    )

    for _, event in events.iterrows():
        start = float(
            table.loc[
                table["frame"]
                == int(
                    event["start_frame"]
                ),
                "time_s",
            ].iloc[0]
        )

        end = float(
            table.loc[
                table["frame"]
                == int(
                    event["end_frame"]
                ),
                "time_s",
            ].iloc[0]
        )

        ax.axvspan(
            start,
            end,
            alpha=0.10,
        )

    ax.set_ylabel(
        "Normalized statistic"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_title(
        "Joint candidate abrupt-motion index"
    )

    ax.legend(
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )

    clean_axes(ax)
    panel_label(ax, "D")

    fig.suptitle(
        "A_001 exploratory acceleration-based abrupt-motion diagnostic",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure_all_formats(
        fig,
        output_dir,
        "Supplementary_Figure_S3_Spontaneous_Motion_Diagnostic",
        cfg_fig.figure_dpi,
    )


# =====================================================================
# Source-data tables and summaries
# =====================================================================

def three_method_summary(analysis):
    rows = []

    for name, method in analysis[
        "methods"
    ].items():
        table = method[
            "table"
        ]

        rows.append({
            "method": name,
            "n_frames": int(
                len(table)
            ),
            "mean_dice": float(
                table["dice"].mean()
            ),
            "median_dice": float(
                table["dice"].median()
            ),
            "median_hd95_mm": float(
                table["hd95_mm"].median()
            ),
            "median_masd_mm": float(
                table["masd_mm"].median()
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
        })

    return pd.DataFrame(rows)


def student_gaussian_summary(
    analysis,
    cfg_ablation,
):
    gaussian = analysis[
        "methods"
    ][
        "Bayesian Triplet-POD (Gaussian)"
    ][
        "table"
    ]

    student = analysis[
        "student_dva"
    ][
        "table"
    ]

    bs = abl.paired_moving_block_bootstrap(
        student["dice"].to_numpy(),
        gaussian["dice"].to_numpy(),
        cfg_ablation.block_length,
        cfg_ablation.bootstrap_replicates,
        cfg_ablation.random_seed,
    )

    return {
        "gaussian_mean_dice": float(
            gaussian["dice"].mean()
        ),
        "student_mean_dice": float(
            student["dice"].mean()
        ),
        "student_minus_gaussian_mean_dice": float(
            bs["mean_difference"]
        ),
        "student_minus_gaussian_ci_low": float(
            bs["ci_low"]
        ),
        "student_minus_gaussian_ci_high": float(
            bs["ci_high"]
        ),
        "student_weight_median": float(
            student[
                "student_t_update_weight"
            ].median()
        ),
    }


# =====================================================================
# Captions, guardrails, packaging
# =====================================================================

def write_captions(
    output_root,
    overlay_selection,
    challenging_frames,
):
    captions = f"""
# Manuscript-ready caption drafts

## Figure 1 — Motion amplitude, endpoint error, and Bayesian reliability
Representative held-out analysis of TrackRAD2025 case A_001. (A) L2 tumor-centroid displacement amplitude in millimetres for the manual target and the three prespecified reduced-order methods. (B) Tumor-centroid endpoint error in millimetres. Because TrackRAD2025 provides target masks but no dense ground-truth deformation vector fields, this target-level endpoint error is used instead of dense physical EPE and is numerically identical to center distance. (C) Gaussian-DVA innovation normalized by its calibration-frozen 95% chi-square reference threshold; values above one cross the reference gate. (D) Held-out Dice loss with the prespecified operational level corresponding to Dice < 0.80.

## Figure 2 — Tracked ROI overlays with zoom
Qualitative comparison of Classical POD, Enriched Triplet-POD, and Bayesian Triplet-POD (Gaussian) for three deterministically selected held-out frames: easy frame {overlay_selection['easy']}, intermediate frame {overlay_selection['intermediate']}, and difficult frame {overlay_selection['difficult']}. Each panel shows the MRI frame with the manual ground-truth tumor contour (solid) and tracked ROI contour (dashed). Tumor-centered insets magnify local contour agreement. Dice and center distance are reported inside each panel.

## Figure 3 — Spatial tracking disagreement and Bayesian uncertainty
Observed target-boundary mismatch for Classical POD, Enriched Triplet-POD, and Bayesian Triplet-POD (Gaussian) on challenging held-out frames {', '.join(str(x) for x in challenging_frames)}. The bottom row shows the Gaussian Bayesian posterior displacement standard deviation in millimetres. Boundary mismatch is retrospective and requires held-out manual contours, whereas posterior uncertainty is model-based; the two quantities should not be interpreted as equivalent.

## Figure 4 — Gaussian-only representation ablation
A_001 comparison of Gaussian D, DV, DA, and DVA state-space models using the same retained rank K=12. Panels show mean Dice, median center distance, fit-only rank required for 99% representation energy, and upper-quartile-motion mean Dice. The high-motion panel uses a focused y-axis to make small between-representation differences visible without changing the underlying values.

## Supplementary Figure S1 — Bootstrap comparisons
Paired moving-block bootstrap 95% confidence intervals for Gaussian representation differences relative to Gaussian D, together with the Student-t DVA versus Gaussian DVA comparison. A block length of 5 frames preserves short-range temporal dependence.

## Supplementary Figure S2 — Student-t mechanism
Mechanistic comparison of Gaussian and Student-t DVA during held-out A_001 tracking. Student-t update weights below one increase the effective observation covariance, causing the robust filter to respond less strongly to large innovations. The bottom panel shows the corresponding framewise Gaussian-minus-Student Dice advantage.

## Supplementary Figure S3 — Candidate abrupt-motion diagnostic
Exploratory acceleration-based analysis of held-out A_001. Acceleration surprise A*_t measures departures from a fit-only expected-acceleration model, Gaussian innovation N*_t measures state-space mismatch, and SMI_t=min(A*_t,N*_t) flags frames where both exceed their predeclared reference gates. Shaded regions denote candidate abrupt-motion episodes. TrackRAD2025 does not provide event-level cough annotations; therefore these regions must not be labelled as confirmed coughs.
""".strip()

    path = (
        Path(output_root)
        / "manuscript_caption_drafts.md"
    )

    path.write_text(
        captions,
        encoding="utf-8",
    )

    return path


def write_guardrails(output_root):
    guardrails = {
        "main_architecture": (
            "Bayesian Triplet-POD (Gaussian DVA)"
        ),
        "main_figure_methods": [
            "Classical POD",
            "Enriched Triplet-POD",
            "Bayesian Triplet-POD (Gaussian)",
        ],
        "do_not_claim": [
            "Dense physical ground-truth EPE is available.",
            "Student-t robustification is the final online correction.",
            "The spontaneous-motion detector identifies confirmed coughs.",
            "Posterior displacement SD is ground-truth segmentation error.",
            "A_001 establishes cohort-level generalization.",
            "Acceleration alone improves tracking accuracy.",
        ],
        "allowed_interpretation": [
            "Low-rank POD preserves the validated target-preserving front end with little loss on A_001.",
            "DVA enrichment provides kinematic state information.",
            "Gaussian innovation is a model-mismatch/reliability signal.",
            "Acceleration surprise plus innovation identifies candidate abrupt-motion episodes.",
            "Student-t online robustification is a negative mechanistic ablation on A_001.",
        ],
    }

    path = (
        Path(output_root)
        / "claim_guardrails.json"
    )

    path.write_text(
        json.dumps(
            guardrails,
            indent=2,
        ),
        encoding="utf-8",
    )

    return path


def run_high_level_manuscript_package(
    final_result,
    cfg_base,
    field_cfg,
    cfg_bayes,
    cfg_ablation,
    cfg_fig,
):
    root = ensure_dir(
        Path(cfg_base.output_root)
        / "HIGH_LEVEL_MANUSCRIPT_PACKAGE"
    )

    main_fig_dir = ensure_dir(
        root / "main_figures"
    )

    supp_fig_dir = ensure_dir(
        root / "supplementary_figures"
    )

    table_dir = ensure_dir(
        root / "source_data"
    )

    analysis = build_analysis(
        final_result,
        cfg_base,
        field_cfg,
        cfg_bayes,
        cfg_ablation,
    )

    overlay_selection = select_overlay_frames(
        analysis,
        cfg_fig,
    )

    challenging_frames = select_challenging_frames(
        analysis,
        n=3,
    )

    # Main figures.
    fig1 = figure1_temporal(
        analysis,
        overlay_selection,
        main_fig_dir,
        cfg_fig,
    )

    fig2 = figure2_overlays(
        analysis,
        overlay_selection,
        main_fig_dir,
        cfg_fig,
    )

    fig3 = figure3_error_uncertainty(
        analysis,
        challenging_frames,
        main_fig_dir,
        cfg_fig,
    )

    gaussian_summary, gaussian_bootstrap = summarize_gaussian_modes(
        analysis,
        cfg_ablation,
    )

    fig4 = figure4_representation_ablation(
        analysis,
        gaussian_summary,
        main_fig_dir,
        cfg_fig,
    )

    # Supplementary figures.
    bootstrap_with_student, fig_s1 = supplement_bootstrap_forest(
        gaussian_bootstrap,
        analysis,
        supp_fig_dir,
        cfg_ablation,
        cfg_fig,
    )

    fig_s2 = supplement_student_mechanism(
        analysis,
        supp_fig_dir,
        cfg_fig,
    )

    spontaneous_table, spontaneous_events, acceleration_model = spontaneous_motion_table(
        analysis,
        cfg_fig,
    )

    fig_s3 = supplement_spontaneous_motion(
        spontaneous_table,
        spontaneous_events,
        supp_fig_dir,
        cfg_fig,
    )

    # Source data.
    three_summary = three_method_summary(
        analysis
    )

    three_summary.to_csv(
        table_dir
        / "Table_A001_Three_Method_Summary.csv",
        index=False,
    )

    for name, method in analysis[
        "methods"
    ].items():
        safe = (
            name
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "_")
        )

        method[
            "table"
        ].to_csv(
            table_dir
            / f"Figure_1_2_Source_{safe}.csv",
            index=False,
        )

    gaussian_summary.to_csv(
        table_dir
        / "Table_Gaussian_Representation_Ablation.csv",
        index=False,
    )

    gaussian_bootstrap.to_csv(
        table_dir
        / "Gaussian_Representation_Bootstrap_vs_D.csv",
        index=False,
    )

    bootstrap_with_student.to_csv(
        table_dir
        / "Supplementary_Bootstrap_All_Key_Comparisons.csv",
        index=False,
    )

    spontaneous_table.to_csv(
        table_dir
        / "Supplementary_Spontaneous_Motion_Framewise.csv",
        index=False,
    )

    spontaneous_events.to_csv(
        table_dir
        / "Supplementary_Spontaneous_Motion_Events.csv",
        index=False,
    )

    student_summary = student_gaussian_summary(
        analysis,
        cfg_ablation,
    )

    (
        table_dir
        / "Student_vs_Gaussian_DVA_Summary.json"
    ).write_text(
        json.dumps(
            student_summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    selection_manifest = {
        "overlay_frame_selection": overlay_selection,
        "challenging_frames": [
            int(x)
            for x in challenging_frames
        ],
        "selection_rules": {
            "overlay_easy": (
                "Highest Gaussian-DVA Dice among lower-half-motion held-out frames."
            ),
            "overlay_intermediate": (
                "Remaining frame closest jointly to median Gaussian-DVA Dice and median manual motion."
            ),
            "overlay_difficult": (
                "Lowest Gaussian-DVA Dice among upper-quartile-motion held-out frames."
            ),
            "error_uncertainty_frames": (
                "Worst Gaussian Dice, maximum manual motion, and maximum normalized Gaussian innovation, deduplicated."
            ),
        },
        "heldout_labels_used_for_model_fitting": False,
        "heldout_labels_used_for_qualitative_frame_selection": True,
        "note": (
            "Frame selection is retrospective for manuscript visualization only "
            "and does not affect model fitting, calibration, or reported all-frame metrics."
        ),
    }

    (
        root
        / "frame_selection_manifest.json"
    ).write_text(
        json.dumps(
            selection_manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    captions = write_captions(
        root,
        overlay_selection,
        challenging_frames,
    )

    guardrails = write_guardrails(
        root
    )

    # Numerical / dimensional audit.
    rank = analysis[
        "rank_table"
    ]

    if not bool(
        np.all(
            rank[
                "old_K_supported"
            ].to_numpy()
        )
    ):
        raise RuntimeError(
            "K=12 is not supported for every representation."
        )

    px_columns = []

    for csv_path in table_dir.glob(
        "*.csv"
    ):
        df = pd.read_csv(
            csv_path,
            nrows=1,
        )

        px_columns.extend([
            f"{csv_path.name}:{c}"
            for c in df.columns
            if "px" in c.lower()
            or "pixel" in c.lower()
        ])

    if px_columns:
        raise RuntimeError(
            "Pixel-unit columns leaked into manuscript source data: "
            + "; ".join(
                px_columns
            )
        )

    manifest = {
        "case_id": cfg_base.case_id,
        "released_grid_mm": cfg_base.grid_mm,
        "rank_K": cfg_bayes.rank,
        "main_architecture": (
            "Gaussian DVA"
        ),
        "main_figures": {
            "Figure_1": fig1,
            "Figure_2": fig2,
            "Figure_3": fig3,
            "Figure_4": fig4,
        },
        "supplementary_figures": {
            "Figure_S1": fig_s1,
            "Figure_S2": fig_s2,
            "Figure_S3": fig_s3,
        },
        "captions": str(
            captions
        ),
        "guardrails": str(
            guardrails
        ),
        "overlay_selection": overlay_selection,
        "challenging_frames": [
            int(x)
            for x in challenging_frames
        ],
        "student_vs_gaussian": student_summary,
        "spontaneous_event_count": int(
            len(
                spontaneous_events
            )
        ),
        "computational_resources_included": False,
        "cohort_claims_included": False,
    }

    (
        root
        / "package_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    readme = f"""
# TrackRAD2025 A_001 High-Level Manuscript Figure Package

## Main figures
1. Figure 1 — L2 displacement amplitude, tumor-centroid endpoint error, normalized Gaussian innovation, and Dice loss.
2. Figure 2 — MRI images with manual ground-truth and tracked ROI overlays plus zoomed tumor insets.
3. Figure 3 — observed boundary-error maps for the three main methods plus Gaussian Bayesian posterior displacement uncertainty.
4. Figure 4 — Gaussian-only D/DV/DA/DVA representation ablation.

## Supplementary figures
S1. Moving-block bootstrap comparisons.
S2. Student-t degradation mechanism.
S3. Exploratory acceleration-surprise / candidate abrupt-motion analysis.

## Main architecture
Bayesian Triplet-POD (Gaussian DVA).

## Main comparison methods
- Classical POD
- Enriched Triplet-POD
- Bayesian Triplet-POD (Gaussian)

## Important guardrails
- No dense ground-truth DVF EPE is claimed.
- Student-t is supplementary mechanistic analysis only.
- Spontaneous-motion candidates are not labelled as coughs.
- A_001 is a development / representative case, not cohort validation.
- Computational-resource analysis is deliberately excluded from this package.

## Selected Figure 2 frames
- Easy: {overlay_selection['easy']}
- Intermediate: {overlay_selection['intermediate']}
- Difficult: {overlay_selection['difficult']}

## Figure 3 challenging frames
{', '.join(str(x) for x in challenging_frames)}
""".strip()

    (
        root
        / "README.md"
    ).write_text(
        readme,
        encoding="utf-8",
    )

    archive = (
        Path(cfg_base.output_root)
        / "TrackRAD2025_A001_HIGH_LEVEL_MANUSCRIPT_FIGURES.zip"
    )

    if archive.exists():
        archive.unlink()

    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:
        for path in root.rglob("*"):
            if path.is_file():
                zf.write(
                    path,
                    arcname=str(
                        path.relative_to(root)
                    ),
                )

    return {
        "analysis": analysis,
        "overlay_selection": overlay_selection,
        "challenging_frames": challenging_frames,
        "gaussian_summary": gaussian_summary,
        "gaussian_bootstrap": gaussian_bootstrap,
        "spontaneous_table": spontaneous_table,
        "spontaneous_events": spontaneous_events,
        "student_summary": student_summary,
        "output_root": root,
        "zip_path": archive,
        "manifest": manifest,
    }


# =====================================================================
# Lightweight self-tests (do not require TrackRAD data)
# =====================================================================

def run_self_tests():
    # Boundary error zero for identical masks.
    m = np.zeros(
        (30, 30),
        dtype=bool,
    )
    m[10:20, 11:21] = True

    e = actual_boundary_error_map(
        m,
        m,
        1.0,
    )

    finite = e[
        np.isfinite(e)
    ]

    if len(finite) == 0:
        raise AssertionError(
            "Boundary-error self-test produced no finite boundary pixels."
        )

    if not np.allclose(
        finite,
        0.0,
    ):
        raise AssertionError(
            "Identical masks should have zero boundary mismatch."
        )

    # Crop contract.
    box = crop_box_from_masks(
        [m],
        pad=2,
    )

    if box != (
        8,
        22,
        9,
        23,
    ):
        raise AssertionError(
            f"Unexpected crop box: {box}"
        )

    # Event grouping.
    df = pd.DataFrame({
        "frame": [50, 51, 52, 53, 54, 55],
        "spontaneous_motion_candidate": [
            False,
            True,
            True,
            False,
            True,
            False,
        ],
        "spontaneous_motion_index": [
            0.2,
            1.5,
            2.0,
            0.4,
            1.2,
            0.3,
        ],
        "dice": [
            0.9,
            0.88,
            0.86,
            0.9,
            0.87,
            0.9,
        ],
        "center_distance_mm": [
            1,
            2,
            3,
            1,
            2,
            1,
        ],
        "manual_displacement_amplitude_mm": [
            2,
            4,
            5,
            3,
            4,
            2,
        ],
    })

    events = group_events(
        df,
        max_gap=1,
    )

    if len(events) != 1:
        raise AssertionError(
            "One-frame gaps should merge into a single event episode."
        )

    return {
        "boundary_error_map": "PASS",
        "crop_box": "PASS",
        "event_grouping": "PASS",
    }
