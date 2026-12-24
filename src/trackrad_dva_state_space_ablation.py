
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr
import trackrad_bayesian_triplet_pod_final as btp


@dataclass
class AblationConfig:
    rank: int = 12
    block_length: int = 5
    bootstrap_replicates: int = 5000
    random_seed: int = 20260809

    # Evaluation-only definition. It does not tune the model.
    high_motion_quantile: float = 0.75

    # Operational effect size for narrative diagnostics, not a p-value.
    material_dice_difference: float = 0.005


# =====================================================================
# Common reconstruction / evaluation
# =====================================================================

def reconstruct_masks_from_D(
    D_sequence_mm,
    reference_sdf_mm,
    full_shape,
    roi,
    grid_mm,
):
    masks = []

    for D in D_sequence_mm:
        mask_roi = tpr.propagate_sdf_from_D(
            reference_sdf_mm,
            D,
            grid_mm,
        )

        masks.append(
            tro.embed_roi_mask(
                mask_roi,
                full_shape,
                roi,
            )
        )

    return np.asarray(
        masks
    )


def evaluate_masks(
    method,
    masks,
    case,
    test_indices,
    cfg_base,
):
    return btp.evaluate_mask_sequence(
        method,
        masks,
        case,
        test_indices,
        cfg_base,
    )


# =====================================================================
# DVA projection without temporal filtering
# =====================================================================

def dva_projection_without_filter(
    Z_test,
    dva_model,
    reference_sdf_mm,
    full_shape,
    roi,
    cfg_base,
):
    coefficients = btp.project_representation(
        Z_test,
        dva_model["pod"],
    )

    fields = np.asarray([
        btp.reconstruct_displacement_mm(
            coeff,
            dva_model["pod"],
            dva_model["flow_shape"],
        )
        for coeff in coefficients
    ])

    masks = reconstruct_masks_from_D(
        fields,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base.grid_mm,
    )

    return {
        "fields_mm": fields,
        "masks": masks,
        "coefficients": coefficients,
    }


# =====================================================================
# Gaussian and Student-t DVA filters with controlled initialization
# =====================================================================

def run_dva_filter(
    Z_test,
    dva_model,
    case,
    test_indices,
    reference_sdf_mm,
    full_shape,
    roi,
    cfg_base,
    cfg_bayes,
    *,
    initialization: str,
    online_update: str,
    method_name: str,
):
    """
    initialization:
        "gaussian" -> final state after Gaussian calibration recursion
        "student"  -> final state after Student-t robust calibration recursion

    online_update:
        "gaussian"
        "student"

    This allows both the two requested main variants and crossover
    diagnostics that isolate initialization from online robustification.
    """
    initialization = initialization.lower()
    online_update = online_update.lower()

    if initialization == "gaussian":
        cal_last = dva_model["gaussian_calibration"]["records"][-1]
        m = cal_last["m"].copy()
        P = cal_last["P"].copy()
    elif initialization == "student":
        cal_last = dva_model["robust_calibration_records"][-1]
        m = cal_last["m"].copy()
        P = cal_last["P"].copy()
    else:
        raise ValueError(initialization)

    if online_update not in {"gaussian", "student"}:
        raise ValueError(online_update)

    K = cfg_bayes.rank
    I = np.eye(K)

    y_test = btp.project_representation(
        Z_test,
        dva_model["pod"],
    )

    rows = []
    masks = []
    fields = []

    for j, frame_idx in enumerate(test_indices):
        y = y_test[j]

        m_pred = (
            dva_model["A"]
            @ m
        )

        P_pred = btp.floor_covariance(
            dva_model["A"]
            @ P
            @ dva_model["A"].T
            + dva_model["Q"],
            cfg_bayes.covariance_floor,
        )

        innovation = (
            y
            - m_pred
        )

        S_base = btp.floor_covariance(
            P_pred
            + dva_model["R"],
            cfg_bayes.covariance_floor,
        )

        B_raw = btp.mahalanobis_sq(
            innovation,
            S_base,
        )

        if online_update == "student":
            weight = btp.student_weight(
                B_raw,
                dva_model["student"]["nu"],
                dva_model["student"]["tau2"],
                K,
                cfg_bayes,
            )

            R_eff = btp.floor_covariance(
                (
                    dva_model["student"]["tau2"]
                    / weight
                )
                * dva_model["R"],
                cfg_bayes.covariance_floor,
            )
        else:
            weight = 1.0
            R_eff = dva_model["R"]

        S_eff = btp.floor_covariance(
            P_pred
            + R_eff,
            cfg_bayes.covariance_floor,
        )

        gain = np.linalg.solve(
            S_eff.T,
            P_pred.T,
        ).T

        m = (
            m_pred
            + gain
            @ innovation
        )

        P = btp.floor_covariance(
            (
                I
                - gain
            )
            @ P_pred
            @ (
                I
                - gain
            ).T
            + gain
            @ R_eff
            @ gain.T,
            cfg_bayes.covariance_floor,
        )

        D_hat = btp.reconstruct_displacement_mm(
            m,
            dva_model["pod"],
            dva_model["flow_shape"],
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

        truth = case["labels_eval_only"][frame_idx]

        rows.append({
            "method": method_name,
            "frame": int(frame_idx),
            "time_s": float(
                frame_idx
                / case["fps"]
            ),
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
            "innovation_statistic_raw": float(
                B_raw
            ),
            "student_t_update_weight": float(
                weight
            ),
            "initialization": initialization,
            "online_update": online_update,
        })

        masks.append(
            pred
        )

        fields.append(
            D_hat
        )

    return {
        "table": pd.DataFrame(
            rows
        ),
        "masks": np.asarray(
            masks
        ),
        "fields_mm": np.asarray(
            fields
        ),
    }


# =====================================================================
# Paired temporal bootstrap
# =====================================================================

def moving_block_indices(
    n,
    block_length,
    rng,
):
    """
    Circular moving-block bootstrap indices of total length n.
    """
    n_blocks = int(
        np.ceil(
            n
            / block_length
        )
    )

    starts = rng.integers(
        0,
        n,
        size=n_blocks,
    )

    indices = []

    for start in starts:
        block = (
            start
            + np.arange(
                block_length
            )
        ) % n

        indices.extend(
            block.tolist()
        )

    return np.asarray(
        indices[:n],
        dtype=int,
    )


def paired_moving_block_bootstrap(
    values_a,
    values_b,
    block_length,
    replicates,
    seed,
):
    a = np.asarray(
        values_a,
        dtype=float,
    )

    b = np.asarray(
        values_b,
        dtype=float,
    )

    if len(a) != len(b):
        raise ValueError(
            "Paired bootstrap requires equal-length series."
        )

    difference = (
        a
        - b
    )

    rng = np.random.default_rng(
        seed
    )

    boot = np.empty(
        replicates,
        dtype=float,
    )

    for i in range(replicates):
        idx = moving_block_indices(
            len(
                difference
            ),
            block_length,
            rng,
        )

        boot[i] = float(
            np.mean(
                difference[idx]
            )
        )

    return {
        "mean_difference": float(
            np.mean(
                difference
            )
        ),
        "ci_low": float(
            np.quantile(
                boot,
                0.025,
            )
        ),
        "ci_high": float(
            np.quantile(
                boot,
                0.975,
            )
        ),
        "block_length": int(
            block_length
        ),
        "bootstrap_replicates": int(
            replicates
        ),
    }


# =====================================================================
# Summaries and mechanistic diagnostics
# =====================================================================

def summarize_method(
    table,
    high_motion_threshold,
):
    high = (
        table[
            "manual_displacement_amplitude_mm"
        ]
        >= high_motion_threshold
    )

    return {
        "method": str(
            table[
                "method"
            ].iloc[0]
        ),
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
        "median_hd95_mm": float(
            table[
                "hd95_mm"
            ].median()
        ),
        "median_center_distance_mm": float(
            table[
                "center_distance_mm"
            ].median()
        ),
        "mean_center_distance_mm": float(
            table[
                "center_distance_mm"
            ].mean()
        ),
        "high_motion_n": int(
            high.sum()
        ),
        "high_motion_mean_dice": float(
            table.loc[
                high,
                "dice",
            ].mean()
        ),
        "high_motion_mean_center_distance_mm": float(
            table.loc[
                high,
                "center_distance_mm",
            ].mean()
        ),
        "high_motion_mean_amplitude_error_mm": float(
            np.mean(
                np.abs(
                    table.loc[
                        high,
                        "predicted_displacement_amplitude_mm",
                    ].to_numpy()
                    - table.loc[
                        high,
                        "manual_displacement_amplitude_mm",
                    ].to_numpy()
                )
            )
        ),
    }


def create_ablation_conclusion(
    tables,
    bootstrap_table,
    high_motion_threshold,
    cfg: AblationConfig,
):
    summary = pd.DataFrame([
        summarize_method(
            table,
            high_motion_threshold,
        )
        for table in tables.values()
    ])

    indexed = summary.set_index(
        "method"
    )

    projection_name = "DVA POD projection (no temporal filter)"
    gaussian_name = "Gaussian Kalman DVA"
    student_name = "Student-t robust Kalman DVA"
    of_name = "Validated target-preserving OF"

    projection_vs_of = float(
        indexed.loc[
            projection_name,
            "mean_dice",
        ]
        - indexed.loc[
            of_name,
            "mean_dice",
        ]
    )

    gaussian_vs_projection = float(
        indexed.loc[
            gaussian_name,
            "mean_dice",
        ]
        - indexed.loc[
            projection_name,
            "mean_dice",
        ]
    )

    student_vs_gaussian = float(
        indexed.loc[
            student_name,
            "mean_dice",
        ]
        - indexed.loc[
            gaussian_name,
            "mean_dice",
        ]
    )

    high_student_vs_gaussian = float(
        indexed.loc[
            student_name,
            "high_motion_mean_dice",
        ]
        - indexed.loc[
            gaussian_name,
            "high_motion_mean_dice",
        ]
    )

    boot = bootstrap_table.set_index(
        "comparison"
    )

    student_boot = boot.loc[
        "Student-t robust Kalman DVA - Gaussian Kalman DVA"
    ]

    gaussian_boot = boot.loc[
        "Gaussian Kalman DVA - DVA POD projection (no temporal filter)"
    ]

    if (
        student_boot[
            "ci_high"
        ] < 0
    ):
        student_effect = (
            "Student-t robustification significantly reduced mean Dice "
            "relative to the Gaussian Kalman variant under the paired "
            "moving-block bootstrap."
        )
    elif (
        student_boot[
            "ci_low"
        ] > 0
    ):
        student_effect = (
            "Student-t robustification significantly improved mean Dice "
            "relative to the Gaussian Kalman variant under the paired "
            "moving-block bootstrap."
        )
    else:
        student_effect = (
            "The paired moving-block bootstrap did not establish a non-zero "
            "overall mean-Dice effect of Student-t robustification relative "
            "to Gaussian Kalman filtering."
        )

    if (
        gaussian_boot[
            "ci_high"
        ] < 0
    ):
        filter_effect = (
            "Gaussian temporal filtering reduced mean Dice relative to "
            "direct DVA POD projection."
        )
    elif (
        gaussian_boot[
            "ci_low"
        ] > 0
    ):
        filter_effect = (
            "Gaussian temporal filtering improved mean Dice relative to "
            "direct DVA POD projection."
        )
    else:
        filter_effect = (
            "The paired moving-block bootstrap did not establish a non-zero "
            "overall mean-Dice effect of Gaussian temporal filtering relative "
            "to direct DVA POD projection."
        )

    return (
        summary,
        {
            "high_motion_threshold_mm": float(
                high_motion_threshold
            ),
            "DVA_projection_minus_OF_mean_dice": projection_vs_of,
            "Gaussian_minus_DVA_projection_mean_dice": gaussian_vs_projection,
            "Student_minus_Gaussian_mean_dice": student_vs_gaussian,
            "Student_minus_Gaussian_high_motion_mean_dice": (
                high_student_vs_gaussian
            ),
            "student_t_overall_interpretation": student_effect,
            "gaussian_filter_overall_interpretation": filter_effect,
            "material_effect_size_threshold_dice": float(
                cfg.material_dice_difference
            ),
            "student_t_high_motion_material_degradation": bool(
                high_student_vs_gaussian
                <= -cfg.material_dice_difference
            ),
            "DVA_projection_materially_differs_from_OF": bool(
                abs(
                    projection_vs_of
                )
                >= cfg.material_dice_difference
            ),
            "note": (
                "High-motion analysis is evaluation-only and is defined from "
                "the upper quartile of manual held-out target displacement. "
                "It does not tune any model parameter."
            ),
        },
    )


# =====================================================================
# Figures
# =====================================================================

def clean_axes(
    ax,
):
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
    directory = Path(
        directory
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


def plot_main_ablation(
    tables,
    high_motion_threshold,
    directory,
):
    ordered = [
        "Validated target-preserving OF",
        "Classical POD-D",
        "DVA POD projection (no temporal filter)",
        "Gaussian Kalman DVA",
        "Student-t robust Kalman DVA",
    ]

    base = tables[
        "Validated target-preserving OF"
    ].sort_values(
        "frame"
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(
            11,
            11.5,
        ),
        sharex=True,
    )

    ax = axes[
        0
    ]

    ax.plot(
        base[
            "time_s"
        ],
        base[
            "manual_displacement_amplitude_mm"
        ],
        linewidth=2.2,
        label="Manual target",
    )

    for name in ordered:
        table = tables[
            name
        ].sort_values(
            "frame"
        )

        ax.plot(
            table[
                "time_s"
            ],
            table[
                "predicted_displacement_amplitude_mm"
            ],
            linewidth=1.15,
            label=name,
        )

    ax.set_ylabel(
        "Displacement amplitude (mm)"
    )

    ax.set_title(
        "A. Motion trajectory"
    )

    ax.legend(
        frameon=False,
        ncol=2,
    )

    clean_axes(
        ax
    )

    ax = axes[
        1
    ]

    for name in ordered:
        table = tables[
            name
        ].sort_values(
            "frame"
        )

        ax.plot(
            table[
                "time_s"
            ],
            table[
                "dice"
            ],
            linewidth=1.15,
            label=name,
        )

    ax.set_ylabel(
        "Dice coefficient"
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.set_title(
        "B. Held-out target overlap"
    )

    clean_axes(
        ax
    )

    gaussian = tables[
        "Gaussian Kalman DVA"
    ].sort_values(
        "frame"
    )

    student = tables[
        "Student-t robust Kalman DVA"
    ].sort_values(
        "frame"
    )

    ax = axes[
        2
    ]

    ax.plot(
        gaussian[
            "time_s"
        ],
        student[
            "dice"
        ].to_numpy()
        - gaussian[
            "dice"
        ].to_numpy(),
        linewidth=1.3,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    high_motion = (
        gaussian[
            "manual_displacement_amplitude_mm"
        ]
        >= high_motion_threshold
    )

    ax.scatter(
        gaussian.loc[
            high_motion,
            "time_s",
        ],
        (
            student.loc[
                high_motion,
                "dice",
            ].to_numpy()
            - gaussian.loc[
                high_motion,
                "dice",
            ].to_numpy()
        ),
        marker="o",
        label="High-motion frames",
    )

    ax.set_ylabel(
        "Student-t Dice - Gaussian Dice"
    )

    ax.set_title(
        "C. Is robustification helping or hurting?"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    ax = axes[
        3
    ]

    ax.plot(
        student[
            "time_s"
        ],
        student[
            "student_t_update_weight"
        ],
        linewidth=1.3,
        marker="o",
        markersize=3,
        label="Student-t update weight",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_ylabel(
        "Robust update weight"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_title(
        "D. Student-t downweighting"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "DVA state-space ablation on held-out A_001"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_1_DVA_Filter_Ablation_Temporal",
    )


def plot_summary(
    summary,
    bootstrap,
    directory,
):
    methods = list(
        summary[
            "method"
        ]
    )

    x = np.arange(
        len(
            methods
        )
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            13,
            9,
        ),
    )

    ax = axes[
        0,
        0
    ]

    ax.bar(
        x,
        summary[
            "mean_dice"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=25,
        ha="right",
    )

    ax.set_ylabel(
        "Mean held-out Dice"
    )

    ax.set_title(
        "A. Overall accuracy"
    )

    clean_axes(
        ax
    )

    ax = axes[
        0,
        1
    ]

    ax.bar(
        x,
        summary[
            "high_motion_mean_dice"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=25,
        ha="right",
    )

    ax.set_ylabel(
        "Mean Dice"
    )

    ax.set_title(
        "B. Upper-quartile motion frames"
    )

    clean_axes(
        ax
    )

    ax = axes[
        1,
        0
    ]

    ax.bar(
        x,
        summary[
            "median_center_distance_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=25,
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

    ax = axes[
        1,
        1
    ]

    labels = list(
        bootstrap[
            "comparison"
        ]
    )

    means = bootstrap[
        "mean_difference"
    ].to_numpy()

    lower = (
        means
        - bootstrap[
            "ci_low"
        ].to_numpy()
    )

    upper = (
        bootstrap[
            "ci_high"
        ].to_numpy()
        - means
    )

    positions = np.arange(
        len(
            labels
        )
    )

    ax.errorbar(
        means,
        positions,
        xerr=np.vstack([
            lower,
            upper,
        ]),
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        positions,
        labels,
    )

    ax.set_xlabel(
        "Paired mean Dice difference"
    )

    ax.set_title(
        "D. Moving-block bootstrap 95% intervals"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Accuracy and mechanistic ablation summary"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_2_DVA_Filter_Ablation_Summary",
    )


def plot_crossover_diagnostics(
    tables,
    directory,
):
    names = [
        "Gaussian Kalman DVA",
        "Student-t robust Kalman DVA",
        "Crossover: robust-calibration init + Gaussian online",
        "Crossover: Gaussian-calibration init + Student online",
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            13,
            4.8,
        ),
    )

    ax = axes[
        0
    ]

    for name in names:
        table = tables[
            name
        ].sort_values(
            "frame"
        )

        ax.plot(
            table[
                "time_s"
            ],
            table[
                "dice"
            ],
            linewidth=1.2,
            label=name,
        )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Dice coefficient"
    )

    ax.set_title(
        "A. Initialization vs online-update crossover"
    )

    ax.legend(
        frameon=False,
    )

    clean_axes(
        ax
    )

    ax = axes[
        1
    ]

    student = tables[
        "Student-t robust Kalman DVA"
    ].sort_values(
        "frame"
    )

    gaussian = tables[
        "Gaussian Kalman DVA"
    ].sort_values(
        "frame"
    )

    improvement = (
        gaussian[
            "dice"
        ].to_numpy()
        - student[
            "dice"
        ].to_numpy()
    )

    ax.scatter(
        student[
            "student_t_update_weight"
        ],
        improvement,
    )

    rho = spearmanr(
        student[
            "student_t_update_weight"
        ],
        improvement,
        nan_policy="omit",
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Student-t update weight"
    )

    ax.set_ylabel(
        "Gaussian Dice - Student-t Dice"
    )

    ax.set_title(
        f"B. Downweighting vs Gaussian advantage (rho={rho.statistic:.3f})"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Crossover diagnostics isolate Student-t calibration and online robustification"
    )

    fig.tight_layout()

    return (
        save_figure(
            fig,
            directory,
            "Figure_3_DVA_StudentT_Crossover_Diagnostics",
        ),
        {
            "spearman_student_weight_vs_gaussian_dice_advantage_rho": float(
                rho.statistic
            ),
            "spearman_student_weight_vs_gaussian_dice_advantage_p": float(
                rho.pvalue
            ),
        },
    )


def plot_late_qualitative(
    case,
    frames,
    test_indices,
    masks,
    directory,
    grid_mm,
):
    # Purely descriptive: last four held-out frames.
    positions = list(
        range(
            max(
                0,
                len(
                    test_indices
                )
                - 4,
            ),
            len(
                test_indices
            ),
        )
    )

    methods = [
        "Validated target-preserving OF",
        "DVA POD projection (no temporal filter)",
        "Gaussian Kalman DVA",
        "Student-t robust Kalman DVA",
    ]

    H = frames.shape[
        1
    ]

    W = frames.shape[
        2
    ]

    xs = np.arange(
        W
    ) * grid_mm

    ys = np.arange(
        H
    ) * grid_mm

    extent = [
        0,
        W
        * grid_mm,
        H
        * grid_mm,
        0,
    ]

    fig, axes = plt.subplots(
        len(
            methods
        ),
        len(
            positions
        ),
        figsize=(
            3.2
            * len(
                positions
            ),
            3.0
            * len(
                methods
            ),
        ),
        squeeze=False,
    )

    for r, method in enumerate(
        methods
    ):
        for c, pos in enumerate(
            positions
        ):
            frame_idx = int(
                test_indices[
                    pos
                ]
            )

            ax = axes[
                r,
                c
            ]

            ax.imshow(
                frames[
                    frame_idx
                ],
                cmap="gray",
                extent=extent,
            )

            ax.contour(
                xs,
                ys,
                case[
                    "labels_eval_only"
                ][
                    frame_idx
                ].astype(
                    float
                ),
                levels=[
                    0.5
                ],
                linewidths=1.8,
                linestyles="-",
            )

            ax.contour(
                xs,
                ys,
                masks[
                    method
                ][
                    pos
                ].astype(
                    float
                ),
                levels=[
                    0.5
                ],
                linewidths=1.3,
                linestyles="--",
            )

            if r == 0:
                ax.set_title(
                    f"Frame {frame_idx}"
                )

            if c == 0:
                ax.set_ylabel(
                    f"{method}\ny (mm)"
                )

            if r == len(
                methods
            ) - 1:
                ax.set_xlabel(
                    "x (mm)"
                )
            else:
                ax.set_xticklabels(
                    []
                )

            ax.invert_yaxis()

    fig.suptitle(
        "Late held-out motion: solid manual contour, dashed prediction"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_4_DVA_Filter_Ablation_Late_Qualitative",
    )


# =====================================================================
# End-to-end experiment
# =====================================================================

def run_ablation(
    cfg_base: tro.Config,
    field_cfg: tpr.FieldConfig,
    cfg_bayes: btp.BayesianConfig,
    cfg_ablation: AblationConfig,
):
    root = Path(
        cfg_base.output_root
    )

    output_root = (
        root
        / "dva_state_space_ablation"
    )

    table_dir = (
        output_root
        / "tables"
    )

    figure_dir = (
        output_root
        / "figures"
    )

    cache_dir = (
        output_root
        / "cache"
    )

    for d in (
        output_root,
        table_dir,
        figure_dir,
        cache_dir,
    ):
        d.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ---------------------------------------------------------------
    # Exact validated front end.
    # ---------------------------------------------------------------
    case = tro.load_case(
        cfg_base
    )

    split = tro.chronological_split(
        case[
            "frames_raw"
        ].shape[
            0
        ],
        cfg_base.fit_fraction,
        cfg_base.calibration_fraction,
    )

    roi = tro.roi_from_reference_mask(
        case[
            "first_label"
        ],
        cfg_base.roi_margin_mm,
        cfg_base.grid_mm,
    )

    intensity_transform = tro.fit_frozen_intensity_transform(
        case[
            "frames_raw"
        ],
        split[
            "fit"
        ],
        roi,
        cfg_base.intensity_low_percentile,
        cfg_base.intensity_high_percentile,
    )

    frames = tro.apply_frozen_intensity_transform(
        case[
            "frames_raw"
        ],
        intensity_transform,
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

    reference_mask_roi = case[
        "first_label"
    ][
        roi
    ]

    reference_sdf_mm = tro.signed_distance_mm(
        reference_mask_roi,
        cfg_base.grid_mm,
    )

    blend_params = tpr.blend_parameters(
        reference_mask_roi,
        cfg_base.grid_mm,
        field_cfg,
    )

    all_indices = np.arange(
        case[
            "frames_raw"
        ].shape[
            0
        ],
        dtype=int,
    )

    print(
        "Computing validated target-preserving physical fields..."
    )

    fields_all = tpr.compute_fields(
        case,
        frames_roi,
        all_indices,
        field_cfg.frozen_alpha,
        reference_mask_roi,
        blend_params,
        cache_dir,
        cfg_base,
        "all_frames",
    )

    D_all = fields_all[
        "D_tp_mm"
    ]

    V_all, A_all = tpr.causal_derivatives(
        D_all,
        case[
            "dt_s"
        ],
        field_cfg.derivative_window,
        field_cfg.derivative_polyorder,
    )

    lambda1_s, lambda2_s2 = tpr.triplet_weights(
        D_all[
            split[
                "fit"
            ]
        ],
        V_all[
            split[
                "fit"
            ]
        ],
        A_all[
            split[
                "fit"
            ]
        ],
    )

    # Strict rank contract.
    rank_table, spectra, rank_rec = tpr.rank_audit(
        D_all[
            split[
                "fit"
            ]
        ],
        V_all[
            split[
                "fit"
            ]
        ],
        A_all[
            split[
                "fit"
            ]
        ],
        lambda1_s,
        lambda2_s2,
        field_cfg,
    )

    if int(
        rank_rec[
            "common_K_99pct_energy"
        ]
    ) != int(
        cfg_ablation.rank
    ):
        raise RuntimeError(
            "Configured ablation K does not match the fit-only common "
            "99%-energy rank."
        )

    # ---------------------------------------------------------------
    # Fit D and DVA only; this ablation does not need DV/DA.
    # ---------------------------------------------------------------
    Z_D = tpr.representation_matrix(
        D_all,
        V_all,
        A_all,
        lambda1_s,
        lambda2_s2,
        "D",
    )

    Z_DVA = tpr.representation_matrix(
        D_all,
        V_all,
        A_all,
        lambda1_s,
        lambda2_s2,
        "DVA",
    )

    flow_shape = D_all.shape[
        1:
    ]

    print(
        "Fitting D POD baseline..."
    )

    D_model = btp.fit_representation_model(
        "D",
        Z_D[
            split[
                "fit"
            ]
        ],
        Z_D[
            split[
                "cal"
            ]
        ],
        flow_shape,
        cfg_bayes,
    )

    print(
        "Fitting DVA state-space model..."
    )

    DVA_model = btp.fit_representation_model(
        "DVA",
        Z_DVA[
            split[
                "fit"
            ]
        ],
        Z_DVA[
            split[
                "cal"
            ]
        ],
        flow_shape,
        cfg_bayes,
    )

    test_indices = split[
        "test"
    ]

    full_shape = case[
        "first_label"
    ].shape

    # ---------------------------------------------------------------
    # Requested five main methods.
    # ---------------------------------------------------------------
    direct_masks = btp.direct_target_preserving_masks(
        D_all[
            test_indices
        ],
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base.grid_mm,
    )

    direct_table = evaluate_masks(
        "Validated target-preserving OF",
        direct_masks,
        case,
        test_indices,
        cfg_base,
    )

    classical = btp.classical_pod_D_masks(
        D_all[
            test_indices
        ],
        D_model[
            "pod"
        ],
        flow_shape,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base.grid_mm,
    )

    classical_table = evaluate_masks(
        "Classical POD-D",
        classical[
            "masks"
        ],
        case,
        test_indices,
        cfg_base,
    )

    projection = dva_projection_without_filter(
        Z_DVA[
            test_indices
        ],
        DVA_model,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base,
    )

    projection_table = evaluate_masks(
        "DVA POD projection (no temporal filter)",
        projection[
            "masks"
        ],
        case,
        test_indices,
        cfg_base,
    )

    gaussian = run_dva_filter(
        Z_DVA[
            test_indices
        ],
        DVA_model,
        case,
        test_indices,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="gaussian",
        online_update="gaussian",
        method_name="Gaussian Kalman DVA",
    )

    student = run_dva_filter(
        Z_DVA[
            test_indices
        ],
        DVA_model,
        case,
        test_indices,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="student",
        online_update="student",
        method_name="Student-t robust Kalman DVA",
    )

    # ---------------------------------------------------------------
    # Internal crossover diagnostics.
    # ---------------------------------------------------------------
    robust_init_gaussian = run_dva_filter(
        Z_DVA[
            test_indices
        ],
        DVA_model,
        case,
        test_indices,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="student",
        online_update="gaussian",
        method_name=(
            "Crossover: robust-calibration init + Gaussian online"
        ),
    )

    gaussian_init_student = run_dva_filter(
        Z_DVA[
            test_indices
        ],
        DVA_model,
        case,
        test_indices,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base,
        cfg_bayes,
        initialization="gaussian",
        online_update="student",
        method_name=(
            "Crossover: Gaussian-calibration init + Student online"
        ),
    )

    tables = {
        "Validated target-preserving OF": direct_table,
        "Classical POD-D": classical_table,
        "DVA POD projection (no temporal filter)": projection_table,
        "Gaussian Kalman DVA": gaussian[
            "table"
        ],
        "Student-t robust Kalman DVA": student[
            "table"
        ],
        (
            "Crossover: robust-calibration init + Gaussian online"
        ): robust_init_gaussian[
            "table"
        ],
        (
            "Crossover: Gaussian-calibration init + Student online"
        ): gaussian_init_student[
            "table"
        ],
    }

    masks = {
        "Validated target-preserving OF": direct_masks,
        "Classical POD-D": classical[
            "masks"
        ],
        "DVA POD projection (no temporal filter)": projection[
            "masks"
        ],
        "Gaussian Kalman DVA": gaussian[
            "masks"
        ],
        "Student-t robust Kalman DVA": student[
            "masks"
        ],
    }

    # ---------------------------------------------------------------
    # High-motion evaluation-only stratum.
    # ---------------------------------------------------------------
    manual_motion = direct_table[
        "manual_displacement_amplitude_mm"
    ].to_numpy()

    high_motion_threshold = float(
        np.quantile(
            manual_motion,
            cfg_ablation.high_motion_quantile,
        )
    )

    main_names = [
        "Validated target-preserving OF",
        "Classical POD-D",
        "DVA POD projection (no temporal filter)",
        "Gaussian Kalman DVA",
        "Student-t robust Kalman DVA",
    ]

    main_tables = {
        name: tables[
            name
        ]
        for name in main_names
    }

    # ---------------------------------------------------------------
    # Moving-block bootstrap comparisons.
    # ---------------------------------------------------------------
    comparisons = [
        (
            "Classical POD-D",
            "Validated target-preserving OF",
        ),
        (
            "DVA POD projection (no temporal filter)",
            "Validated target-preserving OF",
        ),
        (
            "Gaussian Kalman DVA",
            "DVA POD projection (no temporal filter)",
        ),
        (
            "Student-t robust Kalman DVA",
            "Gaussian Kalman DVA",
        ),
        (
            "Student-t robust Kalman DVA",
            "Validated target-preserving OF",
        ),
    ]

    bootstrap_rows = []

    for i, (
        a_name,
        b_name,
    ) in enumerate(
        comparisons
    ):
        result = paired_moving_block_bootstrap(
            tables[
                a_name
            ][
                "dice"
            ].to_numpy(),
            tables[
                b_name
            ][
                "dice"
            ].to_numpy(),
            cfg_ablation.block_length,
            cfg_ablation.bootstrap_replicates,
            cfg_ablation.random_seed
            + i,
        )

        bootstrap_rows.append({
            "comparison": (
                f"{a_name} - {b_name}"
            ),
            **result,
        })

    bootstrap_table = pd.DataFrame(
        bootstrap_rows
    )

    (
        summary,
        conclusion,
    ) = create_ablation_conclusion(
        main_tables,
        bootstrap_table,
        high_motion_threshold,
        cfg_ablation,
    )

    # Crossover summary.
    crossover_summary = pd.DataFrame([
        summarize_method(
            tables[
                name
            ],
            high_motion_threshold,
        )
        for name in [
            "Gaussian Kalman DVA",
            "Student-t robust Kalman DVA",
            "Crossover: robust-calibration init + Gaussian online",
            "Crossover: Gaussian-calibration init + Student online",
        ]
    ])

    (
        _,
        crossover_correlation,
    ) = plot_crossover_diagnostics(
        tables,
        figure_dir,
    )

    conclusion.update(
        crossover_correlation
    )

    # Add explicit crossover deltas.
    cs = crossover_summary.set_index(
        "method"
    )

    conclusion[
        "robust_init_gaussian_online_minus_gaussian_full_mean_dice"
    ] = float(
        cs.loc[
            "Crossover: robust-calibration init + Gaussian online",
            "mean_dice",
        ]
        - cs.loc[
            "Gaussian Kalman DVA",
            "mean_dice",
        ]
    )

    conclusion[
        "gaussian_init_student_online_minus_gaussian_full_mean_dice"
    ] = float(
        cs.loc[
            "Crossover: Gaussian-calibration init + Student online",
            "mean_dice",
        ]
        - cs.loc[
            "Gaussian Kalman DVA",
            "mean_dice",
        ]
    )

    # ---------------------------------------------------------------
    # Save.
    # ---------------------------------------------------------------
    combined = pd.concat(
        tables.values(),
        ignore_index=True,
        sort=False,
    )

    combined.to_csv(
        table_dir
        / "heldout_frame_metrics_all_ablation_variants.csv",
        index=False,
    )

    summary.to_csv(
        table_dir
        / "main_ablation_summary.csv",
        index=False,
    )

    crossover_summary.to_csv(
        table_dir
        / "student_t_crossover_summary.csv",
        index=False,
    )

    bootstrap_table.to_csv(
        table_dir
        / "paired_moving_block_bootstrap_dice.csv",
        index=False,
    )

    rank_table.to_csv(
        table_dir
        / "fit_only_rank_contract.csv",
        index=False,
    )

    (
        table_dir
        / "ablation_conclusion.json"
    ).write_text(
        json.dumps(
            conclusion,
            indent=2,
        ),
        encoding="utf-8",
    )

    calibration_params = {
        "K": int(
            cfg_ablation.rank
        ),
        "lambda1_s": float(
            lambda1_s
        ),
        "lambda2_s2": float(
            lambda2_s2
        ),
        "DVA_sQ": float(
            DVA_model[
                "sQ"
            ]
        ),
        "DVA_sR": float(
            DVA_model[
                "sR"
            ]
        ),
        "DVA_student_nu": float(
            DVA_model[
                "student"
            ][
                "nu"
            ]
        ),
        "DVA_student_tau2": float(
            DVA_model[
                "student"
            ][
                "tau2"
            ]
        ),
        "high_motion_threshold_mm": high_motion_threshold,
    }

    (
        table_dir
        / "frozen_parameters.json"
    ).write_text(
        json.dumps(
            calibration_params,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------------
    # Figures.
    # ---------------------------------------------------------------
    plot_main_ablation(
        main_tables,
        high_motion_threshold,
        figure_dir,
    )

    plot_summary(
        summary,
        bootstrap_table,
        figure_dir,
    )

    plot_late_qualitative(
        case,
        frames,
        test_indices,
        masks,
        figure_dir,
        cfg_base.grid_mm,
    )

    # ---------------------------------------------------------------
    # Package without flow cache.
    # ---------------------------------------------------------------
    archive = (
        root
        / "trackrad_DVA_state_space_ablation_A_001.zip"
    )

    if archive.exists():
        archive.unlink()

    import zipfile

    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:
        for path in output_root.rglob(
            "*"
        ):
            if not path.is_file():
                continue

            if "cache" in path.relative_to(
                output_root
            ).parts:
                continue

            zf.write(
                path,
                arcname=str(
                    path.relative_to(
                        output_root
                    )
                ),
            )

    return {
        "case": case,
        "split": split,
        "frames": frames,
        "rank_table": rank_table,
        "rank_recommendation": rank_rec,
        "lambda1_s": lambda1_s,
        "lambda2_s2": lambda2_s2,
        "D_model": D_model,
        "DVA_model": DVA_model,
        "tables": tables,
        "main_summary": summary,
        "crossover_summary": crossover_summary,
        "bootstrap": bootstrap_table,
        "high_motion_threshold_mm": high_motion_threshold,
        "conclusion": conclusion,
        "output_root": output_root,
        "zip_path": archive,
    }


# =====================================================================
# Self-tests
# =====================================================================

def run_self_tests():
    # Moving block index test.
    rng = np.random.default_rng(
        1
    )

    idx = moving_block_indices(
        50,
        5,
        rng,
    )

    if len(
        idx
    ) != 50:
        raise AssertionError(
            "Moving-block bootstrap returned wrong length."
        )

    if (
        np.min(
            idx
        ) < 0
        or np.max(
            idx
        ) >= 50
    ):
        raise AssertionError(
            "Moving-block bootstrap returned invalid indices."
        )

    # Paired mean difference recovery.
    a = np.arange(
        50,
        dtype=float,
    )

    b = (
        a
        - 2.0
    )

    boot = paired_moving_block_bootstrap(
        a,
        b,
        block_length=5,
        replicates=500,
        seed=3,
    )

    if abs(
        boot[
            "mean_difference"
        ]
        - 2.0
    ) > 1e-12:
        raise AssertionError(
            "Paired bootstrap mean difference is incorrect."
        )

    # Reuse the final Bayesian self-tests.
    bayes_test = btp.run_self_tests()

    return {
        "moving_block_bootstrap": "PASS",
        "paired_difference_test": "PASS",
        "bayesian_dependency_self_test": bayes_test,
    }
