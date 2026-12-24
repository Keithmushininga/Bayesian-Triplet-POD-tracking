
from __future__ import annotations

import json
import math
import shutil
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
from scipy.stats import chi2, f as f_dist, spearmanr, rankdata
from scipy.special import gammaln
from scipy.optimize import minimize

import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr


# =====================================================================
# Configuration
# =====================================================================

@dataclass
class BayesianConfig:
    rank: int = 12
    ridge: float = 1e-3
    covariance_floor: float = 1e-8

    q_scales: Tuple[float, ...] = (
        0.03, 0.10, 0.30, 1.0, 3.0, 10.0
    )
    r_scales: Tuple[float, ...] = (
        0.03, 0.10, 0.30, 1.0, 3.0, 10.0
    )

    alpha_gate: float = 0.05

    # Approximate Student-t scale-mixture robust update.
    student_weight_floor: float = 0.05
    student_weight_ceiling: float = 5.0

    representations: Tuple[str, ...] = (
        "D", "DV", "DA", "DVA"
    )
    primary_representation: str = "DVA"

    failure_dice_threshold: float = 0.80

    # Physical posterior-uncertainty audit.
    uncertainty_dynamic_range_min_fraction: float = 0.01


# =====================================================================
# Linear algebra and POD
# =====================================================================

def floor_covariance(C, floor):
    C = np.atleast_2d(
        np.asarray(
            C,
            dtype=float,
        )
    )

    C = 0.5 * (
        C
        + C.T
    )

    eigvals, eigvecs = np.linalg.eigh(
        C
    )

    eigvals = np.maximum(
        eigvals,
        floor,
    )

    return (
        eigvecs
        @ np.diag(
            eigvals
        )
        @ eigvecs.T
    )


def fit_pod_snapshot(
    Z_fit,
    K,
):
    """
    Centered snapshot POD. Strict K: never silently lowered.
    """
    Z_fit = np.asarray(
        Z_fit,
        dtype=float,
    )

    mu = np.mean(
        Z_fit,
        axis=0,
    )

    X = (
        Z_fit
        - mu
    )

    gram = (
        X
        @ X.T
    )

    eigvals, U = np.linalg.eigh(
        gram
    )

    order = np.argsort(
        eigvals
    )[
        ::-1
    ]

    eigvals = np.maximum(
        eigvals[
            order
        ],
        0.0,
    )

    U = U[
        :,
        order
    ]

    singular_values = np.sqrt(
        eigvals
    )

    if (
        len(
            singular_values
        ) == 0
        or singular_values[
            0
        ] <= 0
    ):
        available_rank = 0
    else:
        tol = (
            singular_values[
                0
            ]
            * max(
                X.shape
            )
            * np.finfo(
                float
            ).eps
        )

        available_rank = int(
            np.sum(
                singular_values
                > tol
            )
        )

        available_rank = min(
            available_rank,
            X.shape[
                0
            ]
            - 1,
            X.shape[
                1
            ],
        )

    if K > available_rank:
        raise RuntimeError(
            f"Requested K={K}, but only {available_rank} "
            "centered POD modes are available."
        )

    U_K = U[
        :,
        :K
    ]

    s_K = singular_values[
        :K
    ]

    V = (
        X.T
        @ U_K
    ) / s_K[
        None,
        :
    ]

    # Numerical orthonormalization.
    V, _ = np.linalg.qr(
        V
    )

    V = V[
        :,
        :K
    ]

    coeff_fit = (
        X
        @ V
    )

    energy = (
        singular_values
        ** 2
    )

    if np.sum(
        energy
    ) > 0:
        cumulative_energy = (
            np.cumsum(
                energy
            )
            / np.sum(
                energy
            )
        )
    else:
        cumulative_energy = np.zeros_like(
            energy
        )

    return {
        "mu": mu,
        "V": V,
        "coeff_fit": coeff_fit,
        "singular_values": singular_values,
        "cumulative_energy": cumulative_energy,
        "available_rank": available_rank,
    }


def project_representation(
    Z,
    pod,
):
    return (
        (
            Z
            - pod[
                "mu"
            ]
        )
        @ pod[
            "V"
        ]
    )


def reconstruct_representation(
    state,
    pod,
):
    return (
        pod[
            "mu"
        ]
        + pod[
            "V"
        ]
        @ state
    )


# =====================================================================
# Fit-only latent dynamics and Q/R base structures
# =====================================================================

def smooth_latent_proxy(
    coeff_fit,
):
    coeff_fit = np.asarray(
        coeff_fit,
        dtype=float,
    )

    n = len(
        coeff_fit
    )

    if n < 5:
        return coeff_fit.copy()

    window = min(
        7,
        n
        if n % 2 == 1
        else n - 1,
    )

    window = max(
        window,
        5,
    )

    return savgol_filter(
        coeff_fit,
        window_length=window,
        polyorder=2,
        axis=0,
        mode="interp",
    )


def fit_transition_ridge(
    latent_fit,
    ridge,
):
    X = latent_fit[
        :-1
    ].T

    Y = latent_fit[
        1:
    ].T

    K = X.shape[
        0
    ]

    return (
        Y
        @ X.T
        @ np.linalg.inv(
            X
            @ X.T
            + ridge
            * np.eye(
                K
            )
        )
    )


def fit_qr_bases(
    coeff_fit,
    latent_fit,
    A,
    floor,
):
    """
    Separate process and observation residual concepts:

    Q_base <- transition residuals of smoothed latent fitting trajectory
    R_base <- observation minus smoothed latent fitting trajectory

    R is diagonal for stability with only 35 fitting observations.
    """
    observation_residual = (
        coeff_fit
        - latent_fit
    )

    transition_residual = (
        latent_fit[
            1:
        ]
        - latent_fit[
            :-1
        ]
        @ A.T
    )

    Q_base = np.cov(
        transition_residual,
        rowvar=False,
    )

    R_diag = np.var(
        observation_residual,
        axis=0,
        ddof=1,
    )

    R_base = np.diag(
        np.maximum(
            R_diag,
            floor,
        )
    )

    return (
        floor_covariance(
            Q_base,
            floor,
        ),
        floor_covariance(
            R_base,
            floor,
        ),
    )


# =====================================================================
# Gaussian calibration filter
# =====================================================================

def mahalanobis_sq(
    x,
    C,
):
    return float(
        x.T
        @ np.linalg.solve(
            C,
            x,
        )
    )


def gaussian_log_likelihood(
    residual,
    covariance,
):
    sign, logdet = np.linalg.slogdet(
        covariance
    )

    if sign <= 0:
        return -np.inf

    K = len(
        residual
    )

    return float(
        -0.5
        * (
            K
            * np.log(
                2
                * np.pi
            )
            + logdet
            + mahalanobis_sq(
                residual,
                covariance,
            )
        )
    )


def gaussian_filter_sequence(
    observations,
    A,
    Q,
    R,
    m0,
    P0,
    floor,
):
    K = len(
        m0
    )

    I = np.eye(
        K
    )

    m = m0.copy()
    P = P0.copy()

    records = []

    for y in observations:
        m_pred = (
            A
            @ m
        )

        P_pred = floor_covariance(
            A
            @ P
            @ A.T
            + Q,
            floor,
        )

        innovation = (
            y
            - m_pred
        )

        S = floor_covariance(
            P_pred
            + R,
            floor,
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

        P = floor_covariance(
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
            @ R
            @ gain.T,
            floor,
        )

        records.append({
            "m_pred": m_pred.copy(),
            "P_pred": P_pred.copy(),
            "innovation": innovation.copy(),
            "S": S.copy(),
            "gain": gain.copy(),
            "m": m.copy(),
            "P": P.copy(),
        })

    return records


def calibration_objective(
    observations,
    A,
    Q,
    R,
    m0,
    P0,
    cfg: BayesianConfig,
):
    records = gaussian_filter_sequence(
        observations,
        A,
        Q,
        R,
        m0,
        P0,
        cfg.covariance_floor,
    )

    K = observations.shape[
        1
    ]

    nis = np.asarray([
        mahalanobis_sq(
            rec[
                "innovation"
            ],
            rec[
                "S"
            ],
        )
        for rec in records
    ])

    mean_nis_over_K = float(
        np.mean(
            nis
        )
        / K
    )

    low = chi2.ppf(
        cfg.alpha_gate
        / 2,
        K,
    )

    high = chi2.ppf(
        1
        - cfg.alpha_gate
        / 2,
        K,
    )

    central_coverage = float(
        np.mean(
            (
                nis
                >= low
            )
            & (
                nis
                <= high
            )
        )
    )

    target_coverage = (
        1
        - cfg.alpha_gate
    )

    nll_per_dim = float(
        -np.mean([
            gaussian_log_likelihood(
                rec[
                    "innovation"
                ],
                rec[
                    "S"
                ],
            )
            for rec in records
        ])
        / K
    )

    objective = float(
        (
            mean_nis_over_K
            - 1.0
        )
        ** 2
        + (
            central_coverage
            - target_coverage
        )
        ** 2
        + 0.01
        * nll_per_dim
    )

    return {
        "objective": objective,
        "records": records,
        "mean_nis_over_K": mean_nis_over_K,
        "nis_central_coverage": central_coverage,
        "mean_nll_per_dim": nll_per_dim,
    }


def calibrate_qr_scales(
    observations,
    A,
    Q_base,
    R_base,
    m0,
    P0,
    cfg: BayesianConfig,
):
    candidates = []

    for sQ in cfg.q_scales:
        for sR in cfg.r_scales:
            Q = floor_covariance(
                float(
                    sQ
                )
                * Q_base,
                cfg.covariance_floor,
            )

            R = floor_covariance(
                float(
                    sR
                )
                * R_base,
                cfg.covariance_floor,
            )

            result = calibration_objective(
                observations,
                A,
                Q,
                R,
                m0,
                P0,
                cfg,
            )

            candidates.append({
                **result,
                "sQ": float(
                    sQ
                ),
                "sR": float(
                    sR
                ),
                "Q": Q,
                "R": R,
            })

    best = min(
        candidates,
        key=lambda row: row[
            "objective"
        ],
    )

    table = pd.DataFrame([
        {
            "sQ": row[
                "sQ"
            ],
            "sR": row[
                "sR"
            ],
            "objective": row[
                "objective"
            ],
            "mean_nis_over_K": row[
                "mean_nis_over_K"
            ],
            "nis_central_coverage": row[
                "nis_central_coverage"
            ],
            "mean_nll_per_dim": row[
                "mean_nll_per_dim"
            ],
        }
        for row in candidates
    ])

    return (
        best,
        table,
    )


# =====================================================================
# Multivariate Student-t predictive calibration + active robust update
# =====================================================================

def fit_multivariate_student_t(
    records,
    K,
    alpha,
):
    """
    Fit:
        r_t ~ multivariate-t_nu(0, tau^2 S_t)

    using calibration pre-update innovations.

    With only 15 calibration frames, nu and tau^2 are intentionally
    constrained to a physically/statisically stable range.
    """
    B = np.asarray([
        mahalanobis_sq(
            rec[
                "innovation"
            ],
            rec[
                "S"
            ],
        )
        for rec in records
    ])

    logdetS = np.asarray([
        np.linalg.slogdet(
            rec[
                "S"
            ]
        )[
            1
        ]
        for rec in records
    ])

    def nll(
        theta,
    ):
        nu = (
            2.0
            + np.exp(
                theta[
                    0
                ]
            )
        )

        tau2 = np.exp(
            theta[
                1
            ]
        )

        constant = (
            gammaln(
                (
                    nu
                    + K
                )
                / 2
            )
            - gammaln(
                nu
                / 2
            )
            - 0.5
            * K
            * np.log(
                nu
                * np.pi
            )
        )

        log_density = (
            constant
            - 0.5
            * (
                logdetS
                + K
                * np.log(
                    tau2
                )
            )
            - 0.5
            * (
                nu
                + K
            )
            * np.log1p(
                B
                / (
                    nu
                    * tau2
                )
            )
        )

        return float(
            -np.sum(
                log_density
            )
        )

    theta0 = np.array([
        np.log(
            20.0
            - 2.0
        ),
        0.0,
    ])

    bounds = [
        (
            np.log(
                0.10
            ),
            np.log(
                198.0
            ),
        ),
        (
            np.log(
                1e-3
            ),
            np.log(
                100.0
            ),
        ),
    ]

    result = minimize(
        nll,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
    )

    nu = float(
        2.0
        + np.exp(
            result.x[
                0
            ]
        )
    )

    tau2 = float(
        np.exp(
            result.x[
                1
            ]
        )
    )

    predictive_threshold = float(
        tau2
        * K
        * f_dist.ppf(
            1
            - alpha,
            K,
            nu,
        )
    )

    return {
        "nu": nu,
        "tau2": tau2,
        "predictive_ellipsoid_threshold": predictive_threshold,
        "optimizer_success": bool(
            result.success
        ),
        "optimizer_message": str(
            result.message
        ),
        "n_calibration_innovations": int(
            len(
                records
            )
        ),
    }


def student_weight(
    B_raw,
    nu,
    tau2,
    K,
    cfg: BayesianConfig,
):
    """
    Scale-mixture expected precision weight.

        w = (nu + K) / (nu + B/tau^2)

    R_eff = tau^2 R / w

    This makes Student-t calibration active in the state update rather
    than merely producing a plotted threshold.
    """
    weight = (
        (
            nu
            + K
        )
        / (
            nu
            + B_raw
            / max(
                tau2,
                1e-12,
            )
        )
    )

    return float(
        np.clip(
            weight,
            cfg.student_weight_floor,
            cfg.student_weight_ceiling,
        )
    )


def robust_student_filter_sequence(
    observations,
    A,
    Q,
    R,
    student,
    m0,
    P0,
    cfg: BayesianConfig,
):
    K = len(
        m0
    )

    I = np.eye(
        K
    )

    m = m0.copy()
    P = P0.copy()

    records = []

    for y in observations:
        m_pred = (
            A
            @ m
        )

        P_pred = floor_covariance(
            A
            @ P
            @ A.T
            + Q,
            cfg.covariance_floor,
        )

        innovation = (
            y
            - m_pred
        )

        S_base = floor_covariance(
            P_pred
            + R,
            cfg.covariance_floor,
        )

        B_raw = mahalanobis_sq(
            innovation,
            S_base,
        )

        weight = student_weight(
            B_raw,
            student[
                "nu"
            ],
            student[
                "tau2"
            ],
            K,
            cfg,
        )

        R_eff = floor_covariance(
            (
                student[
                    "tau2"
                ]
                / weight
            )
            * R,
            cfg.covariance_floor,
        )

        S_eff = floor_covariance(
            P_pred
            + R_eff,
            cfg.covariance_floor,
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

        P = floor_covariance(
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
            cfg.covariance_floor,
        )

        records.append({
            "m_pred": m_pred.copy(),
            "P_pred": P_pred.copy(),
            "innovation": innovation.copy(),
            "S_base": S_base.copy(),
            "B_raw": float(
                B_raw
            ),
            "student_weight": float(
                weight
            ),
            "R_eff": R_eff.copy(),
            "S_eff": S_eff.copy(),
            "gain": gain.copy(),
            "m": m.copy(),
            "P": P.copy(),
        })

    return records


def nis_inflation_from_records(
    records,
    K,
    floor,
):
    values = np.asarray([
        rec[
            "B_raw"
        ]
        for rec in records
    ])

    return max(
        float(
            np.mean(
                values
            )
            / K
        ),
        floor,
    )


# =====================================================================
# Physical displacement reconstruction and uncertainty
# =====================================================================

def displacement_block_size(
    flow_shape,
):
    return int(
        np.prod(
            flow_shape
        )
    )


def reconstruct_displacement_mm(
    state,
    pod,
    flow_shape,
):
    z_hat = reconstruct_representation(
        state,
        pod,
    )

    nD = displacement_block_size(
        flow_shape
    )

    return z_hat[
        :nD
    ].reshape(
        flow_shape
    )


def fit_displacement_residual_variance_mm2(
    Z_fit,
    pod,
    flow_shape,
):
    nD = displacement_block_size(
        flow_shape
    )

    centered_D = (
        Z_fit[
            :,
            :nD
        ]
        - pod[
            "mu"
        ][
            :nD
        ]
    )

    coeff = project_representation(
        Z_fit,
        pod,
    )

    V_D = pod[
        "V"
    ][
        :nD
    ]

    reconstructed_D = (
        coeff
        @ V_D.T
    )

    residual = (
        centered_D
        - reconstructed_D
    )

    return np.var(
        residual,
        axis=0,
        ddof=1,
    ).reshape(
        flow_shape[
            0
        ],
        flow_shape[
            1
        ],
        2,
    )


def mapped_displacement_variance_mm2(
    P,
    pod,
    flow_shape,
    residual_variance_mm2,
):
    nD = displacement_block_size(
        flow_shape
    )

    V_D = pod[
        "V"
    ][
        :nD
    ]

    marginal = np.einsum(
        "ik,kl,il->i",
        V_D,
        P,
        V_D,
    )

    return (
        np.maximum(
            marginal.reshape(
                flow_shape
            ),
            0.0,
        )
        + residual_variance_mm2
    )


# =====================================================================
# Representation fitting
# =====================================================================

def fit_representation_model(
    mode,
    Z_fit,
    Z_cal,
    flow_shape,
    cfg: BayesianConfig,
):
    pod = fit_pod_snapshot(
        Z_fit,
        cfg.rank,
    )

    y_fit = project_representation(
        Z_fit,
        pod,
    )

    y_cal = project_representation(
        Z_cal,
        pod,
    )

    latent_fit = smooth_latent_proxy(
        y_fit
    )

    A = fit_transition_ridge(
        latent_fit,
        cfg.ridge,
    )

    Q_base, R_base = fit_qr_bases(
        y_fit,
        latent_fit,
        A,
        cfg.covariance_floor,
    )

    m0 = latent_fit[
        -1
    ].copy()

    observation_residual = (
        y_fit
        - latent_fit
    )

    P0 = floor_covariance(
        np.cov(
            observation_residual,
            rowvar=False,
        ),
        cfg.covariance_floor,
    )

    (
        calibration,
        calibration_grid,
    ) = calibrate_qr_scales(
        y_cal,
        A,
        Q_base,
        R_base,
        m0,
        P0,
        cfg,
    )

    student = fit_multivariate_student_t(
        calibration[
            "records"
        ],
        cfg.rank,
        cfg.alpha_gate,
    )

    # Re-run the full calibration segment using the now-frozen
    # Student-t robust update. This state becomes the true online
    # initialization for held-out testing.
    robust_calibration_records = (
        robust_student_filter_sequence(
            y_cal,
            A,
            calibration[
                "Q"
            ],
            calibration[
                "R"
            ],
            student,
            m0,
            P0,
            cfg,
        )
    )

    c_nis = nis_inflation_from_records(
        robust_calibration_records,
        cfg.rank,
        cfg.covariance_floor,
    )

    residual_variance_mm2 = (
        fit_displacement_residual_variance_mm2(
            Z_fit,
            pod,
            flow_shape,
        )
    )

    return {
        "mode": mode,
        "pod": pod,
        "A": A,
        "Q": calibration[
            "Q"
        ],
        "R": calibration[
            "R"
        ],
        "Q_base": Q_base,
        "R_base": R_base,
        "sQ": calibration[
            "sQ"
        ],
        "sR": calibration[
            "sR"
        ],
        "calibration_grid": calibration_grid,
        "gaussian_calibration": calibration,
        "student": student,
        "robust_calibration_records": robust_calibration_records,
        "nis_inflation": c_nis,
        "flow_shape": flow_shape,
        "residual_variance_mm2": residual_variance_mm2,
        "m_test0": robust_calibration_records[
            -1
        ][
            "m"
        ].copy(),
        "P_test0": robust_calibration_records[
            -1
        ][
            "P"
        ].copy(),
    }


# =====================================================================
# Evaluation helpers
# =====================================================================

def binary_auc(
    scores,
    labels,
):
    scores = np.asarray(
        scores,
        dtype=float,
    )

    labels = np.asarray(
        labels,
        dtype=bool,
    )

    positive = scores[
        labels
    ]

    negative = scores[
        ~labels
    ]

    if (
        len(
            positive
        ) == 0
        or len(
            negative
        ) == 0
    ):
        return np.nan

    ranks = rankdata(
        np.concatenate([
            positive,
            negative,
        ])
    )

    n1 = len(
        positive
    )

    n0 = len(
        negative
    )

    rank_sum_positive = np.sum(
        ranks[
            :n1
        ]
    )

    U = (
        rank_sum_positive
        - n1
        * (
            n1
            + 1
        )
        / 2
    )

    return float(
        U
        / (
            n1
            * n0
        )
    )


def evaluate_mask_sequence(
    method,
    masks,
    case,
    indices,
    cfg_base,
):
    rows = []

    reference = case[
        "first_label"
    ]

    for j, frame_idx in enumerate(
        indices
    ):
        truth = case[
            "labels_eval_only"
        ][
            frame_idx
        ]

        pred = masks[
            j
        ]

        rows.append({
            "method": method,
            "frame": int(
                frame_idx
            ),
            "time_s": float(
                frame_idx
                / case[
                    "fps"
                ]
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
                        reference,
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
                        reference,
                        cfg_base.grid_mm,
                    )
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def repeat_first_masks(
    case,
    indices,
):
    return np.asarray([
        case[
            "first_label"
        ].copy()
        for _ in indices
    ])


def direct_target_preserving_masks(
    D_test_mm,
    reference_sdf_mm,
    full_shape,
    roi,
    grid_mm,
):
    masks = []

    for D in D_test_mm:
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


def classical_pod_D_masks(
    D_test_mm,
    pod_D,
    flow_shape,
    reference_sdf_mm,
    full_shape,
    roi,
    grid_mm,
):
    masks = []
    fields = []

    for D in D_test_mm:
        z = D.reshape(
            1,
            -1,
        )

        coeff = project_representation(
            z,
            pod_D,
        )[
            0
        ]

        D_hat = reconstruct_displacement_mm(
            coeff,
            pod_D,
            flow_shape,
        )

        mask_roi = tpr.propagate_sdf_from_D(
            reference_sdf_mm,
            D_hat,
            grid_mm,
        )

        masks.append(
            tro.embed_roi_mask(
                mask_roi,
                full_shape,
                roi,
            )
        )

        fields.append(
            D_hat
        )

    return {
        "masks": np.asarray(
            masks
        ),
        "fields_mm": np.asarray(
            fields
        ),
    }


def bayesian_test_representation(
    mode,
    Z_test,
    model,
    case,
    test_indices,
    reference_sdf_mm,
    full_shape,
    roi,
    cfg_base,
    cfg_bayes,
):
    K = cfg_bayes.rank

    chi_threshold = float(
        chi2.ppf(
            1
            - cfg_bayes.alpha_gate,
            K,
        )
    )

    student_threshold = float(
        model[
            "student"
        ][
            "predictive_ellipsoid_threshold"
        ]
    )

    m = model[
        "m_test0"
    ].copy()

    P = model[
        "P_test0"
    ].copy()

    I = np.eye(
        K
    )

    rows = []
    masks = []
    fields = []
    variances = []

    y_test = project_representation(
        Z_test,
        model[
            "pod"
        ],
    )

    for j, frame_idx in enumerate(
        test_indices
    ):
        y = y_test[
            j
        ]

        m_pred = (
            model[
                "A"
            ]
            @ m
        )

        P_pred = floor_covariance(
            model[
                "A"
            ]
            @ P
            @ model[
                "A"
            ].T
            + model[
                "Q"
            ],
            cfg_bayes.covariance_floor,
        )

        innovation = (
            y
            - m_pred
        )

        S_base = floor_covariance(
            P_pred
            + model[
                "R"
            ],
            cfg_bayes.covariance_floor,
        )

        B_raw = mahalanobis_sq(
            innovation,
            S_base,
        )

        weight = student_weight(
            B_raw,
            model[
                "student"
            ][
                "nu"
            ],
            model[
                "student"
            ][
                "tau2"
            ],
            K,
            cfg_bayes,
        )

        R_eff = floor_covariance(
            (
                model[
                    "student"
                ][
                    "tau2"
                ]
                / weight
            )
            * model[
                "R"
            ],
            cfg_bayes.covariance_floor,
        )

        S_eff = floor_covariance(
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

        P = floor_covariance(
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

        D_hat = reconstruct_displacement_mm(
            m,
            model[
                "pod"
            ],
            model[
                "flow_shape"
            ],
        )

        variance_mm2 = mapped_displacement_variance_mm2(
            P,
            model[
                "pod"
            ],
            model[
                "flow_shape"
            ],
            model[
                "residual_variance_mm2"
            ],
        )

        mask_roi = tpr.propagate_sdf_from_D(
            reference_sdf_mm,
            D_hat,
            cfg_base.grid_mm,
        )

        predicted = tro.embed_roi_mask(
            mask_roi,
            full_shape,
            roi,
        )

        # Reliability quantities are formed before truth is read.
        B_calibrated = float(
            B_raw
            / model[
                "nis_inflation"
            ]
        )

        nis_warning = bool(
            B_calibrated
            > chi_threshold
        )

        student_warning = bool(
            B_raw
            > student_threshold
        )

        # Held-out truth is accessed only after prediction and warnings.
        truth = case[
            "labels_eval_only"
        ][
            frame_idx
        ]

        mean_sd = float(
            np.mean(
                np.sqrt(
                    np.maximum(
                        variance_mm2,
                        0.0,
                    )
                )
            )
        )

        rows.append({
            "method": f"Bayesian {mode}-POD",
            "mode": mode,
            "frame": int(
                frame_idx
            ),
            "time_s": float(
                frame_idx
                / case[
                    "fps"
                ]
            ),
            "dice": tro.dice_score(
                predicted,
                truth,
            ),
            "hd95_mm": tro.hd95_mm(
                predicted,
                truth,
                cfg_base.grid_mm,
            ),
            "masd_mm": tro.masd_mm(
                predicted,
                truth,
                cfg_base.grid_mm,
            ),
            "center_distance_mm": tro.center_distance_mm(
                predicted,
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
                        case[
                            "first_label"
                        ],
                        cfg_base.grid_mm,
                    )
                )
            ),
            "predicted_displacement_amplitude_mm": float(
                np.linalg.norm(
                    tro.centroid_mm(
                        predicted,
                        cfg_base.grid_mm,
                    )
                    - tro.centroid_mm(
                        case[
                            "first_label"
                        ],
                        cfg_base.grid_mm,
                    )
                )
            ),
            "innovation_statistic_raw": float(
                B_raw
            ),
            "nis_calibrated": B_calibrated,
            "nis_threshold": chi_threshold,
            "nis_warning": nis_warning,
            "student_t_predictive_threshold": student_threshold,
            "student_t_warning": student_warning,
            "student_t_update_weight": float(
                weight
            ),
            "mean_posterior_displacement_sd_mm": mean_sd,
        })

        masks.append(
            predicted
        )

        fields.append(
            D_hat
        )

        variances.append(
            variance_mm2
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
        "variance_mm2": np.asarray(
            variances
        ),
    }


# =====================================================================
# Diagnostics
# =====================================================================

def reliability_diagnostics(
    table,
    cfg: BayesianConfig,
):
    failure = (
        table[
            "dice"
        ].to_numpy()
        < cfg.failure_dice_threshold
    )

    warning = (
        table[
            "nis_warning"
        ].to_numpy(
            bool
        )
    )

    t_warning = (
        table[
            "student_t_warning"
        ].to_numpy(
            bool
        )
    )

    def metrics(
        flagged,
    ):
        tp = int(
            np.sum(
                flagged
                & failure
            )
        )

        fp = int(
            np.sum(
                flagged
                & ~failure
            )
        )

        tn = int(
            np.sum(
                ~flagged
                & ~failure
            )
        )

        fn = int(
            np.sum(
                ~flagged
                & failure
            )
        )

        def ratio(
            a,
            b,
        ):
            return (
                float(
                    a
                    / b
                )
                if b
                else np.nan
            )

        return {
            "sensitivity": ratio(
                tp,
                tp
                + fn,
            ),
            "specificity": ratio(
                tn,
                tn
                + fp,
            ),
            "ppv": ratio(
                tp,
                tp
                + fp,
            ),
            "npv": ratio(
                tn,
                tn
                + fn,
            ),
            "false_warning_rate": ratio(
                fp,
                fp
                + tn,
            ),
        }

    nis_metrics = metrics(
        warning
    )

    t_metrics = metrics(
        t_warning
    )

    rho_dice = spearmanr(
        table[
            "nis_calibrated"
        ],
        1.0
        - table[
            "dice"
        ],
        nan_policy="omit",
    )

    rho_cd = spearmanr(
        table[
            "nis_calibrated"
        ],
        table[
            "center_distance_mm"
        ],
        nan_policy="omit",
    )

    return {
        "failure_definition": (
            f"Dice < "
            f"{cfg.failure_dice_threshold:.2f}"
        ),
        "n_test": int(
            len(
                table
            )
        ),
        "n_failures": int(
            np.sum(
                failure
            )
        ),
        "n_nis_warnings": int(
            np.sum(
                warning
            )
        ),
        "n_student_t_warnings": int(
            np.sum(
                t_warning
            )
        ),
        "nis_failure_auc": binary_auc(
            table[
                "nis_calibrated"
            ],
            failure,
        ),
        "student_t_failure_auc": binary_auc(
            table[
                "innovation_statistic_raw"
            ],
            failure,
        ),
        "nis_sensitivity": nis_metrics[
            "sensitivity"
        ],
        "nis_specificity": nis_metrics[
            "specificity"
        ],
        "nis_ppv": nis_metrics[
            "ppv"
        ],
        "nis_npv": nis_metrics[
            "npv"
        ],
        "nis_false_warning_rate": nis_metrics[
            "false_warning_rate"
        ],
        "student_t_sensitivity": t_metrics[
            "sensitivity"
        ],
        "student_t_specificity": t_metrics[
            "specificity"
        ],
        "student_t_ppv": t_metrics[
            "ppv"
        ],
        "student_t_npv": t_metrics[
            "npv"
        ],
        "student_t_false_warning_rate": t_metrics[
            "false_warning_rate"
        ],
        "spearman_nis_vs_1_minus_dice_rho": float(
            rho_dice.statistic
        ),
        "spearman_nis_vs_1_minus_dice_p": float(
            rho_dice.pvalue
        ),
        "spearman_nis_vs_center_distance_rho": float(
            rho_cd.statistic
        ),
        "spearman_nis_vs_center_distance_p": float(
            rho_cd.pvalue
        ),
    }


def uncertainty_adaptivity_audit(
    table,
    cfg: BayesianConfig,
):
    values = table[
        "mean_posterior_displacement_sd_mm"
    ].to_numpy(
        dtype=float
    )

    mean_value = float(
        np.mean(
            values
        )
    )

    dynamic_range = float(
        np.max(
            values
        )
        - np.min(
            values
        )
    )

    relative_range = float(
        dynamic_range
        / max(
            abs(
                mean_value
            ),
            1e-12,
        )
    )

    return {
        "mean_posterior_displacement_sd_mm": mean_value,
        "absolute_dynamic_range_mm": dynamic_range,
        "relative_dynamic_range": relative_range,
        "required_relative_dynamic_range": (
            cfg.uncertainty_dynamic_range_min_fraction
        ),
        "frame_adaptive_uncertainty_supported": bool(
            relative_range
            >= cfg.uncertainty_dynamic_range_min_fraction
        ),
    }


# =====================================================================
# Figure generation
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


def plot_temporal_results(
    comparison_tables,
    primary_table,
    cfg,
    directory,
):
    methods = [
        "Repeat first target",
        "Validated target-preserving OF",
        "Classical POD-D",
        "Bayesian DA-POD",
        "Bayesian DVA-POD",
    ]

    methods = [
        m
        for m in methods
        if m
        in comparison_tables
    ]

    base = comparison_tables[
        "Repeat first target"
    ].sort_values(
        "frame"
    )

    time_s = base[
        "time_s"
    ].to_numpy()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(
            10.8,
            11.2,
        ),
        sharex=True,
    )

    ax = axes[
        0
    ]

    ax.plot(
        time_s,
        base[
            "manual_displacement_amplitude_mm"
        ],
        linewidth=2.1,
        label="Manual target",
    )

    for method in methods:
        if method == "Repeat first target":
            continue

        table = comparison_tables[
            method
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
            linewidth=1.2,
            label=method,
        )

    ax.set_ylabel(
        "Displacement amplitude (mm)"
    )

    ax.set_title(
        "A. Physical target motion"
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

    for method in methods:
        table = comparison_tables[
            method
        ].sort_values(
            "frame"
        )

        ax.plot(
            table[
                "time_s"
            ],
            table[
                "center_distance_mm"
            ],
            linewidth=1.2,
            label=method,
        )

    ax.set_ylabel(
        "Center distance (mm)"
    )

    ax.set_title(
        "B. Target-position error"
    )

    clean_axes(
        ax
    )

    ax = axes[
        2
    ]

    for method in methods:
        table = comparison_tables[
            method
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
            label=method,
        )

    ax.axhline(
        cfg.failure_dice_threshold,
        linestyle=":",
        linewidth=1,
        label="Operational failure level",
    )

    ax.set_ylabel(
        "Dice coefficient"
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.set_title(
        "C. Held-out target overlap"
    )

    clean_axes(
        ax
    )

    ax = axes[
        3
    ]

    ax.plot(
        primary_table[
            "time_s"
        ],
        primary_table[
            "nis_calibrated"
        ],
        linewidth=1.2,
        marker="o",
        markersize=3,
        label="Calibrated NIS",
    )

    ax.axhline(
        float(
            primary_table[
                "nis_threshold"
            ].iloc[
                0
            ]
        ),
        linestyle="--",
        linewidth=1,
        label="Chi-square reliability threshold",
    )

    ax.set_ylabel(
        "Innovation statistic"
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_title(
        "D. Bayesian DVA reliability gate"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Held-out A_001 tracking after validated physical-motion reconstruction"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_1_Final_Temporal_Tracking_and_Reliability",
    )


def plot_method_summary(
    summary,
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
        1,
        3,
        figsize=(
            15,
            4.8,
        ),
    )

    ax = axes[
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
        "A. Target overlap"
    )

    clean_axes(
        ax
    )

    ax = axes[
        1
    ]

    ax.bar(
        x,
        summary[
            "median_hd95_mm"
        ],
    )

    ax.set_xticks(
        x,
        methods,
        rotation=25,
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

    ax = axes[
        2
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

    fig.suptitle(
        "Held-out method comparison"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_2_Final_Method_Comparison",
    )


def plot_representation_ablation(
    bayesian_tables,
    models,
    directory,
):
    modes = [
        m
        for m in (
            "D",
            "DV",
            "DA",
            "DVA",
        )
        if m
        in bayesian_tables
    ]

    summary_rows = []

    for mode in modes:
        table = bayesian_tables[
            mode
        ]

        summary_rows.append({
            "mode": mode,
            "mean_dice": float(
                table[
                    "dice"
                ].mean()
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
            "median_student_weight": float(
                table[
                    "student_t_update_weight"
                ].median()
            ),
        })

    summary = pd.DataFrame(
        summary_rows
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
        0
    ]

    for mode in modes:
        energy = models[
            mode
        ][
            "pod"
        ][
            "cumulative_energy"
        ]

        ax.plot(
            np.arange(
                1,
                len(
                    energy
                )
                + 1,
            ),
            energy,
            linewidth=1.2,
            label=mode,
        )

    ax.axvline(
        models[
            modes[
                0
            ]
        ][
            "pod"
        ][
            "V"
        ].shape[
            1
        ],
        linestyle="--",
        linewidth=1,
        label="K=12",
    )

    ax.set_xlabel(
        "Retained POD modes"
    )

    ax.set_ylabel(
        "Cumulative fit energy"
    )

    ax.set_ylim(
        0,
        1.01,
    )

    ax.set_title(
        "A. Fit-only POD energy"
    )

    ax.legend(
        frameon=False
    )

    clean_axes(
        ax
    )

    x = np.arange(
        len(
            modes
        )
    )

    ax = axes[
        0,
        1
    ]

    ax.bar(
        x,
        summary[
            "mean_dice"
        ],
    )

    ax.set_xticks(
        x,
        modes,
    )

    ax.set_ylabel(
        "Mean held-out Dice"
    )

    ax.set_title(
        "B. Bayesian representation accuracy"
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
        modes,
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

    ax.bar(
        x,
        summary[
            "median_student_weight"
        ],
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(
        x,
        modes,
    )

    ax.set_ylabel(
        "Median Student-t update weight"
    )

    ax.set_title(
        "D. Robust Bayesian update strength"
    )

    clean_axes(
        ax
    )

    fig.suptitle(
        "Bayesian D / DV / DA / DVA ablation"
    )

    fig.tight_layout()

    save_figure(
        fig,
        directory,
        "Figure_3_Final_Bayesian_Representation_Ablation",
    )

    return summary


def plot_selected_overlays(
    case,
    frames,
    test_indices,
    comparison_masks,
    primary_table,
    cfg_base,
    directory,
):
    positions = [
        0,
        len(
            test_indices
        )
        // 2,
        int(
            np.nanargmin(
                primary_table[
                    "dice"
                ].to_numpy()
            )
        ),
        len(
            test_indices
        )
        - 1,
    ]

    positions = sorted(
        list(
            dict.fromkeys(
                positions
            )
        )
    )

    while len(
        positions
    ) < 4:
        for p in np.linspace(
            0,
            len(
                test_indices
            )
            - 1,
            6,
            dtype=int,
        ):
            if int(
                p
            ) not in positions:
                positions.append(
                    int(
                        p
                    )
                )

            if len(
                positions
            ) == 4:
                break

    positions = sorted(
        positions[
            :4
        ]
    )

    methods = [
        "Validated target-preserving OF",
        "Classical POD-D",
        "Bayesian DVA-POD",
    ]

    extent = [
        0,
        frames.shape[
            2
        ]
        * cfg_base.grid_mm,
        frames.shape[
            1
        ]
        * cfg_base.grid_mm,
        0,
    ]

    H = frames.shape[
        1
    ]

    W = frames.shape[
        2
    ]

    xs = np.arange(
        W
    ) * cfg_base.grid_mm

    ys = np.arange(
        H
    ) * cfg_base.grid_mm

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
        masks = comparison_masks[
            method
        ]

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
                    pos
                ].astype(
                    float
                ),
                levels=[
                    0.5
                ],
                linewidths=1.4,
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
        "Held-out tracking: solid manual contour, dashed prediction"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_4_Final_Qualitative_Tracking",
    )


def plot_reliability_and_student_t(
    primary_table,
    reliability,
    directory,
):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(
            15,
            4.5,
        ),
    )

    ax = axes[
        0
    ]

    ax.scatter(
        primary_table[
            "nis_calibrated"
        ],
        1.0
        - primary_table[
            "dice"
        ],
    )

    ax.axvline(
        float(
            primary_table[
                "nis_threshold"
            ].iloc[
                0
            ]
        ),
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Calibrated NIS"
    )

    ax.set_ylabel(
        "1 - Dice"
    )

    ax.set_title(
        "A. Reliability statistic vs tracking error"
    )

    clean_axes(
        ax
    )

    ax = axes[
        1
    ]

    ax.plot(
        primary_table[
            "time_s"
        ],
        primary_table[
            "student_t_update_weight"
        ],
        linewidth=1.2,
        marker="o",
        markersize=3,
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Student-t update weight"
    )

    ax.set_title(
        "B. Active robust state update"
    )

    clean_axes(
        ax
    )

    ax = axes[
        2
    ]

    ax.axis(
        "off"
    )

    lines = [
        "Primary DVA reliability",
        "",
        f"Failures: {reliability['n_failures']}/{reliability['n_test']}",
        f"NIS AUROC: {reliability['nis_failure_auc']}",
        f"NIS sensitivity: {reliability['nis_sensitivity']}",
        f"NIS specificity: {reliability['nis_specificity']}",
        (
            "Spearman NIS vs 1-Dice: "
            f"{reliability['spearman_nis_vs_1_minus_dice_rho']:.3f}"
        ),
        (
            "Spearman NIS vs center distance: "
            f"{reliability['spearman_nis_vs_center_distance_rho']:.3f}"
        ),
    ]

    ax.text(
        0.03,
        0.95,
        "\n".join(
            lines
        ),
        va="top",
        ha="left",
    )

    ax.set_title(
        "C. Reliability summary"
    )

    fig.suptitle(
        "Failure detection and Student-t robustification"
    )

    fig.tight_layout()

    return save_figure(
        fig,
        directory,
        "Figure_5_Final_Reliability_and_StudentT",
    )


# =====================================================================
# Model artifact saving
# =====================================================================

def save_model_artifacts(
    models,
    directory,
):
    directory = Path(
        directory
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {}

    for mode, model in models.items():
        mode_dir = (
            directory
            / mode
        )

        mode_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            mode_dir
            / "pod_basis.npy",
            model[
                "pod"
            ][
                "V"
            ].astype(
                np.float32
            ),
        )

        np.save(
            mode_dir
            / "pod_mean.npy",
            model[
                "pod"
            ][
                "mu"
            ].astype(
                np.float32
            ),
        )

        np.save(
            mode_dir
            / "A.npy",
            model[
                "A"
            ],
        )

        np.save(
            mode_dir
            / "Q.npy",
            model[
                "Q"
            ],
        )

        np.save(
            mode_dir
            / "R.npy",
            model[
                "R"
            ],
        )

        np.save(
            mode_dir
            / "residual_variance_mm2.npy",
            model[
                "residual_variance_mm2"
            ].astype(
                np.float32
            ),
        )

        manifest[
            mode
        ] = {
            "K": int(
                model[
                    "pod"
                ][
                    "V"
                ].shape[
                    1
                ]
            ),
            "available_rank": int(
                model[
                    "pod"
                ][
                    "available_rank"
                ]
            ),
            "sQ": float(
                model[
                    "sQ"
                ]
            ),
            "sR": float(
                model[
                    "sR"
                ]
            ),
            "student": model[
                "student"
            ],
            "nis_inflation": float(
                model[
                    "nis_inflation"
                ]
            ),
        }

    (
        directory
        / "model_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    return manifest


# =====================================================================
# End-to-end A_001 final experiment
# =====================================================================

def run_final_experiment(
    cfg_base: tro.Config,
    field_cfg: tpr.FieldConfig,
    cfg_bayes: BayesianConfig,
):
    root = Path(
        cfg_base.output_root
    )

    final_root = (
        root
        / "bayesian_triplet_pod_final"
    )

    table_dir = (
        final_root
        / "tables"
    )

    figure_dir = (
        final_root
        / "figures"
    )

    model_dir = (
        final_root
        / "model_artifacts"
    )

    cache_dir = (
        final_root
        / "cache"
    )

    for directory in (
        final_root,
        table_dir,
        figure_dir,
        model_dir,
        cache_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ---------------------------------------------------------------
    # Load case and reproduce the exact validated preprocessing.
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

    # ---------------------------------------------------------------
    # Hard upstream contract.
    # ---------------------------------------------------------------
    synthetic_table, synthetic_summary = (
        tro.synthetic_validation_for_alpha(
            frames_roi[
                cfg_base.reference_frame_index
            ],
            reference_mask_roi,
            field_cfg.frozen_alpha,
            cfg_base,
        )
    )

    if not synthetic_summary[
        "synthetic_pass"
    ]:
        raise RuntimeError(
            "STOP: frozen alpha failed the physical translation gate."
        )

    # Compute all physical fields. Optical flow at t only uses reference
    # and current image; temporal derivatives below are strictly causal.
    all_indices = np.arange(
        case[
            "frames_raw"
        ].shape[
            0
        ],
        dtype=int,
    )

    print(
        "Computing validated target-preserving physical displacement fields..."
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

    (
        V_all,
        A_all,
    ) = tpr.causal_derivatives(
        D_all,
        case[
            "dt_s"
        ],
        field_cfg.derivative_window,
        field_cfg.derivative_polyorder,
    )

    (
        lambda1_s,
        lambda2_s2,
    ) = tpr.triplet_weights(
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

    # Re-run the fit-only rank contract from these exact fields.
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

    if not bool(
        rank_rec[
            "old_K_supported_for_all_representations"
        ]
    ):
        raise RuntimeError(
            "STOP: K=12 is not supported for every representation "
            "under the exact final target-preserving fields."
        )

    if int(
        rank_rec[
            "common_K_99pct_energy"
        ]
    ) != int(
        cfg_bayes.rank
    ):
        raise RuntimeError(
            "STOP: configured K does not equal the fit-only common "
            "99%-energy rank under the exact final field."
        )

    # Calibration bridge check with the exact fields.
    cal_fields = {
        "D_tp_mm": D_all[
            split[
                "cal"
            ]
        ],
        "D_rigid_mm": fields_all[
            "D_rigid_mm"
        ][
            split[
                "cal"
            ]
        ],
    }

    bridge = tpr.bridge_validation(
        case,
        split[
            "cal"
        ],
        cal_fields,
        reference_sdf_mm,
        roi,
        cfg_base,
    )

    mean_dice_drop = float(
        bridge[
            "rigid_translation_dice"
        ].mean()
        - bridge[
            "target_preserving_dice"
        ].mean()
    )

    if mean_dice_drop > field_cfg.max_calibration_dice_drop_vs_rigid:
        raise RuntimeError(
            "STOP: final spatial field no longer preserves the validated "
            "calibration target-tracking behavior."
        )

    # ---------------------------------------------------------------
    # Fit every representation at the same strict K.
    # ---------------------------------------------------------------
    flow_shape = D_all.shape[
        1:
    ]

    models = {}
    model_failures = []

    representation_matrices = {}

    for mode in cfg_bayes.representations:
        print(
            f"\nFitting Bayesian representation {mode} at K={cfg_bayes.rank}..."
        )

        Z_all = tpr.representation_matrix(
            D_all,
            V_all,
            A_all,
            lambda1_s,
            lambda2_s2,
            mode,
        )

        representation_matrices[
            mode
        ] = {
            "fit": Z_all[
                split[
                    "fit"
                ]
            ],
            "cal": Z_all[
                split[
                    "cal"
                ]
            ],
            "test": Z_all[
                split[
                    "test"
                ]
            ],
        }

        try:
            model = fit_representation_model(
                mode,
                representation_matrices[
                    mode
                ][
                    "fit"
                ],
                representation_matrices[
                    mode
                ][
                    "cal"
                ],
                flow_shape,
                cfg_bayes,
            )

            models[
                mode
            ] = model

            model[
                "calibration_grid"
            ].to_csv(
                table_dir
                / f"calibration_grid_{mode}.csv",
                index=False,
            )

        except Exception as exc:
            model_failures.append({
                "mode": mode,
                "error": repr(
                    exc
                ),
            })

            print(
                "FAILED:",
                exc,
            )

    if set(
        cfg_bayes.representations
    ) != set(
        models
    ):
        raise RuntimeError(
            "STOP: not every D/DV/DA/DVA representation completed "
            f"at strict K={cfg_bayes.rank}. Failures={model_failures}"
        )

    # ---------------------------------------------------------------
    # Baselines.
    # ---------------------------------------------------------------
    full_shape = case[
        "first_label"
    ].shape

    test_indices = split[
        "test"
    ]

    repeat_masks = repeat_first_masks(
        case,
        test_indices,
    )

    direct_of_masks = direct_target_preserving_masks(
        D_all[
            test_indices
        ],
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base.grid_mm,
    )

    classical_D = classical_pod_D_masks(
        D_all[
            test_indices
        ],
        models[
            "D"
        ][
            "pod"
        ],
        flow_shape,
        reference_sdf_mm,
        full_shape,
        roi,
        cfg_base.grid_mm,
    )

    comparison_tables = {
        "Repeat first target": evaluate_mask_sequence(
            "Repeat first target",
            repeat_masks,
            case,
            test_indices,
            cfg_base,
        ),
        "Validated target-preserving OF": evaluate_mask_sequence(
            "Validated target-preserving OF",
            direct_of_masks,
            case,
            test_indices,
            cfg_base,
        ),
        "Classical POD-D": evaluate_mask_sequence(
            "Classical POD-D",
            classical_D[
                "masks"
            ],
            case,
            test_indices,
            cfg_base,
        ),
    }

    comparison_masks = {
        "Repeat first target": repeat_masks,
        "Validated target-preserving OF": direct_of_masks,
        "Classical POD-D": classical_D[
            "masks"
        ],
    }

    # ---------------------------------------------------------------
    # Bayesian held-out evaluation.
    # ---------------------------------------------------------------
    bayesian_results = {}

    for mode in cfg_bayes.representations:
        print(
            f"Evaluating Bayesian {mode}-POD on held-out test..."
        )

        result = bayesian_test_representation(
            mode,
            representation_matrices[
                mode
            ][
                "test"
            ],
            models[
                mode
            ],
            case,
            test_indices,
            reference_sdf_mm,
            full_shape,
            roi,
            cfg_base,
            cfg_bayes,
        )

        bayesian_results[
            mode
        ] = result

        comparison_tables[
            f"Bayesian {mode}-POD"
        ] = result[
            "table"
        ]

        comparison_masks[
            f"Bayesian {mode}-POD"
        ] = result[
            "masks"
        ]

    # ---------------------------------------------------------------
    # Summaries.
    # ---------------------------------------------------------------
    combined = pd.concat(
        comparison_tables.values(),
        ignore_index=True,
        sort=False,
    )

    summary = (
        combined
        .groupby(
            "method",
            as_index=False,
        )
        .agg(
            n_frames=(
                "frame",
                "count",
            ),
            mean_dice=(
                "dice",
                "mean",
            ),
            median_dice=(
                "dice",
                "median",
            ),
            q25_dice=(
                "dice",
                lambda x: float(
                    np.quantile(
                        x,
                        0.25,
                    )
                ),
            ),
            q75_dice=(
                "dice",
                lambda x: float(
                    np.quantile(
                        x,
                        0.75,
                    )
                ),
            ),
            median_hd95_mm=(
                "hd95_mm",
                "median",
            ),
            mean_hd95_mm=(
                "hd95_mm",
                "mean",
            ),
            median_masd_mm=(
                "masd_mm",
                "median",
            ),
            median_center_distance_mm=(
                "center_distance_mm",
                "median",
            ),
            mean_center_distance_mm=(
                "center_distance_mm",
                "mean",
            ),
        )
    )

    primary_table = bayesian_results[
        cfg_bayes.primary_representation
    ][
        "table"
    ]

    reliability = reliability_diagnostics(
        primary_table,
        cfg_bayes,
    )

    uncertainty_audit = uncertainty_adaptivity_audit(
        primary_table,
        cfg_bayes,
    )

    student_rows = []

    for mode, model in models.items():
        student_rows.append({
            "mode": mode,
            "K": cfg_bayes.rank,
            "sQ": model[
                "sQ"
            ],
            "sR": model[
                "sR"
            ],
            "student_nu": model[
                "student"
            ][
                "nu"
            ],
            "student_tau2": model[
                "student"
            ][
                "tau2"
            ],
            "student_predictive_threshold": model[
                "student"
            ][
                "predictive_ellipsoid_threshold"
            ],
            "nis_inflation": model[
                "nis_inflation"
            ],
            "median_test_student_weight": float(
                bayesian_results[
                    mode
                ][
                    "table"
                ][
                    "student_t_update_weight"
                ].median()
            ),
        })

    student_table = pd.DataFrame(
        student_rows
    )

    # ---------------------------------------------------------------
    # Save tables.
    # ---------------------------------------------------------------
    synthetic_table.to_csv(
        table_dir
        / "frozen_alpha_synthetic_validation.csv",
        index=False,
    )

    fields_all[
        "diagnostics"
    ].to_csv(
        table_dir
        / "target_preserving_field_diagnostics_all_frames.csv",
        index=False,
    )

    rank_table.to_csv(
        table_dir
        / "fit_only_rank_audit_final.csv",
        index=False,
    )

    bridge.to_csv(
        table_dir
        / "calibration_bridge_validation_final.csv",
        index=False,
    )

    combined.to_csv(
        table_dir
        / "heldout_frame_metrics_all_methods.csv",
        index=False,
    )

    summary.to_csv(
        table_dir
        / "heldout_method_summary.csv",
        index=False,
    )

    student_table.to_csv(
        table_dir
        / "student_t_and_calibration_parameters.csv",
        index=False,
    )

    (
        table_dir
        / "reliability_diagnostics_DVA.json"
    ).write_text(
        json.dumps(
            reliability,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        table_dir
        / "uncertainty_adaptivity_audit_DVA.json"
    ).write_text(
        json.dumps(
            uncertainty_audit,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        table_dir
        / "fit_only_rank_recommendation_final.json"
    ).write_text(
        json.dumps(
            rank_rec,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------------
    # Save model artifacts and primary predictions.
    # ---------------------------------------------------------------
    model_manifest = save_model_artifacts(
        models,
        model_dir,
    )

    np.savez_compressed(
        final_root
        / "primary_DVA_heldout_predictions.npz",
        frames=test_indices.astype(
            np.int32
        ),
        predicted_masks=bayesian_results[
            "DVA"
        ][
            "masks"
        ].astype(
            np.uint8
        ),
        reconstructed_displacement_mm=bayesian_results[
            "DVA"
        ][
            "fields_mm"
        ].astype(
            np.float32
        ),
        posterior_variance_mm2=bayesian_results[
            "DVA"
        ][
            "variance_mm2"
        ].astype(
            np.float32
        ),
    )

    # ---------------------------------------------------------------
    # Figures.
    # ---------------------------------------------------------------
    plot_temporal_results(
        comparison_tables,
        primary_table,
        cfg_bayes,
        figure_dir,
    )

    plot_method_summary(
        summary,
        figure_dir,
    )

    ablation_summary = plot_representation_ablation(
        {
            mode: bayesian_results[
                mode
            ][
                "table"
            ]
            for mode in bayesian_results
        },
        models,
        figure_dir,
    )

    ablation_summary.to_csv(
        table_dir
        / "bayesian_representation_ablation.csv",
        index=False,
    )

    plot_selected_overlays(
        case,
        frames,
        test_indices,
        comparison_masks,
        primary_table,
        cfg_base,
        figure_dir,
    )

    plot_reliability_and_student_t(
        primary_table,
        reliability,
        figure_dir,
    )

    # ---------------------------------------------------------------
    # Claim audit.
    # ---------------------------------------------------------------
    claim_audit = {
        "case_id": cfg_base.case_id,
        "physical_grid_mm": cfg_base.grid_mm,
        "reported_spatial_units": "millimetres",
        "reported_velocity_units": "millimetres_per_second",
        "reported_acceleration_units": "millimetres_per_second_squared",

        "fit_frames": [
            int(
                split[
                    "fit"
                ][
                    0
                ]
            ),
            int(
                split[
                    "fit"
                ][
                    -1
                ]
            ),
        ],

        "calibration_frames": [
            int(
                split[
                    "cal"
                ][
                    0
                ]
            ),
            int(
                split[
                    "cal"
                ][
                    -1
                ]
            ),
        ],

        "test_frames": [
            int(
                split[
                    "test"
                ][
                    0
                ]
            ),
            int(
                split[
                    "test"
                ][
                    -1
                ]
            ),
        ],

        "frozen_hs_alpha": field_cfg.frozen_alpha,
        "target_preserving_core_margin_mm": blend_params[
            "core_margin_mm"
        ],
        "target_preserving_taper_mm": blend_params[
            "taper_mm"
        ],

        "lambda1_s": lambda1_s,
        "lambda2_s2": lambda2_s2,

        "strict_common_rank_K": cfg_bayes.rank,
        "fit_only_common_K_99pct_energy": rank_rec[
            "common_K_99pct_energy"
        ],
        "K12_supported_for_all_representations": rank_rec[
            "old_K_supported_for_all_representations"
        ],

        "classical_POD_D_has_Kalman_update": False,
        "bayesian_representations": list(
            cfg_bayes.representations
        ),

        "Q_R_scale_selection_uses": "calibration innovations only",
        "student_t_fit_uses": "calibration innovations only",
        "student_t_active_in_state_update": True,
        "student_t_update_description": (
            "Approximate multivariate Student-t scale-mixture robust "
            "Kalman update with calibration-frozen nu and tau^2."
        ),

        "heldout_labels_used_for_model_fitting": False,
        "heldout_labels_used_for_qr_calibration": False,
        "heldout_labels_used_for_student_t_fit": False,
        "heldout_labels_used_for_rank_selection": False,

        "dense_ground_truth_EPE_claimed": False,
        "independent_latent_NEES_available": False,
        "report_NEES_as_independent_validation": False,

        "reliability_validated_against_heldout_tracking_failure": True,

        "frame_adaptive_uncertainty_supported": uncertainty_audit[
            "frame_adaptive_uncertainty_supported"
        ],

        "completed_representations": sorted(
            models.keys()
        ),
        "representation_failures": model_failures,

        "primary_representation": cfg_bayes.primary_representation,
    }

    (
        table_dir
        / "claim_audit.json"
    ).write_text(
        json.dumps(
            claim_audit,
            indent=2,
        ),
        encoding="utf-8",
    )

    protocol = {
        "base_config": asdict(
            cfg_base
        ),
        "field_config": asdict(
            field_cfg
        ),
        "bayesian_config": asdict(
            cfg_bayes
        ),
        "blend_parameters": blend_params,
        "rank_recommendation": rank_rec,
        "model_manifest": model_manifest,
    }

    (
        final_root
        / "final_protocol.json"
    ).write_text(
        json.dumps(
            protocol,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Create a compact manuscript numerical summary.
    primary_summary = summary[
        summary[
            "method"
        ] == "Bayesian DVA-POD"
    ].iloc[
        0
    ].to_dict()

    numerical_summary = {
        "case_id": cfg_base.case_id,
        "n_frames": int(
            case[
                "frames_raw"
            ].shape[
                0
            ]
        ),
        "fps": float(
            case[
                "fps"
            ]
        ),
        "fit_n": int(
            len(
                split[
                    "fit"
                ]
            )
        ),
        "calibration_n": int(
            len(
                split[
                    "cal"
                ]
            )
        ),
        "test_n": int(
            len(
                split[
                    "test"
                ]
            )
        ),
        "K": int(
            cfg_bayes.rank
        ),
        "lambda1_s": float(
            lambda1_s
        ),
        "lambda2_s2": float(
            lambda2_s2
        ),
        "primary_DVA": primary_summary,
        "reliability": reliability,
        "uncertainty": uncertainty_audit,
    }

    (
        table_dir
        / "manuscript_numerical_summary.json"
    ).write_text(
        json.dumps(
            numerical_summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------------
    # Package without the large cache directory.
    # ---------------------------------------------------------------
    archive_path = (
        final_root.parent
        / "trackrad_bayesian_triplet_pod_final_A_001.zip"
    )

    if archive_path.exists():
        archive_path.unlink()

    import zipfile

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:
        for path in final_root.rglob(
            "*"
        ):
            if not path.is_file():
                continue

            if "cache" in path.relative_to(
                final_root
            ).parts:
                continue

            zf.write(
                path,
                arcname=str(
                    path.relative_to(
                        final_root
                    )
                ),
            )

    return {
        "case": case,
        "split": split,
        "roi": roi,
        "frames": frames,
        "blend_params": blend_params,
        "fields_all": fields_all,
        "D_all_mm": D_all,
        "V_all_mm_per_s": V_all,
        "A_all_mm_per_s2": A_all,
        "lambda1_s": lambda1_s,
        "lambda2_s2": lambda2_s2,
        "rank_table": rank_table,
        "rank_recommendation": rank_rec,
        "bridge": bridge,
        "models": models,
        "bayesian_results": bayesian_results,
        "comparison_tables": comparison_tables,
        "comparison_masks": comparison_masks,
        "combined": combined,
        "summary": summary,
        "student_table": student_table,
        "reliability": reliability,
        "uncertainty_audit": uncertainty_audit,
        "claim_audit": claim_audit,
        "output_root": final_root,
        "zip_path": archive_path,
    }


# =====================================================================
# Generic self-tests
# =====================================================================

def run_self_tests():
    rng = np.random.default_rng(
        7
    )

    # POD exact low-rank recovery.
    T = 30
    D = 80
    K_true = 4

    temporal = rng.normal(
        size=(
            T,
            K_true,
        )
    )

    spatial = rng.normal(
        size=(
            D,
            K_true,
        )
    )

    Z = (
        temporal
        @ spatial.T
    )

    pod = fit_pod_snapshot(
        Z,
        K_true,
    )

    coeff = project_representation(
        Z,
        pod,
    )

    reconstructed = (
        np.asarray([
            reconstruct_representation(
                c,
                pod,
            )
            for c in coeff
        ])
    )

    rel_error = float(
        np.linalg.norm(
            Z
            - reconstructed
        )
        / np.linalg.norm(
            Z
        )
    )

    if rel_error > 1e-10:
        raise AssertionError(
            f"POD reconstruction test failed: {rel_error}"
        )

    # Student-t weight must downweight a sufficiently large innovation.
    cfg = BayesianConfig(
        rank=4
    )

    w_small = student_weight(
        B_raw=1.0,
        nu=10.0,
        tau2=1.0,
        K=4,
        cfg=cfg,
    )

    w_large = student_weight(
        B_raw=100.0,
        nu=10.0,
        tau2=1.0,
        K=4,
        cfg=cfg,
    )

    if not (
        w_large
        < w_small
    ):
        raise AssertionError(
            "Student-t robust weight does not downweight large innovations."
        )

    # Stable linear state test.
    A = np.array([
        [
            0.9,
            0.0,
        ],
        [
            0.0,
            0.8,
        ],
    ])

    obs = rng.normal(
        size=(
            8,
            2,
        )
    )

    student = {
        "nu": 10.0,
        "tau2": 1.0,
    }

    records = robust_student_filter_sequence(
        obs,
        A,
        0.01
        * np.eye(
            2
        ),
        0.05
        * np.eye(
            2
        ),
        student,
        np.zeros(
            2
        ),
        np.eye(
            2
        ),
        BayesianConfig(
            rank=2
        ),
    )

    if len(
        records
    ) != len(
        obs
    ):
        raise AssertionError(
            "Robust filter record count mismatch."
        )

    if not np.all(
        np.isfinite(
            records[
                -1
            ][
                "P"
            ]
        )
    ):
        raise AssertionError(
            "Robust filter covariance became non-finite."
        )

    return {
        "pod_exact_reconstruction": "PASS",
        "pod_relative_error": rel_error,
        "student_t_active_downweighting": "PASS",
        "student_weight_small_innovation": float(
            w_small
        ),
        "student_weight_large_innovation": float(
            w_large
        ),
        "robust_filter_stability": "PASS",
    }
