
from __future__ import annotations

import copy
import hashlib
import json
import math
import traceback
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2, spearmanr, wilcoxon

import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr
import trackrad_bayesian_triplet_pod_final as btp
import trackrad_dva_state_space_ablation as abl


# =============================================================================
# Protocol
# =============================================================================

@dataclass
class CohortV2Config:
    # Primary manuscript design: balanced across available TrackRAD case families.
    selection_mode: str = "balanced_family"  # balanced_family | all_eligible | fixed_n
    case_families: tuple = ("A", "B", "C", "X")
    cases_per_family: int = 6
    cohort_size: int | None = None
    selection_seed: int = 20260811

    # Development case is excluded from confirmatory cohort.
    exclude_case_ids: tuple = ("A_001",)

    # Sequence feasibility derived from the retained rank and split sizes.
    # For K=12:
    #   fit >= K+3  -> at least 15 fitting frames
    #   cal >= 6    -> non-degenerate Q/R scale calibration
    #   test >= 10  -> meaningful held-out sequence
    min_fit_extra_over_K: int = 3
    min_calibration_frames: int = 6
    min_test_frames: int = 10

    # Strict production rank.
    strict_rank_K: int = 12

    # Patient-specific UNSUPERVISED alpha selection.
    use_unsupervised_alpha_selection: bool = True

    # Patient is the unit of inference.
    patient_bootstrap_replicates: int = 10000
    patient_bootstrap_seed: int = 20260811

    # Evaluation-only high-motion stratum.
    high_motion_quantile: float = 0.75

    # Resume / output.
    resume_completed_cases: bool = True
    figure_dpi: int = 500


MAIN_METHODS = (
    "Validated target-preserving OF",
    "Classical POD",
    "Enriched Triplet-POD",
    "Bayesian Triplet-POD (Gaussian)",
)

GAUSSIAN_MODES = (
    "D",
    "DV",
    "DA",
    "DVA",
)


class CohortCaseError(RuntimeError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


# =============================================================================
# Generic helpers
# =============================================================================

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def case_family(case_id):
    return str(case_id).split("_", 1)[0]


def save_figure(fig, output_dir, stem, dpi=500):
    output_dir = ensure_dir(output_dir)
    paths = {}

    for ext in ("png", "pdf", "tiff"):
        path = output_dir / f"{stem}.{ext}"
        kwargs = {
            "bbox_inches": "tight",
            "facecolor": "white",
        }
        if ext != "pdf":
            kwargs["dpi"] = dpi

        fig.savefig(path, **kwargs)
        paths[ext] = str(path)

    plt.close(fig)
    return paths


def protocol_fingerprint(cfg_base, field_cfg, bayes_cfg, cohort_cfg):
    payload = {
        "fit_fraction": float(cfg_base.fit_fraction),
        "calibration_fraction": float(cfg_base.calibration_fraction),
        "grid_mm": float(cfg_base.grid_mm),
        "roi_margin_mm": float(cfg_base.roi_margin_mm),
        "intensity_low_percentile": float(cfg_base.intensity_low_percentile),
        "intensity_high_percentile": float(cfg_base.intensity_high_percentile),
        "hs_alpha_candidates": list(cfg_base.hs_alpha_candidates),
        "n_fit_frames_for_alpha": int(cfg_base.n_fit_frames_for_alpha),
        "hs_iterations": int(cfg_base.hs_iterations),
        "pyramid_levels": int(cfg_base.pyramid_levels),
        "pyramid_scale": float(cfg_base.pyramid_scale),
        "warps_per_level": int(cfg_base.warps_per_level),
        "beta": float(field_cfg.frozen_beta),
        "derivative_window": int(field_cfg.derivative_window),
        "derivative_polyorder": int(field_cfg.derivative_polyorder),
        "rank_K": int(bayes_cfg.rank),
        "ridge": float(bayes_cfg.ridge),
        "q_scales": list(bayes_cfg.q_scales),
        "r_scales": list(bayes_cfg.r_scales),
        "alpha_gate": float(bayes_cfg.alpha_gate),
        "cohort_config": asdict(cohort_cfg),
    }

    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


# =============================================================================
# Principled sequence-length criterion
# =============================================================================

def minimum_split_requirements(cohort_cfg):
    K = int(cohort_cfg.strict_rank_K)

    return {
        "min_fit_frames": int(
            K + cohort_cfg.min_fit_extra_over_K
        ),
        "min_calibration_frames": int(
            cohort_cfg.min_calibration_frames
        ),
        "min_test_frames": int(
            cohort_cfg.min_test_frames
        ),
    }


def minimum_sequence_length(
    fit_fraction,
    calibration_fraction,
    cohort_cfg,
    search_limit=1000,
):
    req = minimum_split_requirements(cohort_cfg)

    for T in range(4, int(search_limit) + 1):
        try:
            split = tro.chronological_split(
                T,
                fit_fraction,
                calibration_fraction,
            )
        except Exception:
            continue

        if (
            len(split["fit"]) >= req["min_fit_frames"]
            and len(split["cal"]) >= req["min_calibration_frames"]
            and len(split["test"]) >= req["min_test_frames"]
        ):
            return int(T)

    raise RuntimeError(
        "Could not derive a feasible minimum sequence length."
    )


def split_is_feasible(T, cfg_base, cohort_cfg):
    try:
        split = tro.chronological_split(
            int(T),
            cfg_base.fit_fraction,
            cfg_base.calibration_fraction,
        )
    except Exception as exc:
        return False, None, f"invalid_split:{exc}"

    req = minimum_split_requirements(cohort_cfg)

    failures = []

    if len(split["fit"]) < req["min_fit_frames"]:
        failures.append("fit_too_short")

    if len(split["cal"]) < req["min_calibration_frames"]:
        failures.append("calibration_too_short")

    if len(split["test"]) < req["min_test_frames"]:
        failures.append("test_too_short")

    return (
        len(failures) == 0,
        split,
        ",".join(failures),
    )


# =============================================================================
# Discovery / eligibility / predeclared selection
# =============================================================================

def discover_case_ids(data_root):
    root = Path(data_root)
    ids = set()

    for path in root.rglob("*_frames.mha"):
        name = path.name

        if name.endswith("_frames.mha"):
            case_id = name[:-len("_frames.mha")]

            if case_id:
                ids.add(case_id)

    return sorted(ids)


def screen_eligibility(
    data_root,
    cfg_base_template,
    cohort_cfg,
):
    discovered = discover_case_ids(data_root)
    derived_min_T = minimum_sequence_length(
        cfg_base_template.fit_fraction,
        cfg_base_template.calibration_fraction,
        cohort_cfg,
    )

    rows = []

    for case_id in discovered:
        cfg = copy.deepcopy(cfg_base_template)
        cfg.data_root = str(data_root)
        cfg.case_id = case_id

        row = {
            "case_id": case_id,
            "case_family": case_family(case_id),
            "discovered": True,
            "excluded_development_case": bool(
                case_id in set(cohort_cfg.exclude_case_ids)
            ),
            "derived_minimum_sequence_length": derived_min_T,
            "eligible_data": False,
            "selection_eligible": False,
            "reason": "",
        }

        try:
            case = tro.load_case(cfg)

            T = int(case["frames_raw"].shape[0])
            labels = case["labels_eval_only"]
            first = case["first_label"]

            feasible, split, split_reason = split_is_feasible(
                T,
                cfg,
                cohort_cfg,
            )

            row.update({
                "n_frames": T,
                "fps": float(case["fps"]),
                "first_target_area_mm2": float(
                    np.sum(first)
                    * cfg.grid_mm
                    * cfg.grid_mm
                ),
                "label_time_length": int(labels.shape[0]),
                "fit_n": int(len(split["fit"])) if split is not None else np.nan,
                "calibration_n": int(len(split["cal"])) if split is not None else np.nan,
                "test_n": int(len(split["test"])) if split is not None else np.nan,
                "calibration_frames_less_than_K": bool(
                    split is not None
                    and len(split["cal"]) < cohort_cfg.strict_rank_K
                ),
            })

            checks = {
                "split_feasible": feasible,
                "labels_cover_sequence": int(labels.shape[0]) >= T,
                "reference_target_nonempty": bool(np.any(first)),
                "fps_valid": (
                    np.isfinite(case["fps"])
                    and float(case["fps"]) > 0
                ),
            }

            failed = [
                name
                for name, passed in checks.items()
                if not passed
            ]

            if not feasible and split_reason:
                failed.append(split_reason)

            row["eligible_data"] = bool(len(failed) == 0)

            if failed:
                row["reason"] = (
                    "data_eligibility_failed:"
                    + ",".join(failed)
                )
            elif row["excluded_development_case"]:
                row["reason"] = "excluded_development_case"
            else:
                row["selection_eligible"] = True
                row["reason"] = "eligible"

        except Exception as exc:
            row["reason"] = (
                "load_failure:"
                + repr(exc)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def select_cohort(eligibility, cohort_cfg):
    eligible = (
        eligibility.loc[
            eligibility["selection_eligible"].fillna(False)
        ]
        .copy()
        .sort_values("case_id")
    )

    mode = cohort_cfg.selection_mode.lower()

    if mode == "all_eligible":
        return eligible["case_id"].tolist()

    if mode == "fixed_n":
        if cohort_cfg.cohort_size is None:
            raise ValueError(
                "fixed_n selection requires cohort_size."
            )

        ids = eligible["case_id"].to_numpy(dtype=object)

        if cohort_cfg.cohort_size > len(ids):
            raise ValueError(
                "Requested cohort_size exceeds eligible cases."
            )

        rng = np.random.default_rng(
            cohort_cfg.selection_seed
        )

        return sorted(
            rng.choice(
                ids,
                size=int(cohort_cfg.cohort_size),
                replace=False,
            ).tolist()
        )

    if mode == "balanced_family":
        rng = np.random.default_rng(
            cohort_cfg.selection_seed
        )

        selected = []

        for family in cohort_cfg.case_families:
            ids = (
                eligible.loc[
                    eligible["case_family"] == family,
                    "case_id",
                ]
                .sort_values()
                .to_numpy(dtype=object)
            )

            n = int(cohort_cfg.cases_per_family)

            if len(ids) < n:
                raise ValueError(
                    f"Family {family!r} has only {len(ids)} eligible "
                    f"cases but cases_per_family={n}."
                )

            chosen = sorted(
                rng.choice(
                    ids,
                    size=n,
                    replace=False,
                ).tolist()
            )

            selected.extend(chosen)

        return sorted(selected)

    raise ValueError(
        f"Unknown selection_mode={cohort_cfg.selection_mode!r}"
    )


# =============================================================================
# Gaussian-only state-space model
# =============================================================================

def fit_gaussian_representation_model(
    mode,
    Z_fit,
    Z_cal,
    flow_shape,
    cfg_bayes,
):
    pod = btp.fit_pod_snapshot(
        Z_fit,
        cfg_bayes.rank,
    )

    y_fit = btp.project_representation(
        Z_fit,
        pod,
    )

    y_cal = btp.project_representation(
        Z_cal,
        pod,
    )

    latent_fit = btp.smooth_latent_proxy(
        y_fit
    )

    A = btp.fit_transition_ridge(
        latent_fit,
        cfg_bayes.ridge,
    )

    Q_base, R_base = btp.fit_qr_bases(
        y_fit,
        latent_fit,
        A,
        cfg_bayes.covariance_floor,
    )

    m0 = latent_fit[-1].copy()

    observation_residual = (
        y_fit
        - latent_fit
    )

    P0 = btp.floor_covariance(
        np.cov(
            observation_residual,
            rowvar=False,
        ),
        cfg_bayes.covariance_floor,
    )

    calibration, grid = btp.calibrate_qr_scales(
        y_cal,
        A,
        Q_base,
        R_base,
        m0,
        P0,
        cfg_bayes,
    )

    residual_variance_mm2 = (
        btp.fit_displacement_residual_variance_mm2(
            Z_fit,
            pod,
            flow_shape,
        )
    )

    return {
        "mode": mode,
        "pod": pod,
        "A": A,
        "Q": calibration["Q"],
        "R": calibration["R"],
        "Q_base": Q_base,
        "R_base": R_base,
        "sQ": calibration["sQ"],
        "sR": calibration["sR"],
        "calibration_grid": grid,
        "gaussian_calibration": calibration,
        "flow_shape": flow_shape,
        "residual_variance_mm2": residual_variance_mm2,
    }


def gaussian_nis_inflation(model, K):
    records = model["gaussian_calibration"]["records"]

    values = np.asarray([
        btp.mahalanobis_sq(
            rec["innovation"],
            rec["S"],
        )
        for rec in records
    ], dtype=float)

    if len(values) == 0:
        raise CohortCaseError(
            "gaussian_calibration",
            "No Gaussian calibration records.",
        )

    if not np.all(np.isfinite(values)):
        raise CohortCaseError(
            "gaussian_calibration",
            "Non-finite Gaussian calibration NIS.",
        )

    return max(
        float(np.mean(values) / K),
        1e-12,
    )


def gaussian_test_filter(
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
    K = int(cfg_bayes.rank)
    I = np.eye(K)

    cal_last = model["gaussian_calibration"]["records"][-1]
    m = cal_last["m"].copy()
    P = cal_last["P"].copy()

    y_test = btp.project_representation(
        Z_test,
        model["pod"],
    )

    c_nis = gaussian_nis_inflation(
        model,
        K,
    )

    threshold = float(
        chi2.ppf(
            1.0 - cfg_bayes.alpha_gate,
            K,
        )
    )

    masks = []
    fields = []
    rows = []

    reference = case["first_label"]

    for j, frame_idx in enumerate(test_indices):
        y = y_test[j]

        m_pred = model["A"] @ m

        P_pred = btp.floor_covariance(
            model["A"]
            @ P
            @ model["A"].T
            + model["Q"],
            cfg_bayes.covariance_floor,
        )

        innovation = y - m_pred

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

        m = m_pred + gain @ innovation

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

        truth = case["labels_eval_only"][int(frame_idx)]

        B_cal = float(
            B_raw
            / c_nis
        )

        rows.append({
            "method": f"Gaussian {mode}",
            "mode": mode,
            "frame": int(frame_idx),
            "time_s": float(frame_idx / case["fps"]),
            "dice": tro.dice_score(pred, truth),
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
            "innovation_statistic_raw": float(B_raw),
            "gaussian_nis_inflation": float(c_nis),
            "nis_calibrated": B_cal,
            "nis_over_K": float(B_cal / K),
            "nis_threshold": threshold,
            "nis_normalized": float(B_cal / threshold),
            "nis_warning": bool(B_cal > threshold),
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

    return {
        "table": pd.DataFrame(rows),
        "masks": np.asarray(masks),
        "fields_mm": np.asarray(fields),
        "nis_inflation": float(c_nis),
        "nis_threshold": threshold,
    }


# =============================================================================
# Rank / retained-energy audit
# =============================================================================

def augment_rank_table_with_retained_energy(
    case_id,
    family,
    rank_table,
    spectra,
    K,
):
    out = rank_table.copy()
    out.insert(0, "case_id", case_id)
    out.insert(1, "case_family", family)

    retained = []

    for _, row in out.iterrows():
        mode = row["mode"]
        sp = spectra[mode]

        if (
            row["old_K_supported"]
            and len(sp["cumulative_energy"]) >= K
        ):
            retained.append(
                float(
                    sp["cumulative_energy"][K - 1]
                )
            )
        else:
            retained.append(np.nan)

    out[f"energy_retained_at_K{K}"] = retained
    out[f"energy_lost_at_K{K}"] = (
        1.0
        - out[f"energy_retained_at_K{K}"]
    )

    return out


# =============================================================================
# Per-case metrics
# =============================================================================

def summarize_frame_table(
    case_id,
    family,
    method,
    table,
    high_motion_quantile,
):
    motion_threshold = float(
        table[
            "manual_displacement_amplitude_mm"
        ].quantile(
            high_motion_quantile
        )
    )

    high = (
        table[
            "manual_displacement_amplitude_mm"
        ]
        >= motion_threshold
    )

    return {
        "case_id": case_id,
        "case_family": family,
        "method": method,
        "n_test_frames": int(len(table)),
        "mean_dice": float(table["dice"].mean()),
        "median_dice": float(table["dice"].median()),
        "mean_hd95_mm": float(table["hd95_mm"].mean()),
        "median_hd95_mm": float(table["hd95_mm"].median()),
        "median_masd_mm": float(table["masd_mm"].median()),
        "mean_center_distance_mm": float(
            table["center_distance_mm"].mean()
        ),
        "median_center_distance_mm": float(
            table["center_distance_mm"].median()
        ),
        "manual_motion_q75_mm": motion_threshold,
        "high_motion_mean_dice": float(
            table.loc[high, "dice"].mean()
        ),
        "high_motion_median_center_distance_mm": float(
            table.loc[
                high,
                "center_distance_mm",
            ].median()
        ),
    }


def reliability_summary(
    case_id,
    family,
    table,
    high_motion_quantile,
):
    dice_loss = 1.0 - table["dice"].to_numpy()
    cd = table["center_distance_mm"].to_numpy()
    nis = table["nis_calibrated"].to_numpy()
    posterior_sd = (
        table[
            "mean_posterior_displacement_sd_mm"
        ].to_numpy()
    )

    rho_dice = spearmanr(
        nis,
        dice_loss,
    )

    rho_cd = spearmanr(
        nis,
        cd,
    )

    rho_sd_dice = spearmanr(
        posterior_sd,
        dice_loss,
    )

    motion_threshold = float(
        table[
            "manual_displacement_amplitude_mm"
        ].quantile(
            high_motion_quantile
        )
    )

    high = (
        table[
            "manual_displacement_amplitude_mm"
        ].to_numpy()
        >= motion_threshold
    )

    warning = table[
        "nis_warning"
    ].to_numpy(dtype=bool)

    def safe_mean(values, mask):
        if np.sum(mask) == 0:
            return np.nan
        return float(np.mean(values[mask]))

    return {
        "case_id": case_id,
        "case_family": family,
        "n_test_frames": int(len(table)),
        "mean_test_nis_over_K": float(
            table["nis_over_K"].mean()
        ),
        "median_test_nis_over_K": float(
            table["nis_over_K"].median()
        ),
        "warning_rate": float(np.mean(warning)),
        "rho_nis_vs_dice_loss": float(
            rho_dice.statistic
        ),
        "rho_nis_vs_dice_loss_p": float(
            rho_dice.pvalue
        ),
        "rho_nis_vs_center_distance": float(
            rho_cd.statistic
        ),
        "rho_nis_vs_center_distance_p": float(
            rho_cd.pvalue
        ),
        "rho_posterior_sd_vs_dice_loss": float(
            rho_sd_dice.statistic
        ),
        "high_motion_threshold_mm": motion_threshold,
        "high_motion_warning_rate": safe_mean(
            warning.astype(float),
            high,
        ),
        "remaining_motion_warning_rate": safe_mean(
            warning.astype(float),
            ~high,
        ),
    }


# =============================================================================
# Checkpoint loader
# =============================================================================

def _load_completed_case(case_dir, fingerprint):
    success_path = case_dir / "SUCCESS.json"

    if not success_path.exists():
        return None

    success = json.loads(
        success_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        success.get("protocol_fingerprint")
        != fingerprint
    ):
        return None

    paths = {
        "method_summary": case_dir / "method_summary.csv",
        "reliability": case_dir / "reliability_summary.csv",
        "rank": case_dir / "rank_audit.csv",
        "framewise_main": case_dir / "framewise_main_methods.csv",
        "framewise_gaussian": case_dir / "framewise_gaussian_modes.csv",
        "calibration": case_dir / "gaussian_calibration_parameters.csv",
        "field_audit": case_dir / "field_audit.csv",
        "alpha_summary": case_dir / "alpha_selection_summary.csv",
        "alpha_selected": case_dir / "selected_alpha.json",
    }

    if not all(path.exists() for path in paths.values()):
        return None

    return {
        "method_summary": pd.read_csv(paths["method_summary"]),
        "reliability": pd.read_csv(paths["reliability"]),
        "rank": pd.read_csv(paths["rank"]),
        "framewise_main": pd.read_csv(paths["framewise_main"]),
        "framewise_gaussian": pd.read_csv(paths["framewise_gaussian"]),
        "calibration": pd.read_csv(paths["calibration"]),
        "field_audit": pd.read_csv(paths["field_audit"]),
        "alpha_summary": pd.read_csv(paths["alpha_summary"]),
        "alpha_selected": json.loads(
            paths["alpha_selected"].read_text(
                encoding="utf-8"
            )
        ),
        "success": success,
        "resumed": True,
    }


# =============================================================================
# Run one case
# =============================================================================

def run_case(
    case_id,
    cfg_base_template,
    field_cfg_template,
    bayes_cfg_template,
    cohort_cfg,
    cases_root,
    fingerprint,
):
    family = case_family(case_id)

    case_dir = ensure_dir(
        Path(cases_root)
        / case_id
    )

    if cohort_cfg.resume_completed_cases:
        resumed = _load_completed_case(
            case_dir,
            fingerprint,
        )

        if resumed is not None:
            print(
                f"[{case_id}] resumed completed result."
            )
            return resumed

    cfg_base = copy.deepcopy(
        cfg_base_template
    )

    field_cfg = copy.deepcopy(
        field_cfg_template
    )

    cfg_bayes = copy.deepcopy(
        bayes_cfg_template
    )

    cfg_base.case_id = case_id
    cfg_base.output_root = str(case_dir)

    cfg_bayes.rank = int(
        cohort_cfg.strict_rank_K
    )

    field_cfg.old_K = int(
        cohort_cfg.strict_rank_K
    )

    cache_dir = ensure_dir(
        case_dir / "cache"
    )

    try:
        print(
            f"\n[{case_id}] loading..."
        )

        case = tro.load_case(
            cfg_base
        )

        T = int(
            case["frames_raw"].shape[0]
        )

        feasible, split, split_reason = split_is_feasible(
            T,
            cfg_base,
            cohort_cfg,
        )

        if not feasible:
            raise CohortCaseError(
                "sequence_feasibility",
                split_reason,
            )

        roi = tro.roi_from_reference_mask(
            case["first_label"],
            cfg_base.roi_margin_mm,
            cfg_base.grid_mm,
        )

        intensity_transform = (
            tro.fit_frozen_intensity_transform(
                case["frames_raw"],
                split["fit"],
                roi,
                cfg_base.intensity_low_percentile,
                cfg_base.intensity_high_percentile,
            )
        )

        frames = (
            tro.apply_frozen_intensity_transform(
                case["frames_raw"],
                intensity_transform,
            )
        )

        frames_roi = frames[
            :,
            roi[0],
            roi[1],
        ]

        reference = frames_roi[
            cfg_base.reference_frame_index
        ]

        reference_mask_roi = (
            case["first_label"][roi]
        )

        reference_sdf_mm = tro.signed_distance_mm(
            reference_mask_roi,
            cfg_base.grid_mm,
        )

        blend_params = tpr.blend_parameters(
            reference_mask_roi,
            cfg_base.grid_mm,
            field_cfg,
        )

        # -------------------------------------------------------------
        # Patient-specific UNSUPERVISED alpha selection.
        # Uses reference + fit images only.
        # -------------------------------------------------------------
        print(
            f"[{case_id}] unsupervised alpha selection..."
        )

        try:
            (
                selected_alpha,
                alpha_summary,
                alpha_synthetic,
                alpha_fit,
                alpha_fit_sample,
            ) = tro.select_alpha(
                reference,
                reference_mask_roi,
                frames_roi,
                split,
                cache_dir,
                cfg_base,
            )
        except Exception as exc:
            raise CohortCaseError(
                "alpha_selection",
                str(exc),
            ) from exc

        alpha_summary = alpha_summary.copy()
        alpha_summary.insert(
            0,
            "case_id",
            case_id,
        )
        alpha_summary.insert(
            1,
            "case_family",
            family,
        )

        alpha_summary.to_csv(
            case_dir
            / "alpha_selection_summary.csv",
            index=False,
        )

        alpha_synthetic.to_csv(
            case_dir
            / "alpha_selection_synthetic_tests.csv",
            index=False,
        )

        alpha_fit.to_csv(
            case_dir
            / "alpha_selection_fit_audit.csv",
            index=False,
        )

        selected_alpha_record = {
            "case_id": case_id,
            "case_family": family,
            "selected_alpha": float(
                selected_alpha
            ),
            "fit_sample_frames": [
                int(x)
                for x
                in alpha_fit_sample
            ],
            "heldout_labels_used_for_alpha_selection": False,
        }

        (
            case_dir
            / "selected_alpha.json"
        ).write_text(
            json.dumps(
                selected_alpha_record,
                indent=2,
            ),
            encoding="utf-8",
        )

        # -------------------------------------------------------------
        # Compute FIT fields first, using a shared cache stage.
        # This lets us audit K=12 before spending time on held-out flow.
        # Full all-frame computation later reuses these cached fit flows.
        # -------------------------------------------------------------
        print(
            f"[{case_id}] fit-only rank audit at alpha={selected_alpha:g}..."
        )

        shared_stage = "selected_alpha_shared"

        fit_fields = tpr.compute_fields(
            case,
            frames_roi,
            split["fit"],
            selected_alpha,
            reference_mask_roi,
            blend_params,
            cache_dir,
            cfg_base,
            shared_stage,
        )

        D_fit = fit_fields["D_tp_mm"]

        V_fit, A_fit = tpr.causal_derivatives(
            D_fit,
            case["dt_s"],
            field_cfg.derivative_window,
            field_cfg.derivative_polyorder,
        )

        lambda1_s, lambda2_s2 = tpr.triplet_weights(
            D_fit,
            V_fit,
            A_fit,
        )

        rank_table, spectra, rank_rec = tpr.rank_audit(
            D_fit,
            V_fit,
            A_fit,
            lambda1_s,
            lambda2_s2,
            field_cfg,
        )

        rank_table = augment_rank_table_with_retained_energy(
            case_id,
            family,
            rank_table,
            spectra,
            cfg_bayes.rank,
        )

        rank_table.to_csv(
            case_dir
            / "rank_audit.csv",
            index=False,
        )

        if not bool(
            rank_rec[
                "old_K_supported_for_all_representations"
            ]
        ):
            raise CohortCaseError(
                "rank_support",
                (
                    f"K={cfg_bayes.rank} unsupported; "
                    f"minimum available rank="
                    f"{rank_rec['minimum_available_rank_across_representations']}."
                ),
            )

        # -------------------------------------------------------------
        # Complete physical fields for all frames.
        # FIT frames are reused from the shared cache.
        # -------------------------------------------------------------
        print(
            f"[{case_id}] completing target-preserving fields..."
        )

        all_indices = np.arange(
            T,
            dtype=int,
        )

        fields = tpr.compute_fields(
            case,
            frames_roi,
            all_indices,
            selected_alpha,
            reference_mask_roi,
            blend_params,
            cache_dir,
            cfg_base,
            shared_stage,
        )

        D_all = fields["D_tp_mm"]

        V_all, A_all = tpr.causal_derivatives(
            D_all,
            case["dt_s"],
            field_cfg.derivative_window,
            field_cfg.derivative_polyorder,
        )

        # IMPORTANT: lambda remains fit-only.
        lambda1_s, lambda2_s2 = tpr.triplet_weights(
            D_all[split["fit"]],
            V_all[split["fit"]],
            A_all[split["fit"]],
        )

        flow_shape = D_all.shape[1:]

        Z_all = {}
        models = {}
        calibration_rows = []

        for mode in GAUSSIAN_MODES:
            print(
                f"[{case_id}] fitting Gaussian {mode}, K={cfg_bayes.rank}..."
            )

            Z = tpr.representation_matrix(
                D_all,
                V_all,
                A_all,
                lambda1_s,
                lambda2_s2,
                mode,
            )

            Z_all[mode] = Z

            model = fit_gaussian_representation_model(
                mode,
                Z[split["fit"]],
                Z[split["cal"]],
                flow_shape,
                cfg_bayes,
            )

            models[mode] = model

            cal_records = (
                model[
                    "gaussian_calibration"
                ][
                    "records"
                ]
            )

            raw_cal_nis = np.asarray([
                btp.mahalanobis_sq(
                    rec["innovation"],
                    rec["S"],
                )
                for rec
                in cal_records
            ], dtype=float)

            calibration_rows.append({
                "case_id": case_id,
                "case_family": family,
                "mode": mode,
                "K": int(cfg_bayes.rank),
                "fit_n": int(
                    len(split["fit"])
                ),
                "calibration_n": int(
                    len(split["cal"])
                ),
                "test_n": int(
                    len(split["test"])
                ),
                "calibration_frames_less_than_K": bool(
                    len(split["cal"])
                    < cfg_bayes.rank
                ),
                "sQ": float(
                    model["sQ"]
                ),
                "sR": float(
                    model["sR"]
                ),
                "raw_calibration_mean_nis_over_K": float(
                    np.mean(raw_cal_nis)
                    / cfg_bayes.rank
                ),
                "gaussian_nis_inflation": float(
                    gaussian_nis_inflation(
                        model,
                        cfg_bayes.rank,
                    )
                ),
            })

            model[
                "calibration_grid"
            ].to_csv(
                case_dir
                / f"calibration_grid_{mode}.csv",
                index=False,
            )

        test_indices = np.asarray(
            split["test"],
            dtype=int,
        )

        full_shape = case["first_label"].shape

        # -------------------------------------------------------------
        # Controlled comparison
        # -------------------------------------------------------------
        direct_of_masks = btp.direct_target_preserving_masks(
            D_all[test_indices],
            reference_sdf_mm,
            full_shape,
            roi,
            cfg_base.grid_mm,
        )

        classical = btp.classical_pod_D_masks(
            D_all[test_indices],
            models["D"]["pod"],
            flow_shape,
            reference_sdf_mm,
            full_shape,
            roi,
            cfg_base.grid_mm,
        )

        enriched = abl.dva_projection_without_filter(
            Z_all["DVA"][test_indices],
            models["DVA"],
            reference_sdf_mm,
            full_shape,
            roi,
            cfg_base,
        )

        gaussian_modes = {}

        for mode in GAUSSIAN_MODES:
            gaussian_modes[mode] = gaussian_test_filter(
                mode,
                Z_all[mode][test_indices],
                models[mode],
                case,
                test_indices,
                reference_sdf_mm,
                full_shape,
                roi,
                cfg_base,
                cfg_bayes,
            )

        main_tables = {
            "Validated target-preserving OF": btp.evaluate_mask_sequence(
                "Validated target-preserving OF",
                direct_of_masks,
                case,
                test_indices,
                cfg_base,
            ),
            "Classical POD": btp.evaluate_mask_sequence(
                "Classical POD",
                classical["masks"],
                case,
                test_indices,
                cfg_base,
            ),
            "Enriched Triplet-POD": btp.evaluate_mask_sequence(
                "Enriched Triplet-POD",
                enriched["masks"],
                case,
                test_indices,
                cfg_base,
            ),
            "Bayesian Triplet-POD (Gaussian)": (
                gaussian_modes["DVA"]["table"]
                .copy()
                .assign(
                    method="Bayesian Triplet-POD (Gaussian)"
                )
            ),
        }

        for method, table in main_tables.items():
            if not np.array_equal(
                table["frame"].to_numpy(dtype=int),
                test_indices,
            ):
                raise CohortCaseError(
                    "frame_alignment",
                    f"Frame mismatch in {method}.",
                )

        framewise_main = pd.concat(
            [
                table.assign(
                    case_id=case_id,
                    case_family=family,
                )
                for table
                in main_tables.values()
            ],
            ignore_index=True,
            sort=False,
        )

        framewise_gaussian = pd.concat(
            [
                gaussian_modes[
                    mode
                ][
                    "table"
                ].assign(
                    case_id=case_id,
                    case_family=family,
                )
                for mode
                in GAUSSIAN_MODES
            ],
            ignore_index=True,
            sort=False,
        )

        method_summary_rows = []

        for method, table in main_tables.items():
            method_summary_rows.append(
                summarize_frame_table(
                    case_id,
                    family,
                    method,
                    table,
                    cohort_cfg.high_motion_quantile,
                )
            )

        for mode in GAUSSIAN_MODES:
            method_summary_rows.append(
                summarize_frame_table(
                    case_id,
                    family,
                    f"Gaussian {mode}",
                    gaussian_modes[mode]["table"],
                    cohort_cfg.high_motion_quantile,
                )
            )

        method_summary = pd.DataFrame(
            method_summary_rows
        )

        reliability = pd.DataFrame([
            reliability_summary(
                case_id,
                family,
                gaussian_modes["DVA"]["table"],
                cohort_cfg.high_motion_quantile,
            )
        ])

        calibration = pd.DataFrame(
            calibration_rows
        )

        diagnostics = fields[
            "diagnostics"
        ].copy()

        field_audit = pd.DataFrame([{
            "case_id": case_id,
            "case_family": family,
            "selected_alpha": float(
                selected_alpha
            ),
            "max_fold_fraction": float(
                diagnostics["fold_fraction"].max()
            ),
            "max_extreme_fraction": float(
                diagnostics["extreme_fraction"].max()
            ),
            "median_abs_log_jacobian": float(
                diagnostics[
                    "median_abs_log_jacobian"
                ].median()
            ),
        }])

        # -------------------------------------------------------------
        # Save checkpoint
        # -------------------------------------------------------------
        method_summary.to_csv(
            case_dir
            / "method_summary.csv",
            index=False,
        )

        reliability.to_csv(
            case_dir
            / "reliability_summary.csv",
            index=False,
        )

        framewise_main.to_csv(
            case_dir
            / "framewise_main_methods.csv",
            index=False,
        )

        framewise_gaussian.to_csv(
            case_dir
            / "framewise_gaussian_modes.csv",
            index=False,
        )

        calibration.to_csv(
            case_dir
            / "gaussian_calibration_parameters.csv",
            index=False,
        )

        field_audit.to_csv(
            case_dir
            / "field_audit.csv",
            index=False,
        )

        success = {
            "case_id": case_id,
            "case_family": family,
            "protocol_fingerprint": fingerprint,
            "n_frames": T,
            "fit_n": int(len(split["fit"])),
            "calibration_n": int(len(split["cal"])),
            "test_n": int(len(split["test"])),
            "fps": float(case["fps"]),
            "grid_mm": float(cfg_base.grid_mm),
            "selected_alpha": float(selected_alpha),
            "beta": float(field_cfg.frozen_beta),
            "K": int(cfg_bayes.rank),
            "lambda1_s": float(lambda1_s),
            "lambda2_s2": float(lambda2_s2),
            "K_supported_all_representations": True,
            "student_t_used_online": False,
            "heldout_labels_used_for_alpha_selection": False,
            "heldout_labels_used_for_fitting_or_calibration": False,
        }

        (
            case_dir
            / "SUCCESS.json"
        ).write_text(
            json.dumps(
                success,
                indent=2,
            ),
            encoding="utf-8",
        )

        return {
            "method_summary": method_summary,
            "reliability": reliability,
            "rank": rank_table,
            "framewise_main": framewise_main,
            "framewise_gaussian": framewise_gaussian,
            "calibration": calibration,
            "field_audit": field_audit,
            "alpha_summary": alpha_summary,
            "alpha_selected": selected_alpha_record,
            "success": success,
            "resumed": False,
        }

    except CohortCaseError:
        raise

    except Exception as exc:
        raise CohortCaseError(
            "unexpected",
            repr(exc),
        ) from exc


# =============================================================================
# Patient-level inference
# =============================================================================

def bootstrap_statistic(
    values,
    *,
    statistic="median",
    replicates=10000,
    seed=20260811,
):
    x = np.asarray(
        values,
        dtype=float,
    )

    x = x[np.isfinite(x)]

    if len(x) == 0:
        return {
            "estimate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_patients": 0,
        }

    if statistic == "median":
        fn = np.median
    elif statistic == "mean":
        fn = np.mean
    else:
        raise ValueError(statistic)

    estimate = float(fn(x))

    if len(x) == 1:
        return {
            "estimate": estimate,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_patients": 1,
        }

    rng = np.random.default_rng(seed)

    idx = rng.integers(
        0,
        len(x),
        size=(int(replicates), len(x)),
    )

    reps = fn(
        x[idx],
        axis=1,
    )

    return {
        "estimate": estimate,
        "ci_low": float(
            np.quantile(reps, 0.025)
        ),
        "ci_high": float(
            np.quantile(reps, 0.975)
        ),
        "n_patients": int(len(x)),
    }


def holm_adjust(p_values):
    p = np.asarray(
        p_values,
        dtype=float,
    )

    out = np.full_like(
        p,
        np.nan,
    )

    finite = np.where(
        np.isfinite(p)
    )[0]

    if len(finite) == 0:
        return out

    order = finite[
        np.argsort(
            p[finite]
        )
    ]

    m = len(order)
    running = 0.0

    for rank, idx in enumerate(order):
        adjusted = min(
            1.0,
            (m - rank)
            * p[idx],
        )

        running = max(
            running,
            adjusted,
        )

        out[idx] = running

    return out


def cohort_method_summary(
    per_case,
    cohort_cfg,
):
    metrics = [
        "mean_dice",
        "median_dice",
        "median_hd95_mm",
        "median_masd_mm",
        "median_center_distance_mm",
        "high_motion_mean_dice",
    ]

    rows = []

    for method, group in per_case.groupby(
        "method"
    ):
        row = {
            "method": method,
            "n_patients": int(
                group["case_id"].nunique()
            ),
        }

        for metric in metrics:
            bs = bootstrap_statistic(
                group[metric].to_numpy(),
                statistic="median",
                replicates=cohort_cfg.patient_bootstrap_replicates,
                seed=(
                    cohort_cfg.patient_bootstrap_seed
                    + sum(
                        ord(c)
                        for c
                        in (
                            method
                            + metric
                        )
                    )
                ),
            )

            row[
                f"cohort_median_{metric}"
            ] = bs["estimate"]

            row[
                f"{metric}_ci_low"
            ] = bs["ci_low"]

            row[
                f"{metric}_ci_high"
            ] = bs["ci_high"]

        rows.append(row)

    return pd.DataFrame(rows)


def paired_patient_effect(
    per_case,
    method_a,
    method_b,
    metric,
    cohort_cfg,
    family=None,
):
    data = per_case.copy()

    if family is not None:
        data = data[
            data["case_family"]
            == family
        ]

    pivot = (
        data[
            data["method"].isin(
                [method_a, method_b]
            )
        ]
        .pivot(
            index="case_id",
            columns="method",
            values=metric,
        )
        .dropna()
    )

    delta = (
        pivot[method_a]
        - pivot[method_b]
    )

    bs = bootstrap_statistic(
        delta.to_numpy(),
        statistic="median",
        replicates=cohort_cfg.patient_bootstrap_replicates,
        seed=(
            cohort_cfg.patient_bootstrap_seed
            + sum(
                ord(c)
                for c
                in (
                    method_a
                    + method_b
                    + metric
                    + str(family)
                )
            )
        ),
    )

    try:
        if len(delta) == 0:
            p_value = np.nan
        elif np.allclose(
            delta.to_numpy(),
            0.0,
        ):
            p_value = 1.0
        else:
            p_value = float(
                wilcoxon(
                    delta.to_numpy(),
                    zero_method="wilcox",
                    alternative="two-sided",
                ).pvalue
            )
    except Exception:
        p_value = np.nan

    return {
        "case_family": family if family is not None else "ALL",
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "delta_definition": "A_minus_B",
        "n_patients": int(len(delta)),
        "median_patient_delta": bs["estimate"],
        "ci_low": bs["ci_low"],
        "ci_high": bs["ci_high"],
        "wilcoxon_p_raw": p_value,
    }


def patient_pairwise_effects(
    per_case,
    cohort_cfg,
):
    comparisons = [
        (
            "Classical POD",
            "Validated target-preserving OF",
            "compression: Classical POD - validated OF",
        ),
        (
            "Enriched Triplet-POD",
            "Classical POD",
            "enrichment: DVA projection - Classical POD",
        ),
        (
            "Bayesian Triplet-POD (Gaussian)",
            "Enriched Triplet-POD",
            "Bayesian dynamics: Gaussian DVA - DVA projection",
        ),
        (
            "Bayesian Triplet-POD (Gaussian)",
            "Validated target-preserving OF",
            "end-to-end: Gaussian DVA - validated OF",
        ),
        (
            "Gaussian DV",
            "Gaussian D",
            "Gaussian representation: DV - D",
        ),
        (
            "Gaussian DA",
            "Gaussian D",
            "Gaussian representation: DA - D",
        ),
        (
            "Gaussian DVA",
            "Gaussian D",
            "Gaussian representation: DVA - D",
        ),
    ]

    metrics = [
        "mean_dice",
        "median_center_distance_mm",
        "high_motion_mean_dice",
    ]

    rows = []

    for metric in metrics:
        for method_a, method_b, label in comparisons:
            row = paired_patient_effect(
                per_case,
                method_a,
                method_b,
                metric,
                cohort_cfg,
            )
            row["comparison"] = label
            rows.append(row)

    table = pd.DataFrame(rows)
    table["wilcoxon_p_holm"] = np.nan

    for metric, idx in table.groupby(
        "metric"
    ).groups.items():
        idx = list(idx)

        table.loc[
            idx,
            "wilcoxon_p_holm",
        ] = holm_adjust(
            table.loc[
                idx,
                "wilcoxon_p_raw",
            ].to_numpy()
        )

    return table


def family_effects(
    per_case,
    cohort_cfg,
):
    rows = []

    comparisons = [
        (
            "Bayesian Triplet-POD (Gaussian)",
            "Validated target-preserving OF",
            "Gaussian DVA - validated OF",
        ),
        (
            "Gaussian DVA",
            "Gaussian D",
            "Gaussian DVA - Gaussian D",
        ),
    ]

    for family in sorted(
        per_case["case_family"].unique()
    ):
        for method_a, method_b, label in comparisons:
            row = paired_patient_effect(
                per_case,
                method_a,
                method_b,
                "mean_dice",
                cohort_cfg,
                family=family,
            )
            row["comparison"] = label
            rows.append(row)

    return pd.DataFrame(rows)


def cohort_reliability_summary(
    reliability,
    cohort_cfg,
):
    metrics = [
        "rho_nis_vs_dice_loss",
        "rho_nis_vs_center_distance",
        "rho_posterior_sd_vs_dice_loss",
        "mean_test_nis_over_K",
        "warning_rate",
        "high_motion_warning_rate",
        "remaining_motion_warning_rate",
    ]

    rows = []

    for metric in metrics:
        bs = bootstrap_statistic(
            reliability[metric].to_numpy(),
            statistic="median",
            replicates=cohort_cfg.patient_bootstrap_replicates,
            seed=(
                cohort_cfg.patient_bootstrap_seed
                + sum(
                    ord(c)
                    for c
                    in metric
                )
            ),
        )

        values = reliability[
            metric
        ].to_numpy(dtype=float)

        finite = np.isfinite(values)

        rows.append({
            "metric": metric,
            "n_patients": bs["n_patients"],
            "cohort_median": bs["estimate"],
            "ci_low": bs["ci_low"],
            "ci_high": bs["ci_high"],
            "proportion_positive": float(
                np.mean(values[finite] > 0)
            )
            if np.any(finite)
            else np.nan,
        })

    return pd.DataFrame(rows)


def retained_energy_summary(
    rank_table,
    cohort_cfg,
):
    column = (
        f"energy_retained_at_K"
        f"{cohort_cfg.strict_rank_K}"
    )

    rows = []

    for mode, group in rank_table.groupby(
        "mode"
    ):
        bs = bootstrap_statistic(
            group[column].to_numpy(),
            statistic="median",
            replicates=cohort_cfg.patient_bootstrap_replicates,
            seed=(
                cohort_cfg.patient_bootstrap_seed
                + sum(ord(c) for c in mode)
                + 7000
            ),
        )

        values = group[column].to_numpy(
            dtype=float
        )

        finite = values[
            np.isfinite(values)
        ]

        rows.append({
            "mode": mode,
            "n_patients": int(len(finite)),
            f"median_energy_retained_at_K{cohort_cfg.strict_rank_K}": bs["estimate"],
            "ci_low": bs["ci_low"],
            "ci_high": bs["ci_high"],
            "proportion_retaining_at_least_95pct": float(
                np.mean(finite >= 0.95)
            )
            if len(finite)
            else np.nan,
            "proportion_retaining_at_least_99pct": float(
                np.mean(finite >= 0.99)
            )
            if len(finite)
            else np.nan,
        })

    return pd.DataFrame(rows)


def family_method_summary(per_case):
    metrics = [
        "mean_dice",
        "median_center_distance_mm",
        "high_motion_mean_dice",
    ]

    rows = []

    for (family, method), group in per_case.groupby(
        ["case_family", "method"]
    ):
        row = {
            "case_family": family,
            "method": method,
            "n_patients": int(
                group["case_id"].nunique()
            ),
        }

        for metric in metrics:
            row[
                f"median_{metric}"
            ] = float(
                group[metric].median()
            )

            row[
                f"iqr_{metric}"
            ] = float(
                group[metric].quantile(0.75)
                - group[metric].quantile(0.25)
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

def _jitter_positions(
    n,
    center,
    seed,
    width=0.08,
):
    rng = np.random.default_rng(seed)

    return center + rng.uniform(
        -width,
        width,
        size=n,
    )


def figure1_controlled_methods(
    per_case,
    output_dir,
    cohort_cfg,
):
    methods = list(MAIN_METHODS)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 4.8),
    )

    # A
    ax = axes[0]

    data = [
        per_case.loc[
            per_case["method"] == method,
            "mean_dice",
        ].to_numpy()
        for method in methods
    ]

    ax.boxplot(
        data,
        showfliers=False,
    )

    for i, values in enumerate(
        data,
        start=1,
    ):
        ax.scatter(
            _jitter_positions(
                len(values),
                i,
                cohort_cfg.patient_bootstrap_seed + i,
            ),
            values,
            s=18,
            alpha=0.65,
        )

    ax.set_xticks(
        np.arange(1, 5),
        [
            "TP-OF",
            "Classical\nPOD",
            "Enriched\nTriplet-POD",
            "Gaussian\nTriplet-POD",
        ],
    )

    ax.set_ylabel(
        "Patient mean Dice"
    )

    ax.set_title(
        "A. Held-out target overlap"
    )

    clean_axes(ax)

    # B
    ax = axes[1]

    data = [
        per_case.loc[
            per_case["method"] == method,
            "median_center_distance_mm",
        ].to_numpy()
        for method in methods
    ]

    ax.boxplot(
        data,
        showfliers=False,
    )

    for i, values in enumerate(
        data,
        start=1,
    ):
        ax.scatter(
            _jitter_positions(
                len(values),
                i,
                cohort_cfg.patient_bootstrap_seed + 100 + i,
            ),
            values,
            s=18,
            alpha=0.65,
        )

    ax.set_xticks(
        np.arange(1, 5),
        [
            "TP-OF",
            "Classical\nPOD",
            "Enriched\nTriplet-POD",
            "Gaussian\nTriplet-POD",
        ],
    )

    ax.set_ylabel(
        "Patient median center distance (mm)"
    )

    ax.set_title(
        "B. Positional tracking error"
    )

    clean_axes(ax)

    fig.suptitle(
        "Case-family-stratified TrackRAD2025 cohort: controlled method comparison",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        output_dir,
        "CohortV2_Figure_1_Controlled_Method_Performance",
        cohort_cfg.figure_dpi,
    )


def figure2_gaussian_ablation(
    per_case,
    rank_table,
    effects,
    output_dir,
    cohort_cfg,
):
    methods = [
        "Gaussian D",
        "Gaussian DV",
        "Gaussian DA",
        "Gaussian DVA",
    ]

    labels = [
        "D",
        "DV",
        "DA",
        "DVA",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.6, 7.8),
    )

    # A
    ax = axes[0, 0]

    data = [
        per_case.loc[
            per_case["method"] == method,
            "mean_dice",
        ].to_numpy()
        for method in methods
    ]

    ax.boxplot(
        data,
        showfliers=False,
    )

    ax.set_xticks(
        np.arange(1, 5),
        labels,
    )

    ax.set_ylabel(
        "Patient mean Dice"
    )

    ax.set_title(
        "A. Gaussian representation accuracy"
    )

    clean_axes(ax)

    # B
    ax = axes[0, 1]

    data = [
        per_case.loc[
            per_case["method"] == method,
            "high_motion_mean_dice",
        ].to_numpy()
        for method in methods
    ]

    ax.boxplot(
        data,
        showfliers=False,
    )

    ax.set_xticks(
        np.arange(1, 5),
        labels,
    )

    ax.set_ylabel(
        "High-motion patient mean Dice"
    )

    ax.set_title(
        "B. Upper-quartile-motion performance"
    )

    clean_axes(ax)

    # C
    ax = axes[1, 0]

    subset = effects[
        (
            effects["metric"] == "mean_dice"
        )
        & (
            effects["comparison"].str.contains(
                "Gaussian representation"
            )
        )
    ].copy()

    order = [
        "Gaussian representation: DV - D",
        "Gaussian representation: DA - D",
        "Gaussian representation: DVA - D",
    ]

    subset = (
        subset
        .set_index("comparison")
        .loc[order]
        .reset_index()
    )

    y = np.arange(
        len(subset)
    )

    mean = subset[
        "median_patient_delta"
    ].to_numpy()

    lo = subset[
        "ci_low"
    ].to_numpy()

    hi = subset[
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

    ax.set_yticks(
        y,
        [
            "DV − D",
            "DA − D",
            "DVA − D",
        ],
    )

    ax.set_xlabel(
        "Median patient difference in mean Dice"
    )

    ax.set_title(
        "C. Paired patient-level effects"
    )

    clean_axes(ax)

    # D — K=12 retained fit energy, not just K99.
    ax = axes[1, 1]

    energy_col = (
        f"energy_retained_at_K"
        f"{cohort_cfg.strict_rank_K}"
    )

    data = [
        rank_table.loc[
            rank_table["mode"] == mode,
            energy_col,
        ].to_numpy()
        for mode in labels
    ]

    ax.boxplot(
        data,
        showfliers=False,
    )

    ax.axhline(
        0.95,
        linestyle="--",
        linewidth=1.0,
    )

    ax.axhline(
        0.99,
        linestyle=":",
        linewidth=1.0,
    )

    ax.set_xticks(
        np.arange(1, 5),
        labels,
    )

    ax.set_ylim(
        0.0,
        1.02,
    )

    ax.set_ylabel(
        f"Fit energy retained at K={cohort_cfg.strict_rank_K}"
    )

    ax.set_title(
        "D. Fixed-rank representation retention"
    )

    clean_axes(ax)

    fig.suptitle(
        "Case-family-stratified cohort: Gaussian D / DV / DA / DVA",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        output_dir,
        "CohortV2_Figure_2_Gaussian_Representation_Ablation",
        cohort_cfg.figure_dpi,
    )


def figure3_reliability(
    reliability,
    output_dir,
    cohort_cfg,
):
    families = sorted(
        reliability[
            "case_family"
        ].unique()
    )

    markers = [
        "o",
        "s",
        "^",
        "D",
        "v",
        "P",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.8, 4.7),
    )

    # A
    ax = axes[0]

    for i, family in enumerate(families):
        sub = reliability[
            reliability["case_family"]
            == family
        ]

        ax.scatter(
            np.arange(len(sub))
            + i * 0.05,
            sub[
                "rho_nis_vs_dice_loss"
            ],
            marker=markers[
                i % len(markers)
            ],
            s=28,
            label=f"Family {family}",
        )

    ax.axhline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Spearman ρ"
    )

    ax.set_xlabel(
        "Patient within family"
    )

    ax.set_title(
        "A. NIS vs Dice loss"
    )

    clean_axes(ax)

    # B
    ax = axes[1]

    for i, family in enumerate(families):
        sub = reliability[
            reliability["case_family"]
            == family
        ]

        ax.scatter(
            np.arange(len(sub))
            + i * 0.05,
            sub[
                "rho_nis_vs_center_distance"
            ],
            marker=markers[
                i % len(markers)
            ],
            s=28,
            label=f"Family {family}",
        )

    ax.axhline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Spearman ρ"
    )

    ax.set_xlabel(
        "Patient within family"
    )

    ax.set_title(
        "B. NIS vs center distance"
    )

    clean_axes(ax)

    # C
    ax = axes[2]

    for i, family in enumerate(families):
        sub = reliability[
            reliability["case_family"]
            == family
        ]

        ax.scatter(
            sub[
                "mean_test_nis_over_K"
            ],
            sub[
                "warning_rate"
            ],
            marker=markers[
                i % len(markers)
            ],
            s=30,
            label=f"Family {family}",
        )

    ax.axvline(
        1.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_xlabel(
        "Patient mean held-out NIS / K"
    )

    ax.set_ylabel(
        "Warning rate"
    )

    ax.set_title(
        "C. Calibration and gate activity"
    )

    clean_axes(ax)

    handles, labels = axes[2].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=max(
            1,
            min(
                len(families),
                4,
            ),
        ),
        frameon=False,
        bbox_to_anchor=(
            0.5,
            -0.01,
        ),
    )

    fig.suptitle(
        "Case-family-stratified cohort: Gaussian-DVA reliability",
        fontsize=14,
    )

    fig.tight_layout(
        rect=(0, 0.07, 1, 0.96)
    )

    return save_figure(
        fig,
        output_dir,
        "CohortV2_Figure_3_Gaussian_DVA_Reliability",
        cohort_cfg.figure_dpi,
    )


def supplementary_alpha_figure(
    alpha_selected,
    output_dir,
    cohort_cfg,
):
    df = pd.DataFrame(
        alpha_selected
    )

    families = sorted(
        df["case_family"].unique()
    )

    fig, ax = plt.subplots(
        figsize=(8.8, 4.8)
    )

    for i, family in enumerate(
        families,
        start=1,
    ):
        values = df.loc[
            df["case_family"]
            == family,
            "selected_alpha",
        ].to_numpy()

        ax.scatter(
            _jitter_positions(
                len(values),
                i,
                cohort_cfg.patient_bootstrap_seed
                + 500
                + i,
            ),
            values,
            s=28,
            alpha=0.75,
        )

    ax.set_xticks(
        np.arange(
            1,
            len(families) + 1,
        ),
        [
            f"Family {x}"
            for x
            in families
        ],
    )

    ax.set_ylabel(
        "Unsupervised selected Horn–Schunck α"
    )

    ax.set_title(
        "Patient-specific fit-only optical-flow regularization"
    )

    clean_axes(ax)
    fig.tight_layout()

    return save_figure(
        fig,
        output_dir,
        "CohortV2_Supplementary_Figure_S1_Selected_Alpha",
        cohort_cfg.figure_dpi,
    )


def supplementary_family_effect_figure(
    family_effect_table,
    output_dir,
    cohort_cfg,
):
    comparisons = [
        "Gaussian DVA - validated OF",
        "Gaussian DVA - Gaussian D",
    ]

    families = sorted(
        family_effect_table[
            "case_family"
        ].unique()
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.8),
        sharey=True,
    )

    for ax, comparison in zip(
        axes,
        comparisons,
    ):
        sub = (
            family_effect_table[
                family_effect_table[
                    "comparison"
                ]
                == comparison
            ]
            .set_index(
                "case_family"
            )
            .loc[
                families
            ]
            .reset_index()
        )

        y = np.arange(
            len(sub)
        )

        mean = sub[
            "median_patient_delta"
        ].to_numpy()

        lo = sub[
            "ci_low"
        ].to_numpy()

        hi = sub[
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

        ax.set_yticks(
            y,
            [
                f"Family {x}"
                for x
                in families
            ],
        )

        ax.set_xlabel(
            "Median patient difference in mean Dice"
        )

        ax.set_title(
            comparison
        )

        clean_axes(ax)

    fig.suptitle(
        "Descriptive case-family sensitivity of primary accuracy effects",
        fontsize=14,
    )

    fig.tight_layout()

    return save_figure(
        fig,
        output_dir,
        "CohortV2_Supplementary_Figure_S2_Family_Effects",
        cohort_cfg.figure_dpi,
    )


# =============================================================================
# Main cohort runner
# =============================================================================

def run_cohort_v2(
    cfg_base,
    field_cfg,
    cfg_bayes,
    cohort_cfg,
):
    root = ensure_dir(
        cfg_base.output_root
    )

    tables_dir = ensure_dir(
        root / "tables"
    )

    figures_dir = ensure_dir(
        root / "figures"
    )

    supplementary_dir = ensure_dir(
        root / "supplementary_figures"
    )

    cases_root = ensure_dir(
        root / "cases"
    )

    fingerprint = protocol_fingerprint(
        cfg_base,
        field_cfg,
        cfg_bayes,
        cohort_cfg,
    )

    derived_min_T = minimum_sequence_length(
        cfg_base.fit_fraction,
        cfg_base.calibration_fraction,
        cohort_cfg,
    )

    print(
        "Derived minimum sequence length:",
        derived_min_T,
    )

    print(
        "Minimum split requirements:",
        minimum_split_requirements(
            cohort_cfg
        ),
    )

    # -----------------------------------------------------------------
    # Eligibility and predeclared selection
    # -----------------------------------------------------------------
    print(
        "\nDiscovering and screening cases..."
    )

    eligibility = screen_eligibility(
        cfg_base.data_root,
        cfg_base,
        cohort_cfg,
    )

    selected = select_cohort(
        eligibility,
        cohort_cfg,
    )

    eligibility[
        "selected_for_cohort"
    ] = eligibility[
        "case_id"
    ].isin(
        selected
    )

    eligibility.to_csv(
        tables_dir
        / "cohortV2_eligibility_and_selection.csv",
        index=False,
    )

    selected_table = (
        eligibility[
            eligibility[
                "selected_for_cohort"
            ]
        ][
            [
                "case_id",
                "case_family",
                "n_frames",
                "fit_n",
                "calibration_n",
                "test_n",
                "calibration_frames_less_than_K",
            ]
        ]
        .sort_values(
            [
                "case_family",
                "case_id",
            ]
        )
    )

    selected_table.to_csv(
        tables_dir
        / "cohortV2_predeclared_selected_cases.csv",
        index=False,
    )

    print(
        "\nSelected cohort before any outcome computation:"
    )

    print(
        selected_table.to_string(
            index=False
        )
    )

    # -----------------------------------------------------------------
    # Run cases
    # -----------------------------------------------------------------
    method_summaries = []
    reliability_rows = []
    rank_tables = []
    framewise_main = []
    framewise_gaussian = []
    calibration_tables = []
    field_audits = []
    alpha_summaries = []
    alpha_selected = []
    statuses = []

    for i, case_id in enumerate(
        selected,
        start=1,
    ):
        print(
            f"\n===== CASE {i}/{len(selected)}: {case_id} ====="
        )

        try:
            result = run_case(
                case_id,
                cfg_base,
                field_cfg,
                cfg_bayes,
                cohort_cfg,
                cases_root,
                fingerprint,
            )

            method_summaries.append(
                result["method_summary"]
            )

            reliability_rows.append(
                result["reliability"]
            )

            rank_tables.append(
                result["rank"]
            )

            framewise_main.append(
                result["framewise_main"]
            )

            framewise_gaussian.append(
                result["framewise_gaussian"]
            )

            calibration_tables.append(
                result["calibration"]
            )

            field_audits.append(
                result["field_audit"]
            )

            alpha_summaries.append(
                result["alpha_summary"]
            )

            alpha_selected.append(
                result["alpha_selected"]
            )

            statuses.append({
                "case_id": case_id,
                "case_family": case_family(case_id),
                "status": "SUCCESS",
                "stage": "complete",
                "reason": "",
                "resumed": bool(
                    result["resumed"]
                ),
                "protocol_fingerprint": fingerprint,
            })

        except CohortCaseError as exc:
            print(
                f"[{case_id}] FAILED at {exc.stage}: {exc}"
            )

            statuses.append({
                "case_id": case_id,
                "case_family": case_family(case_id),
                "status": "FAILED",
                "stage": exc.stage,
                "reason": str(exc),
                "resumed": False,
                "protocol_fingerprint": fingerprint,
            })

            failure_dir = ensure_dir(
                cases_root
                / case_id
            )

            (
                failure_dir
                / "FAILURE.json"
            ).write_text(
                json.dumps(
                    {
                        "case_id": case_id,
                        "case_family": case_family(case_id),
                        "stage": exc.stage,
                        "reason": str(exc),
                        "traceback": traceback.format_exc(),
                        "protocol_fingerprint": fingerprint,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        pd.DataFrame(
            statuses
        ).to_csv(
            tables_dir
            / "cohortV2_case_status.csv",
            index=False,
        )

    status_table = pd.DataFrame(
        statuses
    )

    successful = status_table[
        status_table["status"]
        == "SUCCESS"
    ]

    if len(successful) == 0:
        raise RuntimeError(
            "No preselected cohort case completed successfully."
        )

    # -----------------------------------------------------------------
    # Aggregate successful PRESELECTED cases only.
    # No replacement after failure.
    # -----------------------------------------------------------------
    per_case = pd.concat(
        method_summaries,
        ignore_index=True,
        sort=False,
    )

    reliability = pd.concat(
        reliability_rows,
        ignore_index=True,
        sort=False,
    )

    ranks = pd.concat(
        rank_tables,
        ignore_index=True,
        sort=False,
    )

    frames_main = pd.concat(
        framewise_main,
        ignore_index=True,
        sort=False,
    )

    frames_gaussian = pd.concat(
        framewise_gaussian,
        ignore_index=True,
        sort=False,
    )

    calibration = pd.concat(
        calibration_tables,
        ignore_index=True,
        sort=False,
    )

    field_audit = pd.concat(
        field_audits,
        ignore_index=True,
        sort=False,
    )

    alpha_summary_all = pd.concat(
        alpha_summaries,
        ignore_index=True,
        sort=False,
    )

    alpha_selected_table = pd.DataFrame(
        alpha_selected
    )

    cohort_summary = cohort_method_summary(
        per_case,
        cohort_cfg,
    )

    effects = patient_pairwise_effects(
        per_case,
        cohort_cfg,
    )

    family_effect_table = family_effects(
        per_case,
        cohort_cfg,
    )

    reliability_cohort = cohort_reliability_summary(
        reliability,
        cohort_cfg,
    )

    energy_summary = retained_energy_summary(
        ranks,
        cohort_cfg,
    )

    family_summary = family_method_summary(
        per_case
    )

    # -----------------------------------------------------------------
    # Save tables
    # -----------------------------------------------------------------
    per_case.to_csv(
        tables_dir
        / "per_case_method_summary.csv",
        index=False,
    )

    reliability.to_csv(
        tables_dir
        / "per_case_gaussian_DVA_reliability.csv",
        index=False,
    )

    ranks.to_csv(
        tables_dir
        / "per_case_fit_only_rank_and_K12_energy.csv",
        index=False,
    )

    calibration.to_csv(
        tables_dir
        / "per_case_gaussian_calibration_parameters.csv",
        index=False,
    )

    field_audit.to_csv(
        tables_dir
        / "per_case_target_preserving_field_audit.csv",
        index=False,
    )

    alpha_summary_all.to_csv(
        tables_dir
        / "per_case_alpha_selection_candidates.csv",
        index=False,
    )

    alpha_selected_table.to_csv(
        tables_dir
        / "per_case_selected_alpha.csv",
        index=False,
    )

    cohort_summary.to_csv(
        tables_dir
        / "cohort_method_summary_patient_bootstrap.csv",
        index=False,
    )

    effects.to_csv(
        tables_dir
        / "paired_patient_effects.csv",
        index=False,
    )

    family_effect_table.to_csv(
        tables_dir
        / "case_family_primary_effects.csv",
        index=False,
    )

    reliability_cohort.to_csv(
        tables_dir
        / "cohort_gaussian_DVA_reliability_summary.csv",
        index=False,
    )

    energy_summary.to_csv(
        tables_dir
        / "cohort_K12_retained_energy_summary.csv",
        index=False,
    )

    family_summary.to_csv(
        tables_dir
        / "case_family_method_summary.csv",
        index=False,
    )

    frames_main.to_csv(
        tables_dir
        / "framewise_main_methods_all_successful_cases.csv",
        index=False,
    )

    frames_gaussian.to_csv(
        tables_dir
        / "framewise_gaussian_modes_all_successful_cases.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------
    fig1 = figure1_controlled_methods(
        per_case,
        figures_dir,
        cohort_cfg,
    )

    fig2 = figure2_gaussian_ablation(
        per_case,
        ranks,
        effects,
        figures_dir,
        cohort_cfg,
    )

    fig3 = figure3_reliability(
        reliability,
        figures_dir,
        cohort_cfg,
    )

    fig_s1 = supplementary_alpha_figure(
        alpha_selected,
        supplementary_dir,
        cohort_cfg,
    )

    fig_s2 = supplementary_family_effect_figure(
        family_effect_table,
        supplementary_dir,
        cohort_cfg,
    )

    # -----------------------------------------------------------------
    # Accountability / flow
    # -----------------------------------------------------------------
    selected_counts = (
        selected_table[
            "case_family"
        ]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    success_counts = (
        successful[
            "case_family"
        ]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    flow = {
        "protocol_fingerprint": fingerprint,
        "derived_minimum_sequence_length": derived_min_T,
        "minimum_split_requirements": minimum_split_requirements(
            cohort_cfg
        ),
        "discovered_cases": int(
            len(eligibility)
        ),
        "data_eligible_cases": int(
            eligibility[
                "eligible_data"
            ].fillna(False).sum()
        ),
        "selection_mode": cohort_cfg.selection_mode,
        "selected_cases_n": int(
            len(selected)
        ),
        "selected_cases": selected,
        "selected_by_case_family": selected_counts,
        "successful_cases_n": int(
            len(successful)
        ),
        "successful_cases": successful[
            "case_id"
        ].tolist(),
        "successful_by_case_family": success_counts,
        "failed_cases_n": int(
            np.sum(
                status_table["status"]
                == "FAILED"
            )
        ),
        "failed_cases": (
            status_table.loc[
                status_table["status"]
                == "FAILED",
                [
                    "case_id",
                    "case_family",
                    "stage",
                    "reason",
                ],
            ]
            .to_dict(
                orient="records"
            )
        ),
        "development_cases_excluded": list(
            cohort_cfg.exclude_case_ids
        ),
        "strict_rank_K": int(
            cohort_cfg.strict_rank_K
        ),
        "rank_lowering_allowed": False,
        "patient_specific_unsupervised_alpha": True,
        "beta_frozen": float(
            field_cfg.frozen_beta
        ),
        "final_online_architecture": "Gaussian DVA",
        "student_t_online_update_used": False,
        "patient_is_inference_unit": True,
        "heldout_labels_used_for_alpha_selection": False,
        "heldout_labels_used_for_model_fitting_or_calibration": False,
        "failed_selected_cases_replaced": False,
        "case_family_is_used_as_stratum_not_assumed_to_be_clinical_center": True,
    }

    (
        tables_dir
        / "cohortV2_flow_and_claim_audit.json"
    ).write_text(
        json.dumps(
            flow,
            indent=2,
        ),
        encoding="utf-8",
    )

    readme = f"""
# TrackRAD2025 Corrected Cohort V2

## Why V2 exists
The first corrected cohort was unintentionally restricted to 100+ frame cases and therefore selected only A-family sequences. It also froze alpha=1 from A_001, causing avoidable front-end feasibility failures.

V2 fixes those protocol issues before outcome analysis.

## Primary validation design
- A_001 excluded as development/mechanistic case.
- Selection occurs before outcome computation.
- Default selection: {cohort_cfg.cases_per_family} eligible cases from each of {', '.join(cohort_cfg.case_families)}.
- Total predeclared cohort target: {cohort_cfg.cases_per_family * len(cohort_cfg.case_families)} cases.
- No replacement after a selected case fails.
- Case-family strata are descriptive source-group strata and are not automatically interpreted as clinical centers.

## Principled sequence criterion
Derived minimum total sequence length: {derived_min_T} frames.

Required split counts:
- fit >= {minimum_split_requirements(cohort_cfg)['min_fit_frames']}
- calibration >= {minimum_split_requirements(cohort_cfg)['min_calibration_frames']}
- held-out test >= {minimum_split_requirements(cohort_cfg)['min_test_frames']}

The rule is based on K={cohort_cfg.strict_rank_K}, not on the 100-frame length of A_001.

## Patient-specific optical-flow regularization
Horn-Schunck alpha is selected separately for every patient using:
- reference-only synthetic known translations;
- fit-segment photometric consistency;
- forward-backward consistency;
- Jacobian regularity.

No held-out target label is used for alpha selection.

Beta remains frozen at {field_cfg.frozen_beta}.

## Fixed reduced-order architecture
- K={cohort_cfg.strict_rank_K}
- no silent rank lowering
- Gaussian online update only
- Student-t online robustification disabled

The package reports the actual fraction of fit energy retained at K={cohort_cfg.strict_rank_K} for D, DV, DA and DVA in every patient.

## Inference
Patient is the statistical unit.
Primary paired effects use patient-level differences with bootstrap CIs and Holm-adjusted Wilcoxon tests.

## Output
Main cohort figures:
1. controlled method performance;
2. Gaussian D/DV/DA/DVA + K={cohort_cfg.strict_rank_K} retained energy;
3. Gaussian-DVA reliability.

Supplementary:
1. selected alpha by case family;
2. descriptive family-specific primary effects.
""".strip()

    (
        root
        / "README.md"
    ).write_text(
        readme,
        encoding="utf-8",
    )

    manifest = {
        "base_config": asdict(cfg_base),
        "field_config": asdict(field_cfg),
        "bayesian_config": asdict(cfg_bayes),
        "cohort_v2_config": asdict(cohort_cfg),
        "protocol_fingerprint": fingerprint,
        "flow": flow,
        "figures": {
            "main_1": fig1,
            "main_2": fig2,
            "main_3": fig3,
            "supplementary_alpha": fig_s1,
            "supplementary_family_effects": fig_s2,
        },
    }

    (
        root
        / "cohortV2_protocol_and_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # Compact ZIP; omit heavy cached flow arrays.
    # -----------------------------------------------------------------
    archive = (
        root.parent
        / "TrackRAD2025_CORRECTED_COHORT_V2_RESULTS.zip"
    )

    if archive.exists():
        archive.unlink()

    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:
        for path in root.rglob("*"):
            if not path.is_file():
                continue

            rel = path.relative_to(
                root
            )

            if "cache" in rel.parts:
                continue

            zf.write(
                path,
                arcname=str(rel),
            )

    return {
        "eligibility": eligibility,
        "selected_table": selected_table,
        "status": status_table,
        "per_case_method_summary": per_case,
        "cohort_method_summary": cohort_summary,
        "paired_patient_effects": effects,
        "family_effects": family_effect_table,
        "reliability_per_case": reliability,
        "reliability_cohort": reliability_cohort,
        "rank_audit": ranks,
        "retained_energy_summary": energy_summary,
        "calibration": calibration,
        "alpha_selected": alpha_selected_table,
        "field_audit": field_audit,
        "family_method_summary": family_summary,
        "flow": flow,
        "output_root": root,
        "zip_path": archive,
    }


# =============================================================================
# Lightweight self-tests
# =============================================================================

def run_self_tests():
    cfg = CohortV2Config()

    min_T = minimum_sequence_length(
        0.35,
        0.15,
        cfg,
    )

    if min_T != 43:
        raise AssertionError(
            f"Expected derived minimum T=43, got {min_T}."
        )

    df = pd.DataFrame({
        "case_id": [
            "A_001",
            "A_002",
            "A_003",
            "B_001",
            "B_002",
            "C_001",
            "C_002",
            "X_001",
            "X_002",
        ],
        "case_family": [
            "A",
            "A",
            "A",
            "B",
            "B",
            "C",
            "C",
            "X",
            "X",
        ],
        "selection_eligible": [
            False,
            True,
            True,
            True,
            True,
            True,
            True,
            True,
            True,
        ],
    })

    small_cfg = CohortV2Config(
        case_families=(
            "A",
            "B",
            "C",
            "X",
        ),
        cases_per_family=2,
    )

    selected = select_cohort(
        df,
        small_cfg,
    )

    if "A_001" in selected:
        raise AssertionError(
            "Development case leaked into selection."
        )

    families = [
        case_family(x)
        for x
        in selected
    ]

    for family in (
        "A",
        "B",
        "C",
        "X",
    ):
        if families.count(family) != 2:
            raise AssertionError(
                "Balanced-family selection failed."
            )

    p = np.array(
        [0.01, 0.03, 0.20]
    )

    q = holm_adjust(p)

    if np.any(q < p):
        raise AssertionError(
            "Holm adjustment cannot be smaller than raw p."
        )

    return {
        "derived_minimum_sequence_length": "PASS",
        "balanced_family_selection": "PASS",
        "development_case_exclusion": "PASS",
        "holm_adjustment": "PASS",
    }
