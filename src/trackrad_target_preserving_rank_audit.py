
from __future__ import annotations

import json, shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, shift as ndi_shift, map_coordinates

import trackrad_target_regularized_of as tro


@dataclass
class FieldConfig:
    frozen_alpha: float = 1.0
    frozen_beta: float = 0.0

    min_core_margin_mm: float = 5.0
    core_margin_radius_fraction: float = 0.50
    min_taper_mm: float = 10.0
    taper_radius_fraction: float = 1.00

    energy_thresholds: Tuple[float, ...] = (0.95, 0.99)
    old_K: int = 12

    derivative_window: int = 5
    derivative_polyorder: int = 2

    max_calibration_dice_drop_vs_rigid: float = 0.005
    max_fold_fraction: float = 0.005
    max_extreme_fraction: float = 0.10


def equivalent_radius_mm(mask, grid_mm):
    area = float(mask.sum() * grid_mm**2)
    return float(np.sqrt(area / np.pi))


def blend_parameters(reference_mask, grid_mm, fc: FieldConfig):
    r = equivalent_radius_mm(reference_mask, grid_mm)
    core = max(fc.min_core_margin_mm, fc.core_margin_radius_fraction * r)
    taper = max(fc.min_taper_mm, fc.taper_radius_fraction * r)
    return {
        'reference_equivalent_radius_mm': r,
        'core_margin_mm': float(core),
        'taper_mm': float(taper),
    }


def target_weight(reference_mask, translation_grid, grid_mm, core_mm, taper_mm):
    current_target = ndi_shift(
        reference_mask.astype(float),
        shift=(float(translation_grid[1]), float(translation_grid[0])),
        order=0,
        mode='constant',
        cval=0.0,
    ) >= 0.5

    d = distance_transform_edt(~current_target, sampling=(grid_mm, grid_mm))
    w = np.ones_like(d, dtype=float)
    far = d >= (core_mm + taper_mm)
    trans = (d > core_mm) & (~far)
    w[far] = 0.0
    if taper_mm > 0 and np.any(trans):
        x = (d[trans] - core_mm) / taper_mm
        w[trans] = 0.5 * (1.0 + np.cos(np.pi * x))
    return w, current_target


def construct_target_preserving(F, B_dense, reference_mask, grid_mm, params):
    t = tro.robust_target_translation_grid(F, reference_mask)
    B_rigid = np.zeros_like(B_dense, dtype=float)
    B_rigid[..., 0] = -t[0]
    B_rigid[..., 1] = -t[1]

    w, current_target = target_weight(
        reference_mask,
        t,
        grid_mm,
        params['core_margin_mm'],
        params['taper_mm'],
    )

    B_tp = w[..., None] * B_rigid + (1.0 - w[..., None]) * B_dense
    D_tp_mm = -B_tp * grid_mm
    D_rigid_mm = -B_rigid * grid_mm

    core = w >= 1.0 - 1e-12
    diff = np.linalg.norm((B_tp - B_rigid) * grid_mm, axis=-1)
    core_dev = float(np.max(diff[core])) if np.any(core) else np.nan

    J = tro.jacobian_determinant_flow(B_tp, grid_mm)
    js = tro.jacobian_summary(J, 0.25, 4.0)

    return {
        'D_tp_mm': D_tp_mm,
        'D_rigid_mm': D_rigid_mm,
        'B_tp': B_tp,
        'B_rigid': B_rigid,
        'weight': w,
        'translation_mm': t * grid_mm,
        'current_target': current_target,
        'core_max_deviation_mm': core_dev,
        'jacobian': J,
        'jacobian_summary': js,
    }


def compute_fields(case, frames_roi, indices, alpha, reference_mask_roi, params, cache_root, cfg, stage):
    reference = frames_roi[cfg.reference_frame_index]
    H, W = reference.shape
    D_tp, D_rigid, weights, B_tp_all = [], [], [], []
    diagnostics = []

    for j, frame_idx in enumerate(indices, start=1):
        if int(frame_idx) == int(cfg.reference_frame_index):
            F = np.zeros((H, W, 2), dtype=float)
            B = np.zeros((H, W, 2), dtype=float)
        else:
            F, B = tro.cached_flow_pair(
                reference,
                frames_roi[int(frame_idx)],
                alpha,
                int(frame_idx),
                Path(cache_root) / stage,
                cfg,
            )

        c = construct_target_preserving(F, B, reference_mask_roi, cfg.grid_mm, params)
        js = c['jacobian_summary']
        D_tp.append(c['D_tp_mm'])
        D_rigid.append(c['D_rigid_mm'])
        weights.append(c['weight'])
        B_tp_all.append(c['B_tp'])

        diagnostics.append({
            'frame': int(frame_idx),
            'time_s': float(frame_idx / case['fps']),
            'translation_u_mm': float(c['translation_mm'][0]),
            'translation_v_mm': float(c['translation_mm'][1]),
            'translation_amplitude_mm': float(np.linalg.norm(c['translation_mm'])),
            'core_max_deviation_mm': c['core_max_deviation_mm'],
            'fold_fraction': js['fold_fraction'],
            'extreme_fraction': js['extreme_fraction'],
            'median_abs_log_jacobian': js['median_abs_log_jacobian'],
            'jacobian_median': js['jacobian_median'],
            'jacobian_p05': js['jacobian_p05'],
            'jacobian_p95': js['jacobian_p95'],
            'weight_mean': float(np.mean(c['weight'])),
            'rigid_fraction': float(np.mean(c['weight'] >= 1.0 - 1e-12)),
            'dense_fraction': float(np.mean(c['weight'] <= 1e-12)),
        })

        if j % 5 == 0 or j == len(indices):
            print(f'{stage}: {j}/{len(indices)}', end='\r')
    print()

    return {
        'D_tp_mm': np.asarray(D_tp),
        'D_rigid_mm': np.asarray(D_rigid),
        'weights': np.asarray(weights),
        'B_tp': np.asarray(B_tp_all),
        'diagnostics': pd.DataFrame(diagnostics),
    }


def causal_derivatives(values, dt_s, window, polyorder):
    values = np.asarray(values, dtype=float)
    T = values.shape[0]
    flat = values.reshape(T, -1)
    V = np.zeros_like(flat)
    A = np.zeros_like(flat)

    for t in range(T):
        start = max(0, t - window + 1)
        seg = flat[start:t+1]
        n = len(seg)
        if n < 2:
            continue
        degree = min(polyorder, n - 1)
        times = np.arange(n, dtype=float) * dt_s
        endpoint = times[-1]
        X = np.vander(times, N=degree + 1, increasing=True)
        coef = np.linalg.pinv(X) @ seg

        if degree >= 1:
            row = np.zeros(degree + 1)
            for p in range(1, degree + 1):
                row[p] = p * endpoint**(p - 1)
            V[t] = row @ coef

        if degree >= 2:
            row = np.zeros(degree + 1)
            for p in range(2, degree + 1):
                row[p] = p * (p - 1) * endpoint**(p - 2)
            A[t] = row @ coef

    return V.reshape(values.shape), A.reshape(values.shape)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float)**2)))


def triplet_weights(D, V, A, eps=1e-12):
    d = rms(D)
    return float(d / max(rms(V), eps)), float(d / max(rms(A), eps))


def representation_matrix(D, V, A, l1, l2, mode):
    T = D.shape[0]
    blocks = [D.reshape(T, -1)]
    if 'V' in mode:
        blocks.append((l1 * V).reshape(T, -1))
    if 'A' in mode:
        blocks.append((l2 * A).reshape(T, -1))
    return np.concatenate(blocks, axis=1)


def spectrum(Z):
    X = Z - np.mean(Z, axis=0, keepdims=True)
    gram = X @ X.T
    eig = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
    s = np.sqrt(eig)
    if len(s) == 0 or s[0] <= 0:
        avail = 0
    else:
        tol = s[0] * max(X.shape) * np.finfo(float).eps
        avail = min(int(np.sum(s > tol)), X.shape[0] - 1, X.shape[1])
    energy = s**2
    cum = np.cumsum(energy) / np.sum(energy) if np.sum(energy) > 0 else np.zeros_like(energy)
    return {'singular_values': s, 'cumulative_energy': cum, 'available_rank': int(avail)}


def k_for_energy(cum, threshold, avail):
    if avail <= 0:
        return 0
    u = np.asarray(cum[:avail])
    hits = np.where(u >= threshold)[0]
    return int(hits[0] + 1) if len(hits) else int(avail)


def rank_audit(D, V, A, l1, l2, fc: FieldConfig):
    rows, spectra = [], {}
    for mode in ('D', 'DV', 'DA', 'DVA'):
        Z = representation_matrix(D, V, A, l1, l2, mode)
        sp = spectrum(Z)
        spectra[mode] = sp
        row = {
            'mode': mode,
            'available_rank': sp['available_rank'],
            'old_K_supported': bool(fc.old_K <= sp['available_rank']),
        }
        for threshold in fc.energy_thresholds:
            tag = int(round(100 * threshold))
            row[f'K_{tag}pct_energy'] = k_for_energy(sp['cumulative_energy'], threshold, sp['available_rank'])
        rows.append(row)

    table = pd.DataFrame(rows)
    min_avail = int(table['available_rank'].min())
    rec = {
        'minimum_available_rank_across_representations': min_avail,
        'old_K': int(fc.old_K),
        'old_K_supported_for_all_representations': bool(fc.old_K <= min_avail),
    }
    for threshold in fc.energy_thresholds:
        tag = int(round(100 * threshold))
        required = int(table[f'K_{tag}pct_energy'].max())
        supported = bool(required <= min_avail)
        rec[f'common_K_{tag}pct_energy'] = required if supported else None
        rec[f'common_K_{tag}pct_supported'] = supported
    return table, spectra, rec


def propagate_sdf_from_D(reference_sdf_mm, D_mm, grid_mm):
    H, W = D_mm.shape[:2]
    yy, xx = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing='ij')
    source_y = yy - D_mm[..., 1] / grid_mm
    source_x = xx - D_mm[..., 0] / grid_mm
    cval = float(np.max(np.abs(reference_sdf_mm)) + 10.0)
    warped = map_coordinates(reference_sdf_mm, [source_y, source_x], order=1, mode='constant', cval=cval)
    return warped <= 0.0


def bridge_validation(case, cal_indices, cal_fields, reference_sdf_mm, roi, cfg):
    full_shape = case['first_label'].shape
    rows = []
    for j, frame_idx in enumerate(cal_indices):
        pred_tp_roi = propagate_sdf_from_D(reference_sdf_mm, cal_fields['D_tp_mm'][j], cfg.grid_mm)
        pred_rg_roi = propagate_sdf_from_D(reference_sdf_mm, cal_fields['D_rigid_mm'][j], cfg.grid_mm)
        pred_tp = tro.embed_roi_mask(pred_tp_roi, full_shape, roi)
        pred_rg = tro.embed_roi_mask(pred_rg_roi, full_shape, roi)
        truth = case['labels_eval_only'][int(frame_idx)]
        d_tp = tro.dice_score(pred_tp, truth)
        d_rg = tro.dice_score(pred_rg, truth)
        rows.append({
            'frame': int(frame_idx),
            'target_preserving_dice': d_tp,
            'rigid_translation_dice': d_rg,
            'dice_difference_tp_minus_rigid': float(d_tp - d_rg),
            'target_preserving_hd95_mm': tro.hd95_mm(pred_tp, truth, cfg.grid_mm),
            'rigid_translation_hd95_mm': tro.hd95_mm(pred_rg, truth, cfg.grid_mm),
            'target_preserving_center_distance_mm': tro.center_distance_mm(pred_tp, truth, cfg.grid_mm),
            'rigid_translation_center_distance_mm': tro.center_distance_mm(pred_rg, truth, cfg.grid_mm),
        })
    return pd.DataFrame(rows)


def plot_field_example(case, frames, roi, fit_indices, fields, params, cfg, outdir):
    positions = sorted(set([0, len(fit_indices)//2, len(fit_indices)-1]))
    fig, axes = plt.subplots(3, len(positions), figsize=(4*len(positions), 9), squeeze=False)
    extent = [roi[1].start*cfg.grid_mm, roi[1].stop*cfg.grid_mm, roi[0].stop*cfg.grid_mm, roi[0].start*cfg.grid_mm]
    im0 = im1 = im2 = None
    for c, pos in enumerate(positions):
        frame_idx = int(fit_indices[pos])
        image = frames[frame_idx, roi[0], roi[1]]
        w = fields['weights'][pos]
        amp = np.linalg.norm(fields['D_tp_mm'][pos], axis=-1)
        J = tro.jacobian_determinant_flow(fields['B_tp'][pos], cfg.grid_mm)

        axes[0,c].imshow(image, cmap='gray', extent=extent)
        im0 = axes[0,c].imshow(w, alpha=0.7, vmin=0, vmax=1, extent=extent)
        axes[0,c].set_title(f'Frame {frame_idx}: blend weight')

        im1 = axes[1,c].imshow(amp, extent=extent)
        axes[1,c].set_title('|D_target-preserving| (mm)')

        im2 = axes[2,c].imshow(J, extent=extent)
        axes[2,c].set_title('Backward det(J)')
        axes[2,c].set_xlabel('x (mm)')
        if c == 0:
            for r in range(3): axes[r,c].set_ylabel('y (mm)')

    fig.colorbar(im0, ax=axes[0,:].ravel().tolist(), fraction=0.025, pad=0.02).set_label('Rigid-target weight')
    fig.colorbar(im1, ax=axes[1,:].ravel().tolist(), fraction=0.025, pad=0.02).set_label('Displacement (mm)')
    fig.colorbar(im2, ax=axes[2,:].ravel().tolist(), fraction=0.025, pad=0.02).set_label('det(J)')
    fig.suptitle(f"Target-preserving field: core={params['core_margin_mm']:.2f} mm, taper={params['taper_mm']:.2f} mm")
    fig.subplots_adjust(top=0.90, hspace=0.24, wspace=0.12)
    tro.save_figure(fig, outdir, 'Figure_1_Target_Preserving_Field')


def plot_rank(rank_table, spectra, rec, fc, outdir):
    modes = list(rank_table['mode'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    for mode in modes:
        sp = spectra[mode]
        a = sp['available_rank']
        ax.plot(np.arange(1, a+1), sp['cumulative_energy'][:a], label=mode)
    for th in fc.energy_thresholds: ax.axhline(th, linestyle=':', linewidth=1)
    ax.axvline(fc.old_K, linestyle='--', linewidth=1, label=f'Old K={fc.old_K}')
    ax.set_xlabel('Retained modes'); ax.set_ylabel('Cumulative fit energy'); ax.set_ylim(0,1.01); ax.set_title('A. Fit-only spectral energy'); ax.legend(frameon=False); tro.clean_axes(ax)

    ax = axes[1]
    x = np.arange(len(modes)); width = 0.25
    ax.bar(x-width, rank_table['available_rank'], width, label='Available rank')
    ax.bar(x, rank_table['K_95pct_energy'], width, label='K for 95%')
    ax.bar(x+width, rank_table['K_99pct_energy'], width, label='K for 99%')
    ax.axhline(fc.old_K, linestyle='--', linewidth=1, label=f'Old K={fc.old_K}')
    ax.set_xticks(x, modes); ax.set_ylabel('Number of modes'); ax.set_title('B. Rank requirements'); ax.legend(frameon=False); tro.clean_axes(ax)

    axes[2].axis('off')
    lines = [
        'Fit-only common-rank audit','',
        f"Min available rank: {rec['minimum_available_rank_across_representations']}",
        f"Old K={rec['old_K']} supported for all: {rec['old_K_supported_for_all_representations']}",
        f"Common K for 95%: {rec.get('common_K_95pct_energy')}",
        f"Common K for 99%: {rec.get('common_K_99pct_energy')}",
        '', 'No held-out test labels used.'
    ]
    axes[2].text(0.03, 0.95, '\n'.join(lines), va='top', ha='left', fontsize=10)
    axes[2].set_title('C. Rank decision')
    fig.suptitle('Fit-only rank audit for target-preserving Triplet-POD inputs')
    fig.tight_layout()
    tro.save_figure(fig, outdir, 'Figure_2_Fit_Only_Rank_Audit')


def plot_bridge(table, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(13,4.2))
    axes[0].plot(table['frame'], table['rigid_translation_dice'], label='Validated rigid')
    axes[0].plot(table['frame'], table['target_preserving_dice'], label='Target-preserving')
    axes[0].set_xlabel('Calibration frame'); axes[0].set_ylabel('Dice'); axes[0].set_title('A. Target overlap'); axes[0].legend(frameon=False); tro.clean_axes(axes[0])

    axes[1].plot(table['frame'], table['rigid_translation_center_distance_mm'], label='Rigid')
    axes[1].plot(table['frame'], table['target_preserving_center_distance_mm'], label='Target-preserving')
    axes[1].set_xlabel('Calibration frame'); axes[1].set_ylabel('Center distance (mm)'); axes[1].set_title('B. Target-position error'); tro.clean_axes(axes[1])

    axes[2].plot(table['frame'], table['dice_difference_tp_minus_rigid'])
    axes[2].axhline(0, linestyle='--', linewidth=1)
    axes[2].set_xlabel('Calibration frame'); axes[2].set_ylabel('Dice difference'); axes[2].set_title('C. TP - rigid'); tro.clean_axes(axes[2])
    fig.suptitle('Calibration bridge check: spatial anatomy must not damage target tracking')
    fig.tight_layout()
    tro.save_figure(fig, outdir, 'Figure_3_Calibration_Bridge_Validation')


def run(cfg: tro.Config, fc: FieldConfig):
    root = Path(cfg.output_root) / 'target_preserving_rank_audit'
    table_dir, fig_dir, cache_dir = root/'tables', root/'figures', root/'cache'
    for p in (root, table_dir, fig_dir, cache_dir): p.mkdir(parents=True, exist_ok=True)

    case = tro.load_case(cfg)
    split = tro.chronological_split(case['frames_raw'].shape[0], cfg.fit_fraction, cfg.calibration_fraction)
    roi = tro.roi_from_reference_mask(case['first_label'], cfg.roi_margin_mm, cfg.grid_mm)
    transform = tro.fit_frozen_intensity_transform(case['frames_raw'], split['fit'], roi, cfg.intensity_low_percentile, cfg.intensity_high_percentile)
    frames = tro.apply_frozen_intensity_transform(case['frames_raw'], transform)
    frames_roi = frames[:, roi[0], roi[1]]
    ref_mask_roi = case['first_label'][roi]
    ref_sdf = tro.signed_distance_mm(ref_mask_roi, cfg.grid_mm)
    params = blend_parameters(ref_mask_roi, cfg.grid_mm, fc)

    # Reconfirm frozen alpha still passes physical translation gate.
    syn_table, syn_summary = tro.synthetic_validation_for_alpha(frames_roi[cfg.reference_frame_index], ref_mask_roi, fc.frozen_alpha, cfg)
    syn_table.to_csv(table_dir/'frozen_alpha_synthetic_validation.csv', index=False)
    if not syn_summary['synthetic_pass']:
        raise RuntimeError('Frozen alpha failed the physical translation gate.')

    print('Blend parameters:', params)
    print('Computing fit fields...')
    fit = compute_fields(case, frames_roi, split['fit'], fc.frozen_alpha, ref_mask_roi, params, cache_dir, cfg, 'fit')
    fit['diagnostics'].to_csv(table_dir/'fit_field_diagnostics.csv', index=False)

    V, A = causal_derivatives(fit['D_tp_mm'], case['dt_s'], fc.derivative_window, fc.derivative_polyorder)
    l1, l2 = triplet_weights(fit['D_tp_mm'], V, A)
    rank_table, spectra, rec = rank_audit(fit['D_tp_mm'], V, A, l1, l2, fc)
    rank_table.to_csv(table_dir/'fit_only_rank_audit.csv', index=False)
    (table_dir/'fit_only_rank_recommendation.json').write_text(json.dumps(rec, indent=2))

    np.savez_compressed(
        root/'fit_target_preserving_fields_mm.npz',
        D_fit_mm=fit['D_tp_mm'].astype(np.float32),
        V_fit_mm_per_s=V.astype(np.float32),
        A_fit_mm_per_s2=A.astype(np.float32),
        lambda1_s=np.array([l1]),
        lambda2_s2=np.array([l2]),
    )

    for mode, sp in spectra.items():
        np.save(table_dir/f'{mode}_singular_values.npy', sp['singular_values'])
        np.save(table_dir/f'{mode}_cumulative_energy.npy', sp['cumulative_energy'])

    print('Computing calibration fields...')
    cal = compute_fields(case, frames_roi, split['cal'], fc.frozen_alpha, ref_mask_roi, params, cache_dir, cfg, 'calibration')
    cal['diagnostics'].to_csv(table_dir/'calibration_field_diagnostics.csv', index=False)
    bridge = bridge_validation(case, split['cal'], cal, ref_sdf, roi, cfg)
    bridge.to_csv(table_dir/'calibration_bridge_validation.csv', index=False)

    mean_tp = float(bridge['target_preserving_dice'].mean())
    mean_rg = float(bridge['rigid_translation_dice'].mean())
    dice_drop = float(mean_rg - mean_tp)
    max_fold = float(cal['diagnostics']['fold_fraction'].max())
    max_extreme = float(cal['diagnostics']['extreme_fraction'].max())
    max_core_dev = float(cal['diagnostics']['core_max_deviation_mm'].max())
    common99 = rec.get('common_K_99pct_energy')

    tracking_ok = bool(dice_drop <= fc.max_calibration_dice_drop_vs_rigid)
    deformation_ok = bool(max_fold <= fc.max_fold_fraction and max_extreme <= fc.max_extreme_fraction and max_core_dev <= 1e-9)
    rank_ok = bool(rec.get('common_K_99pct_supported', False) and common99 is not None and common99 >= 1)
    ready = bool(tracking_ok and deformation_ok and rank_ok)

    decision = {
        'case_id': cfg.case_id,
        'frozen_alpha': float(fc.frozen_alpha),
        'frozen_beta_from_prior_target_calibration': float(fc.frozen_beta),
        **params,
        'lambda1_s': float(l1),
        'lambda2_s2': float(l2),
        'fit_only_rank_recommendation': rec,
        'calibration_mean_target_preserving_dice': mean_tp,
        'calibration_mean_rigid_dice': mean_rg,
        'calibration_mean_dice_drop_vs_rigid': dice_drop,
        'calibration_max_fold_fraction': max_fold,
        'calibration_max_extreme_fraction': max_extreme,
        'calibration_max_core_deviation_from_rigid_mm': max_core_dev,
        'bridge_tracking_ok': tracking_ok,
        'bridge_deformation_ok': deformation_ok,
        'rank_ready': rank_ok,
        'pod_field_ready': ready,
        'pod_field_ready_uses_test_labels': False,
        'recommended_common_K_99pct_energy': common99,
        'old_K_12_supported_for_all_representations': rec['old_K_supported_for_all_representations'],
        'field_definition': 'B_TP = w*(-t) + (1-w)*B_dense; D_TP_mm = -B_TP*grid_mm',
    }
    (table_dir/'target_preserving_rank_decision.json').write_text(json.dumps(decision, indent=2))
    (root/'protocol.json').write_text(json.dumps({'base_config': asdict(cfg), 'field_config': asdict(fc), 'blend_parameters': params}, indent=2))

    plot_field_example(case, frames, roi, split['fit'], fit, params, cfg, fig_dir)
    plot_rank(rank_table, spectra, rec, fc, fig_dir)
    plot_bridge(bridge, fig_dir)

    archive = Path(shutil.make_archive(str(root), 'zip', root_dir=root))
    return {
        'case': case, 'split': split, 'roi': roi, 'frames': frames,
        'blend_parameters': params, 'fit_fields': fit, 'calibration_fields': cal,
        'lambda1_s': l1, 'lambda2_s2': l2,
        'rank_table': rank_table, 'spectra': spectra, 'recommendations': rec,
        'bridge_table': bridge, 'decision': decision,
        'output_root': root, 'zip_path': archive,
    }


def self_test():
    H = W = 90
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    mask = ((xx-45)**2 + (yy-45)**2) <= 9**2
    F = np.zeros((H,W,2)); B = np.zeros_like(F)
    F[...,0] = 5; F[...,1] = -3
    B[...,0] = -5 + 0.02*(xx-45)
    B[...,1] = 3 - 0.015*(yy-45)
    params = {'core_margin_mm':5.0, 'taper_mm':12.0}
    c = construct_target_preserving(F, B, mask, 1.0, params)
    if c['core_max_deviation_mm'] > 1e-10: raise AssertionError(c['core_max_deviation_mm'])
    if np.min(c['weight']) < -1e-12 or np.max(c['weight']) > 1+1e-12: raise AssertionError('weight')
    if not np.any((c['weight']>0)&(c['weight']<1)): raise AssertionError('no taper')
    return {
        'target_core_rigid': 'PASS',
        'core_max_deviation_mm': float(c['core_max_deviation_mm']),
        'weight_min': float(np.min(c['weight'])),
        'weight_max': float(np.max(c['weight'])),
        'transition_present': True,
    }
