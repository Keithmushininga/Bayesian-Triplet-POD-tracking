"""Definitive controlled spontaneous-motion study of Triplet-POD (Paper 1, Supporting Information).

Reuses the uploaded study code unchanged (run_principal_validation.py: spatial coupling, events, blocks,
residual covariance, FastEvaluator with its numerical guard; original_triplet_phantom.py: Phantom and
TripletPOD). Changes are confined to this driver:
  * C2 event generator (continuous acceleration) with truth at 600 Hz, so 4, 8, 15 and 30 Hz are exact
    decimations (no interpolation between grid points).
  * 30 event-free calibration seeds (100-129) and 30 disjoint test seeds (400-430 without 416; a seed is
    replaced when its out-of-span field keeps < 2% of its norm after orthogonalization, the uploaded guard).
  * Tracking noise: i.i.d. Gaussian, 0 or 0.2 mm per displacement component, added to the observed DVFs.
    Models are fitted and filtered on the noisy observations; all errors are scored against the
    noise-free truth.
  * Primary detection measure: sequence-level AUROC of the event-window maximum NIS against the same window
    of the event-free twin (threshold-free). Secondary: hits at a frame threshold locked on the calibration
    cohort (99th percentile), with the twin's alarms in the same window.
  * Leakage: displacement read-out change produced by each channel (D, V, A) of an in-span event, relative
    to the true event displacement (noise-free, linear decomposition).
  * Kalman handoff: filtering continues chronologically through the residual-covariance block (35-40 s) before
    the held-out evaluation, so each one-step prediction uses the posterior from the immediately preceding frame.
    (The uploaded evaluator restarted the test from the state at 35 s; corrected here, checked by guard().)
Usage: python definitive_study.py <noise_mm> <outdir>
"""
import sys, time
import numpy as np
import pandas as pd
import breathing_sim as _bs
_bs.FS_TRUE = 600.0
import run_principal_validation as rp
from original_triplet_phantom import TripletPOD, causal_derivatives, kalman_run

FPS = (4.0, 8.0, 15.0, 30.0)
K = 8
CAL_SEEDS = range(100, 130)
TEST_SEEDS = [s for s in range(400, 431) if s != 416]   # seed 416 replaced by 430: its out-of-span field kept
                                                         # only 1.8% of its norm (< 2% guard in make_base)
Q_THR = 0.99
REPS = ('D', 'DV', 'DA', 'DVA')
KINDS = ('cough', 'sneeze', 'sigh', 'pause', 'shift')
GEOMS = ('within_basis', 'mixed', 'outside_basis')


def observed(D, seed, fps, noise):
    if noise == 0:
        return D
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(fps * 10), int(noise * 1000), 31]))
    return D + rng.normal(0, noise, D.shape)


def handoff(m, cov):
    """Continue Kalman filtering chronologically through the residual-covariance block (35-40 s), so the first
    held-out prediction uses the posterior from the immediately preceding frame. These frames precede the test
    period; no test observation is used."""
    Mc, Pc, _, _ = kalman_run(m.Y[:, cov], m.A, m.Q, m.R, m.m_cal_end, m.P_cal_end, m.equilibrium)
    m.m_cal_end, m.P_cal_end = Mc[:, -1].copy(), Pc[-1].copy()
    return m


def guard(K=8, rep='DVA', fps=8.0, seed=98765):
    """The fast evaluator after the handoff must equal one uninterrupted Kalman run from the end of calibration
    through the covariance block and the test block (clean and with an event), and the uploaded slow evaluator."""
    base = rp.make_base(seed, 16); ts, D = rp.make_sampled_clean(base, fps); fit, qr, cov, test = rp.blocks(ts)
    m = TripletPOD(K=K, rep=rep, fps=fps).build(D, fit, qr, test)
    m0, P0 = m.m_cal_end.copy(), m.P_cal_end.copy()
    handoff(m, cov); R = rp.cov_residual_clean(m, D, cov); fe = rp.FastEvaluator(m, D, test, R)
    de, _, _ = rp.make_event(base, 'cough', ts, 'within_basis')
    for Dx, out in ((D, fe.base), (D + de, fe.event(de, D + de))):
        Y = m.V.T @ (m.build_Z(Dx) - m.muZ[:, None]) if hasattr(m, 'build_Z') else None
        if Y is None:
            mm = TripletPOD(K=K, rep=rep, fps=fps).build(Dx, fit, qr, test); Y = mm.Y
        idx = np.concatenate([cov, test])
        M, P, Rr, S = kalman_run(Y[:, idx], m.A, m.Q, m.R, m0, P0, m.equilibrium)
        nis = np.array([Rr[:, t] @ np.linalg.solve(S[t], Rr[:, t]) for t in range(len(idx))]) / (m.c * K)
        err = np.max(np.abs(nis[len(cov):] - out['nis']))
        if err > 1e-6 * max(1.0, np.abs(out['nis']).max()):
            raise AssertionError(f'handoff mismatch vs continuous Kalman run: {err}')
        slow = rp.evaluate(m, Dx, test, R, Dx)
        for k in ('prior', 'post', 'nis', 'cov_frame', 'area_frame'):
            e2 = np.max(np.abs(out[k] - slow[k]))
            if e2 > 1e-7: raise AssertionError(f'fast vs slow mismatch {k}: {e2}')
    return True


def fitted(D_obs, D_true, fps, rep, blocks):
    fit, qr, cov, test = blocks
    m = TripletPOD(K=K, rep=rep, fps=fps).build(D_obs, fit, qr, test)
    handoff(m, cov)
    R = rp.cov_residual_clean(m, D_obs, cov)
    fe = rp.FastEvaluator(m, D_obs, test, R)
    fe.base = fe.run(fe.Yclean, D_true[:, test])           # score against the noise-free truth
    return m, fe


def leakage(m, de, mask):
    left = np.flatnonzero(np.linalg.norm(de, axis=0) > 1e-12)
    u = de[:, left[0]] / np.linalg.norm(de[:, left[0]]); c = u @ de
    dv, da = causal_derivatives(c[None, :], 1 / m.fps)
    spec = {'D': [('disp', c)], 'DV': [('disp', c), ('vel', m.lam1 * dv[0])],
            'DA': [('disp', c), ('acc', m.lam2 * da[0])],
            'DVA': [('disp', c), ('vel', m.lam1 * dv[0]), ('acc', m.lam2 * da[0])]}[m.rep]
    N2 = m.M2N; true = np.linalg.norm(de[:, mask]); out = {}
    for bi, (name, b) in enumerate(spec):
        blk = np.zeros((m.V.shape[0], len(c))); blk[bi * N2:(bi + 1) * N2] = u[:, None] * b[None, :]
        out[f'leak_{name}'] = float(np.linalg.norm((m.VD @ (m.V.T @ blk))[:, mask]) / true)
    return out


def rmse(e, m):
    return float(np.sqrt(np.mean(e[:, m]**2)))


def run(noise, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    for rep_ in REPS:
        for fps_ in (4.0, 30.0):
            assert guard(K=K, rep=rep_, fps=fps_)
    # thresholds from the event-free calibration cohort (same noise level)
    thr_rows, thr = [], {}
    for fps in FPS:
        pool = {r: [] for r in REPS}
        for seed in CAL_SEEDS:
            base = rp.make_base(seed, 16); ts, D = rp.make_sampled_clean(base, fps); bl = rp.blocks(ts)
            Do = observed(D, seed, fps, noise)
            for rep in REPS:
                _, fe = fitted(Do, D, fps, rep, bl); pool[rep].append(fe.base['nis'])
        for rep in REPS:
            v = np.concatenate(pool[rep]); thr[(fps, rep)] = float(np.quantile(v, Q_THR))
            thr_rows.append(dict(fps=fps, rep=rep, noise_mm=noise, threshold=thr[(fps, rep)], n_frames=len(v)))
        print(f'noise {noise}: thresholds fps={fps} ({time.time() - t0:.0f} s)', flush=True)
    pd.DataFrame(thr_rows).to_csv(f'{outdir}/thresholds.csv', index=False)
    rows = []
    for fps in FPS:
        for seed in TEST_SEEDS:
            base = rp.make_base(seed, 16); ts, D = rp.make_sampled_clean(base, fps); bl = rp.blocks(ts); test = bl[3]
            Do = observed(D, seed, fps, noise)
            ev = {(k, g): rp.make_event(base, k, ts, g) for k in KINDS for g in GEOMS}
            for rep in REPS:
                m, fe = fitted(Do, D, fps, rep, bl); null = fe.base; th = thr[(fps, rep)]
                clean_fa = float(np.mean(null['nis'] > th))
                for (k, g), (de, mask, lab) in ev.items():
                    w = mask[test]
                    out = fe.event(de, D + de)                  # observed = noisy clean + event; truth = clean + event
                    hit = np.flatnonzero(out['nis'][w] > th)
                    r = dict(noise_mm=noise, fps=fps, seed=seed, rep=rep, event=k, geometry=g,
                             onset=float(lab.iloc[0].onset), frames=int(w.sum()),
                             rmse_prior_evt=rmse(out['prior_err'], w), rmse_prior_null=rmse(null['prior_err'], w),
                             rmse_post_evt=rmse(out['post_err'], w), rmse_post_null=rmse(null['post_err'], w),
                             coverage_evt=float(out['cov_frame'][w].mean()), coverage_null=float(null['cov_frame'][w].mean()),
                             area_mm2=float(null['area_frame'][w].mean()),
                             nis_max_evt=float(out['nis'][w].max()), nis_max_null=float(null['nis'][w].max()),
                             hit=float(len(hit) > 0), twin_alarm=float(np.any(null['nis'][w] > th)),
                             delay_s=float(hit[0] / fps) if len(hit) else np.nan, clean_frame_fa=clean_fa)
                    r['incr_prior'] = r['rmse_prior_evt'] - r['rmse_prior_null']
                    if g == 'within_basis' and noise == 0:
                        r.update(leakage(m, de, mask))
                    rows.append(r)
        print(f'noise {noise}: test fps={fps} done ({time.time() - t0:.0f} s)', flush=True)
    pd.DataFrame(rows).to_csv(f'{outdir}/results.csv', index=False)
    print(f'noise {noise}: finished in {time.time() - t0:.0f} s, {len(rows)} rows', flush=True)


if __name__ == '__main__':
    run(float(sys.argv[1]), sys.argv[2])
