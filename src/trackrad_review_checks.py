"""Three checks on the existing method. Nothing is tuned and the method is not changed.
 1 read-out : displacement recovered from the Triplet subspace by orthogonal projection of displacement alone (least squares)
 2 whiteness: serial correlation of the standardised one-step innovations (D, DV, DA, DVA)
 3 latency  : single-thread time of every per-frame step, on held-out frames
"""
import time, numpy as np, pandas as pd
from pathlib import Path
import trackrad_final_test as fe
tpr, btp, tro, coh = fe.tpr, fe.btp, fe.tro, fe.coh
CTX = {}                                    # cfg, fc, by are set by the caller
MODES, LAGS, N_PERM, N_TIMED = ("D", "DV", "DA", "DVA"), (1, 2, 3), 999, 8


_new_fields = fe.new_fields
def _record_alpha(frames, ref_mask, alpha, params, cfg):
    CTX["alpha"] = alpha; return _new_fields(frames, ref_mask, alpha, params, cfg)
fe.new_fields = _record_alpha               # the smoothness level chosen for this patient is needed by the timing


def _split(T, cfg):
    s = tro.chronological_split(T, cfg.fit_fraction, cfg.calibration_fraction); s = s if isinstance(s, dict) else dict(zip(("fit", "cal", "test"), s)); return {k: np.asarray(v, int) for k, v in s.items()}


def _triplet(D, dt, fit, fc):
    V, A = tpr.causal_derivatives(D, dt, fc.derivative_window, fc.derivative_polyorder); l1, l2 = tpr.triplet_weights(D[fit], V[fit], A[fit]); return V, A, l1, l2


def serial(U, rng):
    """Mean lag autocorrelation over components, and a frame-permutation test of the summed squared autocorrelations."""
    X = U - U.mean(0); X = X[:, X.std(0) > 1e-12]; v = (X ** 2).sum(0); r = lambda Y: np.array([(Y[k:] * Y[:-k]).sum(0) / v for k in LAGS]); R = r(X); q = (R ** 2).sum()
    null = np.array([(r(X[rng.permutation(len(X))]) ** 2).sum() for _ in range(N_PERM)]); return R.mean(1), (1 + (null >= q).sum()) / (N_PERM + 1), np.abs(U.mean(0)).mean()


def readout(D, case, sp, sdf, roi, ref):
    cfg, fc = CTX["cfg"], CTX["fc"]; fit, te = sp["fit"], sp["test"]; T, shp, full = len(D), D.shape[1:], case["first_label"].shape; V, A, l1, l2 = _triplet(D, case["dt_s"], fit, fc)
    if not tpr.rank_audit(D[fit], V[fit], A[fit], l1, l2, fc)[2]["old_K_supported_for_all_representations"]: return None
    Z = tpr.representation_matrix(D, V, A, l1, l2, "DVA"); X = tpr.representation_matrix(D, V, A, l1, l2, "D"); p = X.shape[1]
    def basis(M): mu = M.mean(0); return mu, np.linalg.svd(M - mu, full_matrices=False)[2][:12].T
    m, Q = basis(X[fit]); mu, W = basis(Z[fit]); WD = W[:p]; d = X - m; y = (Z - mu) @ W; s = np.linalg.svd(WD, full_matrices=False); U = s[0][:, s[1] > 1e-10 * s[1][0]]
    B = np.linalg.lstsq(y[fit], d[fit], rcond=None)[0].T                                   # best linear map from the Triplet coefficients on the fitting frames
    rec = dict(Classical=d @ Q @ Q.T, Enriched=y @ WD.T, LeastSquares=d @ U @ U.T)
    masks = [tro.embed_roi_mask(tpr.propagate_sdf_from_D(sdf, x, cfg.grid_mm), full, roi) for x in (m + rec["LeastSquares"][te]).reshape(len(te), *shp)]
    tab = btp.evaluate_mask_sequence("x", np.array(masks), case, te, cfg); en = [btp.evaluate_mask_sequence("x", np.array([tro.embed_roi_mask(tpr.propagate_sdf_from_D(sdf, x, cfg.grid_mm), full, roi) for x in (m + rec[k][te]).reshape(len(te), *shp)]), case, te, cfg) for k in ("Classical", "Enriched")]
    F = pd.concat([t[["frame", "dice", "center_distance_mm", "manual_displacement_amplitude_mm"]].assign(stage=k) for k, t in zip(("Classical", "Enriched", "Enriched, least-squares read-out"), (en[0], en[1], tab))])
    sq = lambda k, i: float(((d[i] - rec[k][i]) ** 2).sum()); info = dict(readout_map_difference=float(np.linalg.norm(B - WD) / np.linalg.norm(WD)))
    for n, i in (("fit", fit), ("test", te)):
        c, e, l = (sq(k, i) for k in rec); info.update({f"sq_classical_{n}": c, f"sq_enriched_{n}": e, f"sq_least_squares_{n}": l, f"readout_share_{n}": (e - l) / (e - c) if e > c else np.nan})
    return F, info


def whiteness(D, case, sp, seed=0):
    cfg, fc, by = CTX["cfg"], CTX["fc"], CTX["by"]; V, A, l1, l2 = _triplet(D, case["dt_s"], sp["fit"], fc); out = []; rng = np.random.default_rng(seed)
    for mode in MODES:
        Z = tpr.representation_matrix(D, V, A, l1, l2, mode); m = coh.fit_gaussian_representation_model(mode, Z[sp["fit"]], Z[sp["cal"]], D.shape[1:], by); l = m["gaussian_calibration"]["records"][-1]; x, P = l["m"].copy(), l["P"].copy(); U = []
        for y in btp.project_representation(Z[sp["test"]], m["pod"]):
            xp = m["A"] @ x; Pp = btp.floor_covariance(m["A"] @ P @ m["A"].T + m["Q"], by.covariance_floor); r = y - xp; S = btp.floor_covariance(Pp + m["R"], by.covariance_floor); U.append(np.linalg.solve(np.linalg.cholesky(S), r))
            G = np.linalg.solve(S.T, Pp.T).T; x = xp + G @ r; I = np.eye(len(x)) - G; P = btp.floor_covariance(I @ Pp @ I.T + G @ m["R"] @ G.T, by.covariance_floor)
        U = np.array(U); a, pval, mean = serial(U, rng); out.append(dict(mode=mode, frames=len(U), lag1=a[0], lag2=a[1], lag3=a[2], p_permutation=pval, mean_abs_component_mean=mean, mean_nis_over_K=float((U ** 2).sum(1).mean() / U.shape[1])))
    return pd.DataFrame(out)


def latency(fr, ref, D, case, sp, sdf, roi, alpha, par):
    cfg, fc, by = CTX["cfg"], CTX["fc"], CTX["by"]; V, A, l1, l2 = _triplet(D, case["dt_s"], sp["fit"], fc); Z = tpr.representation_matrix(D, V, A, l1, l2, "DVA"); m = coh.fit_gaussian_representation_model("DVA", Z[sp["fit"]], Z[sp["cal"]], D.shape[1:], by)
    pod, l, shp, full = m["pod"], m["gaussian_calibration"]["records"][-1], D.shape[1:], case["first_label"].shape; x, P = l["m"].copy(), l["P"].copy(); te = sp["test"]; te = te[np.unique(np.linspace(0, len(te) - 1, N_TIMED).astype(int))]; rows = []
    import cv2; nt = cv2.getNumThreads(); cv2.setNumThreads(1); r, c = np.nonzero(ref); mg, R = fe.CFG["template_margin_px"], fe.CFG["template_search_px"]; y0, y1, x0, x1 = max(0, r.min() - mg), min(ref.shape[0], r.max() + mg + 1), max(0, c.min() - mg), min(ref.shape[1], c.max() + mg + 1); tp = fr[0][y0:y1, x0:x1].astype(np.float32)
    try:
        for j, k in enumerate((te[0], *te)):                                     # the first pass is a warm-up and is dropped
            q = {}; t = [time.perf_counter()]; tick = lambda n: (t.append(time.perf_counter()), q.__setitem__(n, 1e3 * (t[-1] - t[-2])))
            f = fe.hs_from(fr[0], fr[k], alpha, cfg); sh = tro.robust_target_translation_grid(f, ref); tick("Optical flow, reference to current"); b = fe.hs_from(fr[k], fr[0], alpha, cfg); tick("Optical flow, current to reference")
            S = fr[k][max(0, y0 - R):y1 + R, max(0, x0 - R):x1 + R].astype(np.float32); cv2.minMaxLoc(cv2.matchTemplate(S, tp, cv2.TM_CCOEFF_NORMED)); tick("Template match and cross-check")
            d = tpr.construct_target_preserving(np.broadcast_to(np.asarray(sh, float), (*ref.shape, 2)), b, ref, cfg.grid_mm, par)["D_tp_mm"]; tick("Target-preserving field")
            w = fc.derivative_window; W = np.concatenate([D[max(0, k - w + 1):k], d[None]]); v, a = tpr.causal_derivatives(W, case["dt_s"], w, fc.derivative_polyorder); tick("Causal derivatives")
            z = tpr.representation_matrix(d[None], v[-1:], a[-1:], l1, l2, "DVA"); y = btp.project_representation(z, pod)[0]; tick("Projection")
            xp = m["A"] @ x; Pp = m["A"] @ P @ m["A"].T + m["Q"]; Sg = Pp + m["R"]; G = np.linalg.solve(Sg, Pp).T; x1_ = xp + G @ (y - xp); I = np.eye(len(x)) - G; P1 = btp.floor_covariance(I @ Pp @ I.T + G @ m["R"] @ G.T, by.covariance_floor); tick("Kalman update")
            u = btp.reconstruct_displacement_mm(x1_, pod, shp); tro.embed_roi_mask(tpr.propagate_sdf_from_D(sdf, u, cfg.grid_mm), full, roi); tick("Reconstruction and contour")
            np.sqrt(np.maximum(btp.mapped_displacement_variance_mm2(P1, pod, shp, m["residual_variance_mm2"]), 0)); tick("Posterior SD map"); q["Total"] = sum(q.values())
            if j: rows.append(dict(frame=int(k), interval_ms=1e3 * case["dt_s"], roi_pixels=int(ref.size), **q))
    finally: cv2.setNumThreads(nt)
    return pd.DataFrame(rows)


def run_checks(path, fr, ref, roi, case, test, E, aux, flag, D, N):
    """Called once per patient by the pipeline (it replaces the example export)."""
    cfg, fc = CTX["cfg"], CTX["fc"]; out = Path(path).parent; cid = Path(path).name.replace("_examples.npz", ""); sp = _split(len(fr), cfg); sdf = tro.signed_distance_mm(ref, cfg.grid_mm); par = tpr.blend_parameters(ref, cfg.grid_mm, fc); lab = [bool(np.any(case["labels_eval_only"][int(k)])) for k in sp["test"]]
    a, b, w = [], [], []
    for n in ("converged", "checked"):
        q = readout(N[n][1], case, sp, sdf, roi, ref)
        if q is None: print(f"[{cid}] K=12 not supported: checks skipped"); return
        a.append(q[0].assign(case_id=cid, frontend=n, labelled=np.tile(lab, 3))); b.append(dict(case_id=cid, frontend=n, **q[1])); w.append(whiteness(N[n][1], case, sp).assign(case_id=cid, frontend=n))
    pd.concat(a).to_csv(out / f"{cid}_readout.csv", index=False); pd.DataFrame(b).to_csv(out / f"{cid}_readoutinfo.csv", index=False); pd.concat(w).to_csv(out / f"{cid}_whiteness.csv", index=False)
    latency(fr, ref, N["converged"][1], case, sp, sdf, roi, CTX["alpha"], par).assign(case_id=cid).to_csv(out / f"{cid}_latency.csv", index=False)


def _boot(x, f=np.mean, B=10000):
    x = np.asarray(pd.Series(x).dropna(), float); r = np.random.default_rng(20261224).integers(0, len(x), (B, len(x))); return f(x), *np.quantile(f(x[r], axis=1), [.025, .975])


def summary(folder, exclude=()):
    from scipy.stats import wilcoxon
    L = lambda s: (lambda x: x[~x.case_id.isin(exclude)])(pd.concat([pd.read_csv(f) for f in sorted((Path(folder) / "cases").glob(f"*_{s}.csv"))], ignore_index=True)); F, I, W, T = L("readout"), L("readoutinfo"), L("whiteness"), L("latency"); F = F[F.labelled]; ls = "Enriched, least-squares read-out"
    P = F.groupby(["frontend", "stage", "case_id"]).agg(cd=("center_distance_mm", "mean"), dice=("dice", "mean")).reset_index(); t1 = P.groupby(["frontend", "stage"]).agg(patients=("case_id", "nunique"), mean_cd_mm=("cd", "mean"), median_cd_mm=("cd", "median"), median_dice=("dice", "median")); t2 = []
    for n, g in P.groupby("frontend"):
        w = g.pivot(index="case_id", columns="stage", values="cd")
        for a, b in ((ls, "Enriched"), (ls, "Classical"), ("Enriched", "Classical")): d = (w[a] - w[b]).dropna(); e = _boot(d); t2.append(dict(frontend=n, comparison=f"{a} - {b}", patients=len(d), mean_mm=e[0], ci_low=e[1], ci_high=e[2], median_mm=d.median(), better=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum()), p=float(wilcoxon(d).pvalue) if (d.abs() > 1e-9).any() else 1.))
    s = I.groupby("frontend")[["sq_classical_test", "sq_enriched_test", "sq_least_squares_test"]].sum(); t3 = pd.DataFrame(dict(pooled_readout_share_test=(s.sq_enriched_test - s.sq_least_squares_test) / (s.sq_enriched_test - s.sq_classical_test), median_patient_readout_share_test=I.groupby("frontend").readout_share_test.median(), max_readout_map_difference=I.groupby("frontend").readout_map_difference.max()))
    t4 = W.groupby(["frontend", "mode"]).agg(patients=("case_id", "nunique"), median_lag1=("lag1", "median"), q25=("lag1", lambda x: x.quantile(.25)), q75=("lag1", lambda x: x.quantile(.75)), median_lag2=("lag2", "median"), patients_p05=("p_permutation", lambda x: int((x < .05).sum())), white_noise_expectation=("frames", lambda x: float((-1 / x).median())))
    c = [k for k in T.columns if k not in ("frame", "interval_ms", "roi_pixels", "case_id")]; t5 = T[c].describe(percentiles=[.5, .95]).T[["50%", "95%", "max"]].rename(columns={"50%": "median_ms", "95%": "p95_ms", "max": "max_ms"}); t5["frames_over_interval_percent"] = np.nan; t5.loc["Total", "frames_over_interval_percent"] = 100 * (T.Total > T.interval_ms).mean()
    d = Path(folder) / "report"; d.mkdir(exist_ok=True); R = dict(readout_accuracy=t1.reset_index(), readout_comparisons=pd.DataFrame(t2), readout_share=t3.reset_index(), innovation_whiteness=t4.reset_index(), latency=t5.reset_index(names="step"))
    for k, v in R.items(): v.to_csv(d / f"{k}.csv", index=False)
    return R
