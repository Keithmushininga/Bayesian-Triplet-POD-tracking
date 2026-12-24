"""Converged optical flow and flow/template cross-check, FINAL TEST on the eligible patients never used before.

  flow      : the manuscript's front end (Horn-Schunck, 80 Jacobi iterations per warp, not converged)
  converged : the same equations, pyramid, warps and alpha, solved to convergence by successive over-relaxation (SOR)
  template  : tumour shift from template matching alone, same converged surrounding flow
  checked   : tumour shift from the converged flow and from template matching. Agreement within 5 mm: average.
              Otherwise: the one closer to the last accepted position, and the frame is flagged.
Only the motion field changes; POD, Triplet, Bayesian and metric code is the pipeline's own. Causal; the only contour used
is frame 0. The manuscript's solver is run through an equivalent C routine (checked at start-up) to save time.
"""
from __future__ import annotations
import copy, ctypes, json, os, subprocess, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import correlate, distance_transform_edt, shift as nd_shift
import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr
import trackrad_bayesian_triplet_pod_final as btp
import trackrad_dva_state_space_ablation as abl
import trackrad_corrected_cohort_v2 as coh

VERSION = "final-test-B-1.2 (2026-12-22)"
CFG = dict(sor_iterations=1500, sor_omega=1.98, sor_tol=1e-5, agree_mm=5.0, template_margin_px=6, template_search_px=20, init_taper_per_mm_shift=2.0, gross_error_mm=5.0)
FRONTENDS = ("flow", "converged", "template", "checked")
ABLATION_FRONTENDS = ("flow", "converged", "checked")                    # D / DV / DA / DVA, with and without the filter
EXTRA = ("Enriched DV", "Enriched DA", "Bayesian D", "Bayesian DV", "Bayesian DA")
DESIGN = ("A_001", "A_023", "A_026", "C_002")               # patients on which the cross-check was designed
STAGES = ("Motion field (no POD)", "Classical", "Enriched", "Bayesian")
LOCK = tuple(f"{x} (tumour shift restored)" for x in STAGES[1:])    # design A: as SPLIT, then D = w_t S + (1 - w_t) D_POD with the pipeline's weight w_t
SPLIT = tuple(f"{x} (shift separate)" for x in STAGES[1:])     # D_t = S(t_t) + E_t; POD / Triplet / filter model E_t only
PLAN = {"version": VERSION, "settings": CFG,
        "patients": "every eligible TrackRAD2025 patient except A_001 and the 24 originally preselected ones; each run once; failures reported, not replaced",
        "frames": "held-out frames with a non-empty manual contour", "test": "two-sided Wilcoxon signed-rank on patient values, alpha 0.05; bootstrap 95% CI of the mean change",
        "primary": "patient mean centroid distance: Enriched with cross-checked front end - Enriched with current front end",
        "secondary (Holm)": ["patient mean Dice: same comparison", "centroid distance, cross-checked front end: Enriched - Classical", "centroid distance, cross-checked front end: Bayesian - Enriched", "centroid distance, cross-checked front end: Enriched - motion field without POD", "centroid distance, Enriched: cross-checked - converged flow alone (does template matching add anything to a properly solved flow?)"],
        "exploratory": "everything else, including template matching alone, D/DV/DA/DVA with and without the filter, innovation and uncertainty against error, choices made when the two shifts disagree, design A (tumour shift restored) and the surrounding motion"}
PUBLISHED_A001 = {"Classical": (.905, 1.84), "Enriched": (.903, 1.81), "Bayesian": (.905, 1.64)}
EARLIER = {'A_009': {'Bayesian': (0.906670677, 1.748921322), 'Classical': (0.905730942, 1.790925874), 'Enriched': (0.906462167, 1.748921322)}, 'A_010': {'Bayesian': (0.834790774, 1.047525439), 'Classical': (0.835388302, 1.021256406), 'Enriched': (0.831072177, 1.077774361)}, 'A_015': {'Bayesian': (0.898570698, 1.029339041), 'Classical': (0.899474179, 0.999459275), 'Enriched': (0.895677038, 1.110868762)}, 'A_023': {'Bayesian': (0.597718415, 11.112951335), 'Classical': (0.778812548, 6.574907078), 'Enriched': (0.704985067, 7.763705897)}, 'A_026': {'Bayesian': (0.199581753, 22.478291907), 'Classical': (0.508214997, 11.568196845), 'Enriched': (0.317197405, 17.06280254)}, 'A_030': {'Bayesian': (0.899747355, 2.820809623), 'Classical': (0.864058601, 4.001647888), 'Enriched': (0.895108014, 3.080424953)}, 'B_010': {'Bayesian': (0.905799511, 0.909089667), 'Classical': (0.90097327, 1.094987128), 'Enriched': (0.905680334, 0.896359574)}, 'B_011': {'Bayesian': (0.939721788, 2.233383907), 'Classical': (0.937692158, 2.246447278), 'Enriched': (0.938083803, 2.233383907)}, 'B_013': {'Bayesian': (0.772239771, 2.385133167), 'Classical': (0.796255373, 1.650448833), 'Enriched': (0.801042308, 1.558856625)}, 'B_017': {'Bayesian': (0.933140022, 1.478418467), 'Classical': (0.933722608, 1.395435955), 'Enriched': (0.933350935, 1.424773266)}, 'B_018': {'Bayesian': (0.529266793, 2.382991162), 'Classical': (0.549707727, 1.655151201), 'Enriched': (0.550453302, 1.155213113)}, 'B_026': {'Bayesian': (0.867253807, 2.202678143), 'Classical': (0.871932914, 2.222814366), 'Enriched': (0.873639682, 2.04170781)}, 'C_001': {'Bayesian': (0.89699088, 1.065295083), 'Classical': (0.930706343, 0.621956356), 'Enriched': (0.928310239, 0.613032118)}, 'C_002': {'Bayesian': (0.613713621, 5.675755427), 'Classical': (0.730026624, 2.819349421), 'Enriched': (0.665126204, 4.716830344)}, 'C_004': {'Bayesian': (0.899153012, 2.943984212), 'Classical': (0.898990949, 3.081501838), 'Enriched': (0.899153012, 2.943984212)}, 'C_014': {'Bayesian': (0.888968955, 1.023381535), 'Classical': (0.899418913, 0.855979059), 'Enriched': (0.899872567, 0.81601137)}, 'C_018': {'Bayesian': (0.911791147, 1.204653064), 'Classical': (0.911791147, 1.204653064), 'Enriched': (0.911791147, 1.204653064)}, 'X_001': {'Bayesian': (0.87964958, 1.061782618), 'Classical': (0.879400654, 0.98877899), 'Enriched': (0.883670878, 0.882956277)}, 'X_002': {'Bayesian': (0.890369926, 0.670178645), 'Classical': (0.895536992, 0.578544889), 'Enriched': (0.893742451, 0.663772659)}, 'X_003': {'Bayesian': (0.907484521, 1.329589498), 'Classical': (0.906486709, 1.4774207), 'Enriched': (0.906957649, 1.497766876)}, 'X_004': {'Bayesian': (0.79720444, 4.434525474), 'Classical': (0.794942074, 4.325381821), 'Enriched': (0.797970822, 4.640435946)}, 'X_005': {'Bayesian': (0.86550191, 3.548556988), 'Classical': (0.868166368, 3.286132737), 'Enriched': (0.867009184, 3.360312391)}, 'X_006': {'Bayesian': (0.886280446, 1.22091748), 'Classical': (0.889277457, 1.147789097), 'Enriched': (0.887921834, 1.147789097)}}


# ---------------------------------------------------------------- trackers (shift = (u, v) = (columns, rows) in pixels)
def _centroid(m):
    r, c = np.nonzero(m); return np.array([c.mean(), r.mean()])


C_SOURCE = r"""#include <math.h>
#include <stdlib.h>
#include <string.h>
#define C(v,n) ((v)<0?0:((v)>=(n)?(n)-1:(v)))
/* Horn-Schunck increment given Ix,Iy,It (same Jacobi update as the pipeline) */
int hs(const double*Ix,const double*Iy,const double*It,int H,int W,double alpha,int iters,double tol,double*u,double*v){
  double*un=malloc(H*W*8),*vn=malloc(H*W*8);int k;memset(u,0,H*W*8);memset(v,0,H*W*8);
  for(k=0;k<iters;k++){double d=0;
    for(int y=0;y<H;y++){int a=C(y-1,H)*W,b=y*W,c=C(y+1,H)*W;for(int x=0;x<W;x++){int l=C(x-1,W),r=C(x+1,W);
      double ub=(u[a+l]+u[a+r]+u[c+l]+u[c+r])/12+(u[a+x]+u[c+x]+u[b+l]+u[b+r])/6,vb=(v[a+l]+v[a+r]+v[c+l]+v[c+r])/12+(v[a+x]+v[c+x]+v[b+l]+v[b+r])/6;
      int i=b+x;double R=(Ix[i]*ub+Iy[i]*vb+It[i])/(alpha*alpha+Ix[i]*Ix[i]+Iy[i]*Iy[i]+1e-12);un[i]=ub-Ix[i]*R;vn[i]=vb-Iy[i]*R;
      double e=fabs(un[i]-u[i]),f=fabs(vn[i]-v[i]);if(e>d)d=e;if(f>d)d=f;}}
    memcpy(u,un,H*W*8);memcpy(v,vn,H*W*8);if(d<tol){k++;break;}}
  free(un);free(vn);return k;}
int sor(const double*Ix,const double*Iy,const double*It,int H,int W,double al,int iters,double tol,double om,double*u,double*v){int k;memset(u,0,H*W*8);memset(v,0,H*W*8);
 for(k=0;k<iters;k++){double d=0;for(int y=0;y<H;y++){int a=C(y-1,H)*W,b=y*W,c=C(y+1,H)*W;for(int x=0;x<W;x++){int l=C(x-1,W),r=C(x+1,W),i=b+x;
  double ub=(u[a+l]+u[a+r]+u[c+l]+u[c+r])/12+(u[a+x]+u[c+x]+u[b+l]+u[b+r])/6,vb=(v[a+l]+v[a+r]+v[c+l]+v[c+r])/12+(v[a+x]+v[c+x]+v[b+l]+v[b+r])/6;
  double R=(Ix[i]*ub+Iy[i]*vb+It[i])/(al*al+Ix[i]*Ix[i]+Iy[i]*Iy[i]+1e-12),p=om*(ub-Ix[i]*R-u[i]),q=om*(vb-Iy[i]*R-v[i]);u[i]+=p;v[i]+=q;if(fabs(p)>d)d=fabs(p);if(fabs(q)>d)d=fabs(q);}}
  if(d<tol){k++;break;}}return k;}
"""
KX, KY, KT = .25 * np.array([[-1., 1], [-1, 1]]), .25 * np.array([[-1., -1], [1, 1]]), .25 * np.ones((2, 2))
_L = {}


def _lib():
    if not _L:
        d = Path(tempfile.mkdtemp()); (d / "hs.c").write_text(C_SOURCE); subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(d / "hs.c"), "-o", str(d / "hs.so"), "-lm"])
        L = ctypes.CDLL(str(d / "hs.so")); P = np.ctypeslib.ndpointer(np.float64, flags="C"); I, D = ctypes.c_int, ctypes.c_double; L.hs.argtypes = [P, P, P, I, I, D, I, D, P, P]; L.sor.argtypes = [P, P, P, I, I, D, I, D, D, P, P]; _L["L"] = L
    return _L["L"]


def _grad(a, b):
    a, b = np.ascontiguousarray(a, float), np.ascontiguousarray(b, float); c = lambda i, k: correlate(i, k, mode="nearest"); return c(a, KX) + c(b, KX), c(a, KY) + c(b, KY), c(b, KT) - c(a, KT)


def jacobi(I1, I2, alpha, iterations, tolerance):
    """tro.hs_small_increment in C: same update, same stopping rule."""
    g = _grad(I1, I2); u, v = np.zeros(g[0].shape), np.zeros(g[0].shape); _lib().hs(*g, *u.shape, float(alpha), int(iterations), float(tolerance), u, v); return np.stack([u, v], -1)


_N = []                                                     # sweeps used by every SOR solve (list.append is thread-safe)


def sor(I1, I2, alpha, iterations=None, tolerance=None):
    """Same linear system as tro.hs_small_increment, solved to convergence."""
    g = _grad(I1, I2); u, v = np.zeros(g[0].shape), np.zeros(g[0].shape); n = _lib().sor(*g, *u.shape, float(alpha), CFG["sor_iterations"], CFG["sor_tol"], CFG["sor_omega"], u, v); _N.append(n); return np.stack([u, v], -1)


def install_fast_solver():
    """Checks the C routines against the pipeline's Python solver, then uses the equivalent one for the current flow."""
    if getattr(tro.hs_small_increment, "_c", False): return
    r = np.random.default_rng(0); from scipy.ndimage import gaussian_filter as gf
    a, b = gf(r.random((50, 44)), 3) * 4, gf(r.random((50, 44)), 3) * 4; py = tro.hs_small_increment
    e1 = max(np.abs(py(a, b, al, 80, 1e-4) - jacobi(a, b, al, 80, 1e-4)).max() for al in (.05, 1.)); e2 = np.abs(jacobi(a, b, 1., 200000, 1e-12) - sor(a, b, 1.)).max()
    if e1 > 1e-10 or e2 > 1e-3: raise RuntimeError(f"C solver check failed: {e1}, {e2}")
    w = lambda I1, I2, alpha, iterations, tolerance: jacobi(I1, I2, alpha, iterations, tolerance); w._c = True; tro.hs_small_increment = w
    print(f"[solver] current solver in C: identical to {e1:.0e}; converged solver: within {e2:.0e} of the exact solution")


def template_track(frames, ref_mask):
    m, R = CFG["template_margin_px"], CFG["template_search_px"]; r, c = np.nonzero(ref_mask); H, W = ref_mask.shape; y0, y1, x0, x1 = max(0, r.min() - m), min(H, r.max() + m + 1), max(0, c.min() - m), min(W, c.max() + m + 1)
    T = frames[0][y0:y1, x0:x1].astype(np.float32); p = np.zeros(2, int); out, sc = [np.zeros(2)], [1.]
    for k in range(1, len(frames)):
        a, b = max(0, y0 + p[1] - R), max(0, x0 + p[0] - R); S = frames[k][a:min(H, y1 + p[1] + R), b:min(W, x1 + p[0] + R)].astype(np.float32); s = -1.
        if S.shape[0] >= T.shape[0] and S.shape[1] >= T.shape[1]: _, s, _, q = cv2.minMaxLoc(cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)); p = np.array([b + q[0] - x0, a + q[1] - y0])
        out.append(p.astype(float)); sc.append(float(s))
    return np.array(out), np.array(sc)


def cross_check(a, b, grid_mm):
    """a: converged-flow shift, b: template shift (pixels). Returns accepted shift, flag, template_used."""
    last = np.zeros(2); out, fl, tm = [], [], []
    for x, y in zip(a, b):
        if np.hypot(*(x - y)) * grid_mm <= CFG["agree_mm"]: z, f, t = (x + y) / 2, False, False
        else: t = bool(np.hypot(*(y - last)) < np.hypot(*(x - last))); z, f = (y if t else x), True
        out.append(z); fl.append(f); tm.append(t); last = z
    return np.array(out), np.array(fl), np.array(tm)


# ---------------------------------------------------------------- fields
def hs_from(I1, I2, alpha, cfg, init=None):
    """tro.pyramidal_hs_forward with the converged solver and an optional starting flow."""
    p1, p2 = tro.build_pyramid(I1, cfg.pyramid_levels, cfg.pyramid_scale), tro.build_pyramid(I2, cfg.pyramid_levels, cfg.pyramid_scale)
    L = min(len(p1), len(p2)); p1, p2 = p1[:L], p2[:L]
    f = np.zeros((*p1[-1].shape, 2)) if init is None else tro.resize_flow(np.asarray(init, float), p1[-1].shape)
    for l in range(L - 1, -1, -1):
        if f.shape[:2] != p1[l].shape: f = tro.resize_flow(f, p1[l].shape)
        for _ in range(cfg.warps_per_level):
            f = f + sor(p1[l], tro.warp_second_to_first(p2[l], f), alpha)
    return f


def start_field(t, ref_mask, params, grid_mm):
    cur = nd_shift(ref_mask.astype(float), (float(t[1]), float(t[0])), order=0, mode="constant") >= .5
    if not cur.any(): return np.zeros((*ref_mask.shape, 2))
    d = distance_transform_edt(~cur, sampling=(grid_mm, grid_mm)) - params["core_margin_mm"]
    taper = max(params["taper_mm"], CFG["init_taper_per_mm_shift"] * float(np.hypot(*t)) * grid_mm)
    w = .5 * (1 + np.cos(np.pi * np.clip(d / taper, 0, 1))); return -w[..., None] * np.asarray(t, float)


def new_fields(frames, ref_mask, alpha, params, cfg):
    """Fields and shifts for 'converged' and 'checked'."""
    T = len(frames); z = np.zeros((*ref_mask.shape, 2)); _lib()
    with ThreadPoolExecutor(os.cpu_count() or 1) as ex:              # frames are independent (each registers to frame 0)
        F = [z] + list(ex.map(lambda k: hs_from(frames[0], frames[k], alpha, cfg), range(1, T))); B = [z] + list(ex.map(lambda k: hs_from(frames[k], frames[0], alpha, cfg), range(1, T)))
    tc = np.array([tro.robust_target_translation_grid(f, ref_mask) for f in F]); tt, ncc = template_track(frames, ref_mask); tx, flag, used = cross_check(tc, tt, cfg.grid_mm); out = {}
    for name, t in (("converged", tc), ("template", tt), ("checked", tx)):
        D, fold = [], []
        for k in range(T):
            b = hs_from(frames[k], frames[0], alpha, cfg, start_field(t[k], ref_mask, params, cfg.grid_mm)) if name == "checked" and used[k] else B[k]
            c = tpr.construct_target_preserving(np.broadcast_to(np.asarray(t[k], float), (*ref_mask.shape, 2)), b, ref_mask, cfg.grid_mm, params); D.append(c["D_tp_mm"]); fold.append(c["jacobian_summary"]["fold_fraction"])
        out[name] = (t, np.array(D), np.array(fold))
    return out, tt, ncc, flag


# ---------------------------------------------------------------- one patient
def _pod_fields(Y, dt_s, fit, cal, te, fc, by):
    """Classical / Enriched / Bayesian reconstructions of the field sequence Y on the held-out frames (pipeline functions)."""
    shp = Y.shape[1:]; V, A = tpr.causal_derivatives(Y, dt_s, fc.derivative_window, fc.derivative_polyorder); l1, l2 = tpr.triplet_weights(Y[fit], V[fit], A[fit])
    _, _, rec = tpr.rank_audit(Y[fit], V[fit], A[fit], l1, l2, fc)
    if not rec["old_K_supported_for_all_representations"]: return None
    ZD = tpr.representation_matrix(Y, V, A, l1, l2, "D"); Z = tpr.representation_matrix(Y, V, A, l1, l2, "DVA"); pd_ = btp.fit_pod_snapshot(ZD[fit], by.rank)
    m = coh.fit_gaussian_representation_model("DVA", Z[fit], Z[cal], shp, by); y = btp.project_representation(Z[te], m["pod"]); l = m["gaussian_calibration"]["records"][-1]
    r = btp.gaussian_filter_sequence(y, m["A"], m["Q"], m["R"], l["m"], l["P"], by.covariance_floor)
    return [np.array([btp.reconstruct_displacement_mm(c, p, shp) for c in C]) for C, p in ((btp.project_representation(ZD[te], pd_), pd_), (y, m["pod"]), ([q["m"] for q in r], m["pod"]))]


def _split_stages(D, SH, t, frames, ref_mask, params, case, split, sdf, roi, cfg, fc, by):
    """SPLIT and LOCK tumour metrics, and label-free metrics of the surrounding motion for every representation."""
    fit, cal, te = split["fit"], split["cal"], np.asarray(split["test"], int); full = case["first_label"].shape; g = cfg.grid_mm; out, sur = {}, []
    W = np.array([tpr.target_weight(ref_mask, t[k], g, params["core_margin_mm"], params["taper_mm"])[0] for k in te])[..., None]; S = np.asarray(t)[te][:, None, None, :] * g
    ev = lambda X: btp.evaluate_mask_sequence("x", np.array([tro.embed_roi_mask(tpr.propagate_sdf_from_D(sdf, x, g), full, roi) for x in X]), case, te, cfg)
    def around(name, X):
        for x, k, w in zip(X, te, W[..., 0]):
            q = w <= 0
            if q.any(): sur.append(dict(stage=name, frame=int(k), image_mismatch=float(np.sqrt(np.mean((tro.warp_second_to_first(frames[0], -x / g) - frames[k])[q] ** 2))), distance_to_motion_field_mm=float(np.linalg.norm(x - D[k], axis=-1)[q].mean())))
    around("No motion", 0 * D[te]); around("Tumour shift only", SH[te]); around(STAGES[0], D[te]); std = _pod_fields(D, case["dt_s"], fit, cal, te, fc, by); sep = _pod_fields(D - SH, case["dt_s"], fit, cal, te, fc, by)
    if std is not None:
        for n, X in zip(STAGES[1:], std): around(n, X)
    if sep is None: return out, sur, "shift separate: K=12 not supported"
    for a, b, X in zip(SPLIT, LOCK, sep):
        X = SH[te] + X; Y = W * S + (1 - W) * X; out[a] = ev(X); out[b] = ev(Y); around(b, Y)
    return out, sur, ""


def _ablation(D, case, split, sdf, roi, cfg, fc, by):
    """DV and DA projections, and the Gaussian filter for D, DV, DA and DVA (pipeline functions, same rank and split)."""
    fit, cal, test = split["fit"], split["cal"], np.asarray(split["test"], int); full = case["first_label"].shape; shp = D.shape[1:]
    V, A = tpr.causal_derivatives(D, case["dt_s"], fc.derivative_window, fc.derivative_polyorder); l1, l2 = tpr.triplet_weights(D[fit], V[fit], A[fit]); out, rel, aux = {}, [], {}
    if not tpr.rank_audit(D[fit], V[fit], A[fit], l1, l2, fc)[2]["old_K_supported_for_all_representations"]: return out, rel, aux
    for mode in ("D", "DV", "DA", "DVA"):
        Z = tpr.representation_matrix(D, V, A, l1, l2, mode); m = coh.fit_gaussian_representation_model(mode, Z[fit], Z[cal], shp, by)
        en = tpr.spectrum(Z[fit])["cumulative_energy"]; g = coh.gaussian_test_filter(mode, Z[test], m, case, test, sdf, full, roi, cfg, by); rel.append(g["table"].assign(sQ=m["sQ"], sR=m["sR"], energy_retained=float(en[min(fc.old_K, len(en)) - 1])))
        if mode != "DVA": out[f"Bayesian {mode}"] = g["table"]
        if mode in ("DV", "DA"): out[f"Enriched {mode}"] = btp.evaluate_mask_sequence("x", abl.dva_projection_without_filter(Z[test], m, sdf, full, roi, cfg)["masks"], case, test, cfg)
        if mode == "DVA":
            l = m["gaussian_calibration"]["records"][-1]; r = btp.gaussian_filter_sequence(btp.project_representation(Z[test], m["pod"]), m["A"], m["Q"], m["R"], l["m"], l["P"], by.covariance_floor)
            aux = dict(enriched=abl.dva_projection_without_filter(Z[test], m, sdf, full, roi, cfg)["masks"], bayesian=g["masks"], sd=lambda j: np.sqrt(np.maximum(btp.mapped_displacement_variance_mm2(r[j]["P"], m["pod"], shp, m["residual_variance_mm2"]), 0)))
    return out, rel, aux


def _examples(path, fr, ref, roi, case, test, E, aux, flag, D, N):
    """Images and contours of up to four held-out frames chosen by a fixed rule, for the figures."""
    lab = np.array([bool(np.any(case["labels_eval_only"][int(k)])) for k in test]); e = E["Enriched"].center_distance_mm.to_numpy(float); a = E["Enriched"].manual_displacement_amplitude_mm.to_numpy(float); ok = np.nonzero(lab & np.isfinite(e))[0]
    if not len(ok): return
    pick = dict(largest_motion=ok[np.argmax(a[ok])], largest_error=ok[np.argmax(e[ok])], median_error=ok[np.argsort(e[ok])[len(ok) // 2]]); f = [j for j in ok if flag[test[j]]]
    if f: pick["disagreement"] = f[int(np.argmax([np.hypot(*(N["converged"][0][test[j]] - N["template"][0][test[j]])) for j in f]))]
    j = np.array(list(pick.values())); k = test[j]; q = lambda x: np.clip(np.asarray(x) * 255, 0, 255).astype(np.uint8); cut = lambda M: np.asarray(M)[:, roi[0], roi[1]].astype(bool)
    np.savez_compressed(path, rule=list(pick), frame=k, reference=q(fr[0]), reference_mask=ref.astype(bool), images=q(fr[k]), manual=cut([case["labels_eval_only"][int(x)] for x in k]), shifts_px=np.array([[N[n][0][x] for n in ("converged", "template", "checked")] for x in k]), field_mm=D[k].astype(np.float16),
                        **{f"{m}_{n}": cut(aux[m][n][j]) for m in aux for n in ("enriched", "bayesian") if aux[m]}, posterior_sd_mm=np.array([aux["checked"]["sd"](x) for x in j], np.float16) if aux.get("checked") else np.zeros(0))


def _evaluate(D, case, split, sdf, roi, cfg, fc, by):
    fit, cal, test = split["fit"], split["cal"], np.asarray(split["test"], int); full = case["first_label"].shape
    V, A = tpr.causal_derivatives(D, case["dt_s"], fc.derivative_window, fc.derivative_polyorder)
    l1, l2 = tpr.triplet_weights(D[fit], V[fit], A[fit]); shp = D.shape[1:]
    _, _, rec = tpr.rank_audit(D[fit], V[fit], A[fit], l1, l2, fc)
    out = {"Motion field (no POD)": btp.evaluate_mask_sequence("x", np.asarray(btp.direct_target_preserving_masks(D[test], sdf, full, roi, cfg.grid_mm)), case, test, cfg)}
    if not rec["old_K_supported_for_all_representations"]: return out, "K=12 not supported"
    ZD = tpr.representation_matrix(D, V, A, l1, l2, "D"); Z = tpr.representation_matrix(D, V, A, l1, l2, "DVA")
    m = coh.fit_gaussian_representation_model("DVA", Z[fit], Z[cal], shp, by)
    cl = btp.classical_pod_D_masks(D[test], btp.fit_pod_snapshot(ZD[fit], by.rank), shp, sdf, full, roi, cfg.grid_mm)
    en = abl.dva_projection_without_filter(Z[test], m, sdf, full, roi, cfg)
    out["Classical"] = btp.evaluate_mask_sequence("x", cl["masks"], case, test, cfg)
    out["Enriched"] = btp.evaluate_mask_sequence("x", en["masks"], case, test, cfg)
    out["Bayesian"] = coh.gaussian_test_filter("DVA", Z[test], m, case, test, sdf, full, roi, cfg, by)["table"]
    return out, ""


def run_patient(case_id, cfg_base, field_cfg, bayes_cfg, out_dir, alpha=None, frontends=FRONTENDS):
    out = Path(out_dir) / "cases"; out.mkdir(parents=True, exist_ok=True); done = out / f"{case_id}_frames.csv"
    if done.exists(): print(f"[{case_id}] already done"); return
    cfg, by, fc = copy.deepcopy(cfg_base), copy.deepcopy(bayes_cfg), copy.deepcopy(field_cfg); cfg.case_id = case_id; by.rank = fc.old_K = 12
    cache = Path(out_dir) / "cache" / case_id; T0 = time.time(); install_fast_solver(); _N.clear(); case = tro.load_case(cfg); T = len(case["frames_raw"])
    split = tro.chronological_split(T, cfg.fit_fraction, cfg.calibration_fraction)
    if not isinstance(split, dict): split = dict(zip(("fit", "cal", "test"), split))
    roi = tro.roi_from_reference_mask(case["first_label"], cfg.roi_margin_mm, cfg.grid_mm)
    tr = tro.fit_frozen_intensity_transform(case["frames_raw"], split["fit"], roi, cfg.intensity_low_percentile, cfg.intensity_high_percentile)
    fr = tro.apply_frozen_intensity_transform(case["frames_raw"], tr)[:, roi[0], roi[1]]; ref = case["first_label"][roi]
    sdf = tro.signed_distance_mm(ref, cfg.grid_mm); par = tpr.blend_parameters(ref, cfg.grid_mm, fc)
    if alpha is None: alpha = tro.select_alpha(fr[0], ref, fr, split, cache, cfg)[0]
    base = tpr.compute_fields(case, fr, np.arange(T), alpha, ref, par, cache, cfg, "selected_alpha_shared"); D0 = base["D_tp_mm"]
    t0 = base["diagnostics"][["translation_u_mm", "translation_v_mm"]].to_numpy() / cfg.grid_mm; rows, trk, notes, SU = [], [], {}, []; REL, AUX = [], {}
    test = np.asarray(split["test"], int); N, tt, ncc, flag = new_fields(fr, ref, alpha, par, cfg); c0 = _centroid(case["first_label"])
    man = np.array([_centroid(l) - c0 if np.any(l) else np.full(2, np.nan) for l in case["labels_eval_only"][:T]]) * cfg.grid_mm    # evaluation only
    for fe in frontends:
        t, D, fold = (t0, D0, base["diagnostics"].fold_fraction.to_numpy()) if fe == "flow" else N[fe]
        E, note = _evaluate(D, case, split, sdf, roi, cfg, fc, by)
        if fe in ABLATION_FRONTENDS: E1, rel, AUX[fe] = _ablation(D, case, split, sdf, roi, cfg, fc, by); E.update(E1); REL += [x.assign(case_id=case_id, frontend=fe) for x in rel]
        if fe == "checked": _examples(out / f"{case_id}_examples.npz", fr, ref, roi, case, test, E, AUX, flag, D, N)
        E2, sur, n2 = {}, [], ""
        if fe == "checked" and CFG.get("design_a", True): E2, sur, n2 = _split_stages(D, np.array([-start_field(x, ref, par, cfg.grid_mm) for x in t]) * cfg.grid_mm, t, fr, ref, par, case, split, sdf, roi, cfg, fc, by); E.update(E2)
        notes[fe] = "; ".join(x for x in (note, n2) if x)
        SU += [dict(case_id=case_id, frontend=fe, **q) for q in sur]
        for st, tab in E.items():
            g = tab[["frame", "dice", "hd95_mm", "center_distance_mm", "manual_displacement_amplitude_mm", "predicted_displacement_amplitude_mm"]].copy(); g["frontend"] = fe; g["stage"] = st; rows.append(g)
        trk.append(pd.DataFrame(dict(case_id=case_id, frontend=fe, frame=np.arange(T), shift_u_mm=t[:, 0] * cfg.grid_mm, shift_v_mm=t[:, 1] * cfg.grid_mm, template_u_mm=tt[:, 0] * cfg.grid_mm, template_v_mm=tt[:, 1] * cfg.grid_mm, template_score=ncc, flagged=flag, manual_u_mm=man[:, 0], manual_v_mm=man[:, 1], fold_fraction=fold)))
    F = pd.concat(rows).assign(case_id=case_id); lab = np.array([bool(np.any(case["labels_eval_only"][int(k)])) for k in F.frame]); F["labelled"] = lab
    pd.concat(trk).to_csv(out / f"{case_id}_tracker.csv", index=False); (out / f"{case_id}_info.json").write_text(json.dumps(dict(case_id=case_id, alpha=float(alpha), frames=T, fps=float(case["fps"]), notes=notes, sor=dict(calls=len(_N), at_cap=int(sum(n >= CFG["sor_iterations"] for n in _N)), iterations=int(sum(_N))), seconds=time.time() - T0)))
    pd.DataFrame(SU).to_csv(out / f"{case_id}_surround.csv", index=False); pd.concat(REL).to_csv(out / f"{case_id}_reliability.csv", index=False) if REL else None; F.to_csv(done, index=False)
    q = F[F.labelled & (F.stage == "Motion field (no POD)")].groupby("frontend").center_distance_mm.mean().reindex(frontends)
    print(f"[{case_id}] done in {(time.time() - T0) / 60:.1f} min | mean centroid distance (mm): " + ", ".join(f"{k} {v:.2f}" for k, v in q.items()))
    import shutil; shutil.rmtree(cache, ignore_errors=True)


def final_ids(eligibility, original):
    miss = set(EARLIER) - set(original)
    if miss: raise RuntimeError(f"Original selection not reproduced; missing {sorted(miss)}. Check the attached dataset.")
    ok = eligibility.loc[eligibility["selection_eligible"].fillna(False).astype(bool), "case_id"]; return sorted(set(ok) - set(original) - set(DESIGN))


def run_patients(ids, original, *a, **k):
    out_dir = k.get("out_dir") or a[3]; dev = set(original) | set(EARLIER) | set(DESIGN)
    if set(ids) & dev: raise RuntimeError(f"Development patients must not enter the final test: {sorted(set(ids) & dev)}")
    fails = []; Path(out_dir).mkdir(parents=True, exist_ok=True); (Path(out_dir) / "plan.json").write_text(json.dumps(PLAN, indent=2, default=list))
    for i, c in enumerate(ids, 1):
        print(f"\n===== {i}/{len(ids)}: {c} =====")
        try: run_patient(c, *a, **k)
        except Exception as e: fails.append(dict(case_id=c, error=repr(e), trace=traceback.format_exc())); print(f"[{c}] FAILED: {e!r}")
    fp = Path(out_dir) / "failures.csv"; pd.DataFrame(fails, columns=["case_id", "error", "trace"]).to_csv(fp, mode="a", header=not fp.exists(), index=False); return fails


# ---------------------------------------------------------------- report
def _load(out_dir, pat): return pd.concat([pd.read_csv(f) for f in sorted((Path(out_dir) / "cases").glob(pat))], ignore_index=True)


def baseline_control(F):
    rows = []
    b = F[(F.frontend == "flow") & F.stage.isin(STAGES[1:])].groupby(["case_id", "stage"]).agg(dice=("dice", "mean"), cd=("center_distance_mm", "median"))
    for (c, s), r in b.iterrows():
        if c == "A_001": e, tol = PUBLISHED_A001[s], (.00051, .0051)
        elif c in EARLIER: e, tol = EARLIER[c][s], (1e-6, 1e-6)
        else: continue
        rows.append(dict(case_id=c, stage=s, dice=r.dice, dice_expected=e[0], median_cd=r.cd, median_cd_expected=e[1], matches=abs(r.dice - e[0]) <= tol[0] and abs(r.cd - e[1]) <= tol[1]))
    return pd.DataFrame(rows, columns=["case_id", "stage", "dice", "dice_expected", "median_cd", "median_cd_expected", "matches"])


def _effect(d, seed=20261222, B=10000):
    d = np.asarray(d.dropna(), float); n = len(d); nz = d[np.abs(d) > 1e-9]
    if n == 0: return dict(patients=0)
    r = np.random.default_rng(seed).integers(0, n, (B, n)); q = np.quantile(d[r].mean(1), [.025, .975])
    from scipy.stats import wilcoxon
    return dict(patients=n, mean_change=d.mean(), ci_low=q[0], ci_high=q[1], median_change=np.median(d), lower=int((nz < 0).sum()), tied=n - len(nz), higher=int((nz > 0).sum()), p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)


def _holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); m = 0.
    for r, i in enumerate(o): m = max(m, min(1., (len(p) - r) * p[i])); a[i] = m
    return a


def report(out_dir, name, only=None, exclude=()):
    F = _load(out_dir, "*_frames.csv"); U = _load(out_dir, "*_surround.csv"); K = _load(out_dir, "*_tracker.csv"); con = baseline_control(F); keep = lambda x: x[~x.case_id.isin(exclude) & (x.case_id.isin(only) if only is not None else True)]
    F, U, K = keep(F), keep(U), keep(K); G = F[F.labelled].copy(); key = ["case_id", "frontend", "stage"]; g5 = CFG["gross_error_mm"]
    G["high"] = G.manual_displacement_amplitude_mm >= G.groupby(key).manual_displacement_amplitude_mm.transform(lambda s: s.quantile(.75)); G["gross"] = ~(G.center_distance_mm <= g5)
    P = G.groupby(key).agg(mean_dice=("dice", "mean"), mean_cd_mm=("center_distance_mm", "mean"), median_cd_mm=("center_distance_mm", "median"), frames_over_5mm=("gross", "mean"), undefined_frames=("center_distance_mm", lambda x: int(x.isna().sum()))).reset_index().merge(G[G.high].groupby(key).center_distance_mm.mean().rename("high_motion_cd_mm").reset_index(), on=key, how="left")
    so = {k: i for i, k in enumerate((*STAGES, *EXTRA, *SPLIT, *LOCK))}; order = {k: i for i, k in enumerate(FRONTENDS)}; srt = lambda t: t.sort_values(["frontend", "stage"], key=lambda c: c.map(order if c.name == "frontend" else so))
    S = srt(P.groupby(["frontend", "stage"]).agg(patients=("case_id", "nunique"), median_mean_dice=("mean_dice", "median"), median_mean_cd_mm=("mean_cd_mm", "median"), mean_mean_cd_mm=("mean_cd_mm", "mean"), worst_mean_cd_mm=("mean_cd_mm", "max"), mean_high_motion_cd_mm=("high_motion_cd_mm", "mean"), frames_over_5mm=("frames_over_5mm", "mean"), patients_above_5mm=("mean_cd_mm", lambda x: int((x > g5).sum()))).reset_index())
    w = {m: P.pivot(index="case_id", columns=["frontend", "stage"], values=m) for m in ("mean_cd_mm", "mean_dice")}; M, C, E, Y = STAGES; L = LOCK[1]
    cd, dc = "mean_cd_mm", "mean_dice"; new, old = ("checked", E), ("flow", E)
    comp = [("primary", cd, "Enriched: cross-checked - current front end", new, old), ("secondary", dc, "Enriched: cross-checked - current front end", new, old), ("secondary", cd, "Cross-checked: Enriched - Classical", new, ("checked", C)), ("secondary", cd, "Cross-checked: Bayesian - Enriched", ("checked", Y), new), ("secondary", cd, "Cross-checked: Enriched - motion field", new, ("checked", M)), ("secondary", cd, "Enriched: cross-checked - converged flow alone", new, ("converged", E))]
    comp += [("exploratory", m, n, a, b) for m in (cd, dc) for n, a, b in (("Classical: cross-checked - current", ("checked", C), ("flow", C)), ("Bayesian: cross-checked - current", ("checked", Y), ("flow", Y)), ("Motion field: converged - current", ("converged", M), ("flow", M)), ("Motion field: cross-checked - converged", ("checked", M), ("converged", M)), ("Current: Enriched - Classical", old, ("flow", C)), ("Design A - current Enriched", ("checked", L), old), ("Design A - cross-checked Enriched", ("checked", L), new))]
    comp += [("exploratory", dc, "Cross-checked: Enriched - Classical", new, ("checked", C)), ("exploratory", dc, "Cross-checked: Bayesian - Enriched", ("checked", Y), new)]
    X = lambda n: ("checked", n); comp += [("exploratory", dc, "Enriched: cross-checked - converged flow alone", new, ("converged", E))]
    comp += [("exploratory", m, n, a, b) for m in (cd, dc) for n, a, b in (("Enriched: converged flow - current", ("converged", E), old), ("Enriched: template alone - converged flow alone", ("template", E), ("converged", E)), ("Enriched: cross-checked - template alone", new, ("template", E)), ("Projection: DV - D", X("Enriched DV"), X(C)), ("Projection: DA - D", X("Enriched DA"), X(C)), ("Projection: DVA - DV", new, X("Enriched DV")), ("Projection: DVA - DA", new, X("Enriched DA")), ("Filter: D", X("Bayesian D"), X(C)), ("Filter: DV", X("Bayesian DV"), X("Enriched DV")), ("Filter: DA", X("Bayesian DA"), X("Enriched DA")))]
    T = pd.DataFrame([dict(role=r, metric=m, comparison=n, **_effect(w[m][a] - w[m][b])) for r, m, n, a, b in comp]); T["p_holm"] = np.nan; q = T.role == "secondary"; T.loc[q, "p_holm"] = _holm(T.loc[q, "p"])
    PU = U.groupby(key)[["image_mismatch", "distance_to_motion_field_mm"]].mean().reset_index(); so2 = ["No motion", "Tumour shift only", M, C, E, Y, *LOCK]; rows = []
    SU = PU[PU.frontend == "checked"].groupby("stage")[["image_mismatch", "distance_to_motion_field_mm"]].agg(["mean", "median"]).reindex(so2); SU.columns = ["_".join(c) for c in SU.columns]; SU = SU.reset_index()
    for m in ("image_mismatch", "distance_to_motion_field_mm"):
        z = PU[PU.frontend == "checked"].pivot(index="case_id", columns="stage", values=m)
        for a, b in ((LOCK[0], "Tumour shift only"), (LOCK[1], "Tumour shift only"), (LOCK[1], LOCK[0]), (LOCK[2], LOCK[0]), (LOCK[1], E)):
            if a in z and b in z: rows.append(dict(metric=m, comparison=f"{a} - {b}", **_effect(z[a] - z[b])))
    K["shift_error_mm"] = np.hypot(K.shift_u_mm - K.manual_u_mm, K.shift_v_mm - K.manual_v_mm); K["gross"] = K.shift_error_mm > g5
    tk = K[K.frame > 0].groupby(["case_id", "frontend"]).agg(shift_error_mm=("shift_error_mm", "mean"), frames_over_5mm=("gross", "mean"), flagged=("flagged", "mean"), fold_fraction=("fold_fraction", "mean")).reset_index()
    H = K.dropna(subset=["manual_u_mm"]).merge(G[G.stage == M][["case_id", "frontend", "frame"]], on=["case_id", "frontend", "frame"]).pivot(index=["case_id", "frame"], columns="frontend", values="shift_error_mm"); fl = K[K.frontend == "checked"].set_index(["case_id", "frame"])[["flagged", "template_score"]]
    H = H.join(fl).reset_index(); H["selected_better"] = H.checked <= H[["converged", "template"]].min(axis=1) + 1e-9; dis = H[H.flagged.astype(bool)]; RL = keep(_load(out_dir, "*_reliability.csv")); RL = RL.merge(G[["case_id", "frame"]].drop_duplicates(), on=["case_id", "frame"]); RL["dice_loss"] = 1 - RL.dice
    sp = lambda g, a, b: g[a].corr(g[b], method="spearman"); rl = pd.DataFrame([dict(case_id=c, frontend=f, mode=m, mean_cd_mm=g.center_distance_mm.mean(), mean_dice=g.dice.mean(), mean_nis_over_K=g.nis_over_K.mean(), warning_rate=g.nis_warning.mean(), nis_vs_dice_loss=sp(g, "nis_over_K", "dice_loss"), nis_vs_cd=sp(g, "nis_over_K", "center_distance_mm"), sd_vs_cd=sp(g, "mean_posterior_displacement_sd_mm", "center_distance_mm"), mean_sd_mm=g.mean_posterior_displacement_sd_mm.mean(), warned_when_over_5mm=g.nis_warning[g.center_distance_mm > g5].mean()) for (c, f, m), g in RL.groupby(["case_id", "frontend", "mode"])])
    R = dict(motion_estimators=H.groupby("case_id")[list(FRONTENDS)].mean().reset_index(), disagreement_frames=dis, reliability=rl, summary=S, comparisons=T, surrounding=SU, surrounding_comparisons=pd.DataFrame(rows), patients=P, patients_surrounding=PU, tracker=tk, baseline_control=con); d = Path(out_dir) / name; d.mkdir(parents=True, exist_ok=True)
    for k, v in R.items(): v.to_csv(d / f"{k}.csv", index=False)
    _figure(w["mean_cd_mm"], d); inf = [json.loads(f.read_text()) for f in (Path(out_dir) / "cases").glob("*_info.json")]; print(f"{name}: {P.case_id.nunique()} patients analysed | the two shifts disagreed in {len(dis)} of {len(H)} frames, better one chosen in {int(dis.selected_better.sum())} | flow solves that hit the sweep limit: {sum(q['sor']['at_cap'] for q in inf)} of {sum(q['sor']['calls'] for q in inf)}"); return R


def _figure(w, d):
    import matplotlib.pyplot as plt
    c = [(("flow", STAGES[1]), "Classical", "#7a7a7a"), (("flow", STAGES[2]), "Enriched", "#7a7a7a"), (("flow", STAGES[3]), "Bayesian", "#7a7a7a"), (("checked", STAGES[1]), "Classical", "#f47230"), (("checked", STAGES[2]), "Enriched", "#f47230"), (("checked", STAGES[3]), "Bayesian", "#f47230"), (("checked", LOCK[1]), "Design A", "#257de0")]; c = [x for x in c if x[0] in w]
    fig, a = plt.subplots(figsize=(6.3, 2.9)); v = np.array([w[x[0]].to_numpy() for x in c]).T
    for r in v: a.plot(range(len(c)), r, color="#d0d0d0", lw=.5, zorder=1)
    for i, x in enumerate(c): a.scatter([i] * len(v), v[:, i], s=9, color=x[2], zorder=2); a.plot([i - .25, i + .25], [np.nanmedian(v[:, i])] * 2, color="k", lw=1.3, zorder=3)
    a.set_yscale("symlog", linthresh=2, linscale=1.2); a.set_ylim(0); t = [0, 1, 2, 5, 10, 20]; a.set_yticks(t, [str(x) for x in t]); a.minorticks_off(); a.set_xticks(range(len(c)), [x[1] for x in c], fontsize=7.5); a.tick_params(axis="y", labelsize=7.5); a.set_ylabel("Patient mean centroid distance (mm)", fontsize=7.5); a.spines[["top", "right"]].set_visible(False)
    for x0, x1, s_ in ((-.4, 2.4, "Current front end"), (2.6, 5.4, "Cross-checked front end (B)")): a.text((x0 + x1) / 2, 1.02, s_, transform=a.get_xaxis_transform(), ha="center", fontsize=7.5)
    fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(d / f"Final_Test.{e}", dpi=400)
    plt.close(fig)
