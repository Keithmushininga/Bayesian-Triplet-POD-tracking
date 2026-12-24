"""Front-end comparison for the TrackRAD2025 Triplet-POD pipeline (DEVELOPMENT patients only).

Only the tumour translation t_t and the starting point of the dense backward flow change:
  flow     : the manuscript's front end, unchanged (t_t = median Horn-Schunck flow inside the reference target)
  template : t_t from normalised cross-correlation of the frame-0 tumour patch, sub-pixel
  sam2     : t_t = centroid(SAM 2 mask) - centroid(frame-0 contour); original SAM 2.1 weights, NOT tuned on TrackRAD
For template / sam2 the dense flow is started from -t_t, tapered to zero away from the tumour, then refined by the same
Horn-Schunck solver, blended by the same tpr.construct_target_preserving. If a tracker fails its check, the frame uses the
manuscript's flow result. Causal: frame t uses frames <= t; the only contour used is frame 0. POD, Triplet, Bayesian and
metric code is the pipeline's own. All constants are fixed below.
"""
from __future__ import annotations
import copy, json, time, traceback
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, shift as nd_shift
import trackrad_target_regularized_of as tro
import trackrad_target_preserving_rank_audit as tpr
import trackrad_bayesian_triplet_pod_final as btp
import trackrad_dva_state_space_ablation as abl
import trackrad_corrected_cohort_v2 as coh

VERSION = "frontends-1.2 (2026-12-22)"
CFG = dict(template_margin_px=6, template_search_px=20, template_min_ncc=0.5, sam2_model="facebook/sam2.1-hiera-base-plus",
           sam2_area_ratio=(0.4, 2.5), init_taper_per_mm_shift=2.0, gross_error_mm=5.0)
FRONTENDS = ("flow", "template", "sam2")
STAGES = ("Motion field (no POD)", "Classical", "Enriched", "Bayesian")
SPLIT = tuple(f"{x} (shift separate)" for x in STAGES[1:])     # D_t = S(t_t) + E_t; POD / Triplet / filter model E_t only
PLAN = {"version": VERSION, "settings": CFG, "patients": "A_001 and the 24 originally preselected patients only",
        "selection_rule": "lowest cohort mean of patient-mean centroid distance for 'Motion field (no POD)', among front ends whose "
                          "median patient-mean Dice is not more than 0.005 below the current flow",
        "frames": "held-out frames with a non-empty manual contour"}
PUBLISHED_A001 = {"Classical": (.905, 1.84), "Enriched": (.903, 1.81), "Bayesian": (.905, 1.64)}
EARLIER = {'A_009': {'Bayesian': (0.906670677, 1.748921322), 'Classical': (0.905730942, 1.790925874), 'Enriched': (0.906462167, 1.748921322)}, 'A_010': {'Bayesian': (0.834790774, 1.047525439), 'Classical': (0.835388302, 1.021256406), 'Enriched': (0.831072177, 1.077774361)}, 'A_015': {'Bayesian': (0.898570698, 1.029339041), 'Classical': (0.899474179, 0.999459275), 'Enriched': (0.895677038, 1.110868762)}, 'A_023': {'Bayesian': (0.597718415, 11.112951335), 'Classical': (0.778812548, 6.574907078), 'Enriched': (0.704985067, 7.763705897)}, 'A_026': {'Bayesian': (0.199581753, 22.478291907), 'Classical': (0.508214997, 11.568196845), 'Enriched': (0.317197405, 17.06280254)}, 'A_030': {'Bayesian': (0.899747355, 2.820809623), 'Classical': (0.864058601, 4.001647888), 'Enriched': (0.895108014, 3.080424953)}, 'B_010': {'Bayesian': (0.905799511, 0.909089667), 'Classical': (0.90097327, 1.094987128), 'Enriched': (0.905680334, 0.896359574)}, 'B_011': {'Bayesian': (0.939721788, 2.233383907), 'Classical': (0.937692158, 2.246447278), 'Enriched': (0.938083803, 2.233383907)}, 'B_013': {'Bayesian': (0.772239771, 2.385133167), 'Classical': (0.796255373, 1.650448833), 'Enriched': (0.801042308, 1.558856625)}, 'B_017': {'Bayesian': (0.933140022, 1.478418467), 'Classical': (0.933722608, 1.395435955), 'Enriched': (0.933350935, 1.424773266)}, 'B_018': {'Bayesian': (0.529266793, 2.382991162), 'Classical': (0.549707727, 1.655151201), 'Enriched': (0.550453302, 1.155213113)}, 'B_026': {'Bayesian': (0.867253807, 2.202678143), 'Classical': (0.871932914, 2.222814366), 'Enriched': (0.873639682, 2.04170781)}, 'C_001': {'Bayesian': (0.89699088, 1.065295083), 'Classical': (0.930706343, 0.621956356), 'Enriched': (0.928310239, 0.613032118)}, 'C_002': {'Bayesian': (0.613713621, 5.675755427), 'Classical': (0.730026624, 2.819349421), 'Enriched': (0.665126204, 4.716830344)}, 'C_004': {'Bayesian': (0.899153012, 2.943984212), 'Classical': (0.898990949, 3.081501838), 'Enriched': (0.899153012, 2.943984212)}, 'C_014': {'Bayesian': (0.888968955, 1.023381535), 'Classical': (0.899418913, 0.855979059), 'Enriched': (0.899872567, 0.81601137)}, 'C_018': {'Bayesian': (0.911791147, 1.204653064), 'Classical': (0.911791147, 1.204653064), 'Enriched': (0.911791147, 1.204653064)}, 'X_001': {'Bayesian': (0.87964958, 1.061782618), 'Classical': (0.879400654, 0.98877899), 'Enriched': (0.883670878, 0.882956277)}, 'X_002': {'Bayesian': (0.890369926, 0.670178645), 'Classical': (0.895536992, 0.578544889), 'Enriched': (0.893742451, 0.663772659)}, 'X_003': {'Bayesian': (0.907484521, 1.329589498), 'Classical': (0.906486709, 1.4774207), 'Enriched': (0.906957649, 1.497766876)}, 'X_004': {'Bayesian': (0.79720444, 4.434525474), 'Classical': (0.794942074, 4.325381821), 'Enriched': (0.797970822, 4.640435946)}, 'X_005': {'Bayesian': (0.86550191, 3.548556988), 'Classical': (0.868166368, 3.286132737), 'Enriched': (0.867009184, 3.360312391)}, 'X_006': {'Bayesian': (0.886280446, 1.22091748), 'Classical': (0.889277457, 1.147789097), 'Enriched': (0.887921834, 1.147789097)}}


# ---------------------------------------------------------------- trackers (shift = (u, v) = (columns, rows) in pixels)
def _centroid(m):
    r, c = np.nonzero(m); return np.array([c.mean(), r.mean()])


def _parabola(a, b, c):
    d = a - 2 * b + c; return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))


def template_track(frames, ref_mask, t_flow):
    m, R = CFG["template_margin_px"], CFG["template_search_px"]; H, W = ref_mask.shape; r, c = np.nonzero(ref_mask)
    y0, y1, x0, x1 = max(0, r.min() - m), min(H, r.max() + m + 1), max(0, c.min() - m), min(W, c.max() + m + 1)
    T = frames[0][y0:y1, x0:x1].astype(np.float32); prev = np.zeros(2); wide = False; out, sc, ok = [np.zeros(2)], [1.0], [True]; raw = [np.zeros(2)]
    for k in range(1, len(frames)):
        q = max(H, W) if wide else R; py, px = int(round(prev[1])), int(round(prev[0]))
        a0, b0 = max(0, y0 + py - q), max(0, x0 + px - q); S = frames[k][a0:min(H, y1 + py + q), b0:min(W, x1 + px + q)].astype(np.float32)
        s, t = -1.0, None
        if S.shape[0] >= T.shape[0] and S.shape[1] >= T.shape[1]:
            M = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED); M[~np.isfinite(M)] = -1; _, s, _, (lx, ly) = cv2.minMaxLoc(M)
            dx = _parabola(M[ly, lx - 1], M[ly, lx], M[ly, lx + 1]) if 0 < lx < M.shape[1] - 1 else 0.0
            dy = _parabola(M[ly - 1, lx], M[ly, lx], M[ly + 1, lx]) if 0 < ly < M.shape[0] - 1 else 0.0
            t = np.array([b0 + lx + dx - x0, a0 + ly + dy - y0], float)
        good = t is not None and s >= CFG["template_min_ncc"]
        prev = t if good else np.asarray(t_flow[k], float); wide = not good; raw.append(np.full(2, np.nan) if t is None else t.copy()); out.append(prev.copy()); sc.append(float(s)); ok.append(bool(good))
    template_track.raw = np.array(raw)                               # proposal before the score check (logged only)
    return np.array(out), np.array(sc), np.array(ok)


_SAM = {}


def load_sam2(model=None, processor=None, device=None):
    """Loads the original SAM 2.1 weights once (needs internet the first time)."""
    import torch
    if model is None and _SAM: return _SAM
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        model = Sam2VideoModel.from_pretrained(CFG["sam2_model"]); processor = Sam2VideoProcessor.from_pretrained(CFG["sam2_model"])
    _SAM.update(model=model.to(device).eval(), processor=processor, device=device, commit=str(getattr(model.config, "_commit_hash", None)))
    print(f"[sam2] {CFG['sam2_model']} on {device}, commit {_SAM['commit']}")
    if device == "cpu": print("[sam2] WARNING: no GPU found; this will be very slow.")
    return _SAM


def sam2_masks(frames, ref_mask):
    import torch
    s = load_sam2(); H, W = ref_mask.shape; n = max(H, W); pr = s["processor"]
    def sq(a, mode): return np.pad(a, ((0, n - H), (0, n - W)), mode=mode)
    vid = [np.repeat((np.clip(sq(f, "edge"), 0, 1) * 255).astype(np.uint8)[..., None], 3, -1) for f in frames]
    out = []
    with torch.inference_mode():
        ses = pr.init_video_session(video=vid, inference_device=s["device"], inference_state_device=s["device"], processing_device="cpu", video_storage_device="cpu", dtype=torch.float32)
        pr.add_inputs_to_inference_session(ses, frame_idx=0, obj_ids=1, input_masks=[sq(ref_mask, "constant").astype(np.float32)])
        for k in range(len(vid)):                                   # strictly forward: frame k sees memory of frames < k only
            o = s["model"](inference_session=ses, frame_idx=k)
            m = pr.post_process_masks([o.pred_masks.float()], original_sizes=[[n, n]], binarize=False)[0]
            out.append((m.reshape(-1, n, n)[0].cpu().numpy() > 0)[:H, :W])
    del ses
    if s["device"] == "cuda": torch.cuda.empty_cache()
    return np.array(out)


def sam2_track(frames, ref_mask, t_flow):
    M = sam2_masks(frames, ref_mask); lo, hi = CFG["sam2_area_ratio"]; A = ref_mask.sum(); ratio = M.reshape(len(M), -1).sum(1) / A
    ok = (ratio >= lo) & (ratio <= hi); ok[0] = True; c0 = _centroid(ref_mask)
    t = np.array([np.zeros(2) if k == 0 else (_centroid(M[k]) - c0 if ok[k] else np.asarray(t_flow[k], float)) for k in range(len(M))])
    return t, ratio, ok, M


# ---------------------------------------------------------------- fields
def hs_from(I1, I2, alpha, cfg, init=None):
    """tro.pyramidal_hs_forward with a starting flow (identical to it when init is None)."""
    p1, p2 = tro.build_pyramid(I1, cfg.pyramid_levels, cfg.pyramid_scale), tro.build_pyramid(I2, cfg.pyramid_levels, cfg.pyramid_scale)
    L = min(len(p1), len(p2)); p1, p2 = p1[:L], p2[:L]
    f = np.zeros((*p1[-1].shape, 2)) if init is None else tro.resize_flow(np.asarray(init, float), p1[-1].shape)
    for l in range(L - 1, -1, -1):
        if f.shape[:2] != p1[l].shape: f = tro.resize_flow(f, p1[l].shape)
        for _ in range(cfg.warps_per_level):
            f = f + tro.hs_small_increment(p1[l], tro.warp_second_to_first(p2[l], f), alpha=alpha, iterations=cfg.hs_iterations, tolerance=cfg.hs_tolerance)
    return f


def start_field(t, ref_mask, params, grid_mm):
    cur = nd_shift(ref_mask.astype(float), (float(t[1]), float(t[0])), order=0, mode="constant") >= .5
    if not cur.any(): return np.zeros((*ref_mask.shape, 2))
    d = distance_transform_edt(~cur, sampling=(grid_mm, grid_mm)) - params["core_margin_mm"]
    taper = max(params["taper_mm"], CFG["init_taper_per_mm_shift"] * float(np.hypot(*t)) * grid_mm)
    w = .5 * (1 + np.cos(np.pi * np.clip(d / taper, 0, 1))); return -w[..., None] * np.asarray(t, float)


def tracked_fields(frames, ref_mask, t, ok, D_flow, alpha, params, cfg):
    D = np.array(D_flow, copy=True); fold = np.zeros(len(D))
    for k in range(1, len(D)):
        if not ok[k]: continue                                      # tracker rejected: keep the manuscript's flow field
        B = hs_from(frames[k], frames[0], alpha, cfg, start_field(t[k], ref_mask, params, cfg.grid_mm))
        c = tpr.construct_target_preserving(np.broadcast_to(np.asarray(t[k], float), (*ref_mask.shape, 2)), B, ref_mask, cfg.grid_mm, params)
        D[k] = c["D_tp_mm"]; fold[k] = c["jacobian_summary"]["fold_fraction"]
    return D, fold


# ---------------------------------------------------------------- one patient
def _split_stages(D, SH, case, split, sdf, roi, cfg, fc, by):
    """S(t_t), the tapered tumour shift, is passed through; the pipeline's POD, Triplet and Gaussian filter act on E = D - S."""
    fit, cal, te = split["fit"], split["cal"], np.asarray(split["test"], int); E = D - SH; shp = D.shape[1:]; full = case["first_label"].shape
    V, A = tpr.causal_derivatives(E, case["dt_s"], fc.derivative_window, fc.derivative_polyorder); l1, l2 = tpr.triplet_weights(E[fit], V[fit], A[fit])
    _, _, rec = tpr.rank_audit(E[fit], V[fit], A[fit], l1, l2, fc)
    if not rec["old_K_supported_for_all_representations"]: return {}, "shift separate: K=12 not supported"
    ZD = tpr.representation_matrix(E, V, A, l1, l2, "D"); Z = tpr.representation_matrix(E, V, A, l1, l2, "DVA"); pd_ = btp.fit_pod_snapshot(ZD[fit], by.rank)
    m = coh.fit_gaussian_representation_model("DVA", Z[fit], Z[cal], shp, by); y = btp.project_representation(Z[te], m["pod"]); l = m["gaussian_calibration"]["records"][-1]
    r = btp.gaussian_filter_sequence(y, m["A"], m["Q"], m["R"], l["m"], l["P"], by.covariance_floor); out = {}
    for n, C, p in zip(SPLIT, (btp.project_representation(ZD[te], pd_), y, [q["m"] for q in r]), (pd_, m["pod"], m["pod"])):
        X = SH[te] + np.array([btp.reconstruct_displacement_mm(c, p, shp) for c in C])
        out[n] = btp.evaluate_mask_sequence("x", np.array([tro.embed_roi_mask(tpr.propagate_sdf_from_D(sdf, x, cfg.grid_mm), full, roi) for x in X]), case, te, cfg)
    return out, ""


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
    cache = Path(out_dir) / "cache" / case_id; T0 = time.time(); case = tro.load_case(cfg); T = len(case["frames_raw"])
    split = tro.chronological_split(T, cfg.fit_fraction, cfg.calibration_fraction)
    if not isinstance(split, dict): split = dict(zip(("fit", "cal", "test"), split))
    roi = tro.roi_from_reference_mask(case["first_label"], cfg.roi_margin_mm, cfg.grid_mm)
    tr = tro.fit_frozen_intensity_transform(case["frames_raw"], split["fit"], roi, cfg.intensity_low_percentile, cfg.intensity_high_percentile)
    fr = tro.apply_frozen_intensity_transform(case["frames_raw"], tr)[:, roi[0], roi[1]]; ref = case["first_label"][roi]
    sdf = tro.signed_distance_mm(ref, cfg.grid_mm); par = tpr.blend_parameters(ref, cfg.grid_mm, fc)
    if alpha is None: alpha = tro.select_alpha(fr[0], ref, fr, split, cache, cfg)[0]
    base = tpr.compute_fields(case, fr, np.arange(T), alpha, ref, par, cache, cfg, "selected_alpha_shared"); D0 = base["D_tp_mm"]
    t0 = base["diagnostics"][["translation_u_mm", "translation_v_mm"]].to_numpy() / cfg.grid_mm; rows, trk, notes = [], [], {}
    test = np.asarray(split["test"], int); t_flow_s = time.time() - T0; c0 = _centroid(case["first_label"])
    man = np.array([_centroid(l) - c0 if np.any(l) else np.full(2, np.nan) for l in case["labels_eval_only"][:T]]) * cfg.grid_mm    # evaluation only
    for fe in frontends:
        s0 = time.time(); extra = None
        if fe == "flow": t, sc, ok, D, fold = t0, np.full(T, np.nan), np.ones(T, bool), D0, base["diagnostics"].fold_fraction.to_numpy()
        else:
            if fe == "template": t, sc, ok = template_track(fr, ref, t0)
            else: t, sc, ok, extra = sam2_track(fr, ref, t0)
            s1 = time.time() - s0; D, fold = tracked_fields(fr, ref, t, ok, D0, alpha, par, cfg)
        E, note = _evaluate(D, case, split, sdf, roi, cfg, fc, by)
        E2, n2 = _split_stages(D, np.array([-start_field(x, ref, par, cfg.grid_mm) for x in t]) * cfg.grid_mm, case, split, sdf, roi, cfg, fc, by); E.update(E2); notes[fe] = "; ".join(x for x in (note, n2) if x)
        if extra is not None:
            E["SAM 2 mask alone"] = btp.evaluate_mask_sequence("x", np.array([tro.embed_roi_mask(m, case["first_label"].shape, roi) for m in extra[test]]), case, test, cfg)
        for st, tab in E.items():
            g = tab[["frame", "dice", "hd95_mm", "center_distance_mm", "manual_displacement_amplitude_mm"]].copy(); g["frontend"] = fe; g["stage"] = st; rows.append(g)
        trk.append(pd.DataFrame(dict(case_id=case_id, frontend=fe, frame=np.arange(T), shift_u_mm=t[:, 0] * cfg.grid_mm, shift_v_mm=t[:, 1] * cfg.grid_mm, score=sc, raw_u_mm=(template_track.raw if fe == "template" else t)[:, 0] * cfg.grid_mm, raw_v_mm=(template_track.raw if fe == "template" else t)[:, 1] * cfg.grid_mm, manual_u_mm=man[:, 0], manual_v_mm=man[:, 1], tracker_ok=ok, fold_fraction=fold,
                                     tracker_seconds_per_frame=(t_flow_s if fe == "flow" else s1) / T)))
    F = pd.concat(rows).assign(case_id=case_id); lab = np.array([bool(np.any(case["labels_eval_only"][int(k)])) for k in F.frame]); F["labelled"] = lab
    pd.concat(trk).to_csv(out / f"{case_id}_tracker.csv", index=False); (out / f"{case_id}_info.json").write_text(json.dumps(dict(case_id=case_id, alpha=float(alpha), frames=T, fps=float(case["fps"]), notes=notes, seconds=time.time() - T0)))
    F.to_csv(done, index=False)
    q = F[F.labelled & (F.stage == "Motion field (no POD)")].groupby("frontend").center_distance_mm.mean().reindex(frontends)
    print(f"[{case_id}] done in {(time.time() - T0) / 60:.1f} min | mean centroid distance (mm): " + ", ".join(f"{k} {v:.2f}" for k, v in q.items()))
    import shutil; shutil.rmtree(cache, ignore_errors=True)


def run_patients(ids, original, *a, **k):
    out_dir = k.get("out_dir") or a[3]; bad = set(ids) - set(original) - {"A_001"}
    if bad: raise RuntimeError(f"These patients are reserved for the final test and must not be run here: {sorted(bad)}")
    fails = []; Path(out_dir).mkdir(parents=True, exist_ok=True); (Path(out_dir) / "plan.json").write_text(json.dumps(PLAN, indent=2, default=list))
    for i, c in enumerate(ids, 1):
        print(f"\n===== {i}/{len(ids)}: {c} =====")
        try: run_patient(c, *a, **k)
        except Exception as e: fails.append(dict(case_id=c, error=repr(e), trace=traceback.format_exc())); print(f"[{c}] FAILED: {e!r}")
    pd.DataFrame(fails, columns=["case_id", "error", "trace"]).to_csv(Path(out_dir) / "failures.csv", index=False); return fails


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
    return pd.DataFrame(rows)


def report(out_dir, name="report"):
    F = _load(out_dir, "*_frames.csv"); K = _load(out_dir, "*_tracker.csv"); con = baseline_control(F); G = F[F.labelled].copy(); key = ["case_id", "frontend", "stage"]
    G["high"] = G.manual_displacement_amplitude_mm >= G.groupby(key).manual_displacement_amplitude_mm.transform(lambda s: s.quantile(.75)); g5 = CFG["gross_error_mm"]
    P = G.groupby(key).agg(mean_dice=("dice", "mean"), mean_cd_mm=("center_distance_mm", "mean"), median_cd_mm=("center_distance_mm", "median"), gross_error_share=("center_distance_mm", lambda x: float((x > g5).mean() if x.notna().all() else ((x > g5) | x.isna()).mean())), frames=("frame", "size"), undefined_frames=("center_distance_mm", lambda x: int(x.isna().sum()))).reset_index()
    P = P.merge(G[G.high].groupby(key).center_distance_mm.mean().rename("high_motion_cd_mm").reset_index(), on=key, how="left")
    order = {k: i for i, k in enumerate(FRONTENDS)}; so = {k: i for i, k in enumerate((*STAGES, *SPLIT, "SAM 2 mask alone"))}
    n = P.groupby("case_id").apply(lambda x: x[["frontend", "stage"]].drop_duplicates().shape[0]); full = set(n[n == n.max()].index); Q = P[P.case_id.isin(full)]
    S = Q.groupby(["frontend", "stage"]).agg(patients=("case_id", "nunique"), median_mean_dice=("mean_dice", "median"), median_mean_cd_mm=("mean_cd_mm", "median"), mean_mean_cd_mm=("mean_cd_mm", "mean"), worst_mean_cd_mm=("mean_cd_mm", "max"),
                                             median_high_motion_cd_mm=("high_motion_cd_mm", "median"), patients_above_5mm=("mean_cd_mm", lambda x: int((x > g5).sum()))).reset_index()
    S = S.sort_values(["frontend", "stage"], key=lambda c: c.map(order if c.name == "frontend" else so)); rows = []
    for st in (*STAGES, *SPLIT):
        w = Q[Q.stage == st].pivot(index="case_id", columns="frontend", values="mean_cd_mm")
        for fe in FRONTENDS[1:]:
            if fe in w: d = w[fe] - w["flow"]; rows.append(dict(stage=st, comparison=f"{fe} - flow", patients=len(d), mean_cd_change_mm=d.mean(), median_cd_change_mm=d.median(), better=int((d < -.05).sum()), similar=int((d.abs() <= .05).sum()), worse=int((d > .05).sum())))
    tk = K[K.frame > 0].groupby(["case_id", "frontend"]).agg(tracker_ok_share=("tracker_ok", "mean"), mean_fold_fraction=("fold_fraction", "mean"), tracker_seconds_per_frame=("tracker_seconds_per_frame", "first")).reset_index()
    m = S[S.stage == STAGES[0]].set_index("frontend"); el = m[m.median_mean_dice >= m.loc["flow", "median_mean_dice"] - .005]; best = el.mean_mean_cd_mm.idxmin()
    R = dict(summary=S, change=pd.DataFrame(rows), patients=P, tracker=tk, baseline_control=con); d = Path(out_dir) / name; d.mkdir(parents=True, exist_ok=True)
    for k, v in R.items(): v.to_csv(d / f"{k}.csv", index=False)
    (d / "selection.json").write_text(json.dumps(dict(selected=best, patients=len(full), rule=PLAN["selection_rule"], sam2_commit=_SAM.get("commit")))); _figure(Q, d)
    print("Baseline reproduced:", bool(len(con)) and bool(con.matches.all()), f"({int(con.matches.sum()) if len(con) else 0}/{len(con)} checks) | patients in comparison: {len(full)} | selected by the fixed rule: {best}")
    return R


def _figure(Q, d):
    import matplotlib; import matplotlib.pyplot as plt
    col = dict(flow="#7a7a7a", template="#f47230", sam2="#257de0"); fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for a, st in zip(ax, ("Motion field (no POD)", "Enriched")):
        w = Q[Q.stage == st].pivot(index="case_id", columns="frontend", values="mean_cd_mm"); fe = [f for f in FRONTENDS if f in w]; w = w[fe]
        for _, r in w.iterrows(): a.plot(range(len(fe)), r, color="#c8c8c8", lw=.6, zorder=1)
        for i, f in enumerate(fe): a.scatter([i] * len(w), w[f], s=10, color=col[f], zorder=2); a.plot([i - .22, i + .22], [w[f].median()] * 2, color="k", lw=1.3, zorder=3)
        a.set_xticks(range(len(fe)), [dict(flow="Current flow", template="Template\n+ flow", sam2="SAM 2\n+ flow")[f] for f in fe], fontsize=7.5); a.set_title(st, fontsize=8); a.tick_params(labelsize=7.5); a.spines[["top", "right"]].set_visible(False); a.set_ylim(0)
    ax[0].set_ylabel("Patient mean centroid distance (mm)", fontsize=7.5); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(d / f"FrontEnd_Comparison.{e}", dpi=400)
    plt.close(fig)


def validate_a001(R):
    P = R["patients"]; c = R["baseline_control"]; tk = R["tracker"]
    ck = [("published A_001 values reproduced", len(c) == 3 and bool(c.matches.all()), ""), ("all front ends and stages produced", len(P) == 22, f"{len(P)} of 22"),
          ("finite values", bool(np.isfinite(P[["mean_dice", "mean_cd_mm"]].to_numpy()).all()), ""),
          ("SAM 2 mask usable in most frames", float(tk[tk.frontend == "sam2"].tracker_ok_share.iloc[0]) > .5 if (tk.frontend == "sam2").any() else False, "")]
    v = pd.DataFrame(ck, columns=["check", "passed", "detail"]); print("VALIDATION PASSED" if v.passed.all() else "VALIDATION FAILED - send me the output before running the other patients"); return v
