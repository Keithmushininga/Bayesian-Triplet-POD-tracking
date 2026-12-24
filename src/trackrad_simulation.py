"""Simulated cine-MRI with known motion, run through the real front-end comparison (trackrad_frontends) and pipeline code.
All settings were fixed before the first run; the front ends use the same constants as for patients."""
from __future__ import annotations
import json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter as gf, map_coordinates
import trackrad_target_regularized_of as tro
import trackrad_frontends as fe

H, W, T, FPS = 140, 120, 80, 4.0          # 1 mm pixels; split 35/15/50 % -> held-out frames 40-79
SCEN = {   # radius mm, breathing mm, event, event mm, look-alike, tumour contrast, appearance change
 "1 ordinary breathing":          dict(r=12, b=8, ev=None, e=0, twin=False, c=.35, app=0.),
 "2 fast excursion 20 mm":        dict(r=12, b=8, ev="exc", e=20, twin=False, c=.35, app=0.),
 "3 sustained shift 25 mm":       dict(r=12, b=8, ev="shift", e=25, twin=False, c=.35, app=0.),
 "4 small tumour, 20 mm shift":   dict(r=6, b=8, ev="shift", e=20, twin=False, c=.35, app=0.),
 "5 look-alike nearby, 20 mm":    dict(r=10, b=8, ev="shift", e=20, twin=True, c=.35, app=0.),
 "6 faint, changing look, 20 mm": dict(r=12, b=8, ev="shift", e=20, twin=False, c=.12, app=.35)}


def make_case(seed, s):
    g = np.random.default_rng(seed); yy, xx = np.mgrid[:H, :W].astype(float); cy, cx = 52 + g.uniform(-4, 4), 62 + g.uniform(-5, 5)
    n = lambda k: (lambda z: z / z.std())(gf(g.normal(size=(H, W)), k))
    a = .33 + .07 * n(6) + .03 * n(2.5); liver = ((yy - 125) / 38) ** 2 + ((xx - 55) / 60) ** 2 <= 1; a = np.where(liver, a + .16, a)
    for _ in range(7): a += .15 * np.exp(-((yy - g.uniform(10, 130)) / g.uniform(2, 4)) ** 2 - ((xx - g.uniform(10, 85)) / g.uniform(4, 10)) ** 2)
    th = np.arctan2(yy - cy, xx - cx); lob = 1 + .12 * np.sin(3 * th + g.uniform(0, 6)); m = np.hypot((yy - cy), (xx - cx) / .85) <= s["r"] * lob
    tum = lambda mm: gf(mm.astype(float), .8); a = a * (1 - tum(m)) + tum(m) * (.36 + s["c"] + .05 * n(2))
    a = gf(a, .5); spine = xx > 98; stat = np.where(spine, .5 + .1 * np.sin(yy / 5), 0)
    t = np.arange(T) / FPS; ph = np.cumsum(2 * np.pi / FPS / g.uniform(3.6, 4.8, T)) + g.uniform(0, 6); br = s["b"] * g.uniform(.8, 1.2) * np.cos(ph / 2) ** 4; d = br - br[0]
    k0 = g.integers(50, 58); kk = np.arange(T)
    if s["ev"] == "exc": d += s["e"] * np.exp(-.5 * ((kk - k0 - 4) / 3.) ** 2)
    if s["ev"] == "shift": d += s["e"] / (1 + np.exp(-(kk - k0) / 1.2))
    tw = np.hypot(yy - (cy + .9 * s['e']), (xx - (cx - 2.4 * s['r'] - 4)) / .85) <= s['r'] * (1 + .12 * np.sin(3 * th + 1)); twa = gf(tw.astype(float), .8); twt = .36 + s['c'] + .05 * n(2)   # static look-alike beside the final position
    amp = np.abs(d).max() + 1e-9; ps = g.uniform(0, 6)
    ap = .15 * d + .5 * np.sin(t / 3); near = 1 / (1 + np.exp((xx - 92) / 3.5))            # tissue slides past a static spine
    fr, lab, D = [], [], []
    for k in range(T):
        wy = np.exp(-((yy - cy - d[k]) ** 2) / (2 * 42 ** 2) - ((xx - cx - ap[k]) ** 2) / (2 * 38 ** 2)) * near
        rr = np.hypot(yy - cy - d[k], xx - cx - ap[k]); core = np.clip((rr - s["r"] - 4) / 14, 0, 1); core = .5 * (1 + np.cos(np.pi * core)); w = core + (1 - core) * wy
        sc = 1 + .08 * np.sin(2 * np.pi * k / 31. + ps) - .08 * np.sin(ps) + .06 * d[k] / amp; ro = np.deg2rad(8) * d[k] / amp   # tumour scales and rotates
        Y, X = yy - cy - d[k], xx - cx - ap[k]; sy = cy + (np.cos(ro) * Y - np.sin(ro) * X) / sc; sx = cx + (np.sin(ro) * Y + np.cos(ro) * X) / sc
        uy, ux = core * (yy - sy) + (1 - core) * wy * d[k], core * (xx - sx) + (1 - core) * wy * ap[k]; q = [yy - uy, xx - ux]; f = map_coordinates(a, q, order=1, mode="nearest"); L = map_coordinates(m.astype(float), q, order=1) >= .5
        if s["app"]: f = f + s["app"] * .3 * np.sin(2 * np.pi * k / 23.) * gf(L.astype(float), 1.5)      # through-plane change of tumour signal
        if s["twin"]: v = twa * (1 - gf(L.astype(float), .8)); f = f * (1 - v) + v * twt
        f = np.where(spine, stat, f) * (1 + .03 * np.sin(k / 9.)); f = np.hypot(f + g.normal(0, .03, f.shape), g.normal(0, .03, f.shape)); fr.append(f); lab.append(L); D.append(np.stack([ux, uy], -1))
    return dict(case_dir=Path(f"/sim/{seed}"), frames_raw=np.asarray(fr, np.float32) * 400, labels_eval_only=np.asarray(lab), first_label=np.asarray(lab[0]), fps=FPS, dt_s=1 / FPS), np.asarray(D)


def run_one(name, seed, cfgs, out_dir, frontends=fe.FRONTENDS):
    cid = f"S{name[0]}_{seed}"; case, Dt = make_case(seed, SCEN[name]); keep = []; ol, oe = tro.load_case, fe._evaluate
    if (Path(out_dir) / "cases" / f"{cid}_frames.csv").exists(): return
    def ev(D, c, split, sdf, roi, *a):
        t = split["test"]; e = np.linalg.norm(D[t] - Dt[t][:, roi[0], roi[1]], axis=-1); L = c["labels_eval_only"][t][:, roi[0], roi[1]]
        from scipy.ndimage import binary_dilation; ring = np.array([binary_dilation(x, iterations=15) & ~x for x in L]); keep.append((float(e[L].mean()), float(e[ring].mean()), float(e[~(L | ring)].mean()))); return oe(D, c, split, sdf, roi, *a)
    tro.load_case, fe._evaluate = (lambda cfg: case), ev
    try: fe.run_patient(cid, *cfgs, out_dir, alpha=1.0, frontends=frontends)
    finally: tro.load_case, fe._evaluate = ol, oe
    pd.DataFrame([dict(case_id=cid, scenario=name, frontend=f, field_error_tumour_mm=k[0], field_error_ring_mm=k[1], field_error_rest_mm=k[2]) for f, k in zip(frontends, keep)]).to_csv(Path(out_dir) / "cases" / f"{cid}_field.csv", index=False)


def report(out_dir):
    F = fe._load(out_dir, "*_frames.csv"); E = fe._load(out_dir, "*_field.csv"); K = fe._load(out_dir, "*_tracker.csv"); F = F.merge(E[["case_id", "scenario"]].drop_duplicates(), on="case_id")
    P = F.groupby(["scenario", "case_id", "frontend", "stage"]).agg(cd=("center_distance_mm", "mean"), dice=("dice", "mean"), lost=("center_distance_mm", lambda x: ((x > 5) | x.isna()).mean())).reset_index(); o = [f for f in fe.FRONTENDS if f in set(P.frontend)]
    pv = lambda v, f="median": P.groupby(["scenario", "stage", "frontend"])[v].agg(f).unstack()[o].reset_index()
    K = K[K.frame >= 40].merge(E[["case_id", "scenario"]].drop_duplicates(), on="case_id")
    R = dict(centroid_mm=pv("cd"), dice=pv("dice"), share_frames_above_5mm=pv("lost", "mean"), patients=P, tracker_used=K.groupby(["scenario", "frontend"]).tracker_ok.mean().unstack()[o].reset_index(),
             field_error=E.groupby(["scenario", "frontend"])[["field_error_tumour_mm", "field_error_ring_mm", "field_error_rest_mm"]].median().reset_index())
    d = Path(out_dir) / "report"; d.mkdir(exist_ok=True); [v.to_csv(d / f"{k}.csv", index=False) for k, v in R.items()]; return R


def example_figure(path, seed=1):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 6, figsize=(10, 4.2))
    for j, (n, s) in enumerate(SCEN.items()):
        c, _ = make_case(seed, s)
        for i, k in enumerate((0, 68 if s["ev"] != "exc" else int(np.argmax([np.nonzero(l)[0].mean() for l in c["labels_eval_only"]])))):
            ax[i, j].imshow(c["frames_raw"][k], cmap="gray", vmin=0, vmax=380); ax[i, j].contour(c["labels_eval_only"][k], [.5], colors="#f47230", linewidths=1); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[0, j].set_title(n, fontsize=7.5)
    ax[0, 0].set_ylabel("Frame 0", fontsize=8); ax[1, 0].set_ylabel("During the movement", fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
