"""A_001 tracking figure for the manuscript: curves, contours and posterior SD, final front end only."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
import trackrad_final_test as fe
FRAMES = (72, 78, 98)          # the three frames already used in the earlier figure; not chosen from the new results
INK, SLATE, GRID = "#172b3a", "#5b6b78", "#dfe6ea"
COL = {"Classical": "#1261a0", "Enriched": "#08796b", "Bayesian": "#c44727"}
RC = {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.8, "axes.labelsize": 8, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "legend.fontsize": 7.4, "legend.frameon": False,
      "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8d9ba5", "axes.linewidth": .7, "axes.titlecolor": INK, "pdf.fonttype": 42, "svg.fonttype": "none"}


def save_all_frames(path, fr, ref, roi, case, test, E, aux, flag, D, N, front="checked"):
    """Keeps every held-out frame of A_001 for the figure."""
    D = N[front][1]
    tpr, btp, tro = fe.tpr, fe.btp, fe.tro; T = len(fr); s = save_all_frames; sp = tro.chronological_split(T, s.cfg.fit_fraction, s.cfg.calibration_fraction)
    fit = np.asarray(sp["fit"] if isinstance(sp, dict) else sp[0], int); shp = D.shape[1:]; g = s.cfg.grid_mm; full = case["first_label"].shape
    V, A = tpr.causal_derivatives(D, case["dt_s"], s.fc.derivative_window, s.fc.derivative_polyorder); l1, l2 = tpr.triplet_weights(D[fit], V[fit], A[fit]); ZD = tpr.representation_matrix(D, V, A, l1, l2, "D")
    cl = btp.classical_pod_D_masks(D[test], btp.fit_pod_snapshot(ZD[fit], 12), shp, tro.signed_distance_mm(ref, g), full, roi, g)["masks"]
    cut = lambda M: np.asarray(M)[:, roi[0], roi[1]].astype(bool); a = aux[front]
    np.savez_compressed(path, frame=test, grid_mm=g, images=np.clip(fr[test] * 255, 0, 255).astype(np.uint8), manual=cut([case["labels_eval_only"][int(k)] for k in test]), Classical=cut(cl), Enriched=cut(a["enriched"]), Bayesian=cut(a["bayesian"]),
                        posterior_sd_mm=np.array([a["sd"](j) for j in range(len(test))], np.float16), flagged=np.asarray(flag)[test])


def draw(folder, out, name="Fig2_A001_tracking", front="checked"):
    c = Path(folder) / "cases"; out = Path(out); out.mkdir(parents=True, exist_ok=True); F = pd.read_csv(c / "A_001_frames.csv"); F = F[F.frontend == front]; R = pd.read_csv(c / "A_001_reliability.csv"); R = R[(R.frontend == front) & (R["mode"] == "DVA")].sort_values("frame"); z = np.load(c / f"A_001_{front}_images.npz")
    fr = z["frame"]; pick = [k for k in FRAMES if k in fr] or list(fr[[len(fr) // 4, len(fr) // 2, len(fr) - 2]]); st = lambda s: F[F.stage == s].sort_values("frame").set_index("frame")
    SD = np.sqrt((z["posterior_sd_mm"].astype(float) ** 2).sum(-1)); m = z["manual"].any(0) | z["Bayesian"].any(0) | z["Classical"].any(0); r, q = np.nonzero(m); p = 12; H, W = m.shape; h = max(np.ptp(r), np.ptp(q)) // 2 + p; r0, q0 = (r.min() + r.max()) // 2, (q.min() + q.max()) // 2; box = np.s_[max(r0 - h, 0):min(r0 + h, H), max(q0 - h, 0):min(q0 + h, W)]
    with plt.rc_context(RC):
        f = plt.figure(figsize=(7.35, 8.3)); lab = {"Classical": "Classical POD", "Enriched": "Enriched Triplet–POD", "Bayesian": "Bayesian Triplet–POD"}; ax = [f.add_axes([.085, y, .895, .115]) for y in (.835, .675, .515)]
        g = st("Classical"); ax[0].plot(g.index, g.manual_displacement_amplitude_mm, color=INK, lw=1.8, label="Manual contour")
        for s, k in COL.items():
            g = st(s); kw = dict(color=k, lw=1.2, ls={"Classical": "--", "Enriched": "-", "Bayesian": ":"}[s], label=lab[s]); ax[0].plot(g.index, g.predicted_displacement_amplitude_mm, **kw); ax[1].plot(g.index, g.center_distance_mm, **kw)
        ax[2].plot(R.frame, R.nis_normalized, color=COL["Bayesian"], lw=1.1, marker="o", ms=2.6); ax[2].axhline(1, color=INK, lw=.9, ls="--"); ax[2].set_yscale("log")
        for a, y, t, n in zip(ax, ("Displacement (mm)", "Error (mm)", "NIS / threshold"), ("Target displacement", "Centroid error", "Innovation relative to the calibrated threshold"), "abc"):
            a.set_ylabel(y); a.set_title(f"({n}) {t}", loc="left", weight="bold", pad=5); a.grid(axis="y", color=GRID, lw=.55); a.set_axisbelow(True); a.set_xlim(fr[0] - .6, fr[-1] + .6); [a.axvline(k, color=SLATE, lw=.8, ls="--", zorder=0) for k in pick]
        for a in ax[:2]: a.set_ylim(bottom=0); a.tick_params(labelbottom=False)
        ax[2].set_xlabel("Frame"); f.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="center", bbox_to_anchor=(.53, .985), handlelength=2.4); f.align_ylabels(ax)
        f.text(.012, .4475, "(d) Contours and posterior displacement SD", weight="bold", size=8.8, color=INK); f.legend([plt.Line2D([], [], color="#3aa0ff", lw=1.5), plt.Line2D([], [], color="#ffb000", lw=1.3, ls="--")], ["Manual", "Tracked"], ncol=2, loc="center", bbox_to_anchor=(.72, .4515)); cols = (*COL, "Posterior SD")
        J = [int(np.nonzero(fr == k)[0][0]) for k in pick]; vm = float(max(SD[j][box].max() for j in J))
        for i, j in enumerate(J):
            for n, s in enumerate(cols):
                a = f.add_axes([.075 + .222 * n, .282 - .1375 * i, .15, .1325]); im = z["images"][j][box]; a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]
                if s == "Posterior SD": M = a.imshow(SD[j][box], cmap="viridis", vmin=0, vmax=vm); a.contour(z["Bayesian"][j][box], [.5], colors="w", linewidths=.9)
                else:
                    a.imshow(im, cmap="gray"); a.contour(z["manual"][j][box], [.5], colors="#3aa0ff", linewidths=1.4); a.contour(z[s][j][box], [.5], colors="#ffb000", linewidths=1.1, linestyles="--"); e = st(s).loc[pick[i]]
                    a.text(1.04, .62, f"{e.dice:.3f}", transform=a.transAxes, size=7.4, weight="bold", color=INK); a.text(1.04, .36, f"{e.center_distance_mm:.2f} mm", transform=a.transAxes, size=7, color=SLATE)
                if i == 0: a.set_title(s, size=8, color=COL.get(s, INK), weight="bold", pad=3)
                if n == 0: a.set_ylabel(f"Frame {pick[i]}", size=7.8)
        cb = f.colorbar(M, cax=f.add_axes([.905, .04, .012, .355])); cb.set_label("Posterior SD (mm)", size=7.4); cb.outline.set_visible(False)
        for e in ("pdf", "png", "svg"): f.savefig(out / f"{name}.{e}", dpi=600 if e == "pdf" else 300, bbox_inches="tight")
        return f
