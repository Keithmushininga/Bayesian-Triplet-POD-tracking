"""Summaries, figure and LaTeX table for the definitive spontaneous-motion study."""
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = pd.concat([pd.read_csv('out_noise0/results.csv'), pd.read_csv('out_noise02/results.csv')], ignore_index=True)
REPS = ['D', 'DV', 'DA', 'DVA']; FPS = [4.0, 8.0, 15.0, 30.0]
rng = np.random.default_rng(1)


def auc(p, n):
    p = np.asarray(p)[:, None]; n = np.asarray(n)[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def auc_ci(p, n, B=2000):
    p, n = np.asarray(p), np.asarray(n); k = len(p); bs = []
    for _ in range(B):
        i = rng.integers(0, k, k); bs.append(auc(p[i], n[i]))
    return auc(p, n), *np.quantile(bs, [.025, .975])


def seed_ci(x, B=20000):
    x = np.asarray(x); bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), *np.quantile(bs, [.025, .975])


# ---------------- detection: AUROC by noise, fps, geometry, event, representation
A = []
for (nz, fps, g, k, r), x in R.groupby(['noise_mm', 'fps', 'geometry', 'event', 'rep']):
    a, lo, hi = auc_ci(x.nis_max_evt, x.nis_max_null)
    A.append(dict(noise_mm=nz, fps=fps, geometry=g, event=k, rep=r, auroc=a, lo=lo, hi=hi,
                  hit=x.hit.mean(), twin_alarm=x.twin_alarm.mean(), max_abs_nis_change=float(np.abs(x.nis_max_evt - x.nis_max_null).max())))
A = pd.DataFrame(A); A.to_csv('summary_auroc_hits.csv', index=False)

# ---------------- tracking: in-span RMSE increase and DVA-D contrasts (seed is the unit)
T = []
for (nz, fps, g), x in R.groupby(['noise_mm', 'fps', 'geometry']):
    piv = x.pivot_table(index=['seed', 'event'], columns='rep', values='incr_prior').reset_index()
    for r in REPS:
        m, lo, hi = seed_ci(x[x.rep == r].groupby('seed').incr_prior.mean())
        T.append(dict(noise_mm=nz, fps=fps, geometry=g, rep=r, quantity='incr_prior', mean=m, lo=lo, hi=hi))
        if r != 'D':
            m, lo, hi = seed_ci((piv[r] - piv.D).groupby(piv.seed).mean())
            T.append(dict(noise_mm=nz, fps=fps, geometry=g, rep=r, quantity='minus_D', mean=m, lo=lo, hi=hi))
T = pd.DataFrame(T); T.to_csv('summary_tracking.csv', index=False)
C = R.groupby(['noise_mm', 'fps', 'rep'])[['coverage_null', 'coverage_evt', 'area_mm2', 'clean_frame_fa']].mean().reset_index()
C.to_csv('summary_coverage.csv', index=False)
L = R[(R.noise_mm == 0) & (R.geometry == 'within_basis')].groupby(['event', 'rep', 'fps'])[['leak_disp', 'leak_vel', 'leak_acc']].median().reset_index()
L.to_csv('summary_leakage.csv', index=False)

# ---------------- figure
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#444444',
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600})
MM = 1 / 25.4; INK, DARK = '#191919', '#444444'
COL = {'D': '#7a7a7a', 'DV': '#00b894', 'DA': '#f47230', 'DVA': '#257de0'}; MRK = {'D': 's', 'DV': '^', 'DA': 'D', 'DVA': 'o'}


def xr(ax, label=True):
    ax.set_xscale('log'); ax.set_xticks(FPS); ax.set_xticklabels(['4', '8', '15', '30'])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_xlim(3.4, 36)
    if label: ax.set_xlabel('Frame rate (Hz)')
    ax.grid(axis='y', which='major', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)


fig, axs = plt.subplots(2, 2, figsize=(160 * MM, 118 * MM))
fast = A[(A.geometry == 'within_basis') & A.event.isin(['cough', 'sneeze'])].groupby(['noise_mm', 'fps', 'rep']).auroc.mean().reset_index()
ax = axs[0, 0]
for j, r in enumerate(REPS):
    for nz, ls, mfc in ((0.0, '-', None), (0.2, (0, (3, 2)), 'white')):
        y = fast[(fast.rep == r) & (fast.noise_mm == nz)].set_index('fps').auroc.reindex(FPS)
        ax.plot(np.array(FPS) * (1 + 0.025 * (j - 1.5)), y, ls=ls, marker=MRK[r], color=COL[r], mfc=mfc or COL[r],
                mec=COL[r] if mfc else 'white', mew=0.8 if mfc else 0.5, ms=4, lw=1.0)
ax.axhline(0.5, color=DARK, ls=':', lw=0.8); ax.set_ylim(0.45, 1.02); ax.set_ylabel('AUROC, event vs twin'); xr(ax)
ax.set_title('Detection: in-span cough and sneeze', color=INK, pad=4)
ax.text(35, 0.505, 'out of span, no noise: 0.50 for all', ha='right', va='bottom', fontsize=6.5, color=DARK)
ax = axs[0, 1]
slow = A[(A.geometry == 'within_basis') & (A.event == 'sigh')]
for j, r in enumerate(REPS):
    for nz, ls, mfc in ((0.0, '-', None), (0.2, (0, (3, 2)), 'white')):
        y = slow[(slow.rep == r) & (slow.noise_mm == nz)].set_index('fps').auroc.reindex(FPS)
        ax.plot(np.array(FPS) * (1 + 0.025 * (j - 1.5)), y, ls=ls, marker=MRK[r], color=COL[r], mfc=mfc or COL[r],
                mec=COL[r] if mfc else 'white', mew=0.8 if mfc else 0.5, ms=4, lw=1.0)
ax.axhline(0.5, color=DARK, ls=':', lw=0.8); ax.set_ylim(0.45, 1.02); ax.set_ylabel('AUROC, event vs twin'); xr(ax)
ax.set_title('Detection: in-span sigh', color=INK, pad=4)
ax = axs[1, 0]
tr = T[(T.geometry == 'within_basis') & (T.quantity == 'incr_prior')]
for j, r in enumerate(REPS):
    for nz, ls, mfc in ((0.0, '-', None), (0.2, (0, (3, 2)), 'white')):
        y = tr[(tr.rep == r) & (tr.noise_mm == nz)].set_index('fps').reindex(FPS)
        x = np.array(FPS) * (1 + 0.025 * (j - 1.5))
        ax.errorbar(x, y['mean'], yerr=[y['mean'] - y.lo, y.hi - y['mean']], ls=ls, marker=MRK[r], color=COL[r],
                    mfc=mfc or COL[r], mec=COL[r] if mfc else 'white', mew=0.8 if mfc else 0.5, ms=4, lw=1.0, elinewidth=0.7, capsize=0)
ax.set_yscale('log'); ax.set_yticks([0.2, 0.5, 1, 2, 5]); ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
ax.yaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_ylabel('One-step RMSE increase (mm)'); xr(ax)
ax.set_title('Tracking cost of in-span events', color=INK, pad=4)
ax = axs[1, 1]
for r in ('DA', 'DVA'):
    for k, mk in (('cough', 's'), ('sneeze', 'D'), ('sigh', 'o')):
        y = L[(L.rep == r) & (L.event == k)].set_index('fps').leak_acc.reindex(FPS)
        ax.plot(FPS, y, '-' + mk, color=COL[r], ms=3.8, mec='white', mew=0.4, lw=1.0, alpha=1 if k != 'sigh' else 0.55)
ax.axhline(1, color=DARK, ls=':', lw=0.8); ax.set_yscale('log'); ax.set_yticks([0.03, 0.1, 0.3, 1, 3]); ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
ax.yaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_ylabel('Leaked / true displacement'); xr(ax)
ax.set_title('Acceleration leakage (in-span, median)', color=INK, pad=4)
ax.text(3.6, 1.12, 'equal to the event', ha='left', va='bottom', fontsize=6.5, color=DARK)
for a_, s in zip(axs.flat, 'abcd'):
    a_.text(-0.17, 1.04, f'({s})', transform=a_.transAxes, fontsize=8.5, fontweight='bold', va='bottom', color=INK)
h = [Line2D([], [], marker=MRK[r], color=COL[r], ls='-', lw=1.0, ms=4, mec='white', mew=0.5) for r in REPS]
h += [Line2D([], [], color=DARK, ls='-', lw=1.0), Line2D([], [], color=DARK, ls=(0, (3, 2)), lw=1.0, marker='o', mfc='white', ms=3.5)]
h += [Line2D([], [], marker=m, color=DARK, ls='', ms=3.8) for m in ('s', 'D', 'o')]
fig.legend(h, REPS + ['no noise', '0.2 mm noise', 'cough (d)', 'sneeze (d)', 'sigh (d)'], loc='upper center', ncol=9,
           frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.08, wspace=0.3, hspace=0.5)
for ext in ('pdf', 'eps', 'png'):
    fig.savefig(f'FigureS12_Triplet_Spontaneous.{ext}')
plt.close(fig)

# ---------------- LaTeX table (8 Hz, both noise levels)
def f2(v): return f'{v:.2f}'
lines = []
for nz in (0.0, 0.2):
    lines.append(r'\multicolumn{8}{l}{\textit{' + ('no tracking noise' if nz == 0 else r'tracking noise $0.2$\,mm') + r'}}\\')
    for r in REPS:
        a = A[(A.noise_mm == nz) & (A.fps == 8.0) & (A.rep == r)]
        cs = a[(a.geometry == 'within_basis') & a.event.isin(['cough', 'sneeze'])].auroc.mean()
        sg = a[(a.geometry == 'within_basis') & (a.event == 'sigh')].auroc.iloc[0]
        oo = a[a.geometry == 'outside_basis'].auroc.mean()
        t = T[(T.noise_mm == nz) & (T.fps == 8.0) & (T.rep == r) & (T.geometry == 'within_basis')]
        inc = t[t.quantity == 'incr_prior'].iloc[0]
        c = C[(C.noise_mm == nz) & (C.fps == 8.0) & (C.rep == r)].iloc[0]
        lk = R[(R.noise_mm == 0) & (R.geometry == 'within_basis') & (R.fps == 8.0) & (R.rep == r) & R.event.isin(['cough', 'sneeze'])].leak_acc.median() if r in ('DA', 'DVA') else np.nan
        lines.append(' & '.join([r, f2(cs), f2(sg), f2(oo), f'{inc["mean"]:.2f} [{inc.lo:.2f}, {inc.hi:.2f}]',
                                 f'{100 * c.coverage_null:.0f}/{100 * c.coverage_evt:.0f}', '--' if np.isnan(lk) else f'{lk:.1f}',
                                 f'{100 * c.clean_frame_fa:.1f}']) + r'\\')
    if nz == 0.0: lines.append(r'\addlinespace')
tex = r"""\begin{table}[!htbp]
\centering
\caption{Triplet--POD under synthetic spontaneous motion at $8$\,Hz and rank $K=8$ ($30$ held-out seeds; thresholds
and all calibration from $30$ disjoint event-free seeds). AUROC compares the event-window maximum of the normalized
innovation with the same window of the event-free twin. $\Delta$RMSE: event-induced increase of one-step displacement
RMSE for in-span events (mean [95\% seed-bootstrap interval], mm). Coverage: nominal 95\% ellipses, event-free twin /
with event, over event frames (\%). Leakage: displacement produced through the acceleration channel, as a multiple of
the true event displacement (median over in-span coughs and sneezes, no noise). Clean FA: realised frame-level
false-alarm rate at the locked 99th-percentile threshold (\%).}
\label{tab:si-triplet-spontaneous}
\footnotesize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{AUROC} & & & & \\
\cmidrule(lr){2-4}
Rep. & cough/sneeze & sigh & out-of-span & $\Delta$RMSE (mm) & Coverage (\%) & Leakage & Clean FA (\%)\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('table_triplet_spontaneous.tex', 'w').write(tex)
print('analysis written')
