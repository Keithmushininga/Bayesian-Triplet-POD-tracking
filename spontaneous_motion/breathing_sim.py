"""Normal-breathing generator with optional spontaneous events, plus the causal derivative filters.

Breathing: Lujan-type z(t) = baseline(t) - b(t) cos^{2n}(pi*phi(t)), with smooth cycle-to-cycle variation
of period (via the phase phi) and amplitude, n in {1,2,3}. Negative z = inhalation (caudal).
Population parameters: SI amplitude 12 +/- 2 mm and period 3.6 +/- 0.8 s (Seppenwoolde et al 2002),
cycle-to-cycle amplitude SD 20% of the mean extent; cycle-to-cycle period CV 12% (assumed).
Truth is generated at FS_TRUE (default 200 Hz; set breathing_sim.FS_TRUE = 600 for exact decimation to
4, 8, 15 and 30 Hz). All event shapes are C2 (continuous acceleration), so the acceleration reference is
well defined.

Spontaneous events (all parameters configurable; defaults marked ASSUMED are not taken from published
measurements):
  'sigh'   one breath with larger amplitude and longer duration                (modifies the breathing)
  'pause'  end-exhale breath-hold / apnoea of a few seconds                    (modifies the breathing)
  'cough'  short pre-inspiration, then a fast expulsive cranial displacement   (additive, ASSUMED shape/size)
  'sneeze' deeper pre-inspiration, faster and larger expulsion                 (additive, ASSUMED shape/size)
  'shift'  smooth step in baseline position (posture change / relaxation)      (additive)
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

FS_TRUE = 200.0
DUR = 120.0

# Default event parameters. rate = events per minute (Poisson); ranges are uniform draws.
EVENT_DEFAULTS = {
    'sigh':   dict(rate=0.2,  amp_factor=(1.8, 2.5), dur_factor=(1.4, 1.8)),
    'pause':  dict(rate=0.1,  duration_s=(3.0, 8.0)),
    'cough':  dict(rate=0.3,  amp_mm=(4.0, 10.0), burst=(1, 3), spacing_s=(0.5, 0.8),
                   pre_frac=0.5, pre_width_s=0.5, rise_s=0.15),           # ASSUMED
    'sneeze': dict(rate=0.05, amp_mm=(10.0, 20.0), pre_frac=0.8, pre_width_s=1.0, rise_s=0.12),  # ASSUMED
    'shift':  dict(rate=0.1,  amp_mm=(2.0, 5.0), ramp_s=(1.0, 2.0)),
}


# ----------------------------------------------------------------------------- derivative filters
def sg_causal_filters(L, p, dt):          # identical to the manuscript implementation
    tau = -np.arange(L + 1) * dt
    V = np.vander(tau, p + 1, increasing=True)
    Pinv = np.linalg.pinv(V.T @ V) @ V.T
    return Pinv[1], 2 * Pinv[2]


def causal_derivatives_1d(x, dt, Lmax=4, pmax=2):
    v, a = np.zeros_like(x), np.zeros_like(x)
    for t in range(len(x)):
        L = min(Lmax, t)
        if L == 0:
            continue
        p = min(pmax, L)
        tau = -np.arange(L + 1) * dt
        V = np.vander(tau, p + 1, increasing=True)
        P = np.linalg.pinv(V.T @ V) @ V.T
        win = x[t - L:t + 1][::-1]
        v[t] = P[1] @ win
        if p >= 2:
            a[t] = 2 * P[2] @ win
    return v, a


# ----------------------------------------------------------------------------- event helpers
def draw_schedule(rng, duration=DUR, rates=None, margin_s=8.0):
    """Poisson event times per type. rates: dict type -> events per minute (overrides defaults)."""
    rates = {k: v['rate'] for k, v in EVENT_DEFAULTS.items()} | (rates or {})
    sched = []
    for kind, r in rates.items():
        k = rng.poisson(r * (duration - 2 * margin_s) / 60.0)
        sched += [(kind, float(t)) for t in rng.uniform(margin_s, duration - margin_s, k)]
    return sorted(sched, key=lambda e: e[1])


def _smootherstep(x):
    """0 for x<=0, 1 for x>=1, quintic 6x^5-15x^4+10x^3 in between (C2)."""
    x = np.clip(x, 0, 1)
    return x**3 * (x * (6 * x - 15) + 10)


def _smooth_window(t, t_on, t_off, edge):
    """1 inside [t_on, t_off], smootherstep edges of width `edge`, 0 outside (C2)."""
    return _smootherstep((t - (t_on - edge)) / edge) * (1 - _smootherstep((t - t_off) / edge))


def _expulsion(t, t0, rise):
    """Smooth pulse: 0 before t0, peak 1 at t0+rise, then decays (C2 at onset: acceleration is continuous)."""
    x = np.clip((t - t0) / rise, 0, None)
    return x**3 * np.exp(3 - 3 * x)


def _bump(t, t_start, width):
    """sin^4 bump on [t_start, t_start + width], peak 1 at the centre, exactly 0 outside (C3)."""
    x = np.clip((t - t_start) / width, 0, 1)
    return np.sin(np.pi * x)**4


def _step(t, t_start, ramp):
    """Smooth step from 0 to 1 over [t_start, t_start + ramp] (quintic smootherstep, C2)."""
    return _smootherstep((t - t_start) / ramp)


# ----------------------------------------------------------------------------- generator
def patient(rng, cardiac_mm=0.0, schedule=None, params=None):
    """One 120 s superior-inferior trace at FS_TRUE.

    schedule: list of (type, time_s) from draw_schedule(), or None for normal breathing only.
    params:   dict type -> dict of parameter overrides (see EVENT_DEFAULTS).
    Returns dict(t, z, n, tau, b, events) where events is a DataFrame of ground-truth labels.
    """
    P = {k: dict(v) for k, v in EVENT_DEFAULTS.items()}
    for k, v in (params or {}).items():
        P[k].update(v)
    schedule = schedule or []
    n = rng.choice([1, 2, 3])
    tau_bar = float(np.clip(rng.normal(3.6, 0.8), 2.4, 6.0))
    b_bar = float(np.clip(rng.normal(12.0, 2.0), 6.0, 20.0))
    ncyc = int(DUR / tau_bar) + 6
    dur = tau_bar * np.clip(1 + 0.12 * rng.standard_normal(ncyc), 0.6, 1.5)
    amp = b_bar * np.clip(1 + 0.20 * rng.standard_normal(ncyc), 0.3, 2.0)
    base_kn = np.arange(-20, DUR + 21, 20.0)
    base_steps = 0.5 * rng.standard_normal(len(base_kn))
    if cardiac_mm > 0:
        fc, ph_c = rng.uniform(1.0, 1.3), rng.uniform(0, 2 * np.pi)
    # all breathing draws are done above, in the original order; event draws use a separate stream,
    # so adding events never changes the underlying breathing
    erng = np.random.default_rng(rng.integers(2**63))
    labels = []

    knots = np.concatenate([[0.0], np.cumsum(dur)]) - dur[:2].sum()
    phi0 = CubicSpline(knots, np.arange(len(knots), dtype=float))
    peaks = 0.5 * (knots[:-1] + knots[1:])
    bsp = CubicSpline(peaks, amp)

    t = np.arange(0, DUR, 1 / FS_TRUE)
    # pauses and sighs are local time warps s(t) of the breathing phase, applied in time order:
    #   pause: s' = 0 for D seconds from the nearest end-exhale (phi = k + 1/2)
    #   sigh : s' = 1/fd over one breath (end-exhale to end-exhale), plus an amplitude window on that breath
    s = t.copy()
    gain = np.ones_like(t)
    for kind, te in schedule:
        if kind not in ('pause', 'sigh'):
            continue
        ph = phi0(np.interp(te, t, s))
        target = np.floor(ph) + 0.5                                    # end-exhale at or before te
        t_a = float(np.interp(target, phi0(s), t))
        edge = 0.4
        if kind == 'pause':
            D = erng.uniform(*P['pause']['duration_s'])
            w = _smooth_window(t, t_a, t_a + D, edge)
            s = s - np.cumsum(w) / FS_TRUE
            labels.append(dict(type='pause', onset=t_a - edge, offset=t_a + D + edge, duration_s=D))
        else:
            fa, fd = erng.uniform(*P['sigh']['amp_factor']), erng.uniform(*P['sigh']['dur_factor'])
            t_b0 = float(np.interp(target + 1, phi0(s), t))            # next end-exhale before warping
            t_b = t_a + fd * (t_b0 - t_a)
            w = _smooth_window(t, t_a + edge, t_b - edge, edge)        # stays inside the stretched breath
            s = s - (1 - 1 / fd) * np.cumsum(w) / FS_TRUE
            labels.append(dict(type='sigh', onset=t_a, offset=t_b, amp_factor=fa, dur_factor=fd))
    for L in labels:
        if L['type'] == 'sigh':
            ta, tb = L['onset'], L['offset']
            tb = float(np.interp(phi0(np.interp(ta, t, s)) + 1, phi0(s), t))   # end-exhale after the warp
            L['offset'] = tb
            gain *= 1 + (L['amp_factor'] - 1) * _smooth_window(t, ta + 0.3, tb - 0.3, 0.3)
            L['amplitude_mm'] = float(L['amp_factor'] * bsp(np.interp(0.5 * (ta + tb), t, s)))
    phi = phi0(s)
    base = CubicSpline(base_kn, np.cumsum(base_steps))(t)
    z = base - gain * bsp(s) * np.cos(np.pi * phi) ** (2 * n)

    # additive events
    for kind, te in schedule:
        if kind in ('cough', 'sneeze'):
            q = P[kind]
            A = erng.uniform(*q['amp_mm'])
            nb = int(erng.integers(q['burst'][0], q['burst'][1] + 1)) if 'burst' in q else 1
            gap = erng.uniform(*q['spacing_s']) if 'spacing_s' in q else 0.0
            for j in range(nb):
                t0 = te + j * gap
                Aj = A * (1.0 if j == 0 else erng.uniform(0.6, 0.9))
                pre = q['pre_frac'] * Aj * _bump(t, t0 - q['pre_width_s'], q['pre_width_s']) if j == 0 else 0
                z = z - pre + Aj * _expulsion(t, t0, q['rise_s'])
            labels.append(dict(type=kind, onset=te - q['pre_width_s'], offset=te + (nb - 1) * gap + 4.3 * q['rise_s'],
                               amplitude_mm=A, burst=nb))
        elif kind == 'shift':
            q = P['shift']
            A = erng.choice([-1, 1]) * erng.uniform(*q['amp_mm']); r = erng.uniform(*q['ramp_s'])
            z = z + A * _step(t, te - r / 2, r)
            labels.append(dict(type='shift', onset=te - r / 2, offset=te + r / 2, amplitude_mm=A))

    if cardiac_mm > 0:
        z = z + cardiac_mm * np.sin(2 * np.pi * fc * t + ph_c)
    z = z - z.mean()
    assert phi0(s[1:], 1).min() >= -1e-9
    ev = pd.DataFrame(labels, columns=['type', 'onset', 'offset', 'amplitude_mm', 'burst',
                                       'amp_factor', 'dur_factor', 'duration_s'])
    return dict(t=t, z=z, n=n, tau=tau_bar, b=b_bar, events=ev.sort_values('onset').reset_index(drop=True))


def event_mask(events, t_samples, kinds=None, pad_s=0.0):
    """Boolean ground-truth mask at arbitrary sample times (e.g. the 4 or 8 Hz frames)."""
    m = np.zeros(len(t_samples), bool)
    for e in events.itertuples():
        if kinds is None or e.type in kinds:
            m |= (t_samples >= e.onset - pad_s) & (t_samples <= e.offset + pad_s)
    return m
