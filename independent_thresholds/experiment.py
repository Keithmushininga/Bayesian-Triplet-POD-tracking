import numpy as np, pandas as pd, time
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.stats import chi2, t as student_t
QUICK_MODE = True  # False: 30 calibration + 30 held-out seeds
DERIVATIVE_WARMUP = 4
OUT = Path("PMB_Spontaneous_Independent_Results"); OUT.mkdir(exist_ok=True)

def make_grid(n):
    ax = (np.arange(n) + 0.5) / n
    return np.meshgrid(ax, ax, indexing="ij")


def orthonormalize(F):
    Q, _ = np.linalg.qr(F)
    return Q


def smooth_mode_family(n, m, rng):
    X, Y = make_grid(n)
    fields = []
    ks = [(1,0),(0,1),(1,1),(2,0),(0,2),(2,1),(1,2),(2,2),
          (3,0),(0,3),(3,1),(1,3),(3,2),(2,3),(4,0),(0,4)]
    for idx in range(m):
        kx, ky = ks[idx % len(ks)]
        ph = rng.uniform(0, 2*np.pi, size=2)
        u = np.cos(np.pi*kx*X + ph[0]) * np.cos(np.pi*ky*Y + ph[1])
        v = np.sin(np.pi*ky*Y + ph[1]) * np.cos(np.pi*kx*X + ph[0])
        fields.append(np.concatenate([0.35*u.ravel(), v.ravel()]))
    return orthonormalize(np.array(fields).T)


def localized_mode_family(n, m, rng, lead_basis, width_frac=0.10):
    X, Y = make_grid(n)
    fields = []
    for _ in range(m):
        cx, cy = rng.uniform(0.15, 0.85, size=2)
        th = rng.uniform(0, 2*np.pi)
        g = np.exp(-((X-cx)**2 + (Y-cy)**2)/(2*width_frac**2))
        fields.append(np.concatenate([(np.cos(th)*g).ravel(),
                                      (np.sin(th)*g).ravel()]))
    F = np.array(fields).T
    F = F - lead_basis @ (lead_basis.T @ F)
    return orthonormalize(F)


def respiratory_traces(n_lead, T, fps, rng, excursion=False):
    t = np.arange(T)/fps
    C = np.empty((n_lead, T))
    base = rng.uniform(0.22, 0.34)
    for j in range(n_lead):
        f = base*(1 + 0.06*j)
        drift = 1 + 0.15*np.sin(2*np.pi*0.03*t + rng.uniform(0, 2*np.pi))
        C[j] = drift*np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi))
        C[j] += 0.25*np.sin(4*np.pi*f*t + rng.uniform(0, 2*np.pi))
    if excursion:
        t0 = int(0.80*T)
        ramp = np.zeros(T)
        w = np.arange(T-t0)
        ramp[t0:] = 1 - np.exp(-w/max(1.0, 0.25*(T-t0)))
        C[0] += 3.2*ramp
        if n_lead > 1:
            C[1] += 1.4*ramp
    return C


def tail_traces(n_tail, T, rng, corr_lead=None, rho_couple=0.0):
    C = rng.standard_normal((n_tail, T))
    k = np.ones(5)/5
    C = np.array([np.convolve(c, k, mode="same") for c in C])
    C /= C.std(axis=1, keepdims=True) + 1e-12
    if rho_couple > 0 and corr_lead is not None:
        L = corr_lead[:min(len(corr_lead), n_tail)]
        L = L/(L.std(axis=1, keepdims=True) + 1e-12)
        for j in range(L.shape[0]):
            C[j] = np.sqrt(1-rho_couple**2)*C[j] + rho_couple*L[j]
        C /= C.std(axis=1, keepdims=True) + 1e-12
    return C


def reference_image(n, rng):
    X, Y = make_grid(n)
    I = 0.25 + 0.25*np.exp(-((X-0.5)**2)/0.30)
    for _ in range(7):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        s = rng.uniform(0.06, 0.16)
        a = rng.uniform(-0.25, 0.35)
        I += a*np.exp(-((X-cx)**2 + (Y-cy)**2)/(2*s**2))
    tx, ty, ts = 0.50, 0.46, 0.085
    target = np.exp(-((X-tx)**2 + (Y-ty)**2)/(2*ts**2))
    I += 0.55*target
    I += 0.05*np.sin(40*np.pi*X)*np.sin(37*np.pi*Y)
    I = (I-I.min())/(I.max()-I.min())
    mask = ((X-tx)**2 + (Y-ty)**2) < (0.9*ts)**2
    return I.astype(float), mask


def warp_pullback(I, dx, dy):
    """Bilinear pull-back: out(x) = I(x + d(x)), border replicated."""
    n = I.shape[0]
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xs = np.clip(ii + dx, 0, n-1.001)
    ys = np.clip(jj + dy, 0, n-1.001)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs-x0, ys-y0
    x1, y1 = np.minimum(x0+1, n-1), np.minimum(y0+1, n-1)
    return ((1-fx)*(1-fy)*I[x0,y0] + fx*(1-fy)*I[x1,y0]
            + (1-fx)*fy*I[x0,y1] + fx*fy*I[x1,y1])


class Phantom:
    def __init__(self, n=48, T=160, fps=8.0, n_lead=8, n_tail=24,
                 lead_scale=6.0, tail_scale=1.0, decay=0.55,
                 rho_couple=0.0, noise_sigma=0.010, seed=0,
                 make_images=False, excursion=False):
        rng = np.random.default_rng(seed)
        self.n, self.T, self.fps, self.N = n, T, fps, n*n
        self.excursion = excursion

        Phi_l = smooth_mode_family(n, n_lead, rng)
        Phi_t = localized_mode_family(n, n_tail, rng, Phi_l)
        self.Phi = np.hstack([Phi_l, Phi_t])

        C_l = respiratory_traces(n_lead, T, fps, rng, excursion=excursion)
        C_t = tail_traces(n_tail, T, rng, C_l, rho_couple)
        a_l = lead_scale * decay**np.arange(n_lead)
        a_t = tail_scale * decay**np.arange(n_tail)
        self.C = np.vstack([a_l[:,None]*C_l, a_t[:,None]*C_t])
        self.mu_true = self.C.var(axis=1)

        # Physical reference-to-current apparent displacement.
        self.d_gt = self.Phi @ self.C
        self.rho_couple = rho_couple

        self.I_ref = self.mask_ref = self.frames = None
        if make_images:
            I0, mask = reference_image(n, rng)
            self.I_ref, self.mask_ref = I0, mask
            fr = np.empty((T, n, n))
            for t in range(T):
                dx = self.d_gt[:self.N, t].reshape(n,n)
                dy = self.d_gt[self.N:, t].reshape(n,n)
                # Ensures I_t(x + d_gt) ~= I_ref(x) for a translation.
                fr[t] = warp_pullback(I0, -dx, -dy)
            fr += noise_sigma*rng.standard_normal(fr.shape)
            self.frames = fr

    def tail_energy(self, K):
        s = np.sort(self.mu_true)[::-1]
        return float(s[K:].sum())

def sg_causal_filters(L, p, dt):
    tau = -np.arange(L+1)*dt
    V = np.vander(tau, p+1, increasing=True)
    Pinv = np.linalg.pinv(V.T@V)@V.T
    g1 = Pinv[1] if p >= 1 else np.zeros(L+1)
    g2 = 2*Pinv[2] if p >= 2 else np.zeros(L+1)
    return g1, g2


def causal_derivatives(D, dt, Lmax=4, pmax=2):
    M, T = D.shape
    V1, V2 = np.zeros_like(D), np.zeros_like(D)
    for t in range(T):
        L = min(Lmax,t)
        if L == 0:
            continue
        p = min(pmax,L)
        g1,g2 = sg_causal_filters(L,p,dt)
        win = D[:,t-L:t+1][:,::-1]
        V1[:,t] = win@g1
        if p >= 2:
            V2[:,t] = win@g2
    return V1,V2


def sg_smooth(C, window=7, deg=2):
    w = min(window, C.shape[1] if C.shape[1]%2 else C.shape[1]-1)
    if w < deg+2:
        return C.copy()
    return savgol_filter(C,w,deg,axis=1,mode="interp")


def snapshot_pod(Xc,K,tol=1e-12):
    n = Xc.shape[1]
    if K >= n:
        raise ValueError(f"Strict rank K={K} requires >K fitting snapshots; got {n}.")
    G=(Xc.T@Xc)/n
    w,W=np.linalg.eigh(G)
    order=np.argsort(w)[::-1]
    w,W=np.maximum(w[order],0.0),W[:,order]
    rank=int(np.sum(w > tol*max(w[0],1e-30)))
    if rank < K:
        raise ValueError(f"Requested strict K={K}, numerical fitting rank={rank}.")
    V=Xc@W[:,:K]/np.sqrt(n*w[:K])
    V,_=np.linalg.qr(V)
    return V[:,:K],w


def fit_transition(Bc,lam=1e-3):
    K=Bc.shape[0]
    sig2=float(np.mean(Bc**2))
    Xp,Xn=Bc[:,:-1],Bc[:,1:]
    reg=lam*max(sig2,1e-12)
    return Xn@Xp.T@np.linalg.inv(Xp@Xp.T+reg*np.eye(K))


def psd_floor(S,floor=1e-8):
    S=np.atleast_2d(S)
    w,U=np.linalg.eigh((S+S.T)/2)
    return U@np.diag(np.maximum(w,floor))@U.T


def kalman_run(Y,A,Q,R,m0,P0,equilibrium):
    K,T=Y.shape
    eq=np.asarray(equilibrium,float)
    m,P=m0.copy(),P0.copy()
    M=np.empty((K,T)); Ps=np.empty((T,K,K)); Rs=np.empty((K,T)); Ss=np.empty((T,K,K))
    I=np.eye(K)
    for t in range(T):
        mp = eq + A@(m-eq)
        Pp = A@P@A.T + Q
        r = Y[:,t]-mp
        S = psd_floor(Pp+R)
        L = np.linalg.solve(S.T,Pp.T).T
        m = mp + L@r
        J = I-L
        P = J@Pp@J.T + L@R@L.T   # Joseph form
        P = psd_floor(P)
        M[:,t],Ps[t],Rs[:,t],Ss[t]=m,P,r,S
    return M,Ps,Rs,Ss


def calibrate_QR(Ycal,A,Qb,Rb,m0,P0,K,equilibrium,
                 grid=(0.03,0.10,0.30,1.0,3.0,10.0)):
    best,arg=np.inf,(1.0,1.0)
    for sq in grid:
        for sr in grid:
            Q,R=psd_floor(sq*Qb),psd_floor(sr*Rb)
            _,_,Rs,Ss=kalman_run(Ycal,A,Q,R,m0,P0,equilibrium)
            nis=np.array([Rs[:,t]@np.linalg.solve(Ss[t],Rs[:,t]) for t in range(Ycal.shape[1])])
            c95=float(np.mean(nis <= chi2.ppf(.95,K)))
            logdet=np.array([np.linalg.slogdet(S)[1] for S in Ss])
            nll=float(np.mean(.5*(nis+logdet+K*np.log(2*np.pi))))
            J=(nis.mean()/K-1)**2+(c95-.95)**2+.01*nll/K
            if J<best:
                best,arg=J,(sq,sr)
    return arg


class TripletPOD:
    def __init__(self,K=12,rep="DVA",fps=8.0,warmup=DERIVATIVE_WARMUP):
        self.K,self.rep,self.fps,self.warmup=K,rep,fps,warmup

    def build(self,D,fit,cal,test):
        self.M2N,_=D.shape
        fit=np.asarray(fit); cal=np.asarray(cal); test=np.asarray(test)
        if len(fit) <= self.warmup + self.K:
            raise ValueError("Insufficient fitting frames after derivative warm-up exclusion.")
        fit_eff=fit[self.warmup:]
        self.fit_raw,self.fit_eff=fit,fit_eff

        Dd,Ddd=causal_derivatives(D,1.0/self.fps)
        rms=lambda A: np.sqrt(np.sum(A[:,fit_eff]**2)/len(fit_eff))
        self.lam1=rms(D)/max(rms(Dd),1e-12)
        self.lam2=rms(D)/max(rms(Ddd),1e-12)

        blocks={"D":[D],"DV":[D,self.lam1*Dd],"DA":[D,self.lam2*Ddd],
                "DVA":[D,self.lam1*Dd,self.lam2*Ddd]}[self.rep]
        Z=np.vstack(blocks)
        self.muZ=Z[:,fit_eff].mean(axis=1,keepdims=True)
        self.muD=D[:,fit_eff].mean(axis=1,keepdims=True)
        Zc=Z-self.muZ

        self.V,self.nu=snapshot_pod(Zc[:,fit_eff],self.K)
        self.VD=self.V[:self.M2N]
        self.Y=self.V.T@Zc

        Dc=D-self.muD
        Efit=Dc[:,fit_eff]-self.VD@self.Y[:,fit_eff]
        self.Efit=Efit
        self.sig2_res=np.mean(Efit**2,axis=1)
        self.tr_Sres=float(self.sig2_res.sum())

        Bsm=sg_smooth(self.Y[:,fit_eff])
        self.equilibrium=Bsm.mean(axis=1)
        Bc=Bsm-self.equilibrium[:,None]
        self.A=fit_transition(Bc)
        trans_res=Bc[:,1:]-self.A@Bc[:,:-1]
        self.Qb=psd_floor(np.cov(trans_res,bias=True))
        obs_res=self.Y[:,fit_eff]-Bsm
        self.Rb=psd_floor(np.diag(np.var(obs_res,axis=1)))
        self.m0=Bsm[:,-1].copy()
        self.P0=psd_floor(np.cov(obs_res,bias=True))

        sq,sr=calibrate_QR(self.Y[:,cal],self.A,self.Qb,self.Rb,
                           self.m0,self.P0,self.K,self.equilibrium)
        self.sq,self.sr=sq,sr
        self.Q,self.R=psd_floor(sq*self.Qb),psd_floor(sr*self.Rb)
        Mc,Pc,Rc,Sc=kalman_run(self.Y[:,cal],self.A,self.Q,self.R,
                               self.m0,self.P0,self.equilibrium)
        nis_cal=np.array([Rc[:,t]@np.linalg.solve(Sc[t],Rc[:,t]) for t in range(len(cal))])
        self.c=max(float(nis_cal.mean()/self.K),1e-12)
        self.m_cal_end,self.P_cal_end=Mc[:,-1],Pc[-1]
        self.test=test
        return self

    def filter_test(self,test=None):
        test=self.test if test is None else np.asarray(test)
        M,P,Rr,S=kalman_run(self.Y[:,test],self.A,self.Q,self.R,
                            self.m_cal_end,self.P_cal_end,self.equilibrium)
        self.M_test,self.P_test=M,P
        self.nis_test=np.array([Rr[:,t]@np.linalg.solve(S[t],Rr[:,t])
                                for t in range(len(test))])/self.c
        self.d_hat=self.muD+self.VD@M
        return self.d_hat

def event_pulse(T, fps, center, width_s=0.36):
    t = np.arange(T)/fps; u = (t - center/fps)/width_s
    z = np.zeros(T); inside = np.abs(u) < 1
    z[inside] = 0.5*(1 + np.cos(np.pi*u[inside])); return z

EVENT_CENTER_FRAC = 0.73
EVENT_HALFWIDTH_S = 0.36
REPS = ['D', 'DV', 'DA', 'DVA']
EVENTS = ['in_basis', 'out_of_span', 'mixed']
FA_MATCH = 0.05


def blocks(T):
    fit = np.arange(0, round(.35*T)); cal = np.arange(round(.35*T), round(.50*T))
    thr = np.arange(round(.50*T), round(.65*T)); test = np.arange(round(.50*T), T)
    return fit, cal, thr, test


def out_of_span_direction(ph, seed, width=0.10, centre=(0.50, 0.46)):
    rng = np.random.default_rng(10_000 + seed)
    n = ph.n; ax = (np.arange(n) + 0.5)/n
    X, Y = np.meshgrid(ax, ax, indexing='ij')
    g = np.exp(-((X-centre[0])**2 + (Y-centre[1])**2)/(2*width**2))
    th = rng.uniform(0, 2*np.pi)
    w = np.concatenate([(np.cos(th)*g).ravel(), (np.sin(th)*g).ravel()])
    w0 = w/np.linalg.norm(w)
    w = w0 - ph.Phi @ (ph.Phi.T @ w0)
    kept = float(np.linalg.norm(w))
    return w/kept, kept


def directions(ph, seed):
    u = ph.Phi[:, 0]
    w, kept = out_of_span_direction(ph, seed)
    mix = (u + w); mix /= np.linalg.norm(mix)
    return {'in_basis': u, 'out_of_span': w, 'mixed': mix}, kept


def run_model(D, K, rep, fps, fit, cal, test):
    m = TripletPOD(K=K, rep=rep, fps=fps).build(D, fit, cal, test)
    m.filter_test(test)
    prior = collect_prediction(m, test, D)
    Dc = D - m.muD
    # Squared *reconstruction* residual of direct DVFs; not the orthogonal
    # displacement projection residual for DV, DA, or DVA.
    resid = np.mean((Dc - m.VD @ m.Y)[:, test]**2, axis=0)
    return dict(nis=m.nis_test/K, resid=resid,
                err_prior=prior - D[:, test], err_post=m.d_hat - D[:, test], VD=m.VD)


def collect_prediction(model, test, D):
    prior = np.empty_like(model.M_test)
    mprev = model.m_cal_end.copy()
    for j in range(len(test)):
        prior[:, j] = model.equilibrium + model.A @ (mprev - model.equilibrium)
        mprev = model.M_test[:, j]
    return model.muD + model.VD @ prior


def rmse(E, cols):
    return float(np.sqrt(np.mean(E[:, cols]**2)))





import os
from scipy.stats import t as student_t

# Cohorts are disjoint by construction. No test-series scores are used to fit thresholds.
CALIB_SEEDS = tuple(range(10_000, 10_000 + (6 if QUICK_MODE else 30)))
TEST_SEEDS = tuple(range(100, 100 + (8 if QUICK_MODE else 30)))
RANKS = (4, 8, 12)
FPR_TARGET = 0.05
N, T = 48, 200
assert not set(CALIB_SEEDS) & set(TEST_SEEDS)

# Derivatives use only present/past samples; model is fitted only before the event.
def evaluate_frozen(model, D, test):
    v, a = causal_derivatives(D, 1.0 / model.fps)
    Z = np.vstack({'D': [D], 'DV': [D, model.lam1 * v],
                   'DA': [D, model.lam2 * a],
                   'DVA': [D, model.lam1 * v, model.lam2 * a]}[model.rep])
    Y = model.V.T @ (Z - model.muZ)
    M, P, innovation, S = kalman_run(Y[:, test], model.A, model.Q, model.R,
                                     model.m_cal_end, model.P_cal_end,
                                     model.equilibrium)
    nis = np.array([innovation[:, j] @ np.linalg.solve(S[j], innovation[:, j])
                    for j in range(len(test))]) / (model.c * model.K)
    resid = np.mean((D[:, test] - model.muD - model.VD @ Y[:, test]) ** 2, axis=0)
    prior_coeff = np.empty_like(M)
    last = model.m_cal_end.copy()
    for j in range(len(test)):
        prior_coeff[:, j] = model.equilibrium + model.A @ (last - model.equilibrium)
        last = M[:, j]
    prior_d = model.muD + model.VD @ prior_coeff
    post_d = model.muD + model.VD @ M
    return {'nis': nis, 'resid': resid, 'err_prior': prior_d-D[:,test],
            'err_post': post_d-D[:,test], 'VD': model.VD}


def train_evaluate_clean(seed, K, rep):
    ph = Phantom(n=N, T=T, seed=int(seed), tail_scale=1.0)
    fit, cal, thr, test = blocks(T)
    model = TripletPOD(K=K, rep=rep, fps=ph.fps).build(ph.d_gt, fit, cal, test)
    clean = evaluate_frozen(model, ph.d_gt, test)
    return ph, model, clean, test


def get_calibration_scores(seeds=CALIB_SEEDS):
    rows, window_rows = [], []
    for ii, seed in enumerate(seeds):
        for K in RANKS:
            for rep in REPS:
                ph, m, clean, test = train_evaluate_clean(seed, K, rep)
                late = test >= round(0.65*T)
                pulse = event_pulse(T, ph.fps, int(round(EVENT_CENTER_FRAC*T)), EVENT_HALFWIDTH_S)
                event_win = pulse[test] > 0.05
                for score in ('nis', 'resid'):
                    rows.extend({'seed':seed, 'K':K, 'representation':rep,
                                 'score':score, 'value':float(z)} for z in clean[score][late])
                    window_rows.append({'seed':seed,'K':K,'representation':rep,
                        'score':score, 'window_max':float(np.max(clean[score][event_win]))})
        print('threshold calibration seed',ii+1,'/',len(seeds), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(window_rows)


def fixed_thresholds(frame_df, window_df):
    out=[]
    for (K,rep,score), g in frame_df.groupby(['K','representation','score']):
        w = window_df[(window_df.K == K)&(window_df.representation==rep)&(window_df.score==score)]
        out.append({'K':int(K),'representation':rep,'score':score,
                    'tau_frame':float(np.quantile(g.value,1-FPR_TARGET)),
                    'tau_event':float(np.quantile(w.window_max,1-FPR_TARGET)),
                    'n_calibration_sequences':int(w.seed.nunique()),
                    'n_calibration_frames':int(len(g))})
    return pd.DataFrame(out)


def false_alarm_episodes(alarms, fps):
    alarms=np.asarray(alarms,dtype=bool)
    return int(alarms[0])+int(np.sum(alarms[1:] & ~alarms[:-1]))


def eval_test_seed(seed, thresholds):
    ph=Phantom(n=N,T=T,seed=int(seed),tail_scale=1.0)
    fit,cal,thr,test=blocks(T)
    pulse=event_pulse(T,ph.fps,int(round(EVENT_CENTER_FRAC*T)),EVENT_HALFWIDTH_S)
    event_win=(pulse[test]>0.05)
    late=(test>=round(0.65*T))
    event_start=np.flatnonzero(event_win)[0]
    directions_map,kept = directions(ph,int(seed))
    rows, traces=[] ,[]
    for K in RANKS:
        for rep in REPS:
            model=TripletPOD(K=K,rep=rep,fps=ph.fps).build(ph.d_gt,fit,cal,test)
            base=evaluate_frozen(model,ph.d_gt,test)
            for score in ('nis','resid'):
                th=thresholds[(K,rep,score)]
                bs=base[score]
                noevent_FA=(bs[late]>th['tau_frame'])
                episode_rate=false_alarm_episodes(noevent_FA,ph.fps)/(late.sum()/ph.fps/60)
                p_event_null=float(np.max(bs[event_win])>th['tau_event'])
                rows.append(dict(seed=int(seed),K=int(K),representation=rep,score=score,
                                 event='no_event',amplitude=0.,
                                 clean_frame_fpr=float(np.mean(noevent_FA)),
                                 clean_episodes_per_min=float(episode_rate),
                                 clean_event_window_fpr=p_event_null,
                                 frame_sensitivity=np.nan,event_hit=np.nan,
                                 delay_s=np.nan,paired_gain=np.nan,
                                 d_rmse_prior=np.nan,d_rmse_filter=np.nan,
                                 frac_in_span=np.nan))
            for kind, direction in directions_map.items():
                D_event = ph.d_gt + 3.0*direction[:,None]*pulse[None,:]
                r=evaluate_frozen(model,D_event,test)
                for score in ('nis','resid'):
                    th=thresholds[(K,rep,score)]
                    evt=r[score]
                    alarms=evt[event_win]>th['tau_frame']
                    idx=np.flatnonzero(evt>th['tau_event'])
                    detected_evt=(evt[event_win]>th['tau_event'])
                    # Event-level threshold is calibrated using maxima of independent event-free windows.
                    event_hits=np.flatnonzero(event_win & (evt>th['tau_event']))
                    delay=(event_hits[0]-event_start)/ph.fps if len(event_hits) else np.nan
                    rows.append(dict(seed=int(seed),K=int(K),representation=rep,score=score,
                        event=kind,amplitude=3.0,
                        clean_frame_fpr=float(np.mean(base[score][late]>th['tau_frame'])),
                        clean_episodes_per_min=float(false_alarm_episodes(base[score][late]>th['tau_frame'],ph.fps)/(late.sum()/ph.fps/60)),
                        clean_event_window_fpr=float(np.max(base[score][event_win])>th['tau_event']),
                        frame_sensitivity=float(np.mean(alarms)),
                        event_hit=float(bool(len(event_hits))),delay_s=float(delay),
                        paired_gain=float(np.mean(np.log(np.maximum(evt[event_win],1e-20)/np.maximum(base[score][event_win],1e-20)))),
                        d_rmse_prior=float(rmse(r['err_prior'],event_win)-rmse(base['err_prior'],event_win)),
                        d_rmse_filter=float(rmse(r['err_post'],event_win)-rmse(base['err_post'],event_win)),
                        frac_in_span=float(np.linalg.norm(model.VD.T@direction)**2)))
                if seed==TEST_SEEDS[0] and K==12:
                    for score in ('nis','resid'):
                        traces.append(pd.DataFrame(dict(seed=seed,K=K,representation=rep,
                          score=score,event=kind,frame=test,at_event=event_win,
                          no_event_score=base[score],event_score=r[score],
                          threshold=thresholds[(K,rep,score)]['tau_event'])))
    return rows,traces


def run_study():
    if (os.getenv('PMB_REUSE_CAL') == '1'
        and (OUT/'independent_calibration_frame_scores.csv').exists()
        and (OUT/'independent_calibration_window_maxima.csv').exists()):
        candidate=pd.read_csv(OUT/'independent_calibration_frame_scores.csv')
        if set(candidate.seed.unique())==set(CALIB_SEEDS):
            cframe=candidate
            cwindow=pd.read_csv(OUT/'independent_calibration_window_maxima.csv')
        else:
            cframe,cwindow=get_calibration_scores()
    else:
        cframe,cwindow=get_calibration_scores()
    cframe.to_csv(OUT/'independent_calibration_frame_scores.csv',index=False)
    cwindow.to_csv(OUT/'independent_calibration_window_maxima.csv',index=False)
    thr=fixed_thresholds(cframe,cwindow)
    thr.to_csv(OUT/'locked_thresholds.csv',index=False)
    frozen={(int(r.K),r.representation,r.score):r._asdict() for r in thr.itertuples(index=False)}
    outcomes=[]; all_traces=[]
    for i,seed in enumerate(TEST_SEEDS):
        res, tr=eval_test_seed(seed,frozen);outcomes+=res;all_traces+=tr
        print('held-out evaluation seed',i+1,'/',len(TEST_SEEDS),flush=True)
    results=pd.DataFrame(outcomes)
    results.to_csv(OUT/'heldout_results.csv',index=False)
    if all_traces:
        pd.concat(all_traces,ignore_index=True).to_csv(OUT/'trace_seed100.csv',index=False)
    return thr,results


t_start = time.perf_counter()
threshold_df, results = run_study()
print(f"Elapsed: {time.perf_counter()-t_start:.1f} sec")
print("Calibration seed overlap test:",set(CALIB_SEEDS)&set(TEST_SEEDS))


# Summary uses seed-level experimental units and keeps two distinct thresholds explicit.
summary = (
 results.groupby(['K','representation','score','event'],dropna=False)
        .agg(n_seeds=('seed','nunique'),
             fpr_frame=('clean_frame_fpr','mean'),
             false_alarm_episodes_per_min=('clean_episodes_per_min','mean'),
             event_window_false_alarm=('clean_event_window_fpr','mean'),
             sensitivity_frame=('frame_sensitivity','mean'),
             sensitivity_event=('event_hit','mean'),
             mean_delay_detected_s=('delay_s','mean'),
             pred_rmse_excess=('d_rmse_prior','mean'),
             filter_rmse_excess=('d_rmse_filter','mean')).reset_index())
summary.to_csv(OUT/'summary.csv',index=False)

# Paired comparisons computed across independent held-out seeds (not frames).
paired=[]
for (K, score, event), g in results[results.event!='no_event'].groupby(['K','score','event']):
    wide=g.pivot(index='seed',columns='representation',values='event_hit')
    for rep in ('DV','DA','DVA'):
        x=(wide[rep]-wide['D']).values
        mu=float(x.mean())
        half=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else np.nan
        paired.append(dict(K=K,score=score,event=event,rep=rep,paired_event_hit_delta=mu,ci_low=mu-half,ci_high=mu+half,n_seeds=len(x)))
pd.DataFrame(paired).to_csv(OUT/'paired_event_hit_differences.csv',index=False)

from matplotlib import pyplot as plt
plt.rcParams.update({'font.size':10,'savefig.dpi':180})
for method in ('nis','resid'):
    fig,axs=plt.subplots(1,3,figsize=(12,3.4),sharey=True)
    for j,event in enumerate(EVENTS):
        a=axs[j]
        ss=summary[(summary.K==12)&(summary.score==method)&(summary.event==event)]
        ix=np.arange(len(REPS))
        a.bar(ix,[float(ss[ss.representation==r].sensitivity_event.iloc[0]) for r in REPS],width=.65)
        a.set_xticks(ix,REPS);a.set_ylim(0,1.04);a.set_title(event.replace('_',' '))
        a.axhline(0.05,color='gray',ls=':',lw=1,label='Nominal 5% window FPR')
        if j==0:a.set_ylabel('Held-out event-window hit fraction')
    fig.suptitle(f'Independent-threshold event detection: {method.upper()} score, K=12')
    fig.tight_layout()
    fig.savefig(OUT/f'heldout_detection_{method}.png',bbox_inches='tight')
    fig.savefig(OUT/f'heldout_detection_{method}.pdf',bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(9,3.8))
for j,score in enumerate(('nis','resid')):
    base=summary[(summary.K==12)&(summary.score==score)&(summary.event=='no_event')]
    ix=np.arange(len(REPS))
    axs[j].bar(ix,[float(base[base.representation==rep].fpr_frame.iloc[0]) for rep in REPS],width=.65)
    axs[j].axhline(.05,color='gray',ls='--',lw=1)
    axs[j].set_xticks(ix,REPS);axs[j].set_title(score.upper());axs[j].set_ylabel('Held-out frame-level false-alarm fraction')
fig.tight_layout();fig.savefig(OUT/'heldout_false_alarm_rates.png',bbox_inches='tight');fig.savefig(OUT/'heldout_false_alarm_rates.pdf',bbox_inches='tight');plt.close(fig)
print('Held-out results (K=12):')
print(summary[summary.K==12][['representation','score','event','fpr_frame','event_window_false_alarm','sensitivity_event','sensitivity_frame']].round(3).to_string(index=False))
