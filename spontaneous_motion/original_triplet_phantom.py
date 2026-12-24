import numpy as np
import pandas as pd
from scipy.ndimage import zoom, sobel, uniform_filter, shift as ndi_shift, distance_transform_edt
from scipy.signal import savgol_filter
from scipy.stats import chi2, norm
DERIVATIVE_WARMUP = 4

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


def in_subspace_var(VD,P):
    return np.maximum(np.einsum("ij,jk,ik->i",VD,P,VD),1e-18)


def in_subspace_blocks(VD,P,N):
    A,B=VD[:N],VD[N:]
    return (np.einsum("ij,jk,ik->i",A,P,A),
            np.einsum("ij,jk,ik->i",B,P,B),
            np.einsum("ij,jk,ik->i",A,P,B))


def residual_variance(E):
    return np.mean(E**2,axis=1)


def residual_covariance_blocks(E,N):
    Ex,Ey=E[:N],E[N:]
    return np.mean(Ex*Ex,axis=1),np.mean(Ey*Ey,axis=1),np.mean(Ex*Ey,axis=1)


def componentwise_coverage(err,s2_in_t,s2_res,tau=.05,kappa=1.0):
    z=norm.ppf(1-tau/2)
    hit_naive=np.abs(err)<=z*np.sqrt(s2_in_t)
    hit_corr=np.abs(err)<=z*np.sqrt(s2_in_t+s2_res[:,None])
    zeta_t=s2_res[:,None]/s2_in_t
    pred_cor2=2*norm.cdf(z/np.sqrt(1+zeta_t))-1
    pred_kappa=2*norm.cdf(z/np.sqrt(kappa+zeta_t))-1
    return dict(zeta_t=zeta_t,zeta_mean=np.mean(zeta_t,axis=1),
                emp_naive=np.mean(hit_naive,axis=1),emp_corr=np.mean(hit_corr,axis=1),
                pred_cor2=np.mean(pred_cor2,axis=1),pred_kappa=np.mean(pred_kappa,axis=1))


def satterthwaite_vec(g1,g2,tau=.05,d=2.0):
    trM,trM2=g1+g2,g1**2+g2**2
    g=(d+2*trM+trM2)/(d+trM)
    nu=(d+trM)**2/(d+2*trM+trM2)
    return chi2.cdf(chi2.ppf(1-tau,int(d))/g,nu)


def mahalanobis_2d(err,VD,P_list,residual_blocks,N,tau=.05,ridge=1e-10):
    """2D ellipse coverage for diagonal or full local residual covariance."""
    ex,ey=err[:N],err[N:]
    rxx,ryy,rxy=[np.asarray(v) for v in residual_blocks]
    threshold=chi2.ppf(1-tau,2)
    hit_naive=[]; hit_corr=[]; gmax=[]; gmin=[]; pred=[]
    for t,P in enumerate(P_list):
        sxx,syy,sxy=in_subspace_blocks(VD,P,N)
        a=sxx+ridge; d=syy+ridge; b=sxy
        det_in=np.maximum(a*d-b*b,1e-30)
        q0=(d*ex[:,t]**2-2*b*ex[:,t]*ey[:,t]+a*ey[:,t]**2)/det_in
        hit_naive.append(q0<=threshold)

        ac=a+rxx; dc=d+ryy; bc=b+rxy
        det_corr=np.maximum(ac*dc-bc*bc,1e-30)
        qc=(dc*ex[:,t]**2-2*bc*ex[:,t]*ey[:,t]+ac*ey[:,t]**2)/det_corr
        hit_corr.append(qc<=threshold)

        trM=(d*rxx+a*ryy-2*b*rxy)/det_in
        detM=np.maximum((rxx*ryy-rxy*rxy)/det_in,0.0)
        disc=np.sqrt(np.maximum(trM*trM-4*detM,0.0))
        g1=np.maximum(.5*(trM+disc),0.0)
        g2=np.maximum(.5*(trM-disc),0.0)
        gmax.append(g1);gmin.append(g2);pred.append(satterthwaite_vec(g1,g2,tau))
    return dict(cov_naive=float(np.mean(hit_naive)),cov_corr=float(np.mean(hit_corr)),
                pred_naive=float(np.mean(pred)),gamma_max=np.concatenate(gmax),gamma_min=np.concatenate(gmin))


def excess_kurtosis_over_time(err):
    """Median component/location excess kurtosis over the evaluation frames."""
    x=err-err.mean(axis=1,keepdims=True)
    m2=np.mean(x*x,axis=1)
    m4=np.mean(x**4,axis=1)
    k=m4/np.maximum(m2*m2,1e-30)-3.0
    return float(np.median(k[np.isfinite(k)]))
