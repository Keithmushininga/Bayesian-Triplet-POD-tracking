"""Principal controlled validation of Bayesian Triplet-POD for spontaneous motion.

Scientific scope: Paper 1 only. No observability, subspace-detectability theory,
or adaptive model changes. Original TripletPOD/Phantom spatial functions are imported
unchanged from the user's dense-DVF notebook. Breathing and event forms come from
user-provided breathing_sim (1).py. Direct synthetic DVF input, not MRI optical flow.
"""
import os, argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from original_triplet_phantom import (Phantom, TripletPOD, causal_derivatives,
                                     kalman_run, sg_causal_filters)
import breathing_sim as _bs
_bs.FS_TRUE = 600.0          # exact decimation to 4, 8, 15 and 30 Hz
from breathing_sim import patient, event_mask, FS_TRUE

REPS=('D','DV','DA','DVA')
KINDS=('cough','sneeze','sigh','pause','shift')
GEOMS=('within_basis','outside_basis','mixed')
BASE_SEED=21000
EVENT_T=49.0
T_END=60.0
ALPHA=.05


def make_base(seed, n=16):
    """Create the *same continuous-time* displacement and spatial basis for all fps.

    Original Phantom's spatial basis; first coefficient driven by supplied
    Lujan-type respiratory generator; remaining modes are smooth fixed nuisance
    coefficients drawn once at 200 Hz (rate-independent). This is a NEW explicit
    spatial coupling assumption, not the original Phantom's time generator.
    """
    prng=np.random.default_rng(BASE_SEED+int(seed))
    normal=patient(np.random.default_rng(10000+int(seed)), schedule=[])
    t=normal['t']; z=normal['z']; assert len(t)==int(120*FS_TRUE)
    # Only first 60 s will enter the tracking experiment.
    rng=np.random.default_rng(909000+int(seed))
    ph=Phantom(n=n,T=160,fps=8.0,seed=int(seed),make_images=False)
    u=ph.Phi[:,0]
    N=n*n
    coeffs=np.zeros((ph.Phi.shape[1], len(t)),float)
    coeffs[0]=np.sqrt(N)*0.85*z
    for j in range(1,8):
        f=rng.uniform(.13,.48); p=rng.uniform(0,2*np.pi)
        amp=np.sqrt(N)*1.7*.79**(j-1)
        coeffs[j]=amp*(np.sin(2*np.pi*f*t+p)+0.22*np.sin(2*np.pi*2*f*t+p/2))
    for j in range(8, ph.Phi.shape[1]):
        f=rng.uniform(.06,.72); p=rng.uniform(0,2*np.pi)
        amp=np.sqrt(N)*.28*.86**(j-8)
        coeffs[j]=amp*(np.sin(2*np.pi*f*t+p)+.18*np.cos(2*np.pi*1.35*f*t+p))
    # Smooth localized direction orthogonal to ALL modes represented in the phantom.
    ax=(np.arange(n)+.5)/n; X,Y=np.meshgrid(ax,ax,indexing='ij')
    g=np.exp(-((X-.51)**2+(Y-.46)**2)/(2*.10**2))
    a=rng.uniform(0,2*np.pi)
    w0=np.concatenate([np.cos(a)*g.ravel(),np.sin(a)*g.ravel()]);w0/=np.linalg.norm(w0)
    w=w0-ph.Phi@(ph.Phi.T@w0)
    orth_err=np.linalg.norm(ph.Phi.T@w)
    assert np.linalg.norm(w)>.02 and orth_err<1e-10
    w/=np.linalg.norm(w)
    mixed=(u+w)/np.sqrt(2)
    out=dict(seed=seed,n=n,N=N,t_hi=t,ph=ph,normal=normal,coeffs=coeffs,
             dirs={'within_basis':u,'outside_basis':w,'mixed':mixed},
             out_orthogonality=float(np.linalg.norm(ph.Phi.T@w)))
    return out


def make_sampled_clean(base,fps):
    ts=np.arange(0,T_END-1e-9,1./fps)
    idx=ts*FS_TRUE
    # fs_true/fps need not be integer (15 and 30 Hz); interpolate source truth.
    flat=np.vstack([np.interp(ts,base['t_hi'],c) for c in base['coeffs']])
    D=base['ph'].Phi@flat
    return ts,D


def make_event(base,kind,ts,geometry):
    s=patient(np.random.default_rng(10000+int(base['seed'])),schedule=[(kind,EVENT_T)])
    d_hi=s['z']-base['normal']['z']
    d_hi-=float(d_hi[base['t_hi']<20].mean()) # remove global-mean convention shift
    delta=np.interp(ts,s['t'],d_hi)
    u=base['dirs'][geometry]
    D_event_term=np.sqrt(base['N'])*.85*u[:,None]*delta[None,:]
    mask=event_mask(s['events'],ts,kinds=[kind])
    if not mask.any():
        raise RuntimeError(f'Event outside test interval: {kind}, labels: {s["events"]}')
    return D_event_term,mask,s['events']


def blocks(ts):
    fit=np.flatnonzero(ts<25)
    qr=np.flatnonzero((ts>=25)&(ts<35))
    cov=np.flatnonzero((ts>=35)&(ts<40))
    test=np.flatnonzero((ts>=40)&(ts<60))
    return fit,qr,cov,test


def cov_residual_clean(model,D,cov):
    # Independent residual calibration frames 35-40, excluded from POD fitting,
    # Kalman parameter tuning, and final testing.
    E=D[:,cov] - (model.muD+model.VD@model.Y[:,cov])
    N=D.shape[0]//2
    E=np.stack([E[:N],E[N:]],axis=1) # N x 2 x t
    Ec=E-E.mean(axis=2,keepdims=True)
    covR=np.matmul(Ec,Ec.transpose(0,2,1))/max(1,Ec.shape[-1]-1)
    return covR


def evaluate(model,D,test,res_cov,truth_D):
    # Current and past displacement only in causal derivatives.
    v,a=causal_derivatives(D,1/model.fps)
    Z=np.vstack({'D':[D], 'DV':[D,model.lam1*v],
                 'DA':[D,model.lam2*a],
                 'DVA':[D,model.lam1*v,model.lam2*a]}[model.rep])
    Y=model.V.T@(Z-model.muZ)
    M,P,innov,S=kalman_run(Y[:,test],model.A,model.Q,model.R,
                           model.m_cal_end,model.P_cal_end,model.equilibrium)
    nis=np.array([innov[:,j]@np.linalg.solve(S[j],innov[:,j]) for j in range(len(test))])/(model.c*model.K)
    prior=np.empty_like(M); Pprior=np.empty_like(P)
    mprev=model.m_cal_end.copy(); pprev=model.P_cal_end.copy()
    for j in range(len(test)):
        prior[:,j]=model.equilibrium+model.A@(mprev-model.equilibrium)
        Pprior[j]=model.A@pprev@model.A.T+model.Q
        mprev=M[:,j]; pprev=P[j]
    pred_prior=model.muD+model.VD@prior
    pred_post=model.muD+model.VD@M
    truth=truth_D[:,test]
    err_prior=pred_prior-truth
    err_post=pred_post-truth
    Nc=truth.shape[0]//2
    Vb=np.stack([model.VD[:Nc],model.VD[Nc:]],axis=1)
    # pixelwise 2D covariance only; Vb has shape (pixels,2,K).
    q=chi2.ppf(1-ALPHA,2)
    covers=np.empty(len(test)); areas=np.empty(len(test))
    for j in range(len(test)):
        C=np.matmul(np.matmul(Vb,P[j]),Vb.transpose(0,2,1))+res_cov
        # Explicit numerical ridge to allow inversion in the experiment.
        C=C+1.e-9*np.eye(2)[None,:,:]
        A=C[:,0,0]; B=C[:,0,1]; C22=C[:,1,1]
        det=np.maximum(A*C22-B*B,1e-18)
        e=np.stack([err_post[:Nc,j],err_post[Nc:,j]],axis=1)
        d2=(C22*e[:,0]**2-2*B*e[:,0]*e[:,1]+A*e[:,1]**2)/det
        covers[j]=np.mean(d2<=q)
        areas[j]=np.pi*q*np.mean(np.sqrt(det))
    return dict(nis=nis,prior=pred_prior,post=pred_post,
                prior_err=err_prior,post_err=err_post,
                cov_frame=covers,area_frame=areas)


class FastEvaluator:
    """Algebraically equivalent linear-Gaussian evaluation with cached gains.

    Under a fixed model, P_t, S_t and Kalman gain do not depend on current data;
    the cached innovations and reconstructions are still calculated causally.
    """
    def __init__(self,model,Dclean,test,res_cov):
        from original_triplet_phantom import psd_floor
        self.m=model;self.test=test;self.res_cov=res_cov
        K=model.K;nc=model.M2N//2
        Vb=np.stack([model.VD[:nc],model.VD[nc:]],axis=1)
        Ls=[];Sinv=[];Ps=[]
        P=model.P_cal_end.copy();I=np.eye(K)
        for j in range(len(test)):
            Pp=model.A@P@model.A.T+model.Q
            S=psd_floor(Pp+model.R)
            L=np.linalg.solve(S.T,Pp.T).T
            P=psd_floor((I-L)@Pp@(I-L).T + L@model.R@L.T)
            Ps.append(P.copy());Ls.append(L.copy());Sinv.append(np.linalg.inv(S))
        self.L=np.stack(Ls);self.Sinv=np.stack(Sinv);self.P=np.stack(Ps)
        C=np.einsum('nik,tkl,njl->t nij',Vb,self.P,Vb,optimize=True)
        # 't nij' separator accepted by np.einsum
        C+=res_cov[None,:,:,:]
        C+=1e-9*np.eye(2)[None,None,:,:]
        self.c11=C[:,:,0,0];self.c12=C[:,:,0,1];self.c22=C[:,:,1,1]
        self.det=np.maximum(self.c11*self.c22-self.c12**2,1e-18)
        self.area=np.pi*chi2.ppf(1-ALPHA,2)*np.mean(np.sqrt(self.det),axis=1)
        self.Yclean=model.Y[:,test]
        self.Dclean=Dclean
        self.base=self.run(self.Yclean,Dclean[:,test])

    def run(self,Ytest,truth):
        m=self.m;K,T=Ytest.shape
        prev=m.m_cal_end.copy()
        prior=np.empty((K,T));posterior=np.empty((K,T));nis=np.empty(T)
        for j in range(T):
            mp=m.equilibrium + m.A@(prev-m.equilibrium)
            v=Ytest[:,j]-mp
            post=mp+self.L[j]@v
            prior[:,j]=mp;posterior[:,j]=post
            nis[j]=float(v@self.Sinv[j]@v)/(m.c*K)
            prev=post
        est_prior=m.muD+m.VD@prior
        est_post=m.muD+m.VD@posterior
        e=est_post-truth;Nc=e.shape[0]//2
        ex=e[:Nc].T;ey=e[Nc:].T
        md2=(self.c22*ex**2-2*self.c12*ex*ey+self.c11*ey**2)/self.det
        return dict(nis=nis,prior=est_prior,post=est_post,
                    prior_err=est_prior-truth,post_err=e,
                    cov_frame=np.mean(md2<=chi2.ppf(1-ALPHA,2),axis=1),
                    area_frame=self.area)

    def event(self,de,truth):
        m=self.m;T=de.shape[1];K=m.K
        # Injected displacement is separable: g(x)*h(t). Linearity permits
        # computing the derivative channels on its single temporal coefficient.
        left=np.flatnonzero(np.linalg.norm(de,axis=0)>1e-12)
        if not len(left):return self.base
        direction=de[:,left[0]]/np.linalg.norm(de[:,left[0]])
        coeff=direction@de
        dv,da=causal_derivatives(coeff[None,:],1/m.fps)
        blocks={'D':[coeff], 'DV':[coeff,m.lam1*dv[0]],
                'DA':[coeff,m.lam2*da[0]],
                'DVA':[coeff,m.lam1*dv[0],m.lam2*da[0]]}[m.rep]
        perturb=np.vstack([direction[:,None]*b[None,:] for b in blocks])
        Yadd=m.V.T@perturb
        return self.run(self.Yclean+Yadd[:,self.test],truth[:,self.test])


def numerical_guard(base,ts,D,fit,qr,cov,test,K=8,rep='DVA'):
    """Check optimized code against original causal derivatives/Kalman equations."""
    m=TripletPOD(K=K,rep=rep,fps=1/(ts[1]-ts[0])).build(D,fit,qr,test)
    R=cov_residual_clean(m,D,cov)
    fe=FastEvaluator(m,D,test,R)
    slow=evaluate(m,D,test,R,D)
    for k in ('prior','post','nis','cov_frame','area_frame'):
        err=np.max(np.abs(fe.base[k]-slow[k]))
        if err>1e-7: raise AssertionError(f'Optimized clean mismatch {k}: {err}')
    de,_,_=make_event(base,'cough',ts,'within_basis')
    truth=D+de
    got=fe.event(de,truth)
    slow=evaluate(m,truth,test,R,truth)
    for k in ('prior','post','nis','cov_frame','area_frame'):
        err=np.max(np.abs(got[k]-slow[k]))
        if err>1e-7: raise AssertionError(f'Optimized event mismatch {k}: {err}')
    return True

def rmse(err,mask):
    return float(np.sqrt(np.mean(err[:,mask]**2))) if mask.any() else np.nan


def stats_for_case(model,base,Dclean,dev_mask,event_mask_all,ts,test,covR,thr=None):
    # Returns clean counterpart and event result for paired comparison.
    baseout=evaluate(model,Dclean,test,covR,Dclean)
    if dev_mask is None: return baseout
    D_evt=Dclean+dev_mask
    evtout=evaluate(model,D_evt,test,covR,D_evt)
    m=event_mask_all[test]
    if not m.any(): raise RuntimeError('Event not in test')
    r=dict(seed=int(base['seed']),fps=float(model.fps),K=int(model.K),rep=model.rep,
       event_frames=int(m.sum()),
       rmse_prior_evt=rmse(evtout['prior_err'],m),
       rmse_prior_null=rmse(baseout['prior_err'],m),
       rmse_post_evt=rmse(evtout['post_err'],m),
       rmse_post_null=rmse(baseout['post_err'],m),
       incr_prior_rmse=rmse(evtout['prior_err'],m)-rmse(baseout['prior_err'],m),
       incr_post_rmse=rmse(evtout['post_err'],m)-rmse(baseout['post_err'],m),
       coverage_evt=float(np.mean(evtout['cov_frame'][m])),
       coverage_null=float(np.mean(baseout['cov_frame'][m])),
       area_evt=float(np.mean(evtout['area_frame'][m])),
       area_null=float(np.mean(baseout['area_frame'][m])),
       mean_nis_evt=float(np.mean(evtout['nis'][m])),
       mean_nis_null=float(np.mean(baseout['nis'][m])))
    if thr is not None:
        # threshold fixed on independent CLEAN calibration SEQUENCES only
        th=thr[(model.fps,model.K,model.rep)]
        r['threshold_nis']=th
        r['event_frame_hit_rate']=float(np.mean(evtout['nis'][m]>th))
        r['event_any_hit']=int(bool(np.any(evtout['nis'][m]>th)))
        r['clean_twin_frame_fpr']=float(np.mean(baseout['nis']>th))
        r['clean_twin_window_alarm']=int(bool(np.any(baseout['nis'][m]>th)))
        r['event_delay_s']=(float(np.flatnonzero(evtout['nis'][m]>th)[0]/model.fps)
                           if np.any(evtout['nis'][m]>th) else np.nan)
    return r,baseout,evtout


def study(outdir, fps_list=(4.,8.), ranks=(8,), cal_seeds=range(100,106),
          test_seeds=range(400,406), n=16, verbose=True):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    if set(cal_seeds)&set(test_seeds): raise ValueError('Calibration and test seeds overlap')
    # Exact-equivalence guard for the optimized repeated evaluation.
    _base=make_base(98765,n);_ts,_D=make_sampled_clean(_base,fps_list[0]);_fit,_qr,_cov,_test=blocks(_ts)
    assert numerical_guard(_base,_ts,_D,_fit,_qr,_cov,_test,K=ranks[0])
    print('Fast evaluator matches original filter and derivatives',flush=True)
    threshold_rows=[];all_thresholds={}
    # Evaluate framewise clean scores from separate calibration cohort.
    for fps in fps_list:
      for K in ranks:
        by_rep={r:[] for r in REPS}
        for seed in cal_seeds:
            base=make_base(seed,n);ts,D=make_sampled_clean(base,fps)
            fit,qr,cov,test=blocks(ts)
            for rep in REPS:
                model=TripletPOD(K=K,rep=rep,fps=fps).build(D,fit,qr,test)
                R=cov_residual_clean(model,D,cov)
                clean=FastEvaluator(model,D,test,R).base
                by_rep[rep].append(clean['nis'])
        for rep in REPS:
            vals=np.concatenate(by_rep[rep])
            th=float(np.quantile(vals,.95))
            all_thresholds[(float(fps),int(K),rep)]=th
            threshold_rows.append(dict(fps=fps,K=K,rep=rep,threshold=th,
                          n_sequences=len(cal_seeds),n_frames=len(vals),nominal_frame_fpr=.05))
        if verbose: print(f'calibrated fs={fps} K={K}',flush=True)
    pd.DataFrame(threshold_rows).to_csv(outdir/'locked_clean_nis_thresholds.csv',index=False)
    rows=[]; traces=[];illustrated=False
    for fps in fps_list:
      for K in ranks:
        for i,seed in enumerate(test_seeds):
            base=make_base(seed,n);ts,D=make_sampled_clean(base,fps)
            fit,qr,cov,test=blocks(ts)
            event_cache={(kind,geom):make_event(base,kind,ts,geom)
                         for kind in KINDS for geom in GEOMS}
            for rep in REPS:
                model=TripletPOD(K=K,rep=rep,fps=fps).build(D,fit,qr,test)
                R=cov_residual_clean(model,D,cov)
                fe=FastEvaluator(model,D,test,R)
                nullout=fe.base
                th=all_thresholds[(float(fps),int(K),rep)]
                for kind in KINDS:
                    for geom in GEOMS:
                        de,mask,ev=event_cache[(kind,geom)]
                        D_evt=D+de
                        evtout=fe.event(de,D_evt)
                        m=mask[test]
                        if not m.any(): continue
                        r=dict(seed=int(seed),fps=float(fps),K=int(K),rep=rep,
                           event=kind,geometry=geom,event_onset=float(ev.iloc[0]['onset']),
                           event_offset=float(ev.iloc[0]['offset']),event_frames=int(m.sum()),
                           rmse_prior_evt=rmse(evtout['prior_err'],m),rmse_prior_null=rmse(nullout['prior_err'],m),
                           incr_prior_rmse=rmse(evtout['prior_err'],m)-rmse(nullout['prior_err'],m),
                           rmse_post_evt=rmse(evtout['post_err'],m),rmse_post_null=rmse(nullout['post_err'],m),
                           incr_post_rmse=rmse(evtout['post_err'],m)-rmse(nullout['post_err'],m),
                           coverage_evt=float(np.mean(evtout['cov_frame'][m])),
                           coverage_null=float(np.mean(nullout['cov_frame'][m])),
                           ellipse_area_evt=float(np.mean(evtout['area_frame'][m])),
                           ellipse_area_null=float(np.mean(nullout['area_frame'][m])),
                           nis_mean_evt=float(np.mean(evtout['nis'][m])),
                           nis_mean_null=float(np.mean(nullout['nis'][m])),
                           frame_alarm_event=float(np.mean(evtout['nis'][m]>th)),
                           frame_fpr_clean=float(np.mean(nullout['nis']>th)),
                           event_window_hit=int(bool(np.any(evtout['nis'][m]>th))),
                           same_window_clean_alarm=int(bool(np.any(nullout['nis'][m]>th))),
                           threshold=th)
                        rows.append(r)
                        if not illustrated and fps==8. and K==ranks[0] and seed==list(test_seeds)[0] and kind=='cough' and geom=='within_basis' and rep in ('D','DVA'):
                            # A pixel with a strong respiratory y-motion component.
                            N=base['N']; ip=int(np.argmax(np.abs(base['dirs']['within_basis'][N:])))
                            traces.append(pd.DataFrame(dict(time=ts[test],rep=rep,
                              truth=D_evt[N+ip,test],pred_prior=evtout['prior'][N+ip,:],
                              pred_post=evtout['post'][N+ip,:],event_mask=m,
                              nis=evtout['nis'],threshold=th)))
            if verbose: print(f'test fs={fps}, K={K}, seed {i+1}/{len(test_seeds)}',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(outdir/'paired_test_results.csv',index=False)
    if traces:
        pd.concat(traces,ignore_index=True).to_csv(outdir/'example_trace.csv',index=False)
    return df, pd.DataFrame(threshold_rows)


def cluster_ci(values,seed=11,B=1000):
    v=np.asarray(values,float);v=v[np.isfinite(v)]
    if not len(v):return (np.nan,np.nan)
    rng=np.random.default_rng(seed)
    if len(v)<2:return (float(v[0]),float(v[0]))
    boot=np.mean(v[rng.integers(len(v),size=(B,len(v)))],axis=1)
    return tuple(np.quantile(boot,[.025,.975]))


def analysis(df, outdir):
    outdir=Path(outdir)
    # Each independent seed is the inferential unit.
    summary=[]
    for (fps,K,kind,geom,rep),g in df.groupby(['fps','K','event','geometry','rep']):
        rr=dict(fps=fps,K=K,event=kind,geometry=geom,rep=rep,n_seeds=g.seed.nunique())
        for met in ('rmse_prior_evt','incr_prior_rmse','rmse_post_evt','coverage_evt',
                    'ellipse_area_evt','frame_alarm_event','frame_fpr_clean',
                    'event_window_hit','same_window_clean_alarm'):
            rr[met+'_mean']=float(g[met].mean())
            ci=cluster_ci(g[met]);rr[met+'_ci_lo'],rr[met+'_ci_hi']=ci
        summary.append(rr)
    pd.DataFrame(summary).to_csv(outdir/'summary_by_event_geometry_rep.csv',index=False)
    contrasts=[]
    for (fps,K,kind,geom),g in df.groupby(['fps','K','event','geometry']):
        p=g.pivot(index='seed',columns='rep',values='incr_prior_rmse')
        for other in ('DV','DA','DVA'):
            v=(p[other]-p['D']).dropna().values
            ci=cluster_ci(v)
            contrasts.append(dict(fps=fps,K=K,event=kind,geometry=geom,contrast=other+' minus D',
                                  n=len(v),mean_diff=float(np.mean(v)),ci_lo=ci[0],ci_hi=ci[1]))
    pd.DataFrame(contrasts).to_csv(outdir/'paired_prior_rmse_contrasts.csv',index=False)
    # Plots from actual recorded data; one large figure and separate diagnostic.
    plt.rcParams.update({'font.size':10,'figure.dpi':160,'savefig.dpi':230,
                         'axes.spines.top':False,'axes.spines.right':False})
    for fps in sorted(df.fps.unique()):
        dd=df[(df.fps==fps)&(df.K==min(df.K))]
        colors=dict(D='#333333',DV='#007F83',DA='#CC7A00',DVA='#7C3AED')
        fig,axes=plt.subplots(2,3,figsize=(13.5,7.0),sharex='col',constrained_layout=True)
        for j,geom in enumerate(GEOMS):
            gg=dd[dd.geometry==geom]
            for rep in REPS:
                rr=gg[gg.rep==rep].groupby('event',as_index=False).mean(numeric_only=True)
                xx=np.arange(len(KINDS)) + (REPS.index(rep)-1.5)*.18
                vals=np.array([rr.loc[rr.event==ev,'incr_prior_rmse'].iloc[0] for ev in KINDS])
                axes[0,j].bar(xx,vals,width=.17,color=colors[rep],label=rep)
                vh=np.array([rr.loc[rr.event==ev,'event_window_hit'].iloc[0] for ev in KINDS])
                axes[1,j].bar(xx,vh*100,width=.17,color=colors[rep])
            axes[0,j].set_title({'within_basis':'Within generator basis','outside_basis':'Outside generator basis','mixed':'Mixed directions'}[geom],pad=9)
            axes[1,j].set_xticks(range(len(KINDS)),[s.title() for s in KINDS],rotation=30,ha='right')
            axes[1,j].set_ylim(0,104)
            axes[1,j].grid(axis='y',alpha=.14)
            axes[0,j].axhline(0,color='gray',lw=.6)
        axes[0,0].set_ylabel('Increase in one-step RMSE (mm)')
        axes[1,0].set_ylabel('Window containing NIS alarm (%)')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.045),frameon=False)
        fig.suptitle(f'Spontaneous-motion response | {fps:g} Hz, rank K={min(dd.K)} | direct dense DVFs',y=1.09,fontsize=14)
        fig.savefig(outdir/f'Figure1_Primary_RMSE_And_NIS_{int(fps)}Hz.png',bbox_inches='tight')
        fig.savefig(outdir/f'Figure1_Primary_RMSE_And_NIS_{int(fps)}Hz.pdf',bbox_inches='tight')
        plt.close(fig)
    # comparison by sample rate, across seed, event kinds and geometry for each rep.
    g=df.groupby(['fps','rep'],as_index=False).agg(incr_prior=('incr_prior_rmse','mean'),
                                                  coverage=('coverage_evt','mean'),
                                                  area=('ellipse_area_evt','mean'),
                                                  fpr=('frame_fpr_clean','mean'))
    g.to_csv(outdir/'summary_overall_by_fps.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(13.1,4.1),constrained_layout=True)
    colors=dict(D='#333333',DV='#007F83',DA='#CC7A00',DVA='#7C3AED')
    for rep in REPS:
        rr=g[g.rep==rep].sort_values('fps')
        ax[0].plot(rr.fps,rr.incr_prior,'-o',lw=1.8,color=colors[rep],label=rep)
        ax[1].plot(rr.fps,100*rr.coverage,'-o',lw=1.8,color=colors[rep])
        ax[2].plot(rr.fps,100*rr.fpr,'-o',lw=1.8,color=colors[rep])
    ax[0].set(ylabel='Increase in one-step RMSE (mm)',title='Motion tracking error')
    ax[1].axhline(95,color='gray',linestyle='--',lw=1,label='Nominal 95%')
    ax[1].set(ylabel='Event-frame coverage (%)',title='Uncertainty coverage')
    ax[2].axhline(5,color='gray',linestyle='--',lw=1,label='Calibration target 5%')
    ax[2].set(ylabel='Clean-frame alarm rate (%)',title='Measured false-alarm rate')
    for a in ax:
        a.set(xlabel='Sampling frequency (Hz)')
        a.grid(alpha=.15)
    fig.legend(loc='upper center',bbox_to_anchor=(.5,1.08),ncol=4,frameon=False)
    fig.savefig(outdir/'Figure2_Sampling_Comparison.png',bbox_inches='tight')
    fig.savefig(outdir/'Figure2_Sampling_Comparison.pdf',bbox_inches='tight')
    plt.close(fig)
    ex=outdir/'example_trace.csv'
    if ex.exists():
        d=pd.read_csv(ex)
        fig,ax=plt.subplots(2,1,figsize=(11.0,6.0),sharex=True,constrained_layout=True)
        for rep in REPS:
            dd=d[d.rep==rep]
            if dd.empty: continue
            ax[0].plot(dd.time,dd.pred_prior,lw=1.5,label=f'{rep} one-step forecast',alpha=.85)
            ax[1].plot(dd.time,dd.nis,lw=1.3,label=f'{rep} innovation')
            ax[1].axhline(dd.threshold.iloc[0],color='gray',linestyle='--',lw=.8)
        t=d[d.rep==d.rep.iloc[0]]
        ax[0].plot(t.time,t.truth,lw=2.2,color='black',label='True synthetic DVF',alpha=.6)
        for a in ax:
            a.axvspan(t.time[t.event_mask].min(),t.time[t.event_mask].max(),alpha=.12,color='orange')
            a.grid(alpha=.12)
        ax[0].set_ylabel('Selected pixel displacement (mm)')
        ax[1].set(ylabel='Normalized innovation statistic',xlabel='Time (s)')
        ax[0].legend(ncol=3,fontsize=8,frameon=False)
        ax[1].legend(ncol=2,fontsize=8,frameon=False)
        fig.savefig(outdir/'Figure3_Example_Event_Trace.png',bbox_inches='tight')
        fig.savefig(outdir/'Figure3_Example_Event_Trace.pdf',bbox_inches='tight')
        plt.close(fig)
    return g


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true',help='4 calibration + 4 test seeds, 4/8 Hz, K=8')
    p.add_argument('--all-rates',action='store_true',help='include 4, 8, 15, and 30 Hz (more costly)')
    p.add_argument('--n-cal',type=int,default=10)
    p.add_argument('--n-test',type=int,default=10)
    p.add_argument('--ranks',nargs='+',type=int,default=[8])
    p.add_argument('--out',default='PMB_Triplet_Principal_Results')
    args=p.parse_args()
    nc=4 if args.quick else args.n_cal;nt=4 if args.quick else args.n_test
    rates=(4.,8.,15.,30.) if args.all_rates else (4.,8.)
    outdir=Path(args.out)
    t0=time.time()
    df,thr=study(outdir=outdir,fps_list=rates,ranks=tuple(args.ranks),
         cal_seeds=range(100,100+nc),test_seeds=range(400,400+nt),verbose=True)
    g=analysis(df,outdir)
    config=dict(n=16, fps=rates,ranks=args.ranks,n_cal=nc,n_test=nt,n_seeds=nc+nt,
       event_types=KINDS,spatial_geometries=GEOMS, t_end=T_END,event_requested_time=EVENT_T,
       fit_window='0-25s',qr_cal_window='25-35s',res_cov_cal_window='35-40s',
       held_out_window='40-60s',direct_DVF_truth_input=True,
       approximation='spatial coupling of user breathing generator to original Phantom basis',
       nominal_coverage=.95,fpr_calibration_target=.05, runtime_s=time.time()-t0)
    import json
    (outdir/'config.json').write_text(json.dumps(config,indent=2))
    print('\nRUNTIME',round(time.time()-t0,2),'s','rows',len(df))
    print('\nSUMMARY BY FPS\n',g.to_string(index=False))

if __name__=='__main__': main()
