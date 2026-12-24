"""Section S10: source of the added displacement error.  Published run: python readout_simulation.py 6"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import sys,time,numpy as np,pandas as pd
import trackrad_target_regularized_of as tro, trackrad_target_preserving_rank_audit as tpr, trackrad_final_test as ft, trackrad_simulation as ts
from multiprocessing import Pool
cfg=tro.Config(); cfg.grid_mm=1.; cfg.hs_iterations=80; cfg.pyramid_levels=4; cfg.pyramid_scale=.5; cfg.warps_per_level=3; cfg.roi_margin_mm=60.
def basis(Z,K): mu=Z.mean(0); return mu,np.linalg.svd(Z-mu,full_matrices=False)[2][:K].T
def one(a):
    n,seed=a; ft._lib(); c,_=ts.make_case(seed,ts.SCEN[n]); roi=tro.roi_from_reference_mask(c['first_label'],60.,1.); sp=tro.chronological_split(ts.T,cfg.fit_fraction,cfg.calibration_fraction); sp=sp if isinstance(sp,dict) else dict(zip(('fit','cal','test'),sp))
    tr=tro.fit_frozen_intensity_transform(c['frames_raw'],sp['fit'],roi,cfg.intensity_low_percentile,cfg.intensity_high_percentile); fr=tro.apply_frozen_intensity_transform(c['frames_raw'],tr)[:,roi[0],roi[1]]; ref=c['first_label'][roi].astype(bool); r=np.sqrt(ref.sum()/np.pi); par=dict(core_margin_mm=max(5,.5*r),taper_mm=max(10,r)); D=[]
    for k in range(ts.T):
        if k==0: t=np.zeros(2); b=np.zeros((*ref.shape,2))
        else: t=tro.robust_target_translation_grid(ft.hs_from(fr[0],fr[k],1.,cfg),ref); b=ft.hs_from(fr[k],fr[0],1.,cfg)
        D.append(tpr.construct_target_preserving(np.broadcast_to(np.asarray(t,float),(*ref.shape,2)),b,ref,1.,par)['D_tp_mm'])
    return decomp(np.array(D),c['dt_s'],sp,ref,n,seed)
def decomp(D,dt,sp,ref,n,seed):
    fit=np.asarray(sp['fit'],int); te=np.asarray(sp['test'],int); V,A=tpr.causal_derivatives(D,dt,5,2); l1,l2=tpr.triplet_weights(D[fit],V[fit],A[fit]); T=len(D); X=D.reshape(T,-1); p=X.shape[1]; tg=np.repeat(ref.reshape(-1),2); out=[]
    m,Q=basis(X[fit],12); d=X[te]-m; ec=d-d@Q@Q.T; hd=np.linalg.norm(d.reshape(len(te),-1,2)[:,ref.reshape(-1)].mean(1),axis=1)
    rms=lambda e: np.sqrt((e**2).sum(1)/(p/2)); tgt=lambda e: np.linalg.norm(e.reshape(len(e),-1,2)[:,ref.reshape(-1)].mean(1),axis=1)
    rng=np.linalg.norm((X[fit]-m).reshape(len(fit),-1,2)[:,ref.reshape(-1)].mean(1),axis=1).max(); base=dict(scenario=n,seed=seed)
    for w in(0.,.1,.3,1.):
        Zs=np.c_[X,w*l1*V.reshape(T,-1),w*l2*A.reshape(T,-1)]; mu,W=basis(Zs[fit],12); y=(Zs[te]-mu)@W; WD=W[:p]; rec=y@WD.T; e=d-rec
        U,s,_=np.linalg.svd(WD,full_matrices=False); U=U[:,s>1e-10*s[0]]; pr=d@U@U.T; sub=d-pr; coef=pr-rec; yd=d@WD@WD.T
        mt=lambda e: e.reshape(len(e),-1,2)[:,ref.reshape(-1)].mean(1); dt_=mt(d); g=lambda e: (mt(e)*dt_).sum(1)/np.maximum((dt_**2).sum(1),1e-9); q=(Zs[te]-mu); cv=(q[:,p:2*p]@W[p:2*p])@WD.T; ca=(q[:,2*p:]@W[2*p:])@WD.T; G=[g(x) for x in(d@Q@Q.T,rec,yd,cv,ca)]
        for i,k in enumerate(te): out.append(dict(base,gC=G[0][i],gE=G[1][i],gd=G[2][i],gv=G[3][i],ga=G[4][i],w=w,frame=k,outrange=hd[i]/rng,cls_roi=rms(ec)[i],enr_roi=rms(e)[i],sub_roi=rms(sub)[i],coef_roi=rms(coef)[i],cls_t=tgt(ec)[i],enr_t=tgt(e)[i],best_t=tgt(sub)[i],dshare=(s**2).sum()/12,donly_t=tgt(d-yd)[i],damp=hd[i]))
    return pd.DataFrame(out)
if __name__=='__main__':
    t0=time.time(); S=list(ts.SCEN)[:4]; jobs=[(n,3000+s) for s in range(int(sys.argv[1])) for n in S]
    with Pool(2) as p: R=pd.concat(p.imap_unordered(one,jobs))
    R.to_csv('readout_simulation.csv',index=False); print(len(jobs),'cases',round(time.time()-t0),'s'); print(R.groupby(['scenario','w']).mean(numeric_only=True).round(3).drop(columns=['seed','frame']).to_string())
