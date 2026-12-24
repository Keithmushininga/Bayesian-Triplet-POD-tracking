"""Section S9: simulated cine-MRI with known motion, seven conditions.  Published run: python front_end_simulation.py 20"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import sys,time,numpy as np,pandas as pd
import trackrad_target_regularized_of as tro, trackrad_final_test as ft, trackrad_simulation as ts
from multiprocessing import Pool
ts.SCEN['7 faint tumour + look-alike, 20 mm']=dict(r=8,b=8,ev='shift',e=20,twin=True,c=.12,app=.35)
cfg=tro.Config(); cfg.grid_mm=1.; cfg.hs_iterations=80; cfg.pyramid_levels=4; cfg.pyramid_scale=.5; cfg.warps_per_level=3; cfg.roi_margin_mm=60.
def one(a):
    n,seed=a; ft._lib(); tro.hs_small_increment=ft.jacobi if hasattr(ft,'jacobi') else tro.hs_small_increment
    c,_=ts.make_case(seed,ts.SCEN[n]); L=c['labels_eval_only']; roi=tro.roi_from_reference_mask(c['first_label'],60.,1.); sp=tro.chronological_split(ts.T,cfg.fit_fraction,cfg.calibration_fraction); sp=sp if isinstance(sp,dict) else dict(zip(('fit','cal','test'),sp))
    tr=tro.fit_frozen_intensity_transform(c['frames_raw'],sp['fit'],roi,cfg.intensity_low_percentile,cfg.intensity_high_percentile); fr=tro.apply_frozen_intensity_transform(c['frames_raw'],tr)[:,roi[0],roi[1]]; ref=c['first_label'][roi]
    med=lambda f: tro.robust_target_translation_grid(f,ref)
    F0=np.array([np.zeros(2)]+[med(tro.pyramidal_hs_forward(fr[0],fr[k],1.0,cfg)) for k in range(1,ts.T)]); F1=np.array([np.zeros(2)]+[med(ft.hs_from(fr[0],fr[k],1.0,cfg)) for k in range(1,ts.T)])
    t,sc=ft.template_track(fr,ref); g=[np.argwhere(l).mean(0)[::-1] for l in L]; m=np.array(g)-g[0]; o={}
    for th in (3.,5.,8.): ft.CFG['agree_mm']=th; o[th]=ft.cross_check(F1,t,1.)
    ft.CFG['agree_mm']=5.; e=lambda x: np.linalg.norm(x-m,axis=1); d=pd.DataFrame(dict(scenario=n,seed=seed,frame=np.arange(ts.T),flow=e(F0),converged=e(F1),template=e(t),checked=e(o[5.][0]),flag=o[5.][1],used_template=o[5.][2],gap=np.linalg.norm(F1-t,axis=1),checked3=e(o[3.][0]),checked8=e(o[8.][0]),ncc=sc,motion=np.linalg.norm(m,axis=1)))
    return d[np.isin(d.frame,sp['test'])]
if __name__=='__main__':
    seeds=int(sys.argv[1]); t0=time.time(); jobs=[(n,1000+s) for s in range(seeds) for n in ts.SCEN]
    with Pool(2) as p: R=pd.concat(p.imap_unordered(one,jobs))
    R.to_csv(sys.argv[2] if len(sys.argv)>2 else 'front_end_simulation.csv',index=False); print(len(jobs),'cases',round(time.time()-t0),'s'); print(R.groupby('scenario')[['flow','converged','template','checked']].mean().round(2))
