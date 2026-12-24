"""Patient values quoted in the text (sections 3.1.1 to 3.1.3), from the saved results."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd,numpy as np,glob
from scipy.stats import wilcoxon,spearmanr
pd.set_option('display.width',220,'display.max_columns',30)
def load(d,s): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{d}/cases/*_{s}.csv'))],ignore_index=True)
def ci(x,f=np.median):
    x=np.asarray(pd.Series(x).dropna(),float); r=np.random.default_rng(20260811).integers(0,len(x),(10000,len(x))); return [round(float(v),4) for v in (f(x),*np.quantile(f(x[r],axis=1),[.025,.975]))]
def holm(p): p=np.array(p);o=np.argsort(p);q=np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))).clip(max=1);r=np.empty(len(p));r[o]=q;return r.round(4)
S=['Motion field (no POD)','Classical','Enriched','Bayesian']
for n,d in (('DEV',str(ROOT/'results/development')),('FINAL',str(ROOT/'results/final_test'))):
    F=load(d,'frames');F=F[F.labelled.astype(bool)&(F.frontend=='checked')&(F.case_id!='A_001')]; g=F.groupby(['stage','case_id']); mD=g.dice.mean().unstack(0); mC=g.center_distance_mm.mean().unstack(0); medC=g.center_distance_mm.median().unstack(0); H=g.hd95_mm.median().unstack(0)
    print('\n=====',n,F.case_id.nunique(),'frames',len(F)/F.stage.nunique()); print(pd.DataFrame(dict(med_dice=mD.median(),med_medCD=medC.median(),mean_meanCD=mC.mean(),hd=H.median(),worst=mD.min(),over5pat=(mC>5).sum())).round(3))
    P=[('Classical',S[0]),('Enriched','Classical'),('Bayesian','Enriched'),('Bayesian',S[0]),('Enriched',S[0])]; pv=[wilcoxon(mD[a]-mD[b]).pvalue for a,b in P]
    for (a,b),p,h in zip(P,pv,holm(pv)): print('Dice',a,'-',b,ci(mD[a]-mD[b]),'p',round(p,4),'holm',h,'| meanCD',ci(mC[a]-mC[b],np.mean),'p',round(wilcoxon(mC[a]-mC[b]).pvalue,4),'median',round((mC[a]-mC[b]).median(),3))
    M=F[F.stage=='Bayesian'][['case_id','frame','manual_displacement_amplitude_mm']]; thr=M.groupby('case_id').manual_displacement_amplitude_mm.quantile(.75); hi=M[M.manual_displacement_amplitude_mm>=M.case_id.map(thr)][['case_id','frame']]; Fh=F.merge(hi,on=['case_id','frame']); hD=Fh.groupby(['stage','case_id']).dice.mean().unstack(0)
    print('HIGH',[(a,b,ci(hD[a]-hD[b]),round(wilcoxon(hD[a]-hD[b]).pvalue,3)) for a,b in P[:3]])
    R=load(d,'reliability');R=R[(R.frontend=='checked')&(R.case_id!='A_001')].merge(F[['case_id','frame']].drop_duplicates()); D=R.groupby(['mode','case_id']).dice.mean().unstack(0); C=R.groupby(['mode','case_id']).center_distance_mm.mean().unstack(0); print('modes',D.median().round(3).to_dict(),C.mean().round(3).to_dict()); pv=[wilcoxon(D[m]-D['D']).pvalue for m in('DV','DA','DVA')]
    for m,p,h in zip(('DV','DA','DVA'),pv,holm(pv)): print(m,'-D dice',ci(D[m]-D['D']),round(p,4),h,'CD mean',ci(C[m]-C['D'],np.mean),round(wilcoxon(C[m]-C['D']).pvalue,4))
    B=R[R['mode']=='DVA']; sp=lambda a,b: spearmanr(a,b).statistic if a.nunique()>1 and b.nunique()>1 else np.nan
    q=pd.DataFrame([dict(c=c,nis=x.nis_over_K.mean(),wr=100*x.nis_warning.mean(),r1=sp(x.nis_over_K,1-x.dice),r2=sp(x.nis_over_K,x.center_distance_mm),r3=sp(x.mean_posterior_displacement_sd_mm,1-x.dice)) for c,x in B.groupby('case_id')])
    for k in('nis','wr','r1','r2','r3'): print(k,ci(q[k]),'n',q[k].notna().sum(),'pos',(q[k]>0).sum())
    print(q.sort_values('nis').tail(3)); big=B.center_distance_mm>5; print('big',big.sum(),B[big].case_id.nunique(),B[big].nis_warning.mean(),B[~big].nis_warning.mean(),B[big].mean_posterior_displacement_sd_mm.median(),B[big].center_distance_mm.median()); h=B.merge(hi,on=['case_id','frame'],how='left',indicator=True); print('warn hi/lo',h.groupby('_merge',observed=True).nis_warning.mean())
F=pd.read_csv(str(ROOT)+'/results/development/cases/A_001_frames.csv');F=F[F.labelled.astype(bool)&(F.frontend=='checked')];print(F.groupby('stage').agg(md=('dice','mean'),mdd=('dice','median'),mc=('center_distance_mm','mean'),medc=('center_distance_mm','median'),mxc=('center_distance_mm','max'),mind=('dice','min'),hd=('hd95_mm','median')).round(3))
R=pd.read_csv(str(ROOT)+'/results/development/cases/A_001_reliability.csv');R=R[R.frontend=='checked'];print(R.groupby('mode').agg(d=('dice','mean'),c=('center_distance_mm','mean')));R=R[R['mode']=='DVA'];print(R[R.nis_normalized>1].frame.tolist(),R.nis_normalized.max())
