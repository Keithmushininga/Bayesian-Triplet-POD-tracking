"""Supplementary figures S12 to S14 from the saved results.  S12 shows MRI frames, which are not redistributed here:
it is drawn only if the *_examples.npz files written by notebooks/05_Final_Test.ipynb are in results/final_test/cases."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
OUT = Path('supplementary_figures'); OUT.mkdir(exist_ok=True)
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from scipy.ndimage import shift as sh
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.linewidth':.6,'pdf.fonttype':42,'xtick.major.width':.6,'ytick.major.width':.6})
R=str(ROOT/'results/final_test/report')+'/'; Cc=str(ROOT/'results/final_test/cases')+'/'; A=['flow','converged','template','checked']; N=['Original\nflow','Converged\nflow','Template\nalone','Cross-\nchecked']; C=['#8a8a8a','#257de0','#f47230','#2b2b2b']; MK=['o','s','^','D']
sp=lambda x: x.spines[['top','right']].set_visible(False)
def save(f,n): f.savefig(f'{OUT}/{n}.pdf',bbox_inches='tight',dpi=300); f.savefig(f'{OUT}/{n}.png',dpi=200,bbox_inches='tight'); plt.close(f)
def slog(ax,hi):
    ax.set_yscale('symlog',linthresh=2,linscale=.9); t=[0,1,2,5,10,20,40]; ax.set_yticks(t,[str(q) for q in t]); ax.minorticks_off(); ax.set_ylim(0,hi)
if (ROOT/'results/final_test/cases/A_021_examples.npz').exists():
    # Figure 3
    f=plt.figure(figsize=(6.3,7.6)); G=f.add_gridspec(3,1,height_ratios=[1,1.05,1.0],hspace=.42); g1=G[0].subgridspec(1,3,wspace=.08); g2=G[1].subgridspec(1,2,wspace=.3)
    D=pd.read_csv(R+'disagreement_frames.csv')
    ex=[('B_020','largest_motion','Estimates agree',48),('A_021','disagreement','Template chosen, closer',48),('A_007','disagreement','Template chosen, flow closer',80)]
    for i,(c,rule,t,w) in enumerate(ex):
        z=np.load(Cc+c+'_examples.npz'); j=list(z['rule']).index(rule); a=f.add_subplot(g1[i]); a.imshow(z['images'][j],cmap='gray',vmin=0,vmax=255); a.contour(z['manual'][j],[.5],colors='w',linewidths=1.5)
        for q,col,ls in((0,C[1],'-'),(1,C[2],'-')):
            d=z['shifts_px'][j][q]; a.contour(sh(z['reference_mask'].astype(float),(d[1],d[0]),order=1),[.5],colors=col,linewidths=1.2,linestyles=ls)
        y,x=np.nonzero(z['manual'][j]|z['reference_mask']); cy,cx=y.mean(),x.mean(); H,W=z['images'][j].shape; cy=np.clip(cy,w,H-w); cx=np.clip(cx,w,W-w); a.set_xlim(cx-w,cx+w); a.set_ylim(cy+w,cy-w); a.set_xticks([]); a.set_yticks([]); a.plot([cx-.9*w,cx-.9*w+20],[cy+.88*w]*2,color='w',lw=2); a.text(cx-.9*w+10,cy+.82*w,'20 mm',color='w',ha='center',fontsize=7) if w<60 else a.text(cx-.9*w,cy+.82*w,'20 mm',color='w',fontsize=7); a.set_title(f'({"abc"[i]}) {t}',loc='left',fontsize=8.2)
        if i==1: a.legend([Line2D([],[],color=k,lw=1.8) for k in('#bbbbbb',C[1],C[2])],['Manual (white)','Converged flow','Template'],frameon=False,ncol=3,fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.02),handlelength=1.4)
        print(c,rule,z['frame'][j],np.round(z['shifts_px'][j],1).tolist())
    P=pd.read_csv(R+'motion_estimators.csv').set_index('case_id')[A]; a=f.add_subplot(g2[0])
    for r in P.values: a.plot(range(4),r,color='#dcdcdc',lw=.5,zorder=1)
    for i,k in enumerate(A): a.scatter([i]*len(P),P[k],s=8,color=C[i],marker=MK[i],lw=0,zorder=2); a.plot([i-.28,i+.28],[P[k].median()]*2,color='k',lw=1.6,zorder=3); a.text(i,66,f'{P[k].mean():.2f}',ha='center',fontsize=7.5)
    slog(a,85); a.set_xticks(range(4),N,fontsize=7.5); a.set_ylabel('Patient mean shift error (mm)'); a.set_title(f'(d) Final-test patients (n = {len(P)})',loc='left',fontsize=8.5); sp(a)
    a=f.add_subplot(g2[1]); T=(D.checked-D.template).abs()<(D.checked-D.converged).abs()
    for s,m,col in((False,'s',C[1]),(True,'^',C[2])): q=D[T==s]; a.scatter(q.converged,q.template,s=10,marker=m,facecolor=col,alpha=.55,lw=0)
    L=[.25,60]; a.plot(L,L,'--',color='#777',lw=.7); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(L); a.set_ylim(L); t=[.5,1,2,5,10,20,50]; a.set_xticks(t,[str(q) for q in t]); a.set_yticks(t,[str(q) for q in t]); a.minorticks_off(); a.text(.3,42,'Flow better',fontsize=7.5,color='#444'); a.text(55,.31,'Template better',fontsize=7.5,color='#444',ha='right')
    a.legend([Line2D([],[],ls='',marker='s',color=C[1],ms=4.5),Line2D([],[],ls='',marker='^',color=C[2],ms=4.5)],['Flow chosen','Template chosen'],frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(.02,.0),handletextpad=.1); a.set_xlabel('Converged-flow error (mm)'); a.set_ylabel('Template error (mm)'); a.set_title(f'(e) Disagreements ({len(D)} frames, {D.case_id.nunique()} patients)',loc='left',fontsize=8.5); sp(a)
    S=pd.read_csv(ROOT/'results/simulation/front_end_simulation.csv'); sc=sorted(S.scenario.unique()); LB=['Ordinary\nbreathing','Fast excursion\n20 mm','Sustained shift\n25 mm','Small tumour\n20 mm shift','Look-alike\n20 mm shift','Faint, changing\n20 mm shift','Faint with\nlook-alike']; a=f.add_subplot(G[2]); rg=np.random.default_rng(1)
    for i,k in enumerate(A):
        for j,s in enumerate(sc):
            v=S[S.scenario==s].groupby('seed')[k].mean().values; b=rg.choice(v,(5000,len(v))).mean(1); a.errorbar(j+(i-1.5)*.17,v.mean(),yerr=[[v.mean()-np.quantile(b,.025)],[np.quantile(b,.975)-v.mean()]],color=C[i],marker=MK[i],ms=4.2,lw=.9,label=N[i].replace('-\n','-').replace('\n',' ') if j==0 else None)
    a.set_yscale('log'); y=[.2,.5,1,2,5,10,20]; a.set_yticks(y,[str(q) for q in y]); a.minorticks_off(); a.set_ylim(.15,45); a.set_xticks(range(7),LB,fontsize=6.9); a.set_ylabel('Mean shift error (mm)'); a.set_title('(f) Simulated cine-MRI with known motion (20 cases per condition)',loc='left',fontsize=8.5); a.legend(frameon=False,ncol=4,fontsize=7.2,loc='upper left',handletextpad=.2,columnspacing=1.2); sp(a); save(f,'FigureS12_Motion_Estimation')
else: print('S12 skipped: MRI example files not present')
Q=pd.read_csv(R+'patients.csv')
def forest(a,rows,xl,lab):
    for i,(n,m,lo,hi,col) in enumerate(rows): a.errorbar(m,-i,xerr=[[m-lo],[hi-m]],color=col,marker='o',ms=4.2,lw=1.1)
    a.axvline(0,color='#777',lw=.7,ls='--'); a.set_yticks([-i for i in range(len(rows))],[r[0] for r in rows],fontsize=7.2); a.set_ylim(-len(rows)+.4,.6); a.set_xlabel(xl); a.set_title(lab,loc='left',fontsize=8.5); sp(a)
g=lambda n,m='mean_cd_mm': K[(K.comparison==n)&(K.metric==m)].iloc[0][['mean_change','ci_low','ci_high']].tolist()
# Figure 5
f,ax=plt.subplots(1,2,figsize=(6.3,2.7),gridspec_kw=dict(wspace=.12)); V=Q[Q.frontend=='checked']; rg=np.random.default_rng(3); rows={}
for m in('mean_cd_mm','mean_dice'):
    Y=V.pivot(index='case_id',columns='stage',values=m); r=[]
    for n,p,b,col in(('DV $-$ D','Enriched DV','Classical',C[2]),('DA $-$ D','Enriched DA','Classical',C[2]),('DVA $-$ D','Enriched','Classical',C[2]),('Filter, D','Bayesian D','Classical',C[1]),('Filter, DV','Bayesian DV','Enriched DV',C[1]),('Filter, DA','Bayesian DA','Enriched DA',C[1]),('Filter, DVA','Bayesian','Enriched',C[1])):
        d=(Y[p]-Y[b]).values; b_=rg.choice(d,(10000,len(d))).mean(1); r.append((n,d.mean(),*np.quantile(b_,[.025,.975]),col))
    rows[m]=r
forest(ax[0],rows['mean_cd_mm'],'Change in centroid distance (mm)','(a) Distance (positive = worse)'); forest(ax[1],rows['mean_dice'],'Change in Dice','(b) Dice (negative = worse)'); ax[1].set_yticklabels([]); ax[0].axhline(-2.5,color='#ccc',lw=.6); ax[1].axhline(-2.5,color='#ccc',lw=.6); save(f,'FigureS13_Triplet_Contribution')

# Front-end comparison
Q=pd.read_csv(R+'patients.csv'); X=Q.pivot(index='case_id',columns=['frontend','stage'],values='mean_cd_mm'); ST=['Classical','Enriched','Bayesian']; cols=[(q,t) for q in('flow','converged') for t in ST]; pos=[0,1,2,3.5,4.5,5.5]
f,ax=plt.subplots(1,2,figsize=(6.3,3.6),gridspec_kw=dict(width_ratios=[1.2,1],wspace=.85)); a=ax[0]
for r in X[cols].values: a.plot(pos[:3],r[:3],color='#dcdcdc',lw=.5,zorder=1); a.plot(pos[3:],r[3:],color='#dcdcdc',lw=.5,zorder=1)
for p,c in zip(pos,cols): v=X[c]; a.scatter([p]*len(v),v,s=8,lw=0,color=C[0] if c[0]=='flow' else C[1],zorder=2); a.plot([p-.3,p+.3],[v.median()]*2,color='k',lw=1.6,zorder=3); a.text(p,75,f'{v.mean():.2f}',ha='center',fontsize=7.3)
slog(a,130); a.set_xticks(pos,ST*2,fontsize=7,rotation=35,ha='right',rotation_mode='anchor'); a.text(1,100,'Original solver',ha='center',fontsize=7.5); a.text(4.5,100,'Converged solver',ha='center',fontsize=7.5); a.set_ylabel('Patient mean centroid distance (mm)'); a.set_title('(a) Final-test patients (n = 59)',loc='left',fontsize=8.5); sp(a)
E,K,B,M='Enriched','Classical','Bayesian','Motion field (no POD)'; u=ax[1]; rg=np.random.default_rng(20260811)
G=[('Planned (with cross-check)','k','o',[('Cross-checked $-$ original',('checked',E),('flow',E)),('Cross-checked $-$ converged',('checked',E),('converged',E)),('Enriched $-$ motion field',('checked',E),('checked',M)),('Enriched $-$ Classical',('checked',E),('checked',K)),('Bayesian $-$ Enriched',('checked',B),('checked',E))]),
   ('Exploratory (converged flow alone)',C[1],'s',[('Converged $-$ original',('converged',E),('flow',E)),('Enriched $-$ motion field',('converged',E),('converged',M)),('Enriched $-$ Classical',('converged',E),('converged',K)),('Bayesian $-$ Enriched',('converged',B),('converged',E))])]
y=0; T=[];L=[]
for t,col,mk,rows in G:
    u.text(-2.45,-y,t,fontsize=7.4,color=col,va='center'); y+=1
    for n,p,b in rows: d=(X[p]-X[b]).values; q=np.quantile(rg.choice(d,(10000,len(d))).mean(1),[.025,.975]); u.errorbar(d.mean(),-y,xerr=[[d.mean()-q[0]],[q[1]-d.mean()]],color=col,marker=mk,ms=4,lw=1.1); print(n,round(d.mean(),3),q.round(2)); T.append(-y); L.append(n); y+=1
    y+=.3
u.plot([0,0],[-y+.6,.5],'--',color='#777',lw=.7,zorder=0) if 0 else [u.plot([0,0],r,'--',color='#777',lw=.7,zorder=0) for r in([-5.5,-.5],[-y+.8,-6.8])]
u.set_yticks(T,L,fontsize=7.2); u.set_xlim(-2.5,1.5); u.set_ylim(-y+.7,.6); u.set_xlabel('Mean change in distance (mm)'); u.set_title('(b) Paired comparisons',loc='left',fontsize=8.5); sp(u); save(f,'FigureS14_Front_End')
