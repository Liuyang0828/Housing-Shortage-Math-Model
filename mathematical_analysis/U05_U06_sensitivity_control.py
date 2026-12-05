"""MATH 636 U05-U06. Original DDE; no new data or fitted parameters."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc, truncnorm, spearmanr
from numba import njit, prange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'outputs'; OUT.mkdir(exist_ok=True)
N=10000; NAMES=['alpha','delta','A','rho']; LO=np.array([.35,.005,.1,.25]); HI=np.array([2.8,.05,.4,2.]); BASE=np.array([.7,.05,.2,.5]); DELAYS=[0.,6.1,12.2]

@njit(parallel=True)
def solve(p, months, dt):
    n=round(30/dt); lag=months/12/dt; k=int(np.floor(lag)); f=lag-k
    if f<1e-10: f=0.
    if 1-f<1e-10: k+=1; f=0.
    out=np.empty((len(p),4))
    for z in prange(len(p)):
        a,d,A,r=p[z]; hstar=a/(a+d); h=hstar; hist=np.full(k+2,hstar)
        B=0.; prev=A; last=0; surplus=0.; peak=A
        decay=np.exp(-r*dt); shock=A; delayed_shock=A*np.exp(-r*(0 if f==0 else (1-f)*dt))
        for i in range(n):
            j=i-k
            if j<0 or (j==0 and f>0): hs=hstar; ds=1.
            else:
                hs=hist[j%(k+2)] if f==0 else (1-f)*hist[j%(k+2)]+f*hist[(j-1)%(k+2)]
                ds=1+delayed_shock; delayed_shock*=decay
            h+=dt*(a*max(ds-hs,0.)-d*h); hist[(i+1)%(k+2)]=h
            shock*=decay; D=1+shock; E=D-h-(1-hstar)
            B+=dt*(max(prev,0.)+max(E,0.))/2; prev=E
            if abs(E)>.01: last=i+1
            surplus=max(surplus,h-D); peak=max(peak,E)
        out[z,0]=B; out[z,1]=np.nan if last==n else (last+1)*dt; out[z,2]=surplus; out[z,3]=peak
    return out

def samples(seed=636):
    u=qmc.LatinHypercube(d=4,seed=seed).random(N); sd=(HI-LO)/4
    return {'broad_uniform':qmc.scale(u,LO,HI),
            'narrow_uniform':qmc.scale(u,[.35,.025,.1,.25],[1.4,.05,.3,1.]),
            'bounded_normal':truncnorm.ppf(u,(LO-BASE)/sd,(HI-BASE)/sd,loc=BASE,scale=sd)}

def u05():
    rows=[]; pairs=[]; ranks=[]; checks=[]; boxes={}; sampleframes=[]
    designs=samples(); designs['broad_uniform_seed_637']=samples(637)['broad_uniform']
    for name,p in designs.items():
        print('U05',name,flush=True); a,d,A,r=p.T; tc=np.arccos(-d/a)/np.sqrt(a*a-d*d)
        data=pd.DataFrame(p,columns=NAMES); data.insert(0,'design',name); fine=[]; coarse=[]
        for m in DELAYS:
            x=solve(p,m,.0025); y=solve(p,m,.005); fine.append(x); coarse.append(y)
            for j,key in enumerate(['burden','recovery','surplus','peak']): data[f'{key}_{m:g}']=x[:,j]
            B,R,S,P=x.T
            rows.append(dict(design=name,delay_months=m,n=N,burden_p05=np.quantile(B,.05),burden_median=np.median(B),burden_p95=np.quantile(B,.95),recovered_fraction=np.isfinite(R).mean(),median_recovery_recovered_only=np.nanmedian(R),surplus_fraction=(S>1e-8).mean(),unstable_fraction=(m/12>tc).mean()))
            checks.append(dict(design=name,delay_months=m,median_abs_burden_difference=np.median(abs(x[:,0]-y[:,0])),p95_abs_burden_difference=np.quantile(abs(x[:,0]-y[:,0]),.95),max_abs_burden_difference=max(abs(x[:,0]-y[:,0])),recovery_status_agreement=np.mean(np.isfinite(x[:,1])==np.isfinite(y[:,1]))))
            if m==6.1:
                for j,key in enumerate(NAMES): ranks.append(dict(design=name,parameter=key,spearman_burden=spearmanr(p[:,j],B).statistic))
        for dt,z in [(.005,coarse),(.0025,fine)]:
            b,c,e=[x[:,0] for x in z]; pairs.append(dict(design=name,dt=dt,strict_order_fraction=np.mean((b<c)&(c<e)),double_vs_zero_fraction=np.mean(e>b),median_relative_increase=np.median(e/b-1)))
        boxes[name]=[x[:,0] for x in fine]; sampleframes.append(data)
    for name,records in [('summary',rows),('paired',pairs),('rank',ranks),('refinement',checks)]: pd.DataFrame(records).to_csv(OUT/f'U05_{name}.csv',index=False)
    pd.concat(sampleframes,ignore_index=True).to_csv(OUT/'U05_samples.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4.6),sharey=True)
    for ax,name in zip(axes,['broad_uniform','narrow_uniform','bounded_normal']):
        ax.boxplot(boxes[name],whis=(5,95),showfliers=False,labels=['0','6.1','12.2']); ax.set_title(name.replace('_',' ').title()); ax.set_xlabel('Delay (months)'); ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Cumulative excess shortage (D0-years)'); fig.suptitle('Uncertainty analysis: alternative assumed input distributions'); fig.tight_layout(); fig.savefig(OUT/'U05_distribution_sensitivity.png',dpi=180); plt.close(fig)

def u06():
    p=np.array([[.7,.05,.2,.5],[.7,.05,.22,.5],[.7,.05,.25,.5],[.7,.05,.3,.5],[.7,.05,.2,.4],[.7,.05,.2,.25]])
    labels=['baseline','shock_22pct','shock_25pct','shock_30pct','slower_decay_0.40','slower_decay_0.25']; grid=np.round(np.arange(62)*.1,1); rows=[]; bounds=[]
    for dt in [.00125,.000625]:
        target=solve(p[:1],6.1,dt)[0,0]; vals=np.array([solve(p,float(m),dt)[:,0] for m in grid])
        for j,label in enumerate(labels):
            b=vals[:,j]; feasible=b<=target+1e-12; idx=np.flatnonzero(feasible); largest=grid[idx[-1]] if len(idx) else np.nan
            bounds.append(dict(dt=dt,scenario=label,A=p[j,2],rho=p[j,3],target=target,zero_delay_burden=b[0],reference_delay_burden=b[-1],min_grid_burden=b.min(),largest_feasible_grid_months=largest,next_tested_months=round(largest+.1,1) if np.isfinite(largest) and largest<6.1 else np.nan,grid_nondecreasing=bool(np.all(np.diff(b)>=-1e-10))))
            for m,v,ok in zip(grid,b,feasible): rows.append(dict(dt=dt,scenario=label,delay_months=m,burden=v,target=target,feasible=ok))
        print('U06 deterministic',dt,flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/'U06_control_grid.csv',index=False); pd.DataFrame(bounds).to_csv(OUT/'U06_control_summary.csv',index=False)
    policy=[]; raw=[]
    for name,p0 in samples().items():
        for dt in [.005,.0025]:
            target=solve(p0,6.1,dt)[:,0]; shock=p0.copy(); shock[:,2]*=1.1
            for m in [6.1,4.,3.,0.]:
                x=solve(shock,m,dt)[:,0]; ratio=x/target; policy.append(dict(design=name,dt=dt,delay_months=m,shock_multiplier=1.1,success_fraction=np.mean(ratio<=1),median_burden_ratio=np.median(ratio),p05_ratio=np.quantile(ratio,.05),p95_ratio=np.quantile(ratio,.95)))
                if dt==.0025: raw.append(pd.DataFrame(dict(design=name,sample=np.arange(N),delay_months=m,target=target,new_burden=x,ratio=ratio)))
        print('U06 paired',name,flush=True)
    pd.DataFrame(policy).to_csv(OUT/'U06_paired_policy.csv',index=False); pd.concat(raw,ignore_index=True).to_csv(OUT/'U06_policy_samples.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5)); z=df[df.dt==.000625]
    for label,g in z.groupby('scenario',sort=False): ax.plot(g.delay_months,g.burden,label=label.replace('_',' '))
    ax.axhline(z.target.iloc[0],ls='--',color='black',label='Baseline target'); ax.set(xlabel='Construction delay (months)',ylabel='Cumulative excess shortage (D0-years)',title='Model-based control: match the original shortage burden'); ax.legend(fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(OUT/'U06_control_prediction.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); z=pd.DataFrame(policy); z=z[z.dt==.0025]
    for label,g in z.groupby('design',sort=False): ax.plot(g.delay_months,100*g.success_fraction,marker='o',label=label.replace('_',' '))
    ax.set(xlabel='Construction delay after 10% larger shock (months)',ylabel='Samples meeting original burden target (%)',ylim=(-2,102)); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'U06_paired_policy.png',dpi=180); plt.close(fig)

if __name__=='__main__':
    u05(); u06()
