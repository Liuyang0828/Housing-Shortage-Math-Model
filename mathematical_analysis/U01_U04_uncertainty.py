"""Course-style LHS, original housing DDE, no empirical fitting."""
import numpy as np
from scipy.stats import qmc, spearmanr
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
OUT=Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
N=10000
names=['alpha','delta','A','rho']
lo=[.35,.005,.1,.25]; hi=[2.8,.05,.4,2.]
p=qmc.scale(qmc.LatinHypercube(d=4,seed=636).random(N),lo,hi)
def simulate(p,months,dt):
    a,d,A,r=p.T; hstar=a/(a+d); h=hstar.copy(); n=round(30/dt); lag=months/12/dt; k=int(np.floor(lag)); f=lag-k
    if f<1e-10:f=0
    if 1-f<1e-10:k+=1;f=0
    hist=np.empty((k+2,len(p))); hist[:]=hstar
    B=np.zeros(len(p)); prev=A.copy(); last=np.zeros(len(p),dtype=int); over=np.zeros(len(p)); peak=A.copy()
    for i in range(n):
        j=i-k
        if j<0 or (j==0 and f>0): hs=hstar; ds=1.
        else:
            hs=hist[j%(k+2)] if f==0 else (1-f)*hist[j%(k+2)]+f*hist[(j-1)%(k+2)]
            ds=1+A*np.exp(-r*(j-f)*dt)
        h=h+dt*(a*np.maximum(ds-hs,0)-d*h)
        hist[(i+1)%(k+2)]=h
        D=1+A*np.exp(-r*((i+1)*dt)); E=D-h-(1-hstar)
        B+=dt*(np.maximum(prev,0)+np.maximum(E,0))/2;prev=E
        last=np.where(abs(E)>.01,i+1,last);over=np.maximum(over,h-D);peak=np.maximum(peak,E)
    return B,np.where(last==n,np.nan,(last+1)*dt),over,peak

def main():
    rows=[]; raw=pd.DataFrame(p,columns=names); results={}
    for dt in [.005,.0025]:
        for m in [0,6.1,12.2]:
            B,R,S,P=simulate(p,m,dt); results[dt,m]=B
            tc=np.arccos(-p[:,1]/p[:,0])/np.sqrt(p[:,0]**2-p[:,1]**2)
            rows.append(dict(dt=dt,delay=m,median=np.median(B),p05=np.quantile(B,.05),p95=np.quantile(B,.95),recovery_fraction=np.isfinite(R).mean(),median_recovered=np.nanmedian(R),surplus_fraction=(S>1e-8).mean(),unstable_fraction=(m/12>tc).mean(),peak_increased_fraction=(P>p[:,2]+1e-8).mean()))
            if dt==.0025:
                for name,vals in [('burden',B),('recovery',R),('surplus',S),('peak',P)]:raw[f'{name}_{m}']=vals
        base=results[dt,0]; ref=results[dt,6.1]; dbl=results[dt,12.2]
        print('paired',dt,'ref>zero',np.mean(ref>base),'double>ref',np.mean(dbl>ref),'double>zero',np.mean(dbl>base),'median relative increase',np.median(dbl/base-1),flush=True)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    for m in [0,6.1,12.2]:
        print('refinement',m,np.quantile(abs(results[.005,m]-results[.0025,m]),[.5,.95,1]),flush=True)
    print('spearman burden at 6.1',[(n,spearmanr(p[:,j],results[.0025,6.1]).statistic) for j,n in enumerate(names)],flush=True)
    raw.to_csv(OUT/'samples.csv',index=False);pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.8));ax.boxplot([results[.0025,m] for m in [0,6.1,12.2]],labels=['0','6.1','12.2'],showfliers=False,whis=(5,95));ax.set(xlabel='Construction delay (months)',ylabel='Cumulative excess shortage (D0-years)',title='Original DDE: 10,000 matched Latin hypercube samples');fig.tight_layout();fig.savefig(OUT/'burden_boxplot.png',dpi=180);plt.close(fig)
if __name__=='__main__': main()
