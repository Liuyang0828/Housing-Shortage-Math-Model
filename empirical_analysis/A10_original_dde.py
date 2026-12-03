from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
folder=root/'Math636_Housing_Data'
if not (folder/'A07_Merged.csv').exists(): folder=Path.home()/'Downloads'/'Math636_Housing_Data'
df=pd.read_csv(folder/'A07_Merged.csv').sort_values('YEAR')
y=df.YEAR.to_numpy(); h=df.HOUSING_STOCK.to_numpy()/1e6; f=df.EXTRA_FAMILIES.to_numpy()/1e6; v=df.VACANT_AVAILABLE.to_numpy()/1e6; c=df.COMPLETIONS.to_numpy()/1e6
TAU=6.1/12
# Annual ACS estimates are treated as midyear snapshots; calendar-year completions
# are integrated over [year-0.5, year+0.5], only if fully covered by the simulation.
# Missing 2020 demand is linearly interpolated; no 2020 stock residual is used.
def solve(q,a,d,dt=.005,tau=TAU):
    t=np.linspace(y[0],y[-1],round((y[-1]-y[0])/dt)+1); step=t[1]-t[0]
    D=np.interp(t,y,h+q*f-v); DD=np.interp(t-tau,y,h+q*f-v)
    H=np.empty(len(t)); H[0]=h[0]; C=np.empty(len(t)); lag=tau/step; k=int(np.floor(lag)); frac=lag-k
    for i in range(len(t)):
        j=i-k
        if j<=0: delayed=H[0]
        else: delayed=(1-frac)*H[j]+frac*H[j-1]
        C[i]=a*max(DD[i]-delayed,0)
        if i+1<len(t): H[i+1]=H[i]+step*(C[i]-d*H[i])
    return t,D,H,C

def outputs(q,a,d,dt=.005):
    t,D,H,C=solve(q,a,d,dt)
    integ=np.r_[0,np.cumsum((C[:-1]+C[1:])*.5*np.diff(t))]
    annual=np.interp(y+.5,t,integ)-np.interp(y-.5,t,integ)
    annual[(y-.5<t[0])|(y+.5>t[-1])]=np.nan
    return np.interp(y,t,H),annual,(t,D,H,C)

rows=[]; preds=[]
for q in [.25,.5,.75,1.]:
    for mode in ['stock','joint']:
        train=(y<=2016)&(y>2006); test=y>2016
        for split in ['full','holdout']:
            m=(y>2006) if split=='full' else train
            cm=m&(y<2024)
            def res(p):
                hh,cc,_=outputs(q,*p)
                r=hh[m]-h[m]
                if mode=='joint': r=np.r_[r,cc[cm]-c[cm]] # equal weight in millions (stock and annual counts)
                return r
            fits=[least_squares(res,p,bounds=([0,0],[5,.1]),diff_step=1e-4) for p in [[.3,.001],[.8,.005],[.05,.0001]]]
            opt=min(fits,key=lambda z:np.sum(z.fun**2)); a,d=opt.x
            hh,cc,series=outputs(q,a,d); fine=outputs(q,a,d,.0025)[0]; ev=m if split=='full' else test; ce=ev&np.isfinite(cc)
            rm=lambda x: np.sqrt(np.mean(x*x))
            tc=np.arccos(-d/a)/np.sqrt(a*a-d*d) if a>d and d>1e-8 else np.nan
            rows.append(dict(q=q,objective=mode,split=split,alpha=a,delta=d,stock_RMSE=rm((hh-h)[ev]),flow_RMSE=rm((cc-c)[ce]),stock_n=sum(ev),flow_n=sum(ce),max_step_error=max(abs(fine-hh)),critical_delay=tc,stock_2024=hh[-1],success=opt.success))
            for i in range(len(y)): preds.append(dict(q=q,objective=mode,split=split,year=y[i],stock_observed=h[i],stock_predicted=hh[i],demand=h[i]+q*f[i]-v[i],gap_observed=q*f[i]-v[i],gap_predicted=h[i]+q*f[i]-v[i]-hh[i],completion_observed=c[i],completion_predicted=cc[i]))
r=pd.DataFrame(rows); p=pd.DataFrame(preds); r.to_csv(folder/'A10_DDE_Fits.csv',index=False); p.to_csv(folder/'A10_DDE_Predictions.csv',index=False)
print(r.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
for kind in ['stock','completion']:
    fig,ax=plt.subplots(figsize=(10,5)); obs='stock_observed' if kind=='stock' else 'completion_observed'; pred='stock_predicted' if kind=='stock' else 'completion_predicted'
    ax.plot(y,h if kind=='stock' else c,'ko-',label='Observed')
    for q in [.25,.5,.75,1.]:
        z=p[(p.q==q)&(p.objective=='joint')&(p.split=='full')]; ax.plot(z.year,z[pred],marker='.',label=f'q={q:g}')
    ax.set(xlabel='Year',ylabel='Million units' if kind=='stock' else 'Million units/year',title=f'Original DDE: {kind} (joint fit)'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(folder/f'A10_{kind}.png',dpi=160); plt.close(fig)
