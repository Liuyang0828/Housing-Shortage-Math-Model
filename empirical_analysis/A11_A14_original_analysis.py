from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

folder=Path(__file__).resolve().parent/'Math636_Housing_Data'
if not (folder/'A07_Merged.csv').exists(): folder=Path.home()/'Downloads'/'Math636_Housing_Data'
z=pd.read_csv(folder/'A07_Merged.csv').sort_values('YEAR')
y=z.YEAR.to_numpy(); h=z.HOUSING_STOCK.to_numpy()/1e6; f=z.EXTRA_FAMILIES.to_numpy()/1e6; v=z.VACANT_AVAILABLE.to_numpy()/1e6; c=z.COMPLETIONS.to_numpy()/1e6
TAU=6.1/12

def simulate(t,D,H0,a,d,tau,preD=None):
    dt=t[1]-t[0]; lag=tau/dt; k=int(np.floor(lag)); r=lag-k
    DD=np.interp(t-tau,t,D,left=D[0] if preD is None else preD)
    H=np.empty(len(t)); C=np.empty(len(t)); H[0]=H0
    for i in range(len(t)):
        j=i-k; hs=H0 if j<=0 else (1-r)*H[j]+r*H[j-1]
        C[i]=a*max(DD[i]-hs,0.)
        if i<len(t)-1: H[i+1]=H[i]+dt*(C[i]-d*H[i])
    return H,C

def outputs(q,a,d,tau=TAU,dt=.005,missing='linear'):
    t=np.linspace(y[0],y[-1],round((y[-1]-y[0])/dt)+1)
    dy=h+q*f-v
    if missing!='linear':
        yy=np.insert(y,np.searchsorted(y,2020),2020); dd=np.insert(dy,np.searchsorted(y,2020),dy[y==2019][0] if missing=='left' else dy[y==2021][0])
    else: yy,dd=y,dy
    D=np.interp(t,yy,dd); H,C=simulate(t,D,h[0],a,d,tau)
    # Euler stock update and left-endpoint integral use identical quadrature.
    integ=np.r_[0,np.cumsum(C[:-1]*np.diff(t))]
    annual=np.interp(y+.5,t,integ)-np.interp(y-.5,t,integ)
    annual[(y-.5<t[0])|(y+.5>t[-1])]=np.nan
    return np.interp(y,t,H),annual

def tc(a,d):
    if d<=0: return np.nan
    if a<=d: return np.inf
    return np.arccos(-d/a)/np.sqrt(a*a-d*d)

def fit(q,d,tau=TAU,w=1.,missing='linear',train=False):
    m=(y>2006)&((y<=2016) if train else True); cm=m&(y<2024)
    def loss(a):
        hh,cc=outputs(q,a,d,tau,missing=missing); return np.sum((hh[m]-h[m])**2)+w*np.sum((cc[cm]-c[cm])**2)
    # Coarse scan followed by local bounded minimization around the best grid points.
    grid=np.r_[0,np.geomspace(.015,5,30)]; vals=np.array([loss(a) for a in grid]); candidates=[(vals[i],grid[i]) for i in [0,len(grid)-1]]
    for i in np.argsort(vals)[:3]:
        opt=minimize_scalar(loss,bounds=(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]),method='bounded',options={'xatol':1e-6})
        candidates.append((opt.fun,opt.x))
    ss,a=min(candidates); hh,cc=outputs(q,a,d,tau,missing=missing)
    return dict(q=q,delta=d,alpha=a,tau=tau,weight=w,missing=missing,train=train,SSR=ss,stock_RMSE=np.sqrt(np.mean((hh[m]-h[m])**2)),flow_RMSE=np.sqrt(np.mean((cc[cm]-c[cm])**2)),critical_delay=tc(a,d),alpha_boundary=a>4.999)

if __name__=='__main__':
    rows=[]
    for q in [.25,.5,.75,1.]:
        for d in [0,.0005,.001,.002,.005,.01,.05]:
            rows.append(fit(q,d))
    profile=pd.DataFrame(rows); profile.to_csv(folder/'A11_Parameter_Profile.csv',index=False)
    print(profile.to_string(index=False),flush=True)
    rows=[]
    for w in [.25,1,4]:
        for tau in [0,TAU,1.]:
            rows.append(fit(1,.001,tau,w))
    for miss in ['left','right']: rows.append(fit(1,.001,missing=miss))
    sensitivity=pd.DataFrame(rows); sensitivity.to_csv(folder/'A12_Sensitivity.csv',index=False)
    # Conditional scenario, not an independently identified removal rate.
    a=float(profile[(profile.q==1)&(profile.delta==.001)].alpha.iloc[0]); d=.001; crit=tc(a,d)
    print('Scenario alpha,delta,critical:',a,d,crit,flush=True)
    # Pre-shock D0=1, permanent constant demand for local perturbation experiments.
    # Compare initial perturbations much smaller than equilibrium positive gap.
    D0=1.; Hstar=a/(a+d); gap=1-Hstar; eps=gap*.01
    curves=[]; metrics=[]
    for tau in [0,TAU,.8*crit,1.2*crit]:
        t=np.linspace(0,200,40001); D=np.ones_like(t); H,C=simulate(t,D,Hstar+eps,a,d,tau)
        t2=np.linspace(0,200,80001); H2,_=simulate(t2,np.ones_like(t2),Hstar+eps,a,d,tau)
        u=(H-Hstar)/eps; early=np.max(abs(u[t<=25])); late=np.max(abs(u[t>=175])); metrics.append(dict(tau=tau,critical_delay=crit,early_amplitude=early,late_amplitude=late,step_max_error=max(abs(H-H2[::2])),max_stock=max(H),min_stock=min(H)))
        curves.append(pd.DataFrame(dict(t=t[::10],tau=tau,scaled_perturbation=u[::10])))
    pd.DataFrame(metrics).to_csv(folder/'A13_Stability_Check.csv',index=False); pd.concat(curves).to_csv(folder/'A13_Stability_Trajectories.csv',index=False)
    # Original demand shock with normalized D0, original A=.2 and rho=.5.
    rows=[]; curves=[]
    for name,aa,dd in [('GitHub baseline',.7,.05),('Positive removal scenario',a,d)]:
        for tau in [0,TAU,2*TAU]:
            t=np.linspace(0,30,6001); D=1+.2*np.exp(-.5*t); H,C=simulate(t,D,aa/(aa+dd),aa,dd,tau,preD=1.)
            X=D-H; excess=X-dd/(aa+dd); bad=np.where(abs(excess)>.01)[0]; recovery=t[bad[-1]+1] if len(bad) and bad[-1]+1<len(t) else (0 if not len(bad) else np.nan)
            rows.append(dict(scenario=name,alpha=aa,delta=dd,tau=tau,peak_excess=max(excess),cumulative_positive_excess=np.trapz(np.maximum(excess,0),t),recovery_years=recovery,max_surplus=max(np.maximum(-X,0))))
            curves.append(pd.DataFrame(dict(t=t[::5],scenario=name,tau=tau,excess=excess[::5])))
    pd.DataFrame(rows).to_csv(folder/'A14_Shock_Metrics.csv',index=False); shock=pd.concat(curves); shock.to_csv(folder/'A14_Shock_Trajectories.csv',index=False)
    # Holdout benchmarks, fit only training years. Conditional DDE values from A10.
    train=y<=2016; test=y>2016; pred=np.polyval(np.polyfit(y[train],h[train],1),y[test]); cp=c[train&(y>2006)].mean(); cm=test&(y<2024)
    pd.DataFrame([dict(model='Training linear stock trend / training mean completions',stock_RMSE=np.sqrt(np.mean((pred-h[test])**2)),flow_RMSE=np.sqrt(np.mean((c[cm]-cp)**2)))]).to_csv(folder/'A12_Holdout_Benchmark.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for q,g in profile.groupby('q'): ax.plot(g.delta*100,g.stock_RMSE,marker='o',label=f'q={q:g}')
    ax.set(xlabel='Annual removal rate (%)',ylabel='Stock RMSE (million units)',title='Original DDE: fixed removal-rate profile'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'A11_Profile.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for g in curves:
        if g.scenario.iloc[0]=='Positive removal scenario': ax.plot(g.t,g.excess,label=f'tau={g.tau.iloc[0]:.3f}')
    ax.set(xlabel='Years after shock',ylabel='Excess shortage / D0',title='Original DDE: conditional positive removal scenario'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'A14_Shock.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for tau,g in pd.read_csv(folder/'A13_Stability_Trajectories.csv').groupby('tau'): ax.plot(g.t,g.scaled_perturbation,label=f'tau={tau:.3f}')
    ax.set(xlabel='Years',ylabel='Perturbation / initial perturbation',title='Local stability experiments (nonlinear original DDE)'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'A13_Stability.png',dpi=160); plt.close(fig)
    print(sensitivity.to_string(index=False)); print(pd.DataFrame(metrics).to_string(index=False)); print(pd.DataFrame(rows).to_string(index=False)); print('Completed A11-A14')
