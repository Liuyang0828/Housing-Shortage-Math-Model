from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; O=P/'results'; O.mkdir(exist_ok=True)
@njit
def rhs(t,h,H,i,dt,tau,a,d,A,rho,h0):
    s=t-tau
    if tau==0: hs=h
    elif s<=0: hs=h0
    else:
        j=int(min(i,s/dt)); f=min(i,s/dt)-j
        hs=H[j] if j==i else H[j]*(1-f)+H[j+1]*f
    D=1+(A*np.exp(-rho*s) if s>=0 else 0.)
    return a*max(D-hs,0)-d*h
@njit
def solve(a,d,tau,A,rho,T,step):
    n=int(np.ceil(T/step)); dt=T/n; H=np.empty(n+1); h0=a/(a+d); H[0]=h0
    for i in range(n):
        t=i*dt; h=H[i]
        k1=rhs(t,h,H,i,dt,tau,a,d,A,rho,h0); k2=rhs(t+dt/2,h+dt*k1/2,H,i,dt,tau,a,d,A,rho,h0); k3=rhs(t+dt/2,h+dt*k2/2,H,i,dt,tau,a,d,A,rho,h0); k4=rhs(t+dt,h+dt*k3,H,i,dt,tau,a,d,A,rho,h0)
        H[i+1]=h+dt*(k1+2*k2+2*k3+k4)/6
    return np.linspace(0,T,n+1),H
# For the discontinuous delayed shock use a grid that aligns the jump; the endpoint
# RK4 quadrature has O(dt) error there, which is measured by refinement.
def metrics(name,a,d,tau,A=.2,rho=.5,T=30,step=.005):
    t,h=solve(a,d,tau,A,rho,T,step); D=1+A*np.exp(-rho*t); X=D-h; hs=a/(a+d); e=X-(1-hs); dt=t[1]-t[0]
    def recovery(eps):
        bad=np.flatnonzero(np.abs(e)>eps)
        return (t[bad[-1]+1] if bad[-1]+1<len(t) else np.nan) if len(bad) else 0.
    def first(eps):
        good=np.flatnonzero(np.abs(e)<=eps); return t[good[0]] if len(good) else np.nan
    r=dict(scenario=name,alpha=a,delta=d,delay_months=tau*12,A=A,rho=rho,horizon=T,step=dt,initial_excess=e[0],peak_excess=e.max(),peak_year=t[e.argmax()],burden=np.trapz(np.maximum(e,0),t),excess_duration=np.sum(e[:-1]>.01)*dt,actual_shortage_duration=np.sum(X[:-1]>0)*dt,recovery_005=recovery(.005),recovery_01=recovery(.01),recovery_02=recovery(.02),first_entry_01=first(.01),max_oversupply=max(0,-X.min()),terminal_stock=h[-1],terminal_excess=e[-1],monotonic_min_increment=np.diff(h).min())
    return r,t,h,D,e

def main():
    fits=pd.read_csv(P.parent/'Model_Diagnostics/results/A16_Refined_Fits.csv'); z=fits[fits.q==1].sort_values('dt').iloc[0]; profile=pd.read_csv(P.parent/'Model_Diagnostics/results/A20_Removal_Profile.csv'); c=profile[profile.fixed_delta==.001].iloc[0]
    scenarios=[('Original baseline',.7,.05),('Empirical fit',z.alpha,0.),('Conditional sensitivity',c.alpha,.001)]
    pd.DataFrame(scenarios,columns=['scenario','alpha','delta']).to_csv(O/'C01_parameters.csv',index=False)
    rows=[]; paths=[]; refs=[]; sensitivity=[]; horizon=[]
    for name,a,d in scenarios:
        for months in sorted(set(np.arange(0,24.01,.5).tolist()+[6.1,12.2])):
            r,t,h,D,e=metrics(name,a,d,months/12); rows.append(r)
            if months in [0,6.1,12.2,24]:
                paths.append(pd.DataFrame(dict(scenario=name,delay_months=months,t=t[::10],stock=h[::10],demand=D[::10],excess=e[::10])))
                for step in [.005,.0025,.00125]: refs.append(metrics(name,a,d,months/12,step=step)[0])
                for T in [30,100,300,1000]: horizon.append(metrics(name,a,d,months/12,T=T,step=.01)[0])
        for A in [.1,.2,.4]:
            for rho in [.25,.5,1.,2.]:
                for months in [0,6.1,12.2,24]: sensitivity.append(metrics(name,a,d,months/12,A,rho)[0])
        for mult in [.5,2.]:
            for months in [0,6.1,12.2,24]: sensitivity.append(metrics(name+' alpha x'+str(mult),a*mult,d,months/12)[0])
    df=pd.DataFrame(rows); df.to_csv(O/'C02_C04_delay_sweep.csv',index=False); pd.concat(paths).to_csv(O/'C01_trajectories.csv',index=False); pd.DataFrame(refs).to_csv(O/'C05_refinement.csv',index=False); pd.DataFrame(sensitivity).to_csv(O/'C05_sensitivity.csv',index=False); pd.DataFrame(horizon).to_csv(O/'C03_horizon.csv',index=False)
    # Refit alpha is taken from existing profile, not an extra data source.
    removal=[]
    for _,p in profile.iterrows():
        for months in [0,6.1,12.2,24]: removal.append(metrics('Fixed delta profile',p.alpha,p.delta,months/12)[0])
    pd.DataFrame(removal).to_csv(O/'C05_removal_sensitivity.csv',index=False)
    for col,label in [('burden','Cumulative positive excess (D0-years)'),('recovery_01','Recovery within horizon (years)'),('max_oversupply','Maximum actual surplus / D0'),('peak_excess','Peak excess shortage / D0')]:
        fig,ax=plt.subplots(figsize=(8,4.5));
        for name,g in df.groupby('scenario',sort=False): ax.plot(g.delay_months,g[col],label=name,marker='.' if col=='recovery_01' else None)
        ax.set(xlabel='Construction delay (months)',ylabel=label); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(O/f'C_{col}.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=True)
    for ax,(name,g) in zip(axes,pd.concat(paths).groupby('scenario',sort=False)):
        for months,k in g.groupby('delay_months'): ax.plot(k.t,k.excess,label=f'{months:g} months')
        ax.axhline(0,color='gray',lw=.7); ax.set(title=name,ylabel='Excess shortage / D0'); ax.legend(ncol=4,fontsize=8)
    axes[-1].set_xlabel('Years after shock'); fig.tight_layout(); fig.savefig(O/'C01_trajectories.png',dpi=170); plt.close(fig)
    print(df[df.delay_months.round(4).isin([0,6.1,12.2,24])][['scenario','delay_months','peak_excess','peak_year','burden','excess_duration','recovery_01','first_entry_01','max_oversupply','terminal_stock']].to_string(index=False)); print('rows',len(df),len(sensitivity),len(horizon),len(refs),len(removal))
if __name__=='__main__': main()
