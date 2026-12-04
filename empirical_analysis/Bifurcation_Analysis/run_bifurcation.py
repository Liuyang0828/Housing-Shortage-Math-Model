from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import lambertw
from scipy.signal import find_peaks
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; O=P/'results'; O.mkdir(exist_ok=True)
@njit
def rhs(t,h,H,i,dt,tau,a,d,h0):
    if tau==0: hs=h
    elif t-tau<=0: hs=h0
    else:
        s=min(i,(t-tau)/dt); j=int(s); f=s-j
        hs=H[j] if j==i else H[j]*(1-f)+H[j+1]*f
    return a*max(1-hs,0)-d*h
@njit
def simulate(a,d,tau,T,dt,h0):
    n=int(np.ceil(T/dt)); dt=T/n; H=np.empty(n+1); H[0]=h0
    for i in range(n):
        t=i*dt; h=H[i]
        k1=rhs(t,h,H,i,dt,tau,a,d,h0); k2=rhs(t+dt/2,h+dt*k1/2,H,i,dt,tau,a,d,h0); k3=rhs(t+dt/2,h+dt*k2/2,H,i,dt,tau,a,d,h0); k4=rhs(t+dt,h+dt*k3,H,i,dt,tau,a,d,h0)
        H[i+1]=h+dt*(k1+2*k2+2*k3+k4)/6
    return np.linspace(0,T,n+1),H

def tc(a,d): return np.arccos(-d/a)/np.sqrt(a*a-d*d)
def root(a,d,tau): return -a-d if tau==0 else lambertw(-a*tau*np.exp(d*tau),0)/tau-d

def metrics(name,a,d,f,dt=.02,T=None,pert=.01):
    c=tc(a,d); tau=f*c; period=2*np.pi/np.sqrt(a*a-d*d); R=root(a,d,tau); hs=a/(a+d); gap=1-hs
    if T is None: T=min(600,max(200,12*period,10/max(abs(R.real),1e-12)))
    t,H=simulate(a,d,tau,T,dt,hs+pert*gap); u=H-hs; late=u[t>=T-4*period]; prior=u[(t>=T-8*period)&(t<T-4*period)]; amp=np.ptp(late)/2; prev=np.ptp(prior)/2; drift=abs(amp-prev)/max(amp,prev,1e-15)
    peaks,_=find_peaks(u); pk=peaks[(t[peaks]>=period)&(u[peaks]>1e-10)&(u[peaks]<.1*gap)]; hits=np.flatnonzero(abs(u)>=.1*gap)
    if len(hits): pk=pk[pk<hits[0]]
    growth=np.polyfit(t[pk],np.log(u[pk]),1)[0] if len(pk)>=4 else np.nan
    lp=peaks[t[peaks]>=T-4*period]; per=np.median(np.diff(t[lp])) if len(lp)>=3 and amp>1e-8 else np.nan
    clipped=late.max()>=gap
    status='critical finite horizon' if f==1 else ('decayed' if f<1 and max(abs(late))<=1e-5*gap else ('stationary nonzero candidate' if f>1 and clipped and amp>1e-5*gap and drift<.02 else 'unresolved finite horizon'))
    return dict(scenario=name,alpha=a,delta=d,factor=f,tau_years=tau,tau_months=12*tau,critical_months=12*c,horizon=T,dt=t[1]-t[0],perturbation_gap_fraction=pert,root_real=R.real,root_imag=abs(R.imag),growth=growth,growth_peaks=len(pk),late_min=late.min(),late_max=late.max(),amplitude=amp,amplitude_gap_units=amp/gap,drift=drift,late_period=per,clipped=clipped,status=status),t,u

def main():
    # From existing-data diagnostics A20_Removal_Profile.csv, no new data.
    scenarios=[('Original',.7,.05),('Conditional calibrated',.35580560440876097,.001)]
    factors=np.unique(np.round(np.r_[np.linspace(.5,1.75,61),.9,.98,1.,1.02,1.1],10)); rows=[]; ref=[]; trajectories=[]
    for name,a,d in scenarios:
        for f in factors:
            row,t,u=metrics(name,a,d,f); rows.append(row)
            if f in [.9,1,1.1]:
                trajectories.append(pd.DataFrame(dict(scenario=name,factor=f,t=t[::10],deviation=u[::10])))
                for dt in [.01,.005]: ref.append(metrics(name,a,d,f,dt,T=row['horizon'])[0])
                ref.append(row)
        for f in [.9,1.1,1.5]:
            for pert in [.001,.1]: ref.append(metrics(name,a,d,f,.01,pert=pert)[0])
    z=pd.DataFrame(rows); z.to_csv(O/'B03_sweep.csv',index=False); pd.DataFrame(ref).to_csv(O/'B04_refinement.csv',index=False); pd.concat(trajectories).to_csv(O/'B04_trajectories.csv',index=False)
    r=[]
    for name,a,d in scenarios:
        for tau in np.linspace(0,8,401):
            R=root(a,d,tau); r.append(dict(scenario=name,tau_months=tau*12,root_real=R.real,root_imag=abs(R.imag)))
    pd.DataFrame(r).to_csv(O/'B02_roots.csv',index=False)
    # Zero removal: use empirical alpha, check monotonicity and terminal range.
    zz=[]
    for tau in [0,6.1/12,2,4,8]:
        for h0 in [.99,1,1.01]:
            t,H=simulate(.31815,0,tau,600,.01,h0); zz.append(dict(tau=tau,H0=h0,final=H[-1],min_increment=np.min(np.diff(H)),late_range=np.ptp(H[t>=500])))
    pd.DataFrame(zz).to_csv(O/'B05_zero_removal.csv',index=False)
    # Existing main profile, separately labelled from refined q=1 calibration.
    p=pd.read_csv(P/'parameter_profile_input.csv'); p=p[p.delta>0].copy(); p['critical_months']=12*p.critical_delay; p['reference_stable']=6.1<p.critical_months; p.to_csv(O/'B05_existing_profile.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),sharey=False)
    for j,(name,a,d) in enumerate(scenarios):
        g=z[z.scenario==name]; A=ax[j];
        for status,k in g.groupby('status'):
            A.scatter(k.tau_months,k.late_min,s=14,label=status); A.scatter(k.tau_months,k.late_max,s=14,color=A.collections[-1].get_facecolor())
        A.axvline(12*tc(a,d),ls='--',color='black'); A.axhline(0,color='gray',lw=.7); A.set(title=name,xlabel='Delay (months)',ylabel='Late-window deviation H - H*'); A.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(O/'B03_bifurcation.png',dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));
    for name,g in pd.DataFrame(r).groupby('scenario'): ax.plot(g.tau_months,g.root_real,label=name)
    ax.axhline(0,color='black',lw=.8); ax.set(xlabel='Delay (months)',ylabel='Rightmost real part (1/year)'); ax.legend(); fig.tight_layout(); fig.savefig(O/'B02_roots.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=False)
    trajectories_df=pd.concat(trajectories)
    for j,(name,a,d) in enumerate(scenarios):
        for i,f in enumerate([.9,1,1.1]):
            k=trajectories_df[(trajectories_df.scenario==name)&(trajectories_df.factor==f)]
            ax=axes[i,j]; ax.plot(k.t,k.deviation); ax.axhline(0,color='gray',lw=.6)
            ax.set(title=f'{name}: {f:g} times critical delay',xlabel='Years',ylabel='H - H*')
    fig.tight_layout(); fig.savefig(O/'B04_trajectories.png',dpi=170); plt.close(fig)
    print(z.groupby(['scenario','status']).size()); print(z[z.factor.isin([.9,.98,1,1.02,1.1,1.5,1.75])][['scenario','factor','root_real','amplitude','late_period','drift','status']].to_string(index=False)); print(pd.DataFrame(zz).to_string(index=False)); print(p[p.delta==.001][['q','alpha','critical_months','reference_stable','alpha_boundary']].to_string(index=False))
if __name__=='__main__': main()
