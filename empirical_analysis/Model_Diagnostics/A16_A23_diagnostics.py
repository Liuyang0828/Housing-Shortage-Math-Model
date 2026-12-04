"""Original DDE diagnostics. Run from empirical_analysis/Model_Diagnostics.
No changes to the original equation. All stock/flow values in millions.
Optional numba accelerates the grid search. Outputs are separate from A02-A15.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from numba import njit
except ImportError:
    def njit(f): return f

@njit
def integrate(dd, h0, alpha, delta, tau, dt):
    n=len(dd); h=np.empty(n); c=np.empty(n); h[0]=h0
    lag=tau/dt; k=int(np.floor(lag)); f=lag-k
    for i in range(n):
        j=i-k
        hs=h0 if j<=0 else (1-f)*h[j]+f*h[j-1]
        c[i]=alpha*max(dd[i]-hs,0.)
        if i+1<n: h[i+1]=h[i]+dt*(c[i]-delta*h[i])
    return h,c

def rmse(x): return np.sqrt(np.mean(np.asarray(x)**2))

def main(data, construction, out, resume=False):
    out.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(data/'A07_Merged.csv').sort_values('YEAR'); y=m.YEAR.to_numpy(); h=m.HOUSING_STOCK.to_numpy()/1e6; f=m.EXTRA_FAMILIES.to_numpy()/1e6; v=m.VACANT_AVAILABLE.to_numpy()/1e6
    if construction.exists():
        c=pd.read_csv(construction).set_index('year').completions/1e6
        np.testing.assert_allclose(c.loc[y],m.COMPLETIONS/1e6,rtol=0,atol=1e-8)
        source='group housing_annual.csv'
    else:
        c=m.set_index('YEAR').COMPLETIONS/1e6; c.loc[2020]=1.28375; c=c.sort_index(); source='A07 snapshot plus group 2020 completion value'
    n=pd.read_csv(data/'A03_National_Annual.csv').set_index('YEAR'); s=pd.read_csv(data/'A03_State_Annual.csv'); a=pd.read_csv(data/'A02_Data_Audit.csv')
    assert len(n)==18 and len(s)==918 and a.SAMPLE_RECORDS.sum()==26818590 and a.loc[a.GQ.isin([0,1,2]),'SAMPLE_RECORDS'].sum()==24350367
    np.testing.assert_allclose(n,s.groupby('YEAR')[n.columns].sum().loc[n.index],rtol=0,atol=.01)
    np.testing.assert_allclose(n.HOUSING_STOCK,n.OCCUPIED_UNITS+n.VACANT_UNITS,rtol=0,atol=.01)
    np.testing.assert_allclose(n.VACANT_UNITS,n.VACANT_AVAILABLE+n.OTHER_VACANT,rtol=0,atol=.01)
    def setup(q=1,dt=.00125,tau=6.1/12,start=2006,end=2024,missing='linear',initial=None,train_end=None,include2020=True):
        mask=(y>=start)&(y<=end); sy=y[mask]; sh=h[mask]; dy=sh+q*f[mask]-v[mask]; yy=sy.copy(); h0=sh[0]; t=np.linspace(start,end,round((end-start)/dt)+1); dt=t[1]-t[0]
        if missing!='linear' and start<2020<end:
            j=np.searchsorted(yy,2020); dy=np.insert(dy,j,dy[j-1] if missing=='left' else dy[j]); yy=np.insert(yy,j,2020)
        delayed=np.interp(t-tau,yy,dy)
        if initial is not None and tau>0:
            pre=t-tau<start; delayed[pre]=h0+initial+(dy[0]-h0-initial)*(t[pre]-start)/tau
        fy=np.array([i for i in c.index if start<=i-.5 and i+.5<=end and (include2020 or i!=2020)])
        train_end=end if train_end is None else train_end
        sm=(sy>start)&(sy<=train_end); fm=fy<=train_end
        def run(alpha,delta):
            hh,cc=integrate(delayed,h0,alpha,delta,tau,dt)
            cum=np.r_[0,np.cumsum((cc[:-1]+cc[1:])*.5*dt)]
            hs=np.interp(sy,t,hh); cs=np.interp(fy+.5,t,cum)-np.interp(fy-.5,t,cum)
            return hs,cs
        def errors(alpha,delta):
            hs,cs=run(alpha,delta); return (hs-sh)[sm],(cs-c.loc[fy].to_numpy())[fm]
        return run,errors,sy,fy,sh,sm,fm
    def fit(opt,weight=1,fixed=None,dense=False):
        run,err,sy,fy,sh,sm,fm=opt
        def loss(p):
            x,z=err(*p); return float(z@z if np.isinf(weight) else x@x+weight*(z@z))
        # Dense alpha grid and multiple bounded local starts. Not a global-optimum proof.
        ds=[0,.00025,.0005,.001,.002,.005,.01,.02,.05,.1] if fixed is None else [fixed]
        grid=sorted((loss((aa,dd)),aa,dd) for aa in np.linspace(0,5,101 if dense else 21) for dd in ds)
        candidates=grid[:8 if dense else 3]
        if fixed is None:
            for _,aa,dd in grid[:8 if dense else 3]:
                z=minimize(loss,[aa,dd],method='Nelder-Mead',bounds=[(0,5),(0,.1)],options={'xatol':1e-9,'fatol':1e-10,'maxiter':500,'initial_simplex':[[aa,dd],[aa+.025 if aa<4.975 else aa-.025,dd],[aa,dd+.0005 if dd<.0995 else dd-.0005]]})
                candidates.append((z.fun,*z.x))
        else:
            for _,aa,dd in grid[:8 if dense else 3]:
                z=minimize_scalar(lambda x:loss((x,dd)),bounds=(max(0,aa-.05 if dense else aa-.25),min(5,aa+.05 if dense else aa+.25)),method='bounded',options={'xatol':1e-10}); candidates.append((z.fun,z.x,dd))
        ss,aa,dd=min(candidates); x,z=err(aa,dd); hs,cs=run(aa,dd)
        early=(fy<=2011)&(fy>=2007)
        row=dict(alpha=aa,delta=dd,SSR=ss,stock_RMSE=rmse(x),flow_RMSE=rmse(z),stock_n=len(x),flow_n=len(z),early_RMSE=rmse((cs-c.loc[fy].to_numpy())[early]) if early.any() else np.nan)
        for yr in [2007,2011,2020]: row[f'pred_{yr}']=cs[fy==yr][0] if yr in fy else np.nan
        return row,hs,cs
    if not (resume and (out/"A17_Subsamples.csv").exists() and (out/"A16_Refined_Fits.csv").exists()):
        rows=[]; preds=[]
        for q in [.25,.5,.75,1]:
            for dt in [.005,.00125,.000625,.00015625]:
                opt=setup(q=q,dt=dt); row,hs,cs=fit(opt,dense=True); fine=setup(q=q,dt=dt/2)[0](*[row[k] for k in ['alpha','delta']]); rows.append(dict(q=q,dt=dt,**row,stock_step_error=max(abs(hs-fine[0])),flow_step_error=max(abs(cs-fine[1]))))
                if dt==.00015625:
                    preds.append(pd.DataFrame(dict(year=opt[3],q=q,observed=c.loc[opt[3]].to_numpy(),predicted=cs)))
        pd.DataFrame(rows).to_csv(out/'A16_Refined_Fits.csv',index=False); p=pd.concat(preds); p.to_csv(out/'A16_Completion_Predictions.csv',index=False)
        fig,ax=plt.subplots(figsize=(10,5)); z=p[p.q==1]; ax.plot(z.year,z.observed,'ko-',label='Observed');
        for q,g in p.groupby('q'): ax.plot(g.year,g.predicted,marker='.',label=f'q={q:g}')
        ax.set(xlabel='Calendar year (2007-2023)',ylabel='Million units/year',title='Original DDE: matched completion years, including 2020'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'A16_Completion_Matched.png',dpi=170); plt.close(fig)
        rows=[]
        for start,end in [(2006,2024),(2006,2012),(2012,2024),(2012,2019)]: rows.append(dict(start=start,end=end,**fit(setup(start=start,end=end))[0]))
        pd.DataFrame(rows).to_csv(out/'A17_Subsamples.csv',index=False)
    rows=[]
    for w in [0,.25,1,4,np.inf]: rows.append(dict(weight=w,**fit(setup(),weight=w)[0]))
    pd.DataFrame(rows).to_csv(out/'A18_Objective_Sensitivity.csv',index=False)
    rows=[]
    for g in [0,2,4,6,8]: rows.append(dict(initial_gap=g,**fit(setup(initial=g))[0]))
    pd.DataFrame(rows).to_csv(out/'A19_Initial_History.csv',index=False)
    rows=[]
    for d in [0,.0005,.001,.002,.005,.01,.05]: rows.append(dict(fixed_delta=d,**fit(setup(),fixed=d)[0]))
    prof=pd.DataFrame(rows); prof.to_csv(out/'A20_Removal_Profile.csv',index=False)
    pd.DataFrame([dict(stock_increase=h[-1]-h[0],approx_completions=.5*c.loc[2006]+c.loc[2007:2023].sum()+.5*c.loc[2024],implied_removal=.5*c.loc[2006]+c.loc[2007:2023].sum()+.5*c.loc[2024]-(h[-1]-h[0]))]).to_csv(out/'A20_Stock_Flow.csv',index=False)
    rows=[]
    for tau in np.array([0,3,6.1,9,12,18,24])/12: rows.append(dict(tau_months=tau*12,**fit(setup(tau=tau))[0]))
    pd.DataFrame(rows).to_csv(out/'A21_Delay_Sensitivity.csv',index=False)
    rows=[]
    for missing in ['left','linear','right']: rows.append(dict(missing=missing,**fit(setup(missing=missing))[0]))
    pd.DataFrame(rows).to_csv(out/'A21_Missing_2020.csv',index=False)
    opt=setup(train_end=2016); row,hs,cs=fit(opt); sy,fy,sh=opt[2:5]; te=sy>2016; fe=fy>2016; mean=c.loc[2007:2016].mean(); gap=f-v; trend=np.polyval(np.polyfit(y[y<=2016],h[y<=2016],1),sy[te]); constant_gap=h+gap-gap[y<=2016].mean()
    pd.DataFrame([dict(model='conditional_DDE',stock_RMSE=rmse(hs[te]-sh[te]),flow_RMSE=rmse(cs[fe]-c.loc[fy[fe]])),dict(model='linear_stock_and_mean_flow',stock_RMSE=rmse(trend-sh[te]),flow_RMSE=rmse(mean-c.loc[fy[fe]])),dict(model='conditional_constant_gap_and_mean_flow',stock_RMSE=rmse(constant_gap[y>2016]-h[y>2016]),flow_RMSE=rmse(mean-c.loc[fy[fe]]))]).to_csv(out/'A23_Conditional_Holdout.csv',index=False)
    # Exact delayed exponential input; constant equilibrium history. Compare refined shock and stability.
    rows=[]; stab=[]; aa=float(prof.loc[prof.fixed_delta==.001,'alpha'].iloc[0])
    for name,alpha,delta in [('original',.7,.05),('positive_removal_scenario',aa,.001)]:
        tc=np.arccos(-delta/alpha)/np.sqrt(alpha**2-delta**2); hstar=alpha/(alpha+delta)
        for dt in [.005,.000625]:
            for tau in [0,6.1/12,12.2/12]:
                t=np.linspace(0,30,round(30/dt)+1); sd=t-tau; dd=1+.2*np.exp(-.5*np.maximum(sd,0))*(sd>=-1e-12); hh,cc=integrate(dd,hstar,alpha,delta,tau,dt); x=1+.2*np.exp(-.5*t)-hh; ex=x-(1-hstar); bad=np.flatnonzero(abs(ex)>.01); rec=t[bad[-1]+1] if len(bad) and bad[-1]+1<len(t) else (0 if not len(bad) else np.nan); rows.append(dict(scenario=name,alpha=alpha,delta=delta,tau=tau,dt=dt,critical_months=12*tc,burden=np.trapz(np.maximum(ex,0),t),recovery_years=rec,max_surplus=max(np.maximum(-x,0))))
        for factor in [.8,1.2]:
            dt=.000625; t=np.linspace(0,200,round(200/dt)+1); eps=.01*(1-hstar); hh,_=integrate(np.ones_like(t),hstar+eps,alpha,delta,factor*tc,dt); u=abs((hh-hstar)/eps); stab.append(dict(scenario=name,factor=factor,critical_months=12*tc,early_amplitude=max(u[t<=25]),late_amplitude=max(u[t>=175])))
    pd.DataFrame(rows).to_csv(out/'A23_Shock_Refinement.csv',index=False); pd.DataFrame(stab).to_csv(out/'A23_Stability_Refinement.csv',index=False)
    print('Data checks passed;',source,'; results:',out)

if __name__=='__main__':
    here=Path(__file__).resolve().parent; p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=here.parent/'Math636_Housing_Data'); p.add_argument('--construction',type=Path,default=here.parent.parent/'data'/'housing_annual.csv'); p.add_argument('--out',type=Path,default=here/'results'); p.add_argument('--resume',action='store_true'); args=p.parse_args(); main(args.data,args.construction,args.out,args.resume)
