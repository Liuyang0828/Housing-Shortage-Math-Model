from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import lambertw
from A11_A14_original_analysis import folder,y,h,f,v,c,tc

# Independent external spot checks against Census published tables (not independent samples).
a=pd.read_csv(folder/'A03_National_Annual.csv').set_index('YEAR')
bench=[(2023,'HOUSING_STOCK',145333462),(2023,'OCCUPIED_UNITS',131332360),(2023,'VACANT_UNITS',14001102),(2024,'HOUSING_STOCK',146740964),(2024,'OCCUPIED_UNITS',132737146),(2024,'VACANT_UNITS',14003818),(2024,'VACANT_FOR_RENT',2800315),(2024,'VACANT_FOR_SALE',849448),(2024,'VACANT_AVAILABLE',3649763)]
b=pd.DataFrame(bench,columns=['year','metric','Census']); b['PUMS']=[a.loc[year,m] for year,m,_ in bench]; b['difference']=b.PUMS-b.Census; b['abs_pct_difference']=abs(b.difference)/b.Census*100; b.to_csv(folder/'A06_External_Validation.csv',index=False)
# Stock-flow mass balance: ACS snapshots treated as mid-year; half-weight endpoints;
# 2020 completions are from teammate data.py snapshot, not an ACS imputation.
complete=dict(zip(y,c)); complete[2020]=1.28375
integrated=.5*complete[2006]+sum(complete[i] for i in range(2007,2024))+.5*complete[2024]
net=h[-1]-h[0]; balance=integrated-net
pd.DataFrame([dict(start=2006,end=2024,net_stock_increase_m=net,approx_completions_m=integrated,implied_cumulative_removal_m=balance)]).to_csv(folder/'A15_Stock_Flow_Balance.csv',index=False)
# Conditional benchmark uses the same observed demand proxy, not a genuinely exogenous forecast.
tr=y<=2016; te=y>2016; cm=te&(y<2024); rows=[]
for q in [.25,.5,.75,1.]:
    S=q*f-v; D=h+S; pred=D[te]-S[tr].mean()
    rows.append(dict(q=q,stock_RMSE=np.sqrt(np.mean((pred-h[te])**2)),flow_RMSE=np.sqrt(np.mean((c[cm]-c[tr&(y>2006)].mean())**2))))
pd.DataFrame(rows).to_csv(folder/'A15_Conditional_Benchmark.csv',index=False)
# Characteristic spectrum over a finite set of Lambert W branches; analytic threshold is authoritative.
profiles=pd.read_csv(folder/'A11_Parameter_Profile.csv'); row=profiles[(profiles.q==1)&(profiles.delta==.001)].iloc[0]; a0,d0=row.alpha,row.delta; critical=tc(a0,d0)
spectrum=[]
for label,aa,dd in [('GitHub baseline',.7,.05),('Positive removal scenario',a0,d0)]:
    crit=tc(aa,dd)
    for delay in np.r_[0,np.linspace(.02,1.5*crit,160),crit]:
        roots=np.array([-aa-dd]) if delay==0 else -dd+np.array([lambertw(-aa*delay*np.exp(dd*delay),k)/delay for k in range(-12,13)])
        rr=roots[np.argmax(roots.real)]; spectrum.append(dict(scenario=label,alpha=aa,delta=dd,tau=delay,tau_c=crit,max_real=rr.real,imag_abs=abs(rr.imag)))
s=pd.DataFrame(spectrum); s.to_csv(folder/'A15_Characteristic_Spectrum.csv',index=False)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4.5))
for label,g in s.groupby('scenario'):
    g=g.sort_values('tau'); ax.plot(g.tau,g.max_real,label=label); ax.scatter([g.tau_c.iloc[0]],[0],s=30)
ax.axhline(0,color='black',lw=.8); ax.set(xlabel='Construction delay (years)',ylabel='Largest computed real part (1/year)',title='Characteristic roots: first stability crossing'); ax.legend(); fig.tight_layout(); fig.savefig(folder/'A15_Characteristic_Spectrum.png',dpi=160); plt.close(fig)
print(b.to_string(index=False)); print('Mass balance:',net,integrated,balance); print(pd.DataFrame(rows).to_string(index=False)); print('Period scenario:',2*np.pi/np.sqrt(a0*a0-d0*d0)); print('Period baseline:',2*np.pi/np.sqrt(.7**2-.05**2)); print('Completed final checks.')
