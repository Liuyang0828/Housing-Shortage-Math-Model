from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
p = ROOT/'Math636_Housing_Data'/'A03_National_Annual.csv'
if not p.exists(): p = Path.home()/'Downloads'/'Math636_Housing_Data'/'A03_National_Annual.csv'
out = p.parent
# Snapshot from teammate's data/housing_annual.csv and data/census_annual.csv
construction = pd.DataFrame([
(2006,1811916.6666666667,1989000,6.3),(2007,1341833.3333333333,1513833.3333333333,6.5),(2008,900000,1126833.3333333333,6.8),(2009,554000,795500,6.6),(2010,585500,653750,5.8),(2011,611916.6666666666,584583.3333333334,5.4),(2012,783750,641416.6666666666,4.9),(2013,928166.6666666666,763166.6666666666,5.0),(2014,1000250,882666.6666666667,5.4),(2015,1106750,965250,5.5),(2016,1177083.3333333333,1060500,5.8),(2017,1204666.6666666667,1151833.3333333333,5.7),(2018,1246833.3333333333,1190000,5.9),(2019,1291500,1259666.6666666667,6.1),(2020,1394333.3333333333,1283750,5.9),(2021,1603333.3333333333,1340416.6666666667,6.5),(2022,1550250,1387416.6666666667,7.6),(2023,1420916.6666666667,1450083.3333333333,7.5),(2024,1370000,1623083.3333333333,6.3)],columns=['YEAR','STARTS','COMPLETIONS','DELAY_MONTHS'])
d = pd.read_csv(p).merge(construction,on='YEAR',validate='one_to_one').sort_values('YEAR')
assert len(d)==18
assert np.allclose(d.HOUSING_STOCK,d.OCCUPIED_UNITS+d.VACANT_UNITS)
d.to_csv(out/'A07_Merged.csv',index=False)
# Fixed delay, annual point-proxy diagnostic; no extrapolation or interpolation across missing 2020.
tau=6.1/12
z=d.copy(); z['PREV_YEAR']=z.YEAR.shift(); z['F_LAG']=(1-tau)*z.EXTRA_FAMILIES+tau*z.EXTRA_FAMILIES.shift(); z['V_LAG']=(1-tau)*z.VACANT_AVAILABLE+tau*z.VACANT_AVAILABLE.shift(); z=z[z.YEAR-z.PREV_YEAR==1].copy()
y=z.COMPLETIONS.to_numpy()/1e6
rows=[]; preds=[]
for q in [0.25,0.5,0.75,1.0]:
 x=np.maximum(q*z.F_LAG.to_numpy()-z.V_LAG.to_numpy(),0)/1e6
 alpha=np.dot(x,y)/np.dot(x,x) if np.dot(x,x)>0 else np.nan
 pred=x*alpha if np.isfinite(alpha) else np.zeros_like(x)
 sse=np.sum((y-pred)**2)
 rows.append(dict(q=q,alpha=alpha,rmse_m=np.sqrt(sse/len(y)),r2=1-sse/np.sum((y-y.mean())**2),zero_years=int(np.sum(x==0)),n=len(y)))
 preds.append(pd.DataFrame({'YEAR':z.YEAR,'q':q,'observed_m':y,'predicted_m':pred,'lag_gap_m':x}))
r=pd.DataFrame(rows); r.to_csv(out/'A08_Flow_Test.csv',index=False); pred=pd.concat(preds); pred.to_csv(out/'A08_Flow_Predictions.csv',index=False)
# Stock-flow accounting: diagnostic residual, not identified depreciation.
z['NET_STOCK_CHANGE']=z.HOUSING_STOCK-d.HOUSING_STOCK.shift().loc[z.index]; z['IMPLIED_LOSS']=z.COMPLETIONS-z.NET_STOCK_CHANGE; z['IMPLIED_RATE']=z.IMPLIED_LOSS/d.HOUSING_STOCK.shift().loc[z.index]; z[['YEAR','NET_STOCK_CHANGE','COMPLETIONS','IMPLIED_LOSS','IMPLIED_RATE']].to_csv(out/'A08_Stock_Flow.csv',index=False)
fig,ax=plt.subplots(figsize=(10,5)); ax.plot(z.YEAR,y,'ko-',label='Observed completions');
for q,g in pred.groupby('q'): ax.plot(g.YEAR,g.predicted_m,'o--',label=f'q={q:g}')
ax.set(xlabel='Year (2020 and 2021 omitted from lag test)',ylabel='Million units/year',title='Original construction response: conditional fit'); ax.legend(); fig.tight_layout(); fig.savefig(out/'A08_Flow_Test.png',dpi=160); plt.close(fig)
print(r.to_string(index=False)); print('mean-only RMSE',np.std(y)); print(z[['YEAR','IMPLIED_LOSS','IMPLIED_RATE']].to_string(index=False)); print('saved',out)
