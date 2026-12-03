from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(path,out):
    out.mkdir(parents=True,exist_ok=True)
    years=set(range(2006,2025))-{2020}
    states={1,2,4,5,6,8,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,44,45,46,47,48,49,50,51,53,54,55,56}
    cols=['YEAR','SAMPLE','SERIAL','STATEFIP','GQ','HHWT','VACANCY','NFAMS','NSUBFAM']
    parts=[]; audits=[]; total=0; valid=0; prev=None
    for j,c in enumerate(pd.read_csv(path,usecols=cols,chunksize=250000),1):
        total+=len(c)
        assert not c.isna().any().any()
        key=c.SAMPLE.astype('int64')*100000000+c.SERIAL
        assert key.is_monotonic_increasing and key.is_unique and (prev is None or key.iloc[0]>prev), 'Duplicate or unsorted records'
        prev=key.iloc[-1]
        audits.append(c.groupby(['YEAR','GQ','VACANCY']).agg(SAMPLE_RECORDS=('SERIAL','size'),WEIGHTED_COUNT=('HHWT','sum')))
        assert set(c.YEAR)<=years and set(c.STATEFIP)<=states
        c=c[c.GQ.isin([0,1,2])].copy(); valid+=len(c)
        o=c.GQ.isin([1,2]); v=c.GQ.eq(0); w=c.HHWT
        assert (w>0).all() and np.isfinite(w).all(), 'Invalid housing weights'
        assert (c.loc[o,'NFAMS']>=1).all() and (c.loc[v,'NFAMS']==0).all()
        assert (c.loc[v,'VACANCY']!=0).all() and (c.loc[o,'VACANCY']==0).all()
        a=pd.DataFrame({'YEAR':c.YEAR,'STATEFIP':c.STATEFIP,'HOUSING_STOCK':w,'OCCUPIED_UNITS':w*o,'VACANT_UNITS':w*v,'EXTRA_FAMILIES':w*o*(c.NFAMS-1).clip(lower=0),'SUBFAMILIES':w*o*c.NSUBFAM,'MULTIFAMILY_HOUSEHOLDS':w*o*c.NFAMS.gt(1),'VACANT_FOR_RENT':w*v*c.VACANCY.eq(1),'VACANT_FOR_SALE':w*v*c.VACANCY.eq(2),'OTHER_VACANT':w*v*~c.VACANCY.isin([1,2]),'SAMPLE_RECORDS':1})
        parts.append(a.groupby(['YEAR','STATEFIP']).sum())
        if j%20==0: print(f'{total:,} records processed',flush=True)
    s=pd.concat(parts).groupby(level=[0,1]).sum().reset_index(); n=s.groupby('YEAR').sum(numeric_only=True).drop(columns='STATEFIP').reset_index()
    assert set(n.YEAR)==years and s.groupby('YEAR').STATEFIP.nunique().eq(51).all()
    for d in [s,n]:
        d['VACANT_AVAILABLE']=d.VACANT_FOR_RENT+d.VACANT_FOR_SALE
        assert np.allclose(d.HOUSING_STOCK,d.OCCUPIED_UNITS+d.VACANT_UNITS,rtol=0,atol=.01)
        assert np.allclose(d.VACANT_UNITS,d.VACANT_AVAILABLE+d.OTHER_VACANT,rtol=0,atol=.01)
    audit=pd.concat(audits).groupby(level=[0,1,2]).sum().reset_index()
    audit.to_csv(out/'A02_Data_Audit.csv',index=False); s.to_csv(out/'A03_State_Annual.csv',index=False); n.to_csv(out/'A03_National_Annual.csv',index=False)
    scenarios=[]
    for q in [.25,.5,.75,1.]:
        d=n.copy(); d['Q']=q; d['POTENTIAL_DEMAND']=q*d.EXTRA_FAMILIES; d['RESIDENTIAL_DEMAND']=d.OCCUPIED_UNITS+d.POTENTIAL_DEMAND; d['TARGET_DEMAND']=d.RESIDENTIAL_DEMAND+d.OTHER_VACANT; d['SIGNED_GAP']=d.TARGET_DEMAND-d.HOUSING_STOCK; d['HOUSING_SHORTAGE']=d.SIGNED_GAP.clip(lower=0); d['HOUSING_SURPLUS']=(-d.SIGNED_GAP).clip(lower=0)
        assert np.allclose(d.SIGNED_GAP,q*d.EXTRA_FAMILIES-d.VACANT_AVAILABLE,rtol=0,atol=.01)
        scenarios.append(d)
    sc=pd.concat(scenarios,ignore_index=True); sc.to_csv(out/'A04_Demand_Scenarios.csv',index=False)
    n.assign(BREAK_EVEN_Q=n.VACANT_AVAILABLE/n.EXTRA_FAMILIES).to_csv(out/'A04_BreakEven.csv',index=False)
    for kind in ['components','sensitivity','demand']:
        fig,ax=plt.subplots(figsize=(10,5)); p=n.set_index('YEAR').reindex(range(2006,2025))
        if kind=='components':
            for c,l in [('EXTRA_FAMILIES','Extra family units'),('VACANT_AVAILABLE','Available vacant units'),('SUBFAMILIES','Subfamilies (separate measure)')]: ax.plot(p.index,p[c]/1e6,marker='o',label=l)
        elif kind=='sensitivity':
            for q,d in sc.groupby('Q'):
                p=d.set_index('YEAR').reindex(range(2006,2025)); ax.plot(p.index,p.SIGNED_GAP/1e6,marker='o',label=f'q = {q:g}')
            ax.axhline(0,linestyle='--',color='black')
        else:
            p=sc[sc.Q==1].set_index('YEAR').reindex(range(2006,2025)); ax.plot(p.index,p.TARGET_DEMAND/1e6,marker='o',label='Target demand (q=1)'); ax.plot(p.index,p.HOUSING_STOCK/1e6,marker='o',label='Housing stock')
        ax.set(xlabel='Year',ylabel='Million units',title={'components':'Potential housing demand and available supply','sensitivity':'Signed housing gap: conversion scenarios','demand':'Target demand and housing stock'}[kind]); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'A04_{kind}.png',dpi=180); plt.close(fig)
    print(f'Total rows: {total:,}; housing rows: {valid:,}; excluded: {total-valid:,}; national: {len(n)}; state-year: {len(s)}')
    print(n[['YEAR','HOUSING_STOCK','OCCUPIED_UNITS','EXTRA_FAMILIES','VACANT_AVAILABLE']].to_string(index=False))
    print(sc.pivot(index='YEAR',columns='Q',values='SIGNED_GAP').to_string())
    print('All validation checks passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path.home()/'Downloads'/'usa_00001.csv.gz'); p.add_argument('--out',type=Path,default=Path.home()/'Downloads'/'Math636_Housing_Data'); a=p.parse_args(); main(a.input,a.out)
