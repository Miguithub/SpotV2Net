"""Retrospective weekly selection with explicit multi-horizon constraints.

Greedy heuristic, not a claim of globally minimal subset. Whole weeks are retained;
at least 95% of RV, upside RV, downside RV and fourth-power sum must survive.
"""
import analyze as a
import numpy as np
import pandas as pd

def recommend(out):
    d=pd.read_csv(out/'daily.csv');d['block']=(d.day-4)//7
    d['year']=pd.to_datetime(d.day,unit='D').dt.year
    original=d[(d.horizon==1)&(d['sample']=='original')].copy()
    original['month']=pd.to_datetime(original.day,unit='D').dt.to_period('M').astype(str)
    monthly=original.groupby('month').rv.sum().reset_index();monthly['year']=monthly.month.str[:4]
    diagnostic_months=set()
    selections=[]
    for year,group in monthly.groupby('year'):
        maximum=group.loc[group.rv.idxmax(),'month']
        typical=group.loc[(group.rv-group.rv.median()).abs().idxmin(),'month']
        diagnostic_months.update([maximum,typical]);selections.append(dict(year=year,maximum_rv_month=maximum,typical_rv_month=typical))
    a.dump(out/'model_policy.json',{'base_model_all_original_windows':'GARCH_normal','diagnostic_months':sorted(diagnostic_months),'filled_diagnostic_months':[],'selection':'maximum and nearest-median 1s monthly RV per calendar year; retrospective sensitivity only','annual_selections':selections})
    hourly=pd.read_csv(out/'hourly.csv')
    audit=__import__('json').loads((out/'audit.json').read_text(encoding='utf-8'))
    source_lo=pd.Timestamp(audit['start_utc']);source_hi=pd.Timestamp(audit['end_utc'])+pd.Timedelta(seconds=1)
    allblocks=np.arange(d.block.min(),d.block.max()+1)
    records=[];coverage=[];annual_coverage=[]
    metrics=['rv','rv_up','rv_down','sum_r4']
    for policy,samples in [('original',['original'])]:
        chosen=d[d['sample'].isin(samples)]
        table=chosen.groupby(['block','horizon','sample','year'])[metrics].sum().unstack(['horizon','sample','year']).reindex(allblocks).fillna(0)
        totals=table.sum();table=table.loc[:,totals>0];totals=totals[totals>0]
        frac=(table/totals).to_numpy();retained=np.ones(len(allblocks),bool);lost=np.zeros(frac.shape[1])
        # Remove low contribution weeks first; preserve every constraint individually.
        order=np.argsort(frac.max(axis=1),kind='stable')
        for i in order:
            if np.all(lost+frac[i]<=.05+1e-12):retained[i]=False;lost+=frac[i]
        selected=set(allblocks[retained]);subset=d[d.block.isin(selected)]
        for (year,h,sample),g in d.groupby(['year','horizon','sample']):
            kept=subset[(subset.year==year)&(subset.horizon==h)&(subset['sample']==sample)]
            item=dict(policy=policy,year=year,horizon=h,sample=sample,retained_n_fraction=kept.n.sum()/g.n.sum())
            for metric in metrics:item['retained_'+metric]=kept[metric].sum()/g[metric].sum() if g[metric].sum()>0 else 1.
            annual_coverage.append(item)
        for (h,sample),g in d.groupby(['horizon','sample']):
            kept=subset[(subset.horizon==h)&(subset['sample']==sample)]
            row=dict(policy=policy,horizon=h,sample=sample,retained_weeks=len(selected),total_weeks=len(allblocks),retained_n_fraction=kept.n.sum()/g.n.sum())
            for metric in metrics:row['retained_'+metric]=kept[metric].sum()/g[metric].sum() if g[metric].sum()>0 else 1.
            variance=g.rv.sum()/g.n.sum()-(g.sum_r.sum()/g.n.sum())**2
            kept_variance=kept.rv.sum()/kept.n.sum()-(kept.sum_r.sum()/kept.n.sum())**2
            row['variance_ratio_subset_to_full']=kept_variance/variance if variance>0 else np.nan
            row['std_ratio_subset_to_full']=np.sqrt(row['variance_ratio_subset_to_full'])
            row['positive_fraction_original']=g.pos.sum()/g.n.sum();row['positive_fraction_subset']=kept.pos.sum()/kept.n.sum()
            coverage.append(row)
        # Keep maximal consecutive runs, but split at <=28 days for manageable datasets.
        indices=allblocks[retained]
        runs=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        for run in runs:
            for start in range(0,len(run),4):
                chunk=run[start:start+4]
                if not len(chunk):continue
                lo=max(pd.to_datetime(int(chunk[0]*7+4),unit='D',utc=True),source_lo)
                hi=min(pd.to_datetime(int((chunk[-1]+1)*7+4),unit='D',utc=True),source_hi)
                x=subset[(subset.block.isin(chunk))&(subset.horizon==1)&(subset['sample']=='original')]
                records.append(dict(policy=policy,start_utc=str(lo),end_exclusive_utc=str(hi),context_start_utc=str(max(lo-pd.Timedelta(seconds=15),source_lo)),calendar_days=(hi-lo).total_seconds()/86400,original_returns=int(x.n.sum()),up_days=int((x.sum_r>0).sum()),down_days=int((x.sum_r<0).sum()),log_return_sum=float(x.sum_r.sum()),rv=float(x.rv.sum()),original_return_coverage=x.n.sum()/max(1,(hi-lo).total_seconds())))
    pd.DataFrame(records).to_csv(out/'recommended_subsets.csv',index=False)
    pd.DataFrame(records).query("policy == 'original'").to_csv(out/'cortes_recomendados.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'subset_coverage.csv',index=False)
    pd.DataFrame(annual_coverage).to_csv(out/'subset_coverage_by_year.csv',index=False)
    # Partition-only option: no observations are discarded.
    starts=pd.date_range(source_lo.normalize().replace(day=1),source_hi,freq='MS')
    edges=sorted(set([source_lo,source_hi]+[v for v in starts if source_lo<v<source_hi]))
    parts=[dict(start_utc=str(lo),end_exclusive_utc=str(hi),context_start_utc=str(max(source_lo,lo-pd.Timedelta(seconds=15))),retained_fraction_union=1.0) for lo,hi in zip(edges[:-1],edges[1:])]
    pd.DataFrame(parts).to_csv(out/'full_partition.csv',index=False)
    tests=pd.read_csv(out/'stability.csv')
    candidates=tests[(tests['sample']=='original')&(tests.window_days==30)&(tests.vol_hac_p_holm<.05)&((tests.variance_ratio>=2)|(tests.variance_ratio<=.5))].copy()
    candidates['direction']=np.sign(np.log(candidates.variance_ratio))
    consensus=candidates.groupby(['cut_utc','direction']).agg(horizons=('horizon','nunique'),median_ratio=('variance_ratio','median'),max_adjusted_p=('vol_hac_p_holm','max')).reset_index()
    consensus=consensus[consensus.horizons>=3].copy();consensus['strength']=abs(np.log(consensus.median_ratio))
    chosen=[]
    for row in consensus.sort_values('strength',ascending=False).to_dict('records'):
        t=pd.Timestamp(row['cut_utc'])
        if all(abs((t-pd.Timestamp(v['cut_utc'])).days)>=28 for v in chosen):chosen.append(row)
    chosen=sorted(chosen,key=lambda r:r['cut_utc'])
    pd.DataFrame(chosen,columns=['cut_utc','direction','horizons','median_ratio','max_adjusted_p','strength']).to_csv(out/'regime_breaks.csv',index=False)
    edges=[source_lo,*[pd.Timestamp(r['cut_utc']) for r in chosen],source_hi]
    regime_parts=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        # Balance calendar-day lengths so the final file is not an avoidably short tail.
        span_days=int((hi-lo)/pd.Timedelta(days=1))
        count=int(np.ceil(span_days/28))
        subedges=[lo+pd.Timedelta(days=int(k*span_days//count)) for k in range(count+1)]
        for left,right in zip(subedges[:-1],subedges[1:]):
            block=d[(d.horizon==1)&(d['sample']=='original')&(d.day>=left.timestamp()/86400)&(d.day<right.timestamp()/86400)]
            regime_parts.append(dict(start_utc=str(left),end_exclusive_utc=str(right),context_start_utc=str(max(source_lo,left-pd.Timedelta(seconds=15))),start_reason='consensus_volatility_break' if any(left==pd.Timestamp(r['cut_utc']) for r in chosen) else 'source_start' if left==source_lo else '28_day_size_limit',up_days=int((block.sum_r>0).sum()),down_days=int((block.sum_r<0).sum()),original_returns=int(block.n.sum()),retained_fraction_union=1.))
    pd.DataFrame(regime_parts).to_csv(out/'full_partition_regimes.csv',index=False)

if __name__=='__main__':recommend(a.ROOT/'results')
