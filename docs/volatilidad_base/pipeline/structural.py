"""Exact penalized segmentation of daily log realized variance; exploratory, not causal."""
import analyze as a
import numpy as np
import pandas as pd
import json

def optimal_breaks(y,penalty,min_size=21):
    y=np.asarray(y,float);n=len(y);s=np.r_[0.,np.cumsum(y)];q=np.r_[0.,np.cumsum(y*y)]
    value=np.full(n+1,np.inf);value[0]=-penalty;parent=np.full(n+1,-1,dtype=int)
    for end in range(min_size,n+1):
        starts=np.arange(end-min_size+1)
        costs=value[starts]+q[end]-q[starts]-(s[end]-s[starts])**2/(end-starts)+penalty
        best=int(np.argmin(costs));value[end]=costs[best];parent[end]=best
    breaks=[];end=n
    while parent[end]>0:breaks.append(int(parent[end]));end=int(parent[end])
    return sorted(breaks)

def run(out):
    daily=pd.read_csv(out/'daily.csv');daily=daily[daily['sample']=='original']
    records=[]
    for h,d in daily.groupby('horizon'):
        d=d.sort_values('day');d=d[d.n>=.95*86400/h].copy()
        if not np.all(np.diff(d.day)==1):raise ValueError('Segmentation requires continuous eligible daily grid; gaps must be segmented separately')
        logrv=np.log(np.maximum(d.rv.to_numpy(),1e-24))
        weekday=pd.to_datetime(d.day,unit='D').dt.dayofweek.to_numpy()
        adjusted=logrv-np.array([np.mean(logrv[weekday==k]) for k in weekday])
        delta=np.diff(adjusted);sigma=float(np.median(abs(delta-np.median(delta)))/.67448975/np.sqrt(2))
        base=3*max(sigma**2,1e-8)*np.log(len(d))
        for factor in (.5,1.,2.):
            for i in optimal_breaks(adjusted,base*factor):
                ratio=float(np.exp(np.mean(adjusted[i:min(i+21,len(d))])-np.mean(adjusted[max(0,i-21):i])))
                records.append(dict(horizon=int(h),penalty_factor=factor,penalty=base*factor,cut_utc=str(pd.to_datetime(int(d.day.iloc[i]),unit='D',utc=True)),variance_ratio_21d=ratio))
    breaks=pd.DataFrame(records,columns=['horizon','penalty_factor','penalty','cut_utc','variance_ratio_21d'])
    breaks.to_csv(out/'structural_breaks_sensitivity.csv',index=False)
    base=breaks[breaks.penalty_factor==1].copy();base['day']=base.cut_utc.map(lambda x:int(pd.Timestamp(x).timestamp()//86400))
    clusters=[];used=set()
    for day in sorted(base.day.unique()):
        if int(day) in used:continue
        g=base[(base.day>=day)&(base.day<=day+7)]
        used.update(int(v) for v in g.day)
        if g.horizon.nunique()<3:continue
        median_day=int(np.median(g.day));ratio=float(np.median(g.variance_ratio_21d))
        row=dict(cut_utc=str(pd.to_datetime(median_day,unit='D',utc=True)),horizons=int(g.horizon.nunique()),median_variance_ratio_21d=ratio,strength=abs(np.log(ratio)))
        for factor in (.5,2.):
            dates=pd.to_datetime(breaks[breaks.penalty_factor==factor].cut_utc)
            support=breaks[breaks.penalty_factor==factor].loc[abs((dates-pd.to_datetime(median_day,unit='D',utc=True)).dt.days)<=7,'horizon'].nunique()
            row['support_penalty_'+str(factor)]=int(support)
        clusters.append(row)
    chosen=[]
    for row in sorted(clusters,key=lambda x:-x['strength']):
        if all(abs((pd.Timestamp(row['cut_utc'])-pd.Timestamp(v['cut_utc'])).days)>=21 for v in chosen):chosen.append(row)
    chosen.sort(key=lambda x:x['cut_utc'])
    pd.DataFrame(chosen,columns=['cut_utc','horizons','median_variance_ratio_21d','strength','support_penalty_0.5','support_penalty_2.0']).to_csv(out/'structural_consensus.csv',index=False)
    audit=json.loads((out/'audit.json').read_text());start=pd.Timestamp(audit['start_utc']);end=pd.Timestamp(audit['end_utc'])+pd.Timedelta(seconds=1)
    edges=[start,*[pd.Timestamp(v['cut_utc']) for v in chosen],end]
    segments=[];parts=[]
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:]),1):
        one=daily[(daily.horizon==1)&(daily.day>=lo.timestamp()/86400)&(daily.day<hi.timestamp()/86400)]
        segments.append(dict(regime=f'R{i:02d}',start_utc=str(lo),end_exclusive_utc=str(hi),days=(hi-lo).days,n_returns=int(one.n.sum()),up_days=int((one.sum_r>0).sum()),down_days=int((one.sum_r<0).sum()),rv=float(one.rv.sum())))
        span=int((hi-lo).days);count=max(1,int(np.ceil(span/28)))
        sub=[lo+pd.Timedelta(days=k*span//count) for k in range(count+1)]
        for left,right in zip(sub[:-1],sub[1:]):parts.append(dict(regime=f'R{i:02d}',start_utc=str(left),end_exclusive_utc=str(right),context_start_utc=str(max(start,left-pd.Timedelta(seconds=15))),retained_fraction_union=1.))
    pd.DataFrame(segments).to_csv(out/'tramos_estructura_varianza.csv',index=False)
    pd.DataFrame(parts).to_csv(out/'particion_completa_28d.csv',index=False)
    tests=pd.read_csv(out/'stability.csv');t=tests[tests.window_days==30].copy()
    rows=[]
    for date,g in t.groupby('cut_utc'):
        v=int((g.vol_hac_p_holm<.05).sum());m=int((g.mean_hac_p_holm<.05).sum())
        if max(v,m)>=3:rows.append(dict(cut_utc=date,variance_rejected_horizons=v,mean_rejected_horizons=m,median_variance_ratio=float(g.variance_ratio.median()),largest_adjusted_variance_p=float(g.vol_hac_p_holm.max())))
    pd.DataFrame(rows,columns=['cut_utc','variance_rejected_horizons','mean_rejected_horizons','median_variance_ratio','largest_adjusted_variance_p']).to_csv(out/'quiebres_chow_robustos.csv',index=False)
    print('STRUCTURAL',len(chosen),'consensus breaks;',len(segments),'regimes;',len(parts),'complete-file cuts',flush=True)

if __name__=='__main__':run(a.ROOT/'results')
