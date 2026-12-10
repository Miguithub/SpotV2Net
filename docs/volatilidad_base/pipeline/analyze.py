"""Close-only, streaming multi-horizon audit. All time boundaries are UTC.

Uses non-overlapping clock-aligned returns, never joins across missing timestamps.
`original` excludes any horizon touching an imputed Close, including interior points.
Intermediate monthly NPZ files retain individual returns for reproducible estimation.
"""
from pathlib import Path
import sys, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.quant_deps'))
import argparse, json, time, warnings
import importlib.metadata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from scipy import stats
from scipy.signal import lfilter
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf, q_stat
from arch import arch_model
import normalized_optimizer
normalized_optimizer.install()

HORIZONS = (1, 5, 10, 15)

def dump(path, obj):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2, default=str, allow_nan=True), encoding='utf-8')
    temporary.replace(path)

def clock_returns(t, p, imp, h):
    """Input timestamps seconds, prices, boolean Close imputation flag."""
    ix = np.flatnonzero(t % h == 0)
    if len(ix) < 2:
        return np.array([], dtype=np.int64), np.array([]), np.array([], dtype=bool)
    a, b = ix[:-1], ix[1:]
    ok = (t[b]-t[a] == h) & (b-a == h)
    ok &= (p[a] > 0) & (p[b] > 0) & np.isfinite(p[a]) & np.isfinite(p[b])
    bad = imp | ~np.isfinite(p) | (p <= 0)
    cs = np.r_[0, np.cumsum(bad)]
    clean = cs[b+1]-cs[a] == 0
    return t[b[ok]], np.log(p[b[ok]])-np.log(p[a[ok]]), clean[ok]

def prepare(source, out):
    out.mkdir(exist_ok=True, parents=True)
    pf = pq.ParquetFile(source)
    meta = {k.decode():v.decode(errors='replace') for k,v in (pf.schema_arrow.metadata or {}).items()}
    names = pf.schema_arrow.names
    close = next(n for n in names if n.lower() == 'close')
    ts = 'timestamp_utc' if 'timestamp_utc' in names else next(n for n in names if 'timestamp' in n.lower())
    cols = [ts,close] + [n for n in ('imputed_mask','was_imputed','available_at_utc','close_timestamp_utc') if n in names]
    mask_cols = json.loads(meta.get('imputed_mask_columns','[]'))
    bit = mask_cols.index(close) if close in mask_cols else None
    audit = dict(source=str(source), bytes=source.stat().st_size, rows=pf.metadata.num_rows,
                 versions={name:importlib.metadata.version(name) for name in ('numpy','pandas','pyarrow','scipy','arch','statsmodels')},
                 row_groups=pf.num_row_groups, schema=str(pf.schema_arrow), metadata=meta,
                 invalid_close=0, imputed_close=0, gaps=0, duplicates_or_reversed=0,
                 mask_precision='Close' if bit is not None else 'row-level' if 'was_imputed' in cols else 'unknown')
    dump(out/'source_schema.json',{'rows':pf.metadata.num_rows,'columns':names,'metadata':meta,'schema':str(pf.schema_arrow)})
    print('SOURCE',pf.metadata.num_rows,'rows;',pf.num_row_groups,'row groups; imputation provenance:',audit['mask_precision'],flush=True)
    carry = None
    buffers = {h:[] for h in HORIZONS}
    hourly=[]
    current_month=None
    last_t=None
    gap_records=[];reuse=[];price_writer=None;price_month=None
    (out/'series_base').mkdir(exist_ok=True)
    def flush(month):
        if month is None: return
        for h, parts in buffers.items():
            if not parts: continue
            tt=np.concatenate([x[0] for x in parts]); rr=np.concatenate([x[1] for x in parts]); cc=np.concatenate([x[2] for x in parts])
            np.savez(out/f'returns_{month}_{h}s.npz', t=tt, r=rr, clean=cc)
            previous=ROOT.parent/'quant_close_analysis'/'results'/f'returns_{month}_{h}s.npz'
            equal=False;max_difference=None;zero_disagreements=None;matching_times=False
            if previous.exists():
                with np.load(previous) as old:
                    matching_times=bool(np.array_equal(old['t'],tt))
                    equal=bool(matching_times and np.array_equal(old['r'],rr) and np.array_equal(old['clean'],cc) and cc.all())
                    if matching_times:
                        max_difference=float(np.max(np.abs(old['r']-rr)))
                        zero_disagreements=int(np.sum((old['r']==0)!=(rr==0)))
            reuse.append(dict(month=month,horizon=h,identical_garch_inputs=equal,matching_times=matching_times,max_abs_return_difference=max_difference,zero_disagreements=zero_disagreements,n=len(tt)))
            for label, sel in [('original',cc)]:
                d=pd.DataFrame({'hour':tt[sel]//3600,'r':rr[sel]})
                d['r2']=d.r**2; d['r3']=d.r**3; d['r4']=d.r**4
                d['rv_up']=np.where(d.r>0,d.r2,0);d['rv_down']=np.where(d.r<0,d.r2,0)
                d['pos']=d.r>0; d['neg']=d.r<0; d['zero']=d.r==0
                s=d.groupby('hour').agg(n=('r','size'),sum_r=('r','sum'),rv=('r2','sum'),rv_up=('rv_up','sum'),rv_down=('rv_down','sum'),sum_r3=('r3','sum'),sum_r4=('r4','sum'),pos=('pos','sum'),neg=('neg','sum'),zero=('zero','sum'),min_r=('r','min'),max_r=('r','max')).reset_index()
                s['horizon']=h; s['sample']=label; hourly.append(s)
            parts.clear()
        print('PREPARED',month,flush=True)
    for j,batch in enumerate(pf.iter_batches(batch_size=524288, columns=cols)):
        d=batch.to_pandas()
        raw=d[ts]
        if pd.api.types.is_datetime64_any_dtype(raw):
            t=raw.to_numpy(dtype='datetime64[s]').astype('int64')
        else:
            vals=raw.to_numpy(dtype=np.int64)
            unit=meta.get('timestamp_unit','ms' if vals[0]>10**11 else 's')
            t=vals//({'ms':1000,'us':1000000,'ns':1000000000,'s':1}[unit])
        p=d[close].to_numpy(dtype=float)
        imp=((d.imputed_mask.to_numpy().astype(np.uint64)&(1<<bit))!=0) if bit is not None else d.was_imputed.to_numpy(bool) if 'was_imputed' in d else np.zeros(len(d),bool)
        diff=np.diff(t if last_t is None else np.r_[last_t,t])
        sequence=t if last_t is None else np.r_[last_t,t]
        for gi in np.flatnonzero(diff>1):gap_records.append(dict(previous_second=int(sequence[gi]),next_second=int(sequence[gi+1]),missing_seconds=int(diff[gi]-1)))
        audit['duplicates_or_reversed']+=int((diff<=0).sum()); audit['gaps']+=int((diff>1).sum())
        if audit['duplicates_or_reversed']: raise ValueError('Source timestamps are not strictly increasing; no silent sorting/deduplication.')
        audit['invalid_close']+=int((~np.isfinite(p)|(p<=0)).sum()); audit['imputed_close']+=int(imp.sum())
        if last_t is None: audit['start_utc']=str(pd.to_datetime(t[0],unit='s',utc=True))
        last_t=int(t[-1]); audit['end_utc']=str(pd.to_datetime(last_t,unit='s',utc=True))
        # Preserve every source Close in Decimal128; price/availability labels are not shifted.
        batch_months=pd.to_datetime(t,unit='s').to_period('M').astype(str).to_numpy()
        keep_columns=[n for n in (ts,'close_timestamp_utc','available_at_utc',close) if n in cols]
        source_table=pa.Table.from_batches([batch]).select(keep_columns)
        for month in np.unique(batch_months):
            piece=source_table.take(pa.array(np.flatnonzero(batch_months==month)))
            if price_month!=month:
                if price_writer is not None:price_writer.close()
                price_writer=pq.ParquetWriter(out/'series_base'/f'close_{month}.parquet',piece.schema,compression='zstd')
                price_month=month
            price_writer.write_table(piece)
        if carry is not None:
            t=np.r_[carry[0],t];p=np.r_[carry[1],p];imp=np.r_[carry[2],imp]
        new_start = t[0] if carry is None else carry[0][-1]+1
        returns={h:clock_returns(t,p,imp,h) for h in HORIZONS}
        months=pd.to_datetime(t[t>=new_start],unit='s').to_period('M').astype(str).unique()
        for month in months:
            if month!=current_month: flush(current_month);current_month=month
            lo=pd.Timestamp(month).value//10**9; hi=(pd.Timestamp(month)+pd.offsets.MonthBegin()).value//10**9
            for h,(tt,rr,cc) in returns.items():
                sel=(tt>=max(lo,new_start))&(tt<hi)
                if sel.any(): buffers[h].append((tt[sel],rr[sel],cc[sel]))
        carry=(t[-16:].copy(),p[-16:].copy(),imp[-16:].copy())
    flush(current_month)
    if price_writer is not None:price_writer.close()
    pd.DataFrame(gap_records,columns=['previous_second','next_second','missing_seconds']).to_csv(out/'gaps.csv',index=False)
    pd.DataFrame(reuse).to_csv(out/'input_identity.csv',index=False)
    audit['missing_seconds']=int(sum(v['missing_seconds'] for v in gap_records))
    audit['imputation_provenance']='No source flags: original is an operational label, not external verification' if bit is None and 'was_imputed' not in cols else audit['mask_precision']
    pd.concat(hourly,ignore_index=True).to_csv(out/'hourly.csv',index=False)
    dump(out/'audit.json',audit)

def longest_run(t, clean, h):
    ix=np.flatnonzero(clean)
    if not len(ix): return ix
    cuts=np.r_[0,np.flatnonzero(np.diff(t[ix])!=h)+1,len(ix)]
    k=np.argmax(np.diff(cuts))
    return ix[cuts[k]:cuts[k+1]]

def time_grid_hac(fitted, hours, start_hour, end_hour, maxlags=24):
    """Newey-West scores on the actual hourly grid; missing hours are not compressed."""
    x=np.asarray(fitted.model.exog,dtype=float)
    weights=np.asarray(getattr(fitted.model,'weights',np.ones(len(hours))),dtype=float)
    scores=x*(weights*np.asarray(fitted.resid,dtype=float))[:,None]
    grid=np.zeros((int(end_hour-start_hour),x.shape[1]))
    grid[np.asarray(hours,dtype=np.int64)-int(start_hour)]=scores
    meat=grid.T@grid
    for lag in range(1,min(maxlags,len(grid)-1)+1):
        cross=grid[lag:].T@grid[:-lag]
        meat+=(1-lag/(maxlags+1))*(cross+cross.T)
    bread=np.asarray(fitted.normalized_cov_params,dtype=float)
    covariance=bread@meat@bread
    return np.sqrt(np.maximum(0,np.diag(covariance)))

def stability(out):
    hours=pd.read_csv(out/'hourly.csv')
    summaries=[];tests=[];daily=[]
    for (h,sample),d in hours.groupby(['horizon','sample']):
        d=d.sort_values('hour');n=d.n.sum();mu=d.sum_r.sum()/n;second=d.rv.sum()/n
        variance=max(0,second-mu**2);third=d.sum_r3.sum()/n;fourth=d.sum_r4.sum()/n
        skew=(third-3*mu*second+2*mu**3)/variance**1.5 if variance>0 else np.nan
        kurt=(fourth-4*mu*third+6*mu**2*second-3*mu**4)/variance**2-3 if variance>0 else np.nan
        summaries.append(dict(horizon=h,sample=sample,n=n,mean=mu,std=np.sqrt(variance),skewness=skew,excess_kurtosis=kurt,rv=d.rv.sum(),rv_up=d.rv_up.sum(),rv_down=d.rv_down.sum(),zero_fraction=d.zero.sum()/n,positive_fraction=d.pos.sum()/n,negative_fraction=d.neg.sum()/n,min_return=d.min_r.min(),max_return=d.max_r.max()))
        d['day']=d.hour//24
        day=d.groupby('day')[['n','sum_r','rv','rv_up','rv_down','sum_r4','pos','neg','zero']].sum().reset_index();day['horizon']=h;day['sample']=sample;daily.append(day)
        # Predefined calendar week boundaries; windows in elapsed days, no selected breaks.
        for days in (7,30,90):
            first=int(d.hour.min()//24)+days;last=int(d.hour.max()//24)-days
            for cut in range(first+(4-first)%7,last+1,7):
                w=d[(d.hour>=(cut-days)*24)&(d.hour<(cut+days)*24)].copy()
                # Require >=95% clock coverage, including original-only exclusions.
                coverage=w.n.sum()/(2*days*86400/h)
                if coverage<.95: continue
                post=(w.hour.to_numpy()>=cut*24).astype(float)
                if min(post.sum(),(1-post).sum())<24:continue
                pre=w[post==0];after=w[post==1]
                # Exact classical Chow for intercept-only return equation via sufficient stats.
                def rss(v):return v.rv.sum()-v.sum_r.sum()**2/v.n.sum()
                rss_u=rss(pre)+rss(after)
                reduction=(pre.n.sum()*after.n.sum()/w.n.sum())*(pre.sum_r.sum()/pre.n.sum()-after.sum_r.sum()/after.n.sum())**2
                f=reduction/(rss_u/(w.n.sum()-2)) if rss_u>0 else np.nan
                # Hourly return means weighted by n; HAC handles within-hour aggregation and serial dependence.
                x=sm.add_constant(post);meanfit=sm.WLS(w.sum_r/w.n,x,weights=w.n).fit()
                mean_se=time_grid_hac(meanfit,w.hour,(cut-days)*24,(cut+days)*24)[1]
                mean_hac_p=2*stats.norm.sf(abs(float(meanfit.params.iloc[1])/mean_se)) if mean_se>0 else np.nan
                # Log mean squared return per hour: volatility break, distinct from mean Chow.
                lv=np.log(np.maximum(w.rv/w.n,1e-24));vfit=sm.OLS(lv,x).fit()
                vol_rss_u=float(np.sum(vfit.resid**2));vol_rss_r=float(np.sum((lv-lv.mean())**2))
                vol_chow_f=max(0,(vol_rss_r-vol_rss_u)/(vol_rss_u/(len(w)-2))) if vol_rss_u>0 else np.nan
                beta=float(vfit.params.iloc[1]);se=time_grid_hac(vfit,w.hour,(cut-days)*24,(cut+days)*24)[1]
                vol_hac_p=2*stats.norm.sf(abs(beta/se)) if se>0 else np.nan
                ci=beta+np.array([-1,1])*stats.norm.ppf(.975)*se;ratio=np.exp(beta);ratio_ci=np.exp(ci)
                equivalence_p=max(stats.norm.sf((beta-np.log(.8))/se),stats.norm.cdf((beta-np.log(1.25))/se)) if se>0 else np.nan
                tests.append(dict(horizon=h,sample=sample,window_days=days,cut_utc=str(pd.to_datetime(cut,unit='D',utc=True)),coverage=coverage,chow_f=max(0,f),chow_p=stats.f.sf(max(0,f),1,w.n.sum()-2),vol_chow_f=vol_chow_f,vol_chow_p=stats.f.sf(vol_chow_f,1,len(w)-2),mean_hac_p=mean_hac_p,vol_hac_p=vol_hac_p,equivalence_p=equivalence_p,variance_ratio=ratio,variance_ratio_low=ratio_ci[0],variance_ratio_high=ratio_ci[1],equivalent_20pct_pointwise=bool(se>0 and ratio_ci[0]>.8 and ratio_ci[1]<1.25)))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.concat(daily).to_csv(out/'daily.csv',index=False)
    test=pd.DataFrame(tests)
    if len(test):
        for p in ('chow_p','vol_chow_p','mean_hac_p','vol_hac_p','equivalence_p'):
            finite=np.isfinite(test[p]);test[p+'_holm']=np.nan
            if finite.any():test.loc[finite,p+'_holm']=multipletests(test.loc[finite,p],method='holm')[1]
        test.to_csv(out/'stability.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','stability']);ap.add_argument('--source',type=Path);ap.add_argument('--out',type=Path,default=ROOT/'results');ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if a.stage=='prepare': prepare(a.source,a.out)
    elif a.stage=='stability':stability(a.out)
