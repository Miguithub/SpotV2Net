"""Export every source Close row and clock-aligned GARCH series without resampling prices."""
import analyze as a
from fit_full import filter_variance
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json,hashlib,time

OUT=a.ROOT/'results'

def exact_summary(values):
    values=np.asarray(values);unique,counts=np.unique(values,return_counts=True)
    maximum=int(counts.max());modes=unique[counts==maximum]
    return dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values)),mode=float(modes[0]) if len(modes)==1 else np.nan,mode_values_first20=json.dumps(modes[:20].tolist()),mode_count=maximum,mode_ties=len(modes),mode_frequency=maximum/len(values),std=float(np.std(values)),minimum=float(np.min(values)),maximum=float(np.max(values)))

def variances_all(t,r,record,h):
    edges=np.r_[0,np.flatnonzero(np.diff(t)!=h)+1,len(t)];v=np.empty(len(t))
    for lo,hi in zip(edges[:-1],edges[1:]):v[lo:hi]=filter_variance(r[lo:hi]*10000,record['params'],record['initial_variance_bps2'])
    assert np.isfinite(v).all() and (v>0).all()
    return v

def run():
    target=OUT/'serie_completa';target.mkdir(exist_ok=True)
    monthly=[];hourly=[];hourly_vol=[];manifests=[];models=[];windows=[]
    for source in sorted((OUT/'series_base').glob('close_*.parquet')):
        month=source.stem[6:];table=pq.read_table(source);t=table['timestamp_utc'].to_numpy()//1000
        price=table['close'].cast(pa.float64()).to_numpy()
        monthly.append(dict(month=month,variable='Close',horizon=0,**exact_summary(price)))
        prices=pd.DataFrame(dict(hour=t//3600,close=price))
        hour=prices.groupby('hour').close.agg(['first','last','min','max','mean']).reset_index();hourly.append(hour)
        output=table
        for h in a.HORIZONS:
            path=OUT/'fits'/f'{month}_{h}s.json'
            deadline=time.monotonic()+3600
            while not path.exists():
                if time.monotonic()>deadline:raise TimeoutError(f'Missing completed fit: {path}')
                time.sleep(5)
            fit=json.loads(path.read_text(encoding='utf-8'));windows.append({k:v for k,v in fit.items() if k!='models'})
            for m in fit.get('models',[]):
                flat={**{k:v for k,v in fit.items() if k!='models'},**{k:v for k,v in m.items() if k not in ('params','stderr','pvalues','warnings')}}
                for prefix,key in [('param_','params'),('stderr_','stderr'),('pvalue_','pvalues')]:flat.update({prefix+k:v for k,v in m.get(key,{}).items()})
                flat['warnings']=' | '.join(m.get('warnings',[]));models.append(flat)
            baseline=next((m for m in fit.get('models',[]) if m['model']=='GARCH_normal' and m.get('accepted')),None)
            if baseline is None:raise RuntimeError(f'No accepted reference model: {path}')
            selected=next(m for m in fit['models'] if m['model']==fit['selected_model'])
            with np.load(OUT/f'returns_{month}_{h}s.npz') as z:rt=z['t'];r=z['r'];clean=z['clean']
            assert clean.all(),'Flagged data must be handled before complete-series export'
            positions=np.searchsorted(t,rt);assert np.array_equal(t[positions],rt)
            variance=variances_all(rt,r,baseline,h);sigma=np.sqrt(variance)/10000
            best_sigma=sigma if selected['model']==baseline['model'] else np.sqrt(variances_all(rt,r,selected,h))/10000
            ix=a.longest_run(rt,clean,h);split=fit['train_n']
            phase=np.full(len(r),3,dtype=np.int8);phase[ix[:split]]=1;phase[ix[split:]]=2
            arrays={f'log_return_{h}s':r,f'sigma_garch_{h}s':sigma.astype('float32'),f'rho_garch_{h}s':np.full(len(r),baseline['persistence']),f'sigma_selected_{h}s':best_sigma.astype('float32')}
            for name,value in arrays.items():
                full=np.full(len(t),np.nan,dtype=value.dtype);full[positions]=value
                output=output.append_column(name,pa.array(full,mask=np.isnan(full)))
            full_phase=np.zeros(len(t),dtype=np.int8);full_phase[positions]=phase
            output=output.append_column(f'phase_{h}s',pa.array(full_phase))
            monthly.append(dict(month=month,variable='log_return',horizon=h,**exact_summary(r)))
            monthly.append(dict(month=month,variable='sigma_garch',horizon=h,n=len(sigma),mean=float(np.mean(sigma)),median=float(np.median(sigma)),mode=np.nan,mode_count=np.nan,mode_ties=np.nan,mode_frequency=np.nan,std=float(np.std(sigma)),minimum=float(sigma.min()),maximum=float(sigma.max())))
            hv=pd.DataFrame(dict(hour=rt//3600,sigma=sigma,validation=phase==2)).groupby('hour').agg(n=('sigma','size'),sigma_mean=('sigma','mean'),sigma_median=('sigma','median'),sigma_min=('sigma','min'),sigma_max=('sigma','max'),validation_fraction=('validation','mean')).reset_index()
            hv['horizon']=h;hv['month']=month;hv['rho']=baseline['persistence'];hourly_vol.append(hv)
        output=output.replace_schema_metadata({b'timestamp_unit':b'ms',b'timezone':b'UTC',b'price_preservation':b'Close copied unchanged as Decimal128',b'returns':b'nonoverlapping UTC grids; null off-grid or unavailable',b'sigma_units':b'decimal log return; float32 storage',b'phase':b'0 unavailable/off-grid; 1 estimation; 2 held-out validation; 3 other fragment (retrospective)',b'causality':b'Monthly estimation and model selection are retrospective; not causal backtest features'})
        dest=target/f'BTCUSDT_Close_GARCH_{month}.parquet'
        pq.write_table(output,dest,compression='zstd',compression_level=5,row_group_size=131072)
        digest=hashlib.sha256()
        with dest.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
        manifests.append(dict(file=dest.name,month=month,rows=len(t),bytes=dest.stat().st_size,sha256=digest.hexdigest(),start_utc=str(pd.to_datetime(t[0],unit='s',utc=True)),end_utc=str(pd.to_datetime(t[-1],unit='s',utc=True))))
        print('EXPORTED',month,'rows',len(t),'MiB',round(dest.stat().st_size/1024**2,1),flush=True)
    pd.DataFrame(monthly).to_csv(OUT/'estadisticos_mensuales.csv',index=False)
    pd.concat(hourly).to_csv(OUT/'close_hourly.csv',index=False)
    pd.concat(hourly_vol).to_csv(OUT/'garch_volatility_hourly.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'serie_completa_manifest.csv',index=False)
    pd.DataFrame(models).to_csv(OUT/'garch_models.csv',index=False)
    pd.DataFrame(windows).to_csv(OUT/'garch_windows.csv',index=False)

if __name__=='__main__':run()
