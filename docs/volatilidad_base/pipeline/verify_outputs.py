"""Read back every exported value; audit source conservation and return alignment."""
import analyze as a
from fit_full import filter_variance
from summaries import modal_interval
import json,hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def run():
    out=a.ROOT/'results';manifest=pd.read_csv(out/'serie_completa_manifest.csv');audit=json.loads((out/'audit.json').read_text())
    total=0;counts={h:0 for h in a.HORIZONS};previous=None
    for row in manifest.itertuples():
        file=out/'serie_completa'/row.file;tab=pq.read_table(file);source=pq.read_table(out/'series_base'/f'close_{row.month}.parquet')
        assert tab.num_rows==source.num_rows==row.rows
        for column in source.column_names:assert tab[column].equals(source[column]),(row.month,column)
        t=tab['timestamp_utc'].to_numpy()//1000
        assert (np.diff(t)==1).all()
        if previous is not None:assert t[0]==previous+1
        previous=t[-1];total+=len(t)
        for h in a.HORIZONS:
            with np.load(out/f'returns_{row.month}_{h}s.npz') as z:rt=z['t'];expected=z['r']
            r=tab[f'log_return_{h}s'].to_numpy();mask=np.isfinite(r)
            assert np.array_equal(t[mask],rt);np.testing.assert_array_equal(r[mask],expected)
            sig=tab[f'sigma_garch_{h}s'].to_numpy();rho=tab[f'rho_garch_{h}s'].to_numpy();best=tab[f'sigma_selected_{h}s'].to_numpy();phase=tab[f'phase_{h}s'].to_numpy()
            assert np.array_equal(np.isfinite(sig),mask) and np.array_equal(np.isfinite(rho),mask) and np.array_equal(np.isfinite(best),mask)
            assert (sig[mask]>0).all() and (best[mask]>0).all() and (phase[~mask]==0).all()
            fit=json.loads((out/'fits'/f'{row.month}_{h}s.json').read_text());base=next(m for m in fit['models'] if m['model']=='GARCH_normal')
            assert base['accepted'] and np.allclose(rho[mask],base['persistence'],rtol=0,atol=0)
            assert (phase==1).sum()==fit['train_n'] and (phase==2).sum()==fit['test_n']
            expected_sigma=np.sqrt(filter_variance(expected*10000,base['params'],base['initial_variance_bps2']))/10000
            np.testing.assert_allclose(sig[mask],expected_sigma,rtol=1e-6,atol=1e-12)
            counts[h]+=int(mask.sum())
        digest=hashlib.sha256()
        with file.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
        assert digest.hexdigest()==row.sha256 and file.stat().st_size==row.bytes
        print('VERIFIED',row.month,flush=True)
    assert total==audit['rows']==113184000
    for h,n in counts.items():assert n==total//h-1
    partition=pd.read_csv(out/'particion_completa_28d.csv');starts=pd.to_datetime(partition.start_utc,utc=True);ends=pd.to_datetime(partition.end_exclusive_utc,utc=True)
    assert starts.iloc[0]==pd.Timestamp(audit['start_utc']) and ends.iloc[-1]==pd.Timestamp(audit['end_utc'])+pd.Timedelta(seconds=1)
    assert (starts.iloc[1:].reset_index(drop=True)==ends.iloc[:-1].reset_index(drop=True)).all() and ((ends-starts).dt.total_seconds()<=28*86400).all()
    year=pd.read_csv(out/'subset_coverage_by_year.csv')
    cols=[c for c in year if c.startswith('retained_') and any(v in c for v in ('rv','sum_r4'))]
    assert cols and (year[cols]>=.95-1e-10).all().all()
    regimes=pd.read_csv(out/'persistencia_por_regimen.csv');assert len(regimes)==28*4
    assert modal_interval([.9995,1.,1.])['mode_count']==3
    assert modal_interval([.5])['mode_count']==0
    assert modal_interval([.5001,.5002,.7001,.7002])['mode_ties']==2
    a.dump(out/'verification.json',dict(status='passed',rows=total,monthly_files=len(manifest),return_counts=counts,checks=['Every original timestamp and Decimal128 Close equals source extraction','All adjacent seconds and monthly boundaries continuous','Every exported return equals computed clock return','Every reference sigma matches independent full recursion after float32 rounding','Phase labels match training/validation lengths','SHA256 and byte counts match manifest','Complete <=28 day partition covers all source time','At least 95% variation, both semivariations and fourth raw moment per year/horizon','All 28 regimes x four horizons represented','Modal bins handle ties, sparse estimates and unit boundary']))
    print('ALL_OUTPUT_CHECKS_PASSED',flush=True)

if __name__=='__main__':run()
