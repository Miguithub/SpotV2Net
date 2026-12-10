from pathlib import Path
import tempfile
import unittest
import analyze as a
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

class ClockTests(unittest.TestCase):
    def test_hac_calendar(self):
        rng=np.random.default_rng(91);n=300
        x=a.sm.add_constant(rng.normal(size=n));y=rng.normal(size=n);weights=rng.uniform(1,5,n)
        fit=a.sm.WLS(y,x,weights=weights).fit()
        reference=fit.get_robustcov_results(cov_type='HAC',maxlags=24,use_correction=False).bse
        np.testing.assert_allclose(a.time_grid_hac(fit,np.arange(n),0,n),reference,rtol=1e-10)
        # With two-hour spacing and a one-hour bandwidth, no lagged score pairs exist.
        reference_white=fit.get_robustcov_results(cov_type='HC0').bse
        np.testing.assert_allclose(a.time_grid_hac(fit,np.arange(n)*2,0,n*2,maxlags=1),reference_white,rtol=1e-10)

    def test_interior_imputation_and_missing_second(self):
        t=np.arange(31,dtype='int64');p=np.exp(t*.001);mask=np.zeros(31,bool);mask[7]=True
        tt,r,clean=a.clock_returns(t,p,mask,5)
        np.testing.assert_allclose(r,.005)
        self.assertEqual(tt.tolist(),[5,10,15,20,25,30])
        self.assertEqual(clean.tolist(),[True,False,True,True,True,True])
        keep=t!=17
        tt,_,_=a.clock_returns(t[keep],p[keep],mask[keep],5)
        self.assertNotIn(20,tt)

    def test_stream_month_and_batch_boundaries(self):
        with tempfile.TemporaryDirectory(dir=a.ROOT) as tmp:
            tmp=Path(tmp);n=524288+160
            start=int(pd.Timestamp('2024-01-31T23:59:00Z').timestamp())
            t=np.arange(start,start+n,dtype='int64');p=30000*np.exp(np.sin(np.arange(n)/10)*.001)
            mask=np.zeros(n,dtype=np.uint16);mask[524285:524290]=1
            table=pa.table({'timestamp_utc':t*1000,'close':p,'imputed_mask':mask,'was_imputed':mask>0})
            table=table.replace_schema_metadata({'timestamp_unit':'ms','imputed_mask_columns':'["close"]'})
            source=tmp/'source.parquet';pq.write_table(table,source,row_group_size=100000)
            a.prepare(source,tmp/'out')
            for h in a.HORIZONS:
                parts=[np.load(f) for f in sorted((tmp/'out').glob(f'returns_*_{h}s.npz'))]
                tt=np.concatenate([v['t'] for v in parts]);r=np.concatenate([v['r'] for v in parts]);clean=np.concatenate([v['clean'] for v in parts])
                et,er,ec=a.clock_returns(t,p,mask>0,h)
                np.testing.assert_array_equal(tt,et);np.testing.assert_allclose(r,er);np.testing.assert_array_equal(clean,ec)
                self.assertEqual(len(tt),len(np.unique(tt)))
                for v in parts:v.close()

    def test_known_volatility_break(self):
        with tempfile.TemporaryDirectory(dir=a.ROOT) as tmp:
            out=Path(tmp);rng=np.random.default_rng(42)
            # 220 days, abrupt fourfold variance change at a prespecified weekly boundary.
            hour=np.arange(220*24);cut=109
            variance=np.where(hour<cut*24,1e-8,4e-8)
            n=np.full(len(hour),3600)
            sums=rng.normal(size=len(hour))*np.sqrt(n*variance)
            rv=variance*(rng.chisquare(n-1)+sums**2/(n*variance))
            d=pd.DataFrame(dict(hour=hour,n=n,sum_r=sums,rv=rv,rv_up=rv/2,rv_down=rv/2,sum_r3=0,sum_r4=3*n*variance**2,pos=n//2,neg=n//2,zero=0,min_r=-.001,max_r=.001,horizon=1,sample='original'))
            d.to_csv(out/'hourly.csv',index=False)
            a.stability(out)
            tests=pd.read_csv(out/'stability.csv')
            hit=tests[(tests.cut_utc==str(pd.to_datetime(cut,unit='D',utc=True)))&(tests.window_days==30)].iloc[0]
            self.assertLess(hit.vol_hac_p_holm,.001)
            self.assertTrue(3.8<hit.variance_ratio<4.2)
            self.assertGreater(hit.equivalence_p_holm,.05)

if __name__=='__main__':unittest.main()
