"""Exact descriptive statistics within variance regimes; no random subsampling."""
import analyze as a
from export_series import exact_summary
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def run():
    out=a.ROOT/'results';regimes=pd.read_csv(out/'tramos_estructura_varianza.csv');rows=[]
    sources=sorted((out/'series_base').glob('close_*.parquet'))
    for reg in regimes.itertuples():
        start=pd.Timestamp(reg.start_utc);end=pd.Timestamp(reg.end_exclusive_utc)
        lo=int(start.timestamp());hi=int(end.timestamp());parts={h:[] for h in [0,*a.HORIZONS]}
        for file in sources:
            month=file.stem[6:];ms=pd.Timestamp(month,tz='UTC');me=ms+pd.offsets.MonthBegin()
            if me<=start or ms>=end:continue
            tab=pq.read_table(file,columns=['timestamp_utc','close']);t=tab['timestamp_utc'].to_numpy()//1000
            price=tab['close'].cast(pa.float64()).to_numpy();parts[0].append(price[(t>=lo)&(t<hi)])
            for h in a.HORIZONS:
                with np.load(out/f'returns_{month}_{h}s.npz') as z:
                    mask=(z['t']>=lo)&(z['t']<hi);parts[h].append(z['r'][mask])
        for h,chunks in parts.items():
            x=np.concatenate(chunks)
            rows.append(dict(regime=reg.regime,start_utc=reg.start_utc,end_exclusive_utc=reg.end_exclusive_utc,variable='Close' if h==0 else 'log_return',horizon=h,zero_fraction=float(np.mean(x==0)),**exact_summary(x)))
        print('REGIME_STATS',reg.regime,flush=True)
    pd.DataFrame(rows).to_csv(out/'estadisticos_por_tramo.csv',index=False)

if __name__=='__main__':run()
