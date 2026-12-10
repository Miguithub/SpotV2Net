"""Fresh monthly estimates, training-only scaling, and full-grid variance filters."""
import analyze as a
import json,time,warnings
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.signal import lfilter
from scipy import stats
from statsmodels.tsa.stattools import acf,q_stat
from concurrent.futures import ProcessPoolExecutor,as_completed

OUT=a.ROOT/'results'
OLD=a.ROOT.parent/'quant_close_analysis'/'results'

def valid_parameters(p):
    alpha=p['alpha[1]'];beta=p['beta[1]'];gamma=p.get('gamma[1]',0)
    return p['omega']>0 and min(alpha,beta,alpha+gamma)>=-1e-7 and alpha+beta+gamma/2<=1+1e-6 and p.get('nu',8)>2

def filter_variance(y,p,initial):
    e=y-p['mu'];beta=p['beta[1]'];gamma=p.get('gamma[1]',0)
    innovation=p['omega']+(p['alpha[1]']+gamma*(e[:-1]<0))*e[:-1]**2
    tail,_=lfilter([1.],[1.,-beta],innovation,zi=[beta*initial])
    return np.r_[initial,tail]

def one(filename):
    file=OUT/filename;month,hpart=file.stem.split('_')[1:];h=int(hpart[:-1])
    folder=OUT/'fits';folder.mkdir(exist_ok=True)
    dest=folder/f'{month}_{h}s.json'
    if dest.exists():return dest.name
    with np.load(file) as data:t=data['t'];r=data['r'];clean=data['clean']
    ix=a.longest_run(t,clean,h);split=int(len(ix)*.8)
    base=dict(month=month,horizon=h,available_n=len(r),fit_n=len(ix),train_n=split,test_n=len(ix)-split)
    if split<8000:a.dump(dest,{**base,'status':'insufficient_contiguous_data'});return dest.name
    y=r[ix]*10000;scale=float(np.std(y[:split]));ys=y/scale
    if not np.isfinite(scale) or scale<=0:raise ValueError('Nonpositive training scale')
    previous=OLD/'fits_normalized'/f'{month}_{h}s_original.json'
    old={};match=False;difference=None;zero_difference=None
    if previous.exists():
        with np.load(OLD/filename) as previous_data:
            if np.array_equal(previous_data['t'],t) and previous_data['clean'].all() and clean.all():
                difference=float(np.max(np.abs(previous_data['r']-r)))
                zero_difference=int(np.sum((previous_data['r']==0)!=(r==0)))
                match=bool(difference<=1e-12 and zero_difference==0)
        if match:old={m['model']:m for m in json.loads(previous.read_text())['models'] if m.get('convergence')==0 and not m.get('numerically_rejected')}
    base.update(warm_start_eligible=match,max_abs_previous_return_difference=difference,zero_disagreements=zero_difference,training_scale_bps=scale,start_utc=str(pd.to_datetime(t[ix[0]],unit='s',utc=True)),end_utc=str(pd.to_datetime(t[ix[-1]],unit='s',utc=True)))
    policy=json.loads((OUT/'model_policy.json').read_text());specs=[('GARCH_normal',0,'normal')]
    if month in policy['diagnostic_months']:specs += [('GARCH_t',0,'t'),('GJR_t',1,'t')]
    records=[];baseline=None
    for name,o,dist in specs:
        started=time.time()
        try:
            model=arch_model(ys,mean='Constant',vol='GARCH',p=1,o=o,q=1,dist=dist,rescale=False)
            starting=None
            source=old.get(name,{}).get('params')
            if source is None and baseline is not None:source={**baseline,'gamma[1]':0.,'nu':8.}
            if source is not None:
                gamma=source.get('gamma[1]',0.) if o else 0.
                alpha=max(1e-7,source['alpha[1]']);gamma=max(-alpha+1e-8,gamma)
                beta=max(1e-7,min(source['beta[1]'],1-alpha-.5*gamma-1e-8))
                starting=[source['mu']/scale,max(1e-8,source['omega']/scale**2),alpha]
                if o:starting.append(gamma)
                starting.append(beta)
                if dist=='t':starting.append(np.clip(source.get('nu',8.),2.06,499.))
            with warnings.catch_warnings(record=True) as caught:
                result=model.fit(last_obs=split,disp='off',starting_values=starting)
            p=result.params.to_dict();p['mu']*=scale;p['omega']*=scale**2
            se=result.std_err.to_dict();se['mu']*=scale;se['omega']*=scale**2
            initial=float(np.asarray(result.conditional_volatility)[0]**2*scale**2)
            variance=filter_variance(y,p,initial)
            if np.any(~np.isfinite(variance)) or np.any(variance<=0):raise ValueError('Invalid conditional variances')
            z=(y[split:]-p['mu'])/np.sqrt(variance[split:])
            rho=p['alpha[1]']+p['beta[1]']+.5*p.get('gamma[1]',0.)
            w=pd.Series(0.,index=result.params.index);w['alpha[1]']=1.;w['beta[1]']=1.
            if o:w['gamma[1]']=.5
            rho_variance=float(w@result.param_cov@w)
            accepted=bool(result.convergence_flag==0 and valid_parameters(p))
            record=dict(model=name,params=p,stderr=se,pvalues=result.pvalues.to_dict(),convergence=int(result.convergence_flag),accepted=accepted,warnings=[str(x.message) for x in caught],persistence=float(rho),persistence_se=float(np.sqrt(rho_variance)) if rho_variance>=0 else None,aic=float(result.aic+2*split*np.log(scale)),bic=float(result.bic+2*split*np.log(scale)),qlike_test=float(np.mean(np.log(variance[split:])+(y[split:]-p['mu'])**2/variance[split:])),initial_variance_bps2=initial,sigma_mean_bps=float(np.mean(np.sqrt(variance))),sigma_median_bps=float(np.median(np.sqrt(variance))),sigma_p95_bps=float(np.quantile(np.sqrt(variance),.95)),z_variance_test=float(np.var(z)),z_excess_kurtosis_test=float(stats.kurtosis(z)),half_life_seconds=float(np.log(.5)/np.log(rho)*h) if 0<rho<1-1e-6 else None,optimizer_iterations=int(result.optimization_result.nit),optimizer_initial_average_objective=float(result.optimization_result.initial_average_objective),optimizer_final_average_objective=float(result.optimization_result.final_average_objective),seconds=time.time()-started)
            for lag in (1,5,10,30):
                record[f'acf_z_{lag}']=float(np.corrcoef(z[:-lag],z[lag:])[0,1]);record[f'acf_z2_{lag}']=float(np.corrcoef(z[:-lag]**2,z[lag:]**2)[0,1])
            for label,v in [('z',z),('z2',z*z)]:record[f'ljungbox_{label}_30_p']=float(q_stat(acf(v,nlags=30,fft=True)[1:],len(v))[1][-1])
            records.append(record)
            if name=='GARCH_normal' and accepted:baseline=p
            print('FIT',month,h,name,'accepted',accepted,'iterations',record['optimizer_iterations'],'seconds',round(record['seconds'],1),flush=True)
        except Exception as error:
            records.append(dict(model=name,accepted=False,error=repr(error)))
            print('FIT_ERROR',month,h,name,repr(error),flush=True)
    candidates=[m for m in records if m.get('accepted') and np.isfinite(m['qlike_test'])]
    selected=min(candidates,key=lambda x:x['qlike_test'])['model'] if candidates else None
    a.dump(dest,{**base,'status':'fitted','candidate_models':[v[0] for v in specs],'selected_model':selected,'models':records})
    return dest.name

def run(workers=6):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one,p.name):p.name for p in sorted(OUT.glob('returns_*.npz'))}
        for future in as_completed(futures):print('DONE',future.result(),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6);args=parser.parse_args();run(args.workers)
