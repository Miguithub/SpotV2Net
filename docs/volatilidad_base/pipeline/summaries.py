"""Separate descriptive location summaries from GARCH persistence summaries."""
import analyze as a
import numpy as np
import pandas as pd
import json

def modal_interval(x,width=.001):
    x=np.asarray(x,float)
    if len(x)<3:return dict(mode_interval='N/D (menos de 3 ajustes)',mode_count=0,mode_share=np.nan,mode_ties=0)
    bins=np.linspace(0,1,int(round(1/width))+1);counts,_=np.histogram(np.clip(x,0,1),bins=bins)
    winners=np.flatnonzero(counts==counts.max())
    labels=[f'[{bins[i]:.3f}, {bins[i+1]:.3f}'+(']' if i==len(bins)-2 else ')') for i in winners]
    return dict(mode_interval=' / '.join(labels),mode_count=int(counts.max()),mode_share=float(counts.max()/len(x)),mode_ties=len(winners))

def summarize_rho(g,kind,label):
    x=g.persistence.to_numpy()
    return dict(group_type=kind,tramo=label,horizon=int(g.horizon.iloc[0]),n_monthly_estimates=len(x),rho_mean=float(np.mean(x)),rho_median=float(np.median(x)),rho_min=float(np.min(x)),rho_max=float(np.max(x)),rho_std=float(np.std(x)),near_unit_share=float(np.mean(x>=1-1e-6)),**modal_interval(x))

def run(out):
    models=pd.read_csv(out/'garch_models.csv');ref=models[(models.model=='GARCH_normal')&models.accepted.fillna(False)].copy()
    ref['month_start']=pd.to_datetime(ref.month,utc=True);ref['month_midpoint']=ref.month_start+(ref.month_start+pd.offsets.MonthBegin()-ref.month_start)/2
    ref['year']=ref.month.str[:4];ref['quarter']=ref.month_start.dt.tz_localize(None).dt.to_period('Q').astype(str)
    regimes=pd.read_csv(out/'tramos_estructura_varianza.csv')
    ref['regime']=''
    for row in regimes.itertuples():ref.loc[(ref.month_midpoint>=pd.Timestamp(row.start_utc))&(ref.month_midpoint<pd.Timestamp(row.end_exclusive_utc)),'regime']=row.regime
    assert (ref.regime!='').all()
    rows=[]
    for h,g in ref.groupby('horizon'):rows.append(summarize_rho(g,'total','Todo el periodo'))
    for grouping in ('year','quarter','regime'):
        for (label,h),g in ref.groupby([grouping,'horizon']):rows.append(summarize_rho(g,grouping,label))
    summary=pd.DataFrame(rows);summary.to_csv(out/'persistencia_media_mediana_moda.csv',index=False)
    ref.to_csv(out/'persistencia_mensual.csv',index=False)
    # Add explicit empty regime/horizon cells; never invent a mode from zero or one model.
    grid=regimes.merge(pd.DataFrame({'horizon':a.HORIZONS}),how='cross')
    regime_summary=grid.merge(summary[summary.group_type=='regime'],left_on=['regime','horizon'],right_on=['tramo','horizon'],how='left')
    regime_summary['n_monthly_estimates']=regime_summary.n_monthly_estimates.fillna(0).astype(int)
    regime_summary['mode_interval']=regime_summary.mode_interval.fillna('N/D (sin ajustes mensuales)')
    regime_summary.to_csv(out/'persistencia_por_regimen.csv',index=False)
    stats=pd.read_csv(out/'estadisticos_mensuales.csv');stats.to_csv(out/'media_mediana_moda_close_retornos.csv',index=False)
    stability=pd.read_csv(out/'stability.csv');rows=[]
    for (h,w),g in stability.groupby(['horizon','window_days']):
        rows.append(dict(horizon=h,days_each_side=w,n_tests=len(g),mean_chow_rejections=int((g.chow_p_holm<.05).sum()),mean_hac_rejections=int((g.mean_hac_p_holm<.05).sum()),variance_chow_rejections=int((g.vol_chow_p_holm<.05).sum()),variance_hac_rejections=int((g.vol_hac_p_holm<.05).sum()),variance_hac_reject_pct=100*(g.vol_hac_p_holm<.05).mean(),equivalence_certified=int((g.equivalence_p_holm<.05).sum())))
    pd.DataFrame(rows).to_csv(out/'stability_summary.csv',index=False)
    daily=pd.read_csv(out/'daily.csv');wide=daily.pivot(index='day',columns='horizon',values='rv');counts=daily.pivot(index='day',columns='horizon',values='n')
    complete=np.logical_and.reduce([counts[h].to_numpy()==86400/h for h in a.HORIZONS]);rv=wide.loc[complete].sum()
    pd.DataFrame([dict(horizon=h,common_complete_days=int(complete.sum()),realized_variation=float(rv[h]),ratio_to_15s=float(rv[h]/rv[15])) for h in a.HORIZONS]).to_csv(out/'volatility_signature.csv',index=False)
    base_quality=pd.read_csv(out/'summary.csv');quality=[]
    for h,g in ref.groupby('horizon'):
        quality.append(dict(horizon=h,accepted_months=len(g),fit_coverage=g.fit_n.sum()/base_quality.loc[base_quality.horizon==h,'n'].iloc[0],sigma_median_bps=g.sigma_median_bps.median(),sigma_mean_bps=g.sigma_mean_bps.mean(),persistence_median=g.persistence.median(),persistence_mean=g.persistence.mean(),near_unit_pct=100*(g.persistence>=1-1e-6).mean(),residual_acf1_abs_gt_005_pct=100*(g.acf_z_1.abs()>.05).mean(),squared_residual_acf1_abs_gt_005_pct=100*(g.acf_z2_1.abs()>.05).mean()))
    pd.DataFrame(quality).to_csv(out/'garch_reference_summary.csv',index=False)
    print('SUMMARY',len(ref),'reference fits;',len(regimes),'structural regimes',flush=True)

if __name__=='__main__':run(a.ROOT/'results')
