"""Summarize remaining model misspecification and selection sensitivity."""
import analyze as a
import numpy as np
import pandas as pd
out=a.ROOT/'results'
m=pd.read_csv(out/'garch_models.csv');ref=m[(m.model=='GARCH_normal')&m.accepted]
rows=[]
for h,g in ref.groupby('horizon'):
    rows.append(dict(horizon=h,months=len(g),acf_z_1_median=g.acf_z_1.median(),acf_z_1_min=g.acf_z_1.min(),acf_z_1_max=g.acf_z_1.max(),acf_z2_1_median=g.acf_z2_1.median(),standardized_excess_kurtosis_median=g.z_excess_kurtosis_test.median(),finite_half_life_months=int(g.half_life_seconds.notna().sum()),half_life_seconds_median_conditional_on_rho_below_boundary=g.half_life_seconds.median(),near_unit_months=int((g.persistence>=1-1e-6).sum())))
pd.DataFrame(rows).to_csv(out/'diagnostico_residuos.csv',index=False)
w=pd.read_csv(out/'garch_windows.csv');rows=[]
for (h,model),g in w.groupby(['horizon','selected_model']):rows.append(dict(horizon=h,selected_model=model,months=len(g)))
pd.DataFrame(rows).to_csv(out/'model_selection_counts.csv',index=False)
assert m.accepted.all() and np.isfinite(m.persistence).all()
assert (m.optimizer_final_average_objective<=m.optimizer_initial_average_objective+1e-7).all()
print('MODEL_DIAGNOSTICS',len(m),'accepted; objective guards passed',flush=True)
