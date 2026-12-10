import analyze as a
from structural import optimal_breaks
from fit_full import filter_variance
from arch import arch_model
import numpy as np

def run():
    rng=np.random.default_rng(82);n=30000;y=np.empty(n);v=1.
    for i,z in enumerate(rng.normal(size=n)):
        y[i]=np.sqrt(v)*z;v=.02+.08*y[i]**2+.9*v
    scale=np.std(y[:24000]);model=arch_model(y/scale,rescale=False)
    res=model.fit(last_obs=24000,disp='off');p=res.params.to_dict();p['mu']*=scale;p['omega']*=scale**2
    initial=float(res.conditional_volatility[0]**2*scale**2);vol=filter_variance(y,p,initial)
    np.testing.assert_allclose(vol[:24000],res.conditional_volatility[:24000]**2*scale**2,rtol=1e-10)
    assert .94<p['alpha[1]']+p['beta[1]']<.995
    assert res.optimization_result.final_average_objective<=res.optimization_result.initial_average_objective+1e-7
    assert res.convergence_flag==0
    series=np.r_[rng.normal(0,.1,200),rng.normal(2,.1,200)]
    found=optimal_breaks(series,3*.1**2*np.log(400),21)
    assert found==[200],found
    print('Training-only scaling, variance recursion and known structural break: OK',flush=True)

if __name__=='__main__':run()
