"""Mean likelihood optimization with an explicit initial-objective safeguard."""
import numpy as np
import arch.univariate.base as base
from scipy.optimize import minimize

def normalized_minimize(fun,x0,args=(),**kwargs):
    n=len(args[0]);options=dict(kwargs.get('options',{}))
    options.update(ftol=1e-9,maxiter=200);kwargs['options']=options
    def average(x,*args):return fun(x,*args)/n
    initial=float(average(x0,*args))
    result=minimize(average,x0,args=args,**kwargs)
    result.initial_average_objective=initial
    result.final_average_objective=float(result.fun)
    if not np.isfinite(result.fun) or result.fun>initial+1e-7:
        result.status=8;result.success=False;result.message='Objective worsened from feasible initial point'
    result.fun*=n
    if getattr(result,'jac',None) is not None:result.jac*=n
    return result

def install():base.minimize=normalized_minimize
