"""Table S1, n = 10, delta = 0: percentile and BCa false-positive rates with
2,000 bootstrap resamples (seed 31). Recovered verbatim from the exploratory run
of 21 Oct 2026 that produced the printed values; only this docstring and the
__main__ guard were added. Expected output:
  n=10 sd=0.5 B=2000: percentile 0.115 (MC se 0.007), BCa 0.117
  n=10 sd=1.0 B=2000: percentile 0.195 (MC se 0.009), BCa 0.184
Run: python -I figures/bca_check.py   (no data needed)
"""
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(31)
def run(n,s,B,reps=2000,sigma=0.8,chunk=100):
    pct=bca=0
    for _ in range(reps//chunk):
        h=np.exp(rng.normal(0,sigma,(chunk,n))); q=h*np.exp(s*rng.normal(size=(chunk,n))-s*s/2)
        th=1-q.sum(1)/h.sum(1)
        idx=rng.integers(0,n,(chunk,B,n)); r=np.arange(chunk)[:,None,None]
        bt=1-q[r,idx].sum(2)/h[r,idx].sum(2)
        pct+=(np.quantile(bt,0.025,axis=1)>0).sum()
        for k in range(chunk):
            jack=np.array([1-np.delete(q[k],j).sum()/np.delete(h[k],j).sum() for j in range(n)])
            z0=norm.ppf(np.clip((bt[k]<th[k]).mean(),1e-4,1-1e-4)); d=jack.mean()-jack
            a=(d**3).sum()/(6*((d**2).sum())**1.5); z=norm.ppf(0.025)
            bca+=np.quantile(bt[k],norm.cdf(z0+(z0+z)/(1-a*(z0+z))))>0
    return pct/reps,bca/reps
if __name__=="__main__":
    for s in (0.5,1.0):
        p,b=run(10,s,2000)
        se=np.sqrt(p*(1-p)/2000)
        print(f"n=10 sd={s} B=2000: percentile {p:.3f} (MC se {se:.3f}), BCa {b:.3f}")
