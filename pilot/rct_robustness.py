"""Developer-trial robustness checks not printed by public_analysis.py (supplement,
"Developer-trial robustness"); deterministic, no random numbers.

1. Missing post-review time: count by arm; complete-case and imputed estimates (imputation:
   each arm's post-review share of implementation time on complete issues, times the issue's
   implementation time). Added in release v1.1.
2. Developer-stratified size-adjusted estimate: geometric mean over the 16 developers
of the within-developer ratio (sum P / sum e in the AI arm) / (same, no-AI arm).
P = initial + post-review implementation time (missing post-review counted as 0),
e = pre-randomization forecast of no-AI time. Recovered from the exploratory run
of 21 Oct 2026; part 1 was added in release v1.1. Expected output ends:
  devs 16 geo-mean stratified -0.2309... hour-weighted -0.1800...
Run from the project root after downloading the data (see README):
  python -I pilot/rct_robustness.py
"""
import csv
import numpy as np
rows=list(csv.DictReader(open('pilot/public_data/metr_dev_rct/data_complete.csv')))
dev=np.array([r['dev_id'] for r in rows]); ai=np.array([r['ai_treatment']=='1.0' for r in rows])
e=np.array([float(r['predicted_time_no_ai']) for r in rows]); P=np.array([float(r['initial_implementation_time'])+float(r['post_review_implementation_time'] or 0) for r in rows])
has=np.array([r['post_review_implementation_time'].strip()!='' for r in rows])
init=np.array([float(r['initial_implementation_time']) for r in rows]); post=P-init
def nrtd(P,e,a): return 1-(P[a].sum()/e[a].sum())/(P[~a].sum()/e[~a].sum())
print("missing post-review", int((~has).sum()), "AI", int((~has&ai).sum()), "no-AI", int((~has&~ai).sum()))
print("zero-filled %.4f | complete cases %.4f" % (nrtd(P,e,ai), nrtd(P[has],e[has],ai[has])))
imp=post.copy()
for arm in (True,False):
    m=has&(ai==arm); imp[~has&(ai==arm)]=post[m].sum()/init[m].sum()*init[~has&(ai==arm)]
print("imputed %.4f" % nrtd(init+imp,e,ai))
ratios=[];wts=[]
for d in np.unique(dev):
    m=dev==d
    if ai[m].any() and (~ai[m]).any():
        r=(P[m&ai].sum()/e[m&ai].sum())/(P[m&~ai].sum()/e[m&~ai].sum()); ratios.append(r); wts.append(e[m].sum())
ratios=np.array(ratios); wts=np.array(wts)
print("devs",len(ratios),"geo-mean stratified",1-np.exp(np.mean(np.log(ratios))),"hour-weighted",1-np.exp(np.average(np.log(ratios),weights=wts)))
