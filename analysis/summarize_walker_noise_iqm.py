"""IQM over five noise/reset evaluations, then SE across trained checkpoints."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import trim_mean
root=Path('results/walker10m_reward_direction_noise')
paths=list(root.glob('tilt_*_sigma*_noise*.json'))
for seed in [43,44,45]:paths+=list((root/f'seed{seed}').glob('tilt_*_sigma*_noise*.json'))
df=pd.DataFrame([json.loads(p.read_text()) for p in paths]);df=df[df.sigma<=1]
assert len(df)==640 and not df.duplicated(['mode','checkpoint_seed','task','sigma','noise_seed']).any()
checkpoint=df.groupby(['mode','checkpoint_seed','task','sigma'],as_index=False).agg(iqm=('return',lambda x:trim_mean(x.to_numpy(),.25)),cosine=('cosine','mean'),n=('return','size'))
assert checkpoint.n.eq(5).all()
avg=checkpoint.groupby(['mode','checkpoint_seed','sigma'],as_index=False).agg(iqm=('iqm','mean'),cosine=('cosine','mean'));avg['task']='4-task mean'
work=pd.concat([checkpoint,avg],ignore_index=True);work.to_csv(root/'checkpoint_iqm_42_45.csv',index=False)
out=[]
for task in ['stand','walk','run','flip','4-task mean']:
 for sigma in [0.,.25,.5,1.]:
  def values(mode,level):
   sub=work[(work['mode']==mode)&(work.task==task)&(work.sigma==level)].sort_values('checkpoint_seed');assert sub.checkpoint_seed.tolist()==[42,43,44,45];return sub.iqm.to_numpy()
  off,on=values('tilt_off',sigma),values('tilt_on',sigma);off0,on0=values('tilt_off',0.),values('tilt_on',0.)
  r={'task':task,'sigma':sigma}
  for label,v in [('off',off),('on',on),('on_minus_off',on-off),('off_change',off-off0),('on_change',on-on0),('change_advantage',(on-on0)-(off-off0))]:
   r[label+'_mean']=float(v.mean());r[label+'_se']=float(v.std(ddof=1)/math.sqrt(len(v)))
  out.append(r)
res=pd.DataFrame(out);res.to_csv(root/'summary_iqm_42_45.csv',index=False)
lines=['| Task | σ | Tilt off IQM ± SE | Tilt on IQM ± SE | On − off ± SE |','|---|---:|---:|---:|---:|']
for _,r in res.iterrows():lines.append(f'| {r.task} | {r.sigma:g} | {r.off_mean:.1f} ± {r.off_se:.1f} | {r.on_mean:.1f} ± {r.on_se:.1f} | {r.on_minus_off_mean:+.1f} ± {r.on_minus_off_se:.1f} |')
lines+=['','IQM trims the highest and lowest of the five noise/reset returns separately for each checkpoint, task and noise level; the remaining three are averaged. Mean ± SE is across four checkpoint seeds 42–45; on−off is paired by seed. The 4-task mean is formed within each checkpoint before computing SE. Noise/reset seeds and inference data are shared across models. With only five rollouts, estimates are exploratory.']
(root/'report_iqm_42_45.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
print('\nRobustness changes relative to sigma=0')
print(res[['task','sigma','off_change_mean','off_change_se','on_change_mean','on_change_se','change_advantage_mean','change_advantage_se']].round(2).to_string(index=False))
