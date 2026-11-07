"""Combine saved W&B zero-noise best IQMs with post-hoc noisy-rollout IQMs."""
import math
from pathlib import Path
import pandas as pd
P=Path('results/walker10m_reward_direction_noise')
x=pd.read_csv(P/'checkpoint_iqm_42_45.csv');x=x[(x.sigma>0)&(x.task!='4-task mean')][['mode','checkpoint_seed','task','sigma','iqm']].copy()
history=pd.read_csv('results/walker10m_uniform_behavior/best_task_scores.csv')
saved=[]
for _,r in history.iterrows():
 if int(r['seed']) not in [42,43,44,45]:continue
 for task in ['stand','walk','run','flip']:
  saved.append({'mode':r['mode'],'checkpoint_seed':int(r['seed']),'task':task,'sigma':0.,'iqm':float(r[task])})
base=pd.DataFrame(saved)
assert len(base)==32 and not base.duplicated(['mode','checkpoint_seed','task']).any()
d=pd.concat([x,base],ignore_index=True)
assert len(d)==128 and not d.duplicated(['mode','checkpoint_seed','task','sigma']).any()
avg=d.groupby(['mode','checkpoint_seed','sigma'],as_index=False).iqm.mean();avg['task']='4-task mean';d=pd.concat([d,avg],ignore_index=True)
d.to_csv(P/'checkpoint_iqm_42_45_saved_zero.csv',index=False)
rows=[]
for task in ['stand','walk','run','flip','4-task mean']:
 for sig in [0.,.25,.5,1.]:
  def vals(mode,level):
   y=d[(d['mode']==mode)&(d.task==task)&(d.sigma==level)].sort_values('checkpoint_seed');assert y.checkpoint_seed.tolist()==[42,43,44,45];return y.iqm.to_numpy()
  a,b=vals('tilt_off',sig),vals('tilt_on',sig);a0,b0=vals('tilt_off',0.),vals('tilt_on',0.)
  r={'task':task,'sigma':sig}
  for key,v in [('off',a),('on',b),('on_minus_off',b-a),('off_change',a-a0),('on_change',b-b0),('change_advantage',(b-b0)-(a-a0))]:r[key+'_mean']=float(v.mean());r[key+'_se']=float(v.std(ddof=1)/math.sqrt(len(v)))
  rows.append(r)
s=pd.DataFrame(rows);s.to_csv(P/'summary_iqm_42_45_saved_zero.csv',index=False)
lines=['| Task | σ | Tilt off IQM ± SE | Tilt on IQM ± SE | On − off ± SE |','|---|---:|---:|---:|---:|']
for _,r in s.iterrows():lines.append(f'| {r.task} | {r.sigma:g} | {r.off_mean:.1f} ± {r.off_se:.1f} | {r.on_mean:.1f} ± {r.on_se:.1f} | {r.on_minus_off_mean:+.1f} ± {r.on_minus_off_se:.1f} |')
lines+=['','σ=0 uses previously logged W&B task IQM at each run best checkpoint. σ>0 uses IQM of five newly sampled noisy rollouts (the middle three), then mean ± SE across matched checkpoint seeds 42–45. The noise evaluation uses a shared inference sample and reset seeds; historical σ=0 evaluation used its own inference sample and rollouts, so noise-to-zero differences include protocol differences. Four-task mean is formed per checkpoint before across-seed SE.']
(P/'report_iqm_42_45_saved_zero.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
