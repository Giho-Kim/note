"""Aggregate candidate/noise repetitions first, then report SE across checkpoints."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('results/walker10m_reward_direction_noise')
paths=list(root.glob('tilt_*_sigma*_noise*.json'))
for seed in [43,44,45]:paths+=list((root/f'seed{seed}').glob('tilt_*_sigma*_noise*.json'))
rows=[json.loads(p.read_text()) for p in paths]
df=pd.DataFrame(rows);df=df[df.sigma<=1].copy()
keys=['mode','checkpoint_seed','task','sigma','noise_seed']
assert not df.duplicated(keys).any()
assert len(df)==640, f'Expected 640 rollouts, received {len(df)}'
assert set(df.checkpoint_seed)=={42,43,44,45}
assert set(df.noise_seed)=={42,43,44,45,46}
assert set(df.steps)=={1000}
for key,g in df.groupby(['mode','checkpoint_seed','task','sigma']):
 assert len(g)==5, (key,len(g))
checkpoint=df.groupby(['mode','checkpoint_seed','task','sigma'],as_index=False)[['return','cosine']].mean()
checkpoint.to_csv(root/'checkpoint_means_42_45.csv',index=False)
# Average the 4 tasks within checkpoint first, so checkpoint is the SE unit.
avg=checkpoint.groupby(['mode','checkpoint_seed','sigma'],as_index=False)[['return','cosine']].mean();avg['task']='4-task mean'
work=pd.concat([checkpoint,avg],ignore_index=True)
summary=[]
for task in ['stand','walk','run','flip','4-task mean']:
 for sigma in [0.,.25,.5,1.]:
  def vals(mode,which_sigma):
   g=work[(work['mode']==mode)&(work.task==task)&(work.sigma==which_sigma)].sort_values('checkpoint_seed')
   assert g.checkpoint_seed.tolist()==[42,43,44,45]
   return g['return'].to_numpy()
  off,on=vals('tilt_off',sigma),vals('tilt_on',sigma)
  off0,on0=vals('tilt_off',0.),vals('tilt_on',0.)
  delta_off,delta_on=off-off0,on-on0
  f=lambda x:(float(np.mean(x)),float(np.std(x,ddof=1)/math.sqrt(len(x))))
  dm,ds=f((delta_on-delta_off))
  record={'task':task,'sigma':sigma,'robustness_advantage_mean':dm,'robustness_advantage_se':ds}
  for name,x in [('off',off),('on',on),('off_change',delta_off),('on_change',delta_on),('on_minus_off',on-off)]:
   record[name+'_mean'],record[name+'_se']=f(x)
  summary.append(record)
s=pd.DataFrame(summary);s.to_csv(root/'summary_42_45.csv',index=False)
lines=['| task | σ | tilt off | tilt on | off change from σ=0 | on change from σ=0 |','|---|---:|---:|---:|---:|---:|']
for _,r in s.iterrows():
 lines.append(f"| {r.task} | {r.sigma:g} | {r.off_mean:.1f} ± {r.off_se:.1f} | {r.on_mean:.1f} ± {r.on_se:.1f} | {r.off_change_mean:+.1f} ± {r.off_change_se:.1f} | {r.on_change_mean:+.1f} ± {r.on_change_se:.1f} |")
lines+=['','Each checkpoint: 5 fixed noise vectors/reset seeds, shared across methods and sigma; first average 5 returns per trained checkpoint. Mean ± SE then computed across four matched training checkpoints 42–45. 4-task mean is formed within each checkpoint before SE. σ2 is omitted. Inference uses the same 10k offline sample for all conditions.']
(root/'report_42_45.md').write_text('\n'.join(lines)+'\n')
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout='constrained')
for ax,task in zip(axes.ravel(),['stand','walk','run','flip']):
 g=s[s.task==task].sort_values('sigma')
 for mode,color in [('off','#377eb8'),('on','#e66101')]:ax.errorbar(g.sigma,g[mode+'_mean'],yerr=g[mode+'_se'],marker='o',capsize=3,label='Tilt '+mode,color=color)
 ax.set_title(task);ax.set_ylim(0,1000);ax.set_xticks([0,.25,.5,1]);ax.grid(alpha=.2);ax.set_xlabel('Noise scale σ');ax.set_ylabel('Episode return')
axes[0,0].legend();fig.suptitle('Walker 10M: 5 noise/reset pairs averaged per checkpoint; error bars SE over 4 training seeds')
fig.savefig(root/'noise_response_42_45.png',dpi=180);fig.savefig(root/'noise_response_42_45.pdf');plt.close(fig)
print('\n'.join(lines));print('\npaired robustness advantage on−off:')
print(s[['task','sigma','robustness_advantage_mean','robustness_advantage_se']].to_string(index=False))
