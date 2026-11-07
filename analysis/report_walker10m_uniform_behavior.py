"""Plot and document shared-candidate Walker trajectory comparisons."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
from scipy.stats import entropy,t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
P=Path('results/walker10m_uniform_behavior')
df=pd.read_csv(P/'per_checkpoint.csv');tasks=pd.read_csv(P/'best_task_scores.csv'); summary=json.loads((P/'summary.json').read_text())
states={(mode,seed):[np.load(P/f'{mode}_train{seed}_z{i:03d}.npz')['state'] for i in range(32)] for mode in ['tilt_off','tilt_on'] for seed in range(42,46)}
allstates=np.concatenate([np.concatenate(v) for v in states.values()]); assert np.all(allstates[:,1]==0)

def make_edges(vals,width):
 lo=np.floor(vals.min()/width)*width-width;hi=np.ceil(vals.max()/width)*width+width
 return np.arange(lo,hi+width/2,width)

def paired_entropy(xw,zw):
 xe=make_edges(allstates[:,0],xw);ze=make_edges(allstates[:,2],zw);out={}
 for key,arrs in states.items():
  a=np.concatenate(arrs); h=np.histogram2d(a[:,0],a[:,2],bins=(xe,ze))[0];out[key]=float(entropy(h.ravel()))
 diffs=np.array([out['tilt_on',i]-out['tilt_off',i] for i in range(42,46)])
 return out,diffs,xe,ze

sensitivity=[]
for xw,zw in [(0.25,0.05),(0.5,0.1),(1.0,0.2)]:
 vals,diff,_,_=paired_entropy(xw,zw);sensitivity.append({'x_width':xw,'z_width':zw,'off_mean':np.mean([vals['tilt_off',i] for i in range(42,46)]),'on_mean':np.mean([vals['tilt_on',i] for i in range(42,46)]),'paired_diff':diff.mean(),'paired_se':diff.std(ddof=1)/2})
pd.DataFrame(sensitivity).to_csv(P/'bin_sensitivity.csv',index=False)
vals,diff,xe,ze=paired_entropy(.5,.1)
counts=[]
for mode in ['tilt_off','tilt_on']:
 distributions=[]
 for seed in range(42,46):
  a=np.concatenate(states[mode,seed]);h=np.histogram2d(a[:,0],a[:,2],bins=(xe,ze))[0];distributions.append(h/h.sum())
 counts.append(np.mean(distributions,axis=0))
fig,ax=plt.subplots(1,3,figsize=(14,4),layout='constrained')
for i,mode in enumerate(['tilt_off','tilt_on']):
 arr=np.ma.masked_less_equal(counts[i].T,0)
 im=ax[i].pcolormesh(xe,ze,arr,norm=LogNorm(vmin=1e-5,vmax=max(v.max() for v in counts)),cmap='viridis',shading='flat',rasterized=True)
 ax[i].set_title(mode.replace('_',' '));ax[i].set_xlabel('torso x (m)');ax[i].set_ylabel('torso height z (m)')
fig.colorbar(im,ax=ax[:2],label='occupancy probability per bin')
for seed in range(42,46):
 off=df[(df['mode']=='tilt_off')&(df.seed==seed)].iloc[0];on=df[(df['mode']=='tilt_on')&(df.seed==seed)].iloc[0]
 ax[2].plot([0,1],[off.entropy_xz_nats,on.entropy_xz_nats],'-o',label=str(seed))
ax[2].set_xticks([0,1],['Tilt off','Tilt on']);ax[2].set_ylabel('x–z occupancy entropy (nats)');ax[2].set_title('Matched training seeds');ax[2].legend(title='Seed')
fig.savefig(P/'occupancy_comparison.png',dpi=180);fig.savefig(P/'occupancy_comparison.pdf');plt.close(fig)
lines=['# Walker 10M FB: shared uniform-latent behavior','',
'FB best checkpoints: W&B ICLR tilt on versus ICLR_FB tilt off, same actor LR 3e-5, training seeds 42–45. Tilt on seed 46 excluded for paired analysis. Best checkpoint step was validated against optimizer step and the peak W&B eval/task_reward_iqm history. Tilt off stores replay on CPU and tilt on on GPU; tilt-specific settings also differ.', '',
'32 z vectors sampled once from the uniform sphere in dimension 50 (seed 1701), reused exactly for all eight checkpoints. Every z uses the same environment reset seed across models and training seeds. Deterministic mean actor; 1000 steps / trajectory, sampled every five steps plus terminal; no tilt selection or reweighting. All 256 saved trajectory files were checked to contain the exact same candidate vectors and matching initial seeds. Walker is planar: all torso y coordinates are zero.', '',
'Occupancy H is discrete Shannon entropy in nats over common shared torso x/z bins of 0.5m × 0.1m, with each candidate/time step equally weighted. H is not a continuous differential entropy and bin choice matters. SE is across the four matched training checkpoint seeds, not over 32 z values. Within-z entropy measures average spread over time for one latent. Candidate-position mutual information is an empirical finite-sample statistic and can have positive bias. Speed and torso-angle entropies use common 0.5m/s and 24 angle bins.', '', '| Metric | Tilt off | Tilt on | Paired on − off |', '|---|---:|---:|---:|']
for metric in ['entropy_xz_nats','entropy_xz_within_z_nats','candidate_position_mi_nats','entropy_x_nats','entropy_z_nats','entropy_vx_nats','entropy_angle_nats','end_x_std','end_z_std','mean_abs_end_x']:
 off=df[df['mode']=='tilt_off'].sort_values('seed')[metric].to_numpy();on=df[df['mode']=='tilt_on'].sort_values('seed')[metric].to_numpy();f=lambda v:f'{v.mean():.3f} ± {v.std(ddof=1)/math.sqrt(len(v)):.3f}';lines.append(f'| {metric} | {f(off)} | {f(on)} | {f(on-off)} |')
lines+=['','Task-conditioned W&B IQM at each best checkpoint; the task inference procedures are distinct from the random-z trajectory probe.','', '| Task | Tilt off | Tilt on | Paired on − off |','|---|---:|---:|---:|']
for m in ['stand','walk','run','flip','overall']:
 off=tasks[tasks['mode']=='tilt_off'].sort_values('seed')[m].to_numpy();on=tasks[tasks['mode']=='tilt_on'].sort_values('seed')[m].to_numpy();f=lambda v:f'{v.mean():.2f} ± {v.std(ddof=1)/math.sqrt(len(v)):.2f}';lines.append(f'| {m} | {f(off)} | {f(on)} | {f(on-off)} |')
ci=t.interval(.95,df=3,loc=diff.mean(),scale=diff.std(ddof=1)/2)
lines+=['',f'Paired 95% t interval for on−off xz entropy: [{ci[0]:.3f}, {ci[1]:.3f}] nats (only four training seeds). The experiment cannot prove equality or establish causal benefit of sampling.', '', 'Grid sensitivity (x width × z width, paired on−off):']
for a in sensitivity:lines.append(f"- {a['x_width']}m × {a['z_width']}m: {a['paired_diff']:.3f} ± {a['paired_se']:.3f} nats.")
lines+=['','![Occupancy and checkpoint entropies](occupancy_comparison.png)']
(P/'report.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
