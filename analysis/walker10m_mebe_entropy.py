"""Measure planar Walker velocity/orientation entropy using FB-MEBE's histogram convention."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import custom_dmc_tasks as cdmc
from scipy.stats import entropy
OUT=Path('results/walker10m_mebe_entropy')

def collect(seed,n,modes):
 torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
 original=np.load('results/walker10m_uniform_behavior/uniform_latents.npy')
 rng=np.random.default_rng(1701);z=rng.normal(size=(n,50)).astype('float32');z=np.sqrt(50)*z/np.linalg.norm(z,axis=1,keepdims=True)
 assert np.array_equal(z[:min(n,len(original))],original[:min(n,len(original))])
 env=cdmc.make(domain='walker',task='flip',environment_kwargs={'flat_observation':True},task_kwargs={'random':42})
 for mode in modes:
  checkpoint=Path(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{seed}/best.pickle')
  agent=torch.load(checkpoint,map_location='cpu',weights_only=False);agent.to('cpu');agent._device=torch.device('cpu');agent.eval();agent.std_dev_schedule=.05
  for i in range(n):
   path=OUT/f'{mode}_seed{seed}_z{i:03d}.npz'
   if path.exists():continue
   env.task.random.seed(100000+i);ts=env.reset();samples=[];step=0
   while not ts.last():
    action,_=agent.act(ts.observation['observations'],task=z[i],step=None,sample=False)
    ts=env.step(action);physics=env.physics
    if step%5==0 or ts.last():
     rot=np.asarray(physics.named.data.xmat['torso']).reshape(3,3)
     gravity=-rot[2,:]
     samples.append([float(physics.named.data.qvel['rootx']),float(physics.named.data.qvel['rooty']),*gravity])
    step+=1
   np.savez_compressed(path,samples=np.asarray(samples),latent=z[i],reset_seed=100000+i,steps=step)
   print(mode,seed,i+1,'/',n,flush=True)

def hist_entropy(data,ranges,bins=50):
 # Same convention as FB-MEBE's public implementation: outliers clamp to edge bins.
 bins_ind=[np.clip(((data[:,j]-low)/(high-low)*bins).astype(np.int64),0,bins-1) for j,(low,high) in enumerate(ranges)]
 flat=np.ravel_multi_index(bins_ind,(bins,)*len(ranges));return float(entropy(np.bincount(flat,minlength=bins**len(ranges))))

def summarize(n,seeds):
 import pandas as pd
 rows=[]
 for mode in ['tilt_off','tilt_on']:
  for seed in seeds:
   arrays=[np.load(OUT/f'{mode}_seed{seed}_z{i:03d}.npz')['samples'] for i in range(n)];x=np.concatenate(arrays)
   vel=x[:,[0,1]];grav=x[:,2:5]
   rows.append({'mode':mode,'seed':seed,'velocity_entropy_code':hist_entropy(vel,[(-3,3),(-3,3)]),'gravity_entropy_code':hist_entropy(grav,[(-3,3)]*3),'velocity_entropy_intended':hist_entropy(vel,[(-3,3),(-5,5)]),'gravity_entropy_intended':hist_entropy(grav,[(-1,1)]*3),'vx_clipped_pct':100*float((abs(vel[:,0])>3).mean()),'wy_clipped_pct':100*float((abs(vel[:,1])>3).mean()),'n_samples':len(x)})
 df=pd.DataFrame(rows);df.to_csv(OUT/'per_checkpoint.csv',index=False)
 columns=['velocity_entropy_code','gravity_entropy_code','velocity_entropy_intended','gravity_entropy_intended','vx_clipped_pct','wy_clipped_pct']
 lines=['| metric | tilt off | tilt on | on − off |','|---|---:|---:|---:|']
 for m in columns:
  off=df[df['mode']=='tilt_off'].sort_values('seed')[m].to_numpy();on=df[df['mode']=='tilt_on'].sort_values('seed')[m].to_numpy()
  f=lambda x: f'{x.mean():.3f}' if len(x)==1 else f'{x.mean():.3f} ± {x.std(ddof=1)/math.sqrt(len(x)):.3f}'
  lines.append(f'| {m} | {f(off)} | {f(on)} | {f(on-off)} |')
 lines+=['',f'{len(seeds)} paired training seed(s); {n} fixed uniform sphere latents per checkpoint, 1000-step rollouts and samples every 5 steps, identical initial states. The Walker is planar: v_y and projected g_y are identically zero. Velocity uses world x root speed and instantaneous root y-axis angular velocity. The projected gravity vector uses the torso frame. Code ranges mimic the FB-MEBE implementation ([-3,3] each axis); intended ranges use vx [-3,3], angular speed [-5,5], projected gravity [-1,1]. Values are discrete plug-in histogram entropy, nats, not directly comparable with the paper because our sample count differs from their larger replay-buffer sample.']
 (OUT/'summary.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['run','summarize']);p.add_argument('--seed',type=int);p.add_argument('--summary-seeds',nargs='+',type=int);p.add_argument('--candidates',type=int,default=8);p.add_argument('--mode',choices=['tilt_off','tilt_on']);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args()
 OUT=a.output
 if a.command=='run':collect(a.seed,a.candidates,[a.mode] if a.mode else ['tilt_off','tilt_on'])
 else:summarize(a.candidates,a.summary_seeds or ([a.seed] if a.seed is not None else list(range(42,46))))
