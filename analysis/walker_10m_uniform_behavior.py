"""Compare Walker FB checkpoint behavior on the same uniform-sphere latents.

No latent tilt/reweighting or checkpoint Gram is used. Each z is paired with the
same environment random seed across every model. Save trajectories first;
compute all entropies with common fixed grid edges after every rollout finishes.
"""
import argparse,json,math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import custom_dmc_tasks as cdmc
from scipy.stats import entropy

OUT=Path('results/walker10m_uniform_behavior')

def collect(n, stride, seeds):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    rng=np.random.default_rng(1701)
    z=rng.normal(size=(n,50)).astype('float32')
    z=np.sqrt(50)*z/np.linalg.norm(z,axis=1,keepdims=True)
    np.save(OUT/'uniform_latents.npy',z)
    env=cdmc.make(domain='walker',task='flip',environment_kwargs={'flat_observation': True},task_kwargs={'random':42})
    for mode in ['tilt_off','tilt_on']:
      for seed in seeds:
        checkpoint=Path(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{seed}/best.pickle')
        agent=torch.load(checkpoint,map_location='cpu',weights_only=False);agent.to('cpu');agent._device=torch.device('cpu');agent.eval();agent.std_dev_schedule=0.05
        for i in range(n):
          dest=OUT/f'{mode}_train{seed}_z{i:03d}.npz'
          if dest.exists():continue
          env.task.random.seed(100000+i)
          ts=env.reset();sample=[];actions=[];t=0
          while not ts.last():
            action,_=agent.act(ts.observation['observations'],task=z[i],step=None,sample=False)
            ts=env.step(action);p=env.physics
            if t%stride==0 or ts.last():
              xyz=np.asarray(p.named.data.xpos['torso'],dtype=np.float64).copy()
              mat=np.asarray(p.named.data.xmat['torso']).reshape(3,3)
              angle=math.atan2(float(mat[0,2]),float(mat[2,2]))
              sample.append([*xyz,float(p.horizontal_velocity()),angle]);actions.append(action)
            t+=1
          np.savez_compressed(dest,state=np.asarray(sample),actions=np.asarray(actions),steps=t,latent=z[i],reset_seed=100000+i,checkpoint=str(checkpoint))
          if (i+1)%8==0:print(mode,seed,f'{i+1}/{n}',flush=True)

def summarize(n,stride):
    items=[]
    for mode in ['tilt_off','tilt_on']:
      for seed in range(42,46):
       trajectories=[]
       for i in range(n):
        f=np.load(OUT/f'{mode}_train{seed}_z{i:03d}.npz');trajectories.append(f['state'])
       items.append((mode,seed,trajectories))
    all_states=np.concatenate([np.concatenate(t) for _,_,t in items])
    def edges(v,w):
        lo=math.floor(float(np.min(v))/w)*w-w
        hi=math.ceil(float(np.max(v))/w)*w+w
        return np.arange(lo,hi+w*.5,w)
    xedges=edges(all_states[:,0],0.5);zedges=edges(all_states[:,2],0.1);vedges=edges(all_states[:,3],0.5)
    angle_edges=np.linspace(-math.pi,math.pi,25)
    rows=[]
    for mode,seed,trajectories in items:
      states=np.concatenate(trajectories);ends=np.stack([t[-1] for t in trajectories]);
      hist,_,_=np.histogram2d(states[:,0],states[:,2],bins=(xedges,zedges));nonzero=hist[hist>0];h=float(entropy(nonzero));within=float(np.mean([entropy(np.histogram2d(t[:,0],t[:,2],bins=(xedges,zedges))[0].ravel()) for t in trajectories]));hx=float(entropy(np.histogram(states[:,0],bins=xedges)[0]));hz=float(entropy(np.histogram(states[:,2],bins=zedges)[0]));hv=float(entropy(np.histogram(states[:,3],bins=vedges)[0]));ha=float(entropy(np.histogram(states[:,4],bins=angle_edges)[0]));
      rows.append({'mode':mode,'seed':seed,'entropy_xz_nats':h,'entropy_xz_within_z_nats':within,'candidate_position_mi_nats':h-within,'entropy_x_nats':hx,'entropy_z_nats':hz,'entropy_vx_nats':hv,'entropy_angle_nats':ha,'effective_xz_bins':math.exp(h),'end_x_std':float(ends[:,0].std()),'end_z_std':float(ends[:,2].std()),'mean_abs_end_x':float(np.abs(ends[:,0]).mean()),'mean_end_z':float(ends[:,2].mean()),'x_min':float(states[:,0].min()),'x_max':float(states[:,0].max()),'y_min':float(states[:,1].min()),'y_max':float(states[:,1].max())})
    import pandas as pd
    df=pd.DataFrame(rows);df.to_csv(OUT/'per_checkpoint.csv',index=False)
    metrics=['entropy_xz_nats','entropy_xz_within_z_nats','candidate_position_mi_nats','entropy_x_nats','entropy_z_nats','entropy_vx_nats','entropy_angle_nats','effective_xz_bins','end_x_std','end_z_std','mean_abs_end_x','mean_end_z']
    lines=['| metric | tilt off mean ± SE | tilt on mean ± SE | paired on − off mean ± SE |','|---|---:|---:|---:|']
    paired={}
    for m in metrics:
      off=df[df['mode']=='tilt_off'].sort_values('seed')[m].to_numpy();on=df[df['mode']=='tilt_on'].sort_values('seed')[m].to_numpy();diff=on-off
      f=lambda x:f'{x.mean():.3f} ± {x.std(ddof=1)/math.sqrt(len(x)):.3f}'
      paired[m]={'off_mean':float(off.mean()),'on_mean':float(on.mean()),'diff_mean':float(diff.mean()),'diff_se':float(diff.std(ddof=1)/math.sqrt(len(diff)))}
      lines.append(f'| {m} | {f(off)} | {f(on)} | {f(diff)} |')
    (OUT/'summary.json').write_text(json.dumps({'paired':paired,'n_latents':n,'stride':stride,'x_bin_width':0.5,'z_bin_width':0.1,'vx_bin_width':0.5,'angle_bins':24,'latent_seed':1701,'environment_seed_base':100000,'protocol':'uniform sphere, common z and reset seeds; mean actor; paired training seeds 42-45','y_range':[float(all_states[:,1].min()),float(all_states[:,1].max())]},indent=2))
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidates',type=int,default=32);p.add_argument('--stride',type=int,default=5);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45]);p.add_argument('--collect-only',action='store_true');p.add_argument('--summary-only',action='store_true');args=p.parse_args()
 if not args.summary_only: collect(args.candidates,args.stride,args.seeds)
 if not args.collect_only: summarize(args.candidates,args.stride)
