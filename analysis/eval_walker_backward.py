"""Quick three-rollout backward task check using the same offline inference sample as yoga."""
import argparse,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from rewards import RewardFunctionConstructor
from analysis import eval_walker_yoga as base
base.OUT=Path('results/walker10m_backward')
base.TASKS=['walk_backward','run_backward']

def prepare():
 base.OUT.mkdir(parents=True,exist_ok=True)
 selection=json.loads(Path('results/walker10m_yoga/inference_selection.json').read_text())
 rc=RewardFunctionConstructor('walker',base.TASKS,42,torch.device('cpu'))
 physics=[];actions=[]
 with np.load(selection['dataset'],allow_pickle=True) as ds:
  for row in selection['episodes']:
   ep=ds[row['episode']].item();idx=np.asarray(row['indices']);physics.append(ep['physics'][idx]);actions.append(ep['action'][idx+1])
 obs,rewards=rc.process_timesteps(np.concatenate(physics),np.concatenate(actions))
 np.savez_compressed(base.OUT/'inference_data.npz',observations=obs.numpy(),**{t:rewards[t].numpy() for t in base.TASKS})
 print('Prepared',len(obs),'common transitions',{k:float(v.mean()) for k,v in rewards.items()},flush=True)

def summarize():
 import pandas as pd
 rows=[json.loads(p.read_text()) for p in base.OUT.glob('tilt_*_seed*_*.json')];df=pd.DataFrame(rows);assert len(df)==16,len(df)
 df.drop(columns=['returns','inference_z','rollout_reset_seeds']).to_csv(base.OUT/'per_checkpoint.csv',index=False)
 lines=['| task | tilt off | tilt on | on − off |','|---|---:|---:|---:|']
 for task in base.TASKS:
  a=df[(df['mode']=='tilt_off')&(df.task==task)].sort_values('checkpoint_seed').episode_reward_mean.to_numpy()
  b=df[(df['mode']=='tilt_on')&(df.task==task)].sort_values('checkpoint_seed').episode_reward_mean.to_numpy()
  fmt=lambda x:f'{x.mean():.1f} ± {x.std(ddof=1)/math.sqrt(len(x)):.1f}'
  lines.append(f'| {task} | {fmt(a)} | {fmt(b)} | {fmt(b-a)} |')
 lines+=['','Three episodes per task and checkpoint; values are the mean of those rollouts, then mean ± SE across matched checkpoint seeds 42–45. Common offline inference transitions and environment reset seeds across all checkpoints. Exploratory, not a full statistical evaluation.']
 (base.OUT/'summary.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','summarize']);p.add_argument('--seed',type=int);a=p.parse_args()
 if a.command=='prepare':prepare()
 elif a.command=='run':base.run(a.seed,rollouts=3)
 else:summarize()
