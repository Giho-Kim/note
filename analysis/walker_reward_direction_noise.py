"""FB Walker reward-inferred latent direction robustness with paired isotropic noise."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from rewards import RewardFunctionConstructor
OUT=Path('results/walker10m_reward_direction_noise')
TASKS=['stand','walk','run','flip']
SIGMAS=[0.,.25,.5,1.,2.]
NOISE_SEEDS=[42,43,44,45,46]

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 selection=json.loads(Path('results/walker10m_yoga/inference_selection.json').read_text())
 rc=RewardFunctionConstructor('walker',TASKS,42,torch.device('cpu'));physics=[];actions=[]
 with np.load(selection['dataset'],allow_pickle=True) as ds:
  for row in selection['episodes']:
   ep=ds[row['episode']].item();idx=np.asarray(row['indices']);physics.append(ep['physics'][idx]);actions.append(ep['action'][idx+1])
 obs,rewards=rc.process_timesteps(np.concatenate(physics),np.concatenate(actions))
 np.savez_compressed(OUT/'inference_data.npz',observations=obs.numpy(),**{k:v.numpy() for k,v in rewards.items()})
 print('inference sample',len(obs),{k:round(float(v.mean()),4) for k,v in rewards.items()},flush=True)

def run(mode, checkpoint_seed, max_sigma):
 torch.set_num_threads(1);data=np.load(Path('results/walker10m_reward_direction_noise/inference_data.npz'));OUT.mkdir(parents=True,exist_ok=True);obs=torch.tensor(data['observations'],dtype=torch.float32)
 rc=RewardFunctionConstructor('walker',TASKS,42,torch.device('cpu'));env=rc._env
 checkpoint=Path(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{checkpoint_seed}/best.pickle')
 agent=torch.load(checkpoint,map_location='cpu',weights_only=False);agent.to('cpu');agent._device=torch.device('cpu');agent.eval();agent.std_dev_schedule=.05
 for module in agent.modules():
  if hasattr(module,'device'):module.device=torch.device('cpu')
 for task_index,task in enumerate(TASKS):
  z=agent.infer_z(obs,torch.tensor(data[task],dtype=torch.float32)).astype(np.float64);radius=np.linalg.norm(z)
  for sigma in [x for x in SIGMAS if x <= max_sigma]:
   for noise_seed in NOISE_SEEDS:
    dest=OUT/f'{mode}_{task}_sigma{sigma:g}_noise{noise_seed}.json'
    if dest.exists():continue
    rng=np.random.default_rng(np.random.SeedSequence([9109,task_index,noise_seed]));eps=rng.normal(size=z.shape)
    # Isotropic N(0,I) added to radius-sqrt(d) z; normalize back to original norm.
    znoisy=z+sigma*eps;znoisy=radius*znoisy/np.linalg.norm(znoisy)
    cosine=float(np.dot(z,znoisy)/(radius*radius))
    env.task.random.seed(500000+noise_seed);ts=env.reset();reward=0.;length=0
    while not ts.last():
     action,_=agent.act(ts.observation['observations'],task=znoisy.astype(np.float32),step=None,sample=False)
     ts=env.step(action);reward+=float(rc.reward_functions[task](env.physics));length+=1
    record={'mode':mode,'checkpoint_seed':checkpoint_seed,'task':task,'sigma':sigma,'noise_seed':noise_seed,'reset_seed':500000+noise_seed,'return':reward,'cosine':cosine,'steps':length,'latent_norm':radius,'checkpoint':str(checkpoint)}
    dest.write_text(json.dumps(record,indent=2))
   print(mode,task,'sigma',sigma,'complete',flush=True)

def summarize():
 import pandas as pd
 rows=[json.loads(p.read_text()) for p in OUT.glob('tilt_*_sigma*_noise*.json')];df=pd.DataFrame(rows);assert len(df)==200,len(df)
 df.to_csv(OUT/'rollouts.csv',index=False)
 table=[]
 for task in TASKS+['4-task mean']:
  data=df if task=='4-task mean' else df[df.task==task]
  if task=='4-task mean':data=data.groupby(['mode','sigma','noise_seed'],as_index=False)[['return','cosine']].mean()
  for sigma in SIGMAS:
   a=data[(data['mode']=='tilt_off')&(data.sigma==sigma)].sort_values('noise_seed');b=data[(data['mode']=='tilt_on')&(data.sigma==sigma)].sort_values('noise_seed')
   a0=data[(data['mode']=='tilt_off')&(data.sigma==0)].sort_values('noise_seed');b0=data[(data['mode']=='tilt_on')&(data.sigma==0)].sort_values('noise_seed')
   av=a['return'].to_numpy();bv=b['return'].to_numpy();da=av-a0['return'].to_numpy();db=bv-b0['return'].to_numpy()
   table.append({'task':task,'sigma':sigma,'cosine_off':a.cosine.mean(),'cosine_on':b.cosine.mean(),'return_off':av.mean(),'return_on':bv.mean(),'return_off_se_over_noise_reset':av.std(ddof=1)/math.sqrt(5),'return_on_se_over_noise_reset':bv.std(ddof=1)/math.sqrt(5),'delta_off':da.mean(),'delta_on':db.mean(),'delta_off_se':da.std(ddof=1)/math.sqrt(5),'delta_on_se':db.std(ddof=1)/math.sqrt(5),'paired_robustness_delta_on_minus_off':(db-da).mean(),'paired_robustness_delta_se':(db-da).std(ddof=1)/math.sqrt(5)})
 dfout=pd.DataFrame(table);dfout.to_csv(OUT/'summary.csv',index=False)
 print(dfout.round(3).to_string(index=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','summarize']);p.add_argument('--mode',choices=['tilt_on','tilt_off']);p.add_argument('--seed',type=int,default=42);p.add_argument('--max-sigma',type=float,default=2.0);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();OUT=a.output
 if a.command=='prepare':prepare()
 elif a.command=='run':run(a.mode,a.seed,a.max_sigma)
 else:summarize()
