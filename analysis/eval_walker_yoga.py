"""Evaluate 10M Walker FB best checkpoints on seven zero-shot yoga rewards.

Build one common reward-inference set from offline RND transitions. The same
inference transitions and environment reset seeds are used for every model.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.stats import trim_mean
from rewards import RewardFunctionConstructor

OUT=Path('results/walker10m_yoga')
TASKS=['arabesque','lying_down','legs_up','high_kick','one_foot','lunge_pose','sit_knees']

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    rc=RewardFunctionConstructor('walker',TASKS,42,torch.device('cpu'))
    rng=np.random.default_rng(4242);physics=[];actions=[];records=[]
    path=Path('datasets/walker/rnd/dataset.npz')
    with np.load(path,allow_pickle=True) as ds:
      names=np.array(ds.files); selected=rng.choice(names,size=200,replace=False)
      for name in selected:
        ep=ds[str(name)].item();num=min(len(ep['physics']),len(ep['action'])-1)
        indices=rng.integers(0,num,size=50)
        physics.append(ep['physics'][indices]);actions.append(ep['action'][indices+1]);records.append({'episode':str(name),'indices':indices.tolist()})
    phy=np.concatenate(physics);act=np.concatenate(actions)
    obs,rewards=rc.process_timesteps(phy,act)
    np.savez_compressed(OUT/'inference_data.npz',observations=obs.cpu().numpy(),**{t:rewards[t].cpu().numpy() for t in TASKS})
    (OUT/'inference_selection.json').write_text(json.dumps({'dataset':str(path),'seed':4242,'episodes':records},indent=2))
    print('Prepared',len(obs),'offline transitions, reward means:',{k:float(v.mean()) for k,v in rewards.items()},flush=True)

def run(seed,rollouts):
    torch.set_num_threads(1);source=np.load(OUT/'inference_data.npz');obs=torch.as_tensor(source['observations'],dtype=torch.float32)
    rc=RewardFunctionConstructor('walker',TASKS,42,torch.device('cpu'));env=rc._env
    for mode in ['tilt_off','tilt_on']:
      path=Path(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{seed}/best.pickle')
      agent=torch.load(path,map_location='cpu',weights_only=False);agent.to('cpu');agent._device=torch.device('cpu');agent.eval();agent.std_dev_schedule=.05
      for module in agent.modules():
        if hasattr(module,'device'):module.device=torch.device('cpu')
      for task in TASKS:
        dest=OUT/f'{mode}_seed{seed}_{task}.json'
        if dest.exists():continue
        z=agent.infer_z(obs,torch.as_tensor(source[task],dtype=torch.float32))
        rewards=[]
        for i in range(rollouts):
          env.task.random.seed(700000+i)
          timestep=env.reset();total=0.;steps=0
          while not timestep.last():
            action,_=agent.act(timestep.observation['observations'],task=z,step=None,sample=False)
            timestep=env.step(action);total+=float(rc.reward_functions[task](env.physics));steps+=1
          rewards.append(total)
        record={'mode':mode,'checkpoint_seed':seed,'task':task,'checkpoint':str(path),'rollout_reset_seeds':[700000+i for i in range(rollouts)],'returns':rewards,'episode_reward_iqm':float(trim_mean(rewards,.25)),'episode_reward_mean':float(np.mean(rewards)),'steps':steps,'inference_z':z.tolist(),'inference_dataset':'inference_data.npz'}
        dest.write_text(json.dumps(record,indent=2));print(mode,seed,task,'IQM',record['episode_reward_iqm'],flush=True)

def summarize():
    import pandas as pd,math
    rows=[json.loads(p.read_text()) for p in OUT.glob('tilt_*_seed*_*.json')];df=pd.DataFrame(rows)
    assert len(df)==56, f'Expected 56 model-task rows, found {len(df)}'
    df.drop(columns=['returns','inference_z','rollout_reset_seeds']).to_csv(OUT/'per_checkpoint.csv',index=False)
    lines=['| Task | Tilt off (mean ± SE) | Tilt on (mean ± SE) | Paired on − off (mean ± SE) |','|---|---:|---:|---:|']
    details={}
    for task in TASKS:
      off=df[(df['mode']=='tilt_off')&(df.task==task)].sort_values('checkpoint_seed').episode_reward_iqm.to_numpy();on=df[(df['mode']=='tilt_on')&(df.task==task)].sort_values('checkpoint_seed').episode_reward_iqm.to_numpy();f=lambda x:f'{x.mean():.1f} ± {x.std(ddof=1)/math.sqrt(len(x)):.1f}'
      lines.append(f'| {task} | {f(off)} | {f(on)} | {f(on-off)} |');details[task]={'off':off.tolist(),'on':on.tolist()}
    grouped=df.groupby(['mode','checkpoint_seed']).episode_reward_iqm.mean()
    off=grouped.loc['tilt_off'].sort_index().to_numpy();on=grouped.loc['tilt_on'].sort_index().to_numpy();f=lambda x:f'{x.mean():.1f} ± {x.std(ddof=1)/math.sqrt(len(x)):.1f}'
    lines.append(f'| 7-task mean | {f(off)} | {f(on)} | {f(on-off)} |')
    details['7-task mean']={'off':off.tolist(),'on':on.tolist()}
    lines+=['','IQM is 25% trimmed mean of 10 rollout returns per checkpoint/task; mean ± SE is across matched checkpoint seeds 42–45. Both methods use identical offline inference transitions and reset seeds. The inference source is a fixed stratified sample from the full 10M RND dataset, not necessarily the precise inference samples used by historical runs. Each reward is summed over the 1000-step episode.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n');(OUT/'paired_scores.json').write_text(json.dumps(details,indent=2));print('\n'.join(lines),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','summarize']);p.add_argument('--seed',type=int);p.add_argument('--rollouts',type=int,default=10);a=p.parse_args()
 if a.command=='prepare':prepare()
 elif a.command=='run':run(a.seed,a.rollouts)
 else:summarize()
