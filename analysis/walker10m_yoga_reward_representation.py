"""Held-out reward regression in FB backward features, split by offline episode."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json,math
import numpy as np
import torch
import pandas as pd
root=Path('results/walker10m_yoga');data=np.load(root/'inference_data.npz');obs=torch.tensor(data['observations']);tasks=['arabesque','lying_down','legs_up','high_kick','one_foot','lunge_pose','sit_knees'];y=np.column_stack([data[t].reshape(-1) for t in tasks]).astype(np.float64)
torch.set_num_threads(4)
rng=np.random.default_rng(119);episode=rng.permutation(200);train=np.zeros(10000,dtype=bool)
for i in episode[:100]:train[i*50:(i+1)*50]=True
rows=[]
for mode in ['tilt_off','tilt_on']:
 for seed in range(42,46):
  a=torch.load(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{seed}/best.pickle',map_location='cpu',weights_only=False);a.to('cpu');a.eval()
  for module in a.modules():
   if hasattr(module,'device'):module.device=torch.device('cpu')
  with torch.no_grad():f=torch.cat([a.FB.backward_representation(x).cpu() for x in obs.split(512)]).numpy().astype(np.float64)
  fmean=f[train].mean(0);ymean=y[train].mean(0);X=f-fmean;Y=y-ymean
  gram=X[train].T@X[train]/train.sum(); ridge=1e-3*np.trace(gram)/len(gram)
  coef=np.linalg.solve(gram+ridge*np.eye(len(gram)),X[train].T@Y[train]/train.sum())
  pred=X[~train]@coef+ymean; mse=np.mean((pred-y[~train])**2,axis=0);base=np.mean((y[~train]-ymean)**2,axis=0)
  for j,task in enumerate(tasks):rows.append({'mode':mode,'seed':seed,'task':task,'test_mse':mse[j],'test_nmse':mse[j]/max(base[j],1e-12),'test_r2_reference_train_mean':1-mse[j]/max(base[j],1e-12),'ridge':ridge})
  print(mode,seed,flush=True)
df=pd.DataFrame(rows);df.to_csv(root/'reward_representation_gap.csv',index=False)
for task in tasks:
 a=df[(df['mode']=='tilt_off')&(df.task==task)].sort_values('seed').test_nmse.to_numpy();b=df[(df['mode']=='tilt_on')&(df.task==task)].sort_values('seed').test_nmse.to_numpy(); print(task,'nmse off,on,delta',round(a.mean(),3),round(b.mean(),3),round((b-a).mean(),3),'se',round((b-a).std(ddof=1)/2,3))
