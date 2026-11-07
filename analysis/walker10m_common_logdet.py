"""Common-coordinate logdet diagnostic for saved 10M Walker trajectories."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('results/walker10m_uniform_behavior')
items={}
for mode in ['tilt_off','tilt_on']:
 for seed in range(42,46):
  x=np.concatenate([np.load(ROOT/f'{mode}_train{seed}_z{i:03d}.npz')['state'] for i in range(32)])
  items[mode,seed]=np.column_stack((x[:,0],x[:,2],x[:,3],np.sin(x[:,4]),np.cos(x[:,4])))
# A single reference fitted to the equally weighted pooled evaluation samples,
# ensuring that coordinates and scaling are identical across all checkpoints.
pooled=np.concatenate(list(items.values()));mean=pooled.mean(0);scale=pooled.std(0).clip(1e-6);ridge=.01
rows=[]
for (mode,seed),features in items.items():
 x=(features-mean)/scale;G=x.T@x/len(x)
 rows.append({'mode':mode,'seed':seed,'logdet':float(np.linalg.slogdet(np.eye(x.shape[1])+G/ridge)[1]),'n_samples':len(x)})
df=pd.DataFrame(rows);df.to_csv(ROOT/'physical_feature_logdet.csv',index=False)
a=df[df['mode']=='tilt_off'].sort_values('seed').logdet.to_numpy();b=df[df['mode']=='tilt_on'].sort_values('seed').logdet.to_numpy();f=lambda x:f'{x.mean():.3f} ± {x.std(ddof=1)/math.sqrt(len(x)):.3f}'
summary={'features':['torso_world_x','torso_height_z','torso_com_velocity_x','sin_torso_pitch','cos_torso_pitch'],'standardization':'mean and population std from pooled equally weighted samples of all eight checkpoints','reference_mean':mean.tolist(),'reference_std':scale.tolist(),'ridge':ridge,'definition':'logdet(I+E[phi phi^T]/ridge)','candidate_count':32,'checkpoint_seeds':[42,43,44,45],'tilt_off':f(a),'tilt_on':f(b),'paired_on_minus_off':f(b-a)}
(ROOT/'physical_feature_logdet.json').write_text(json.dumps(summary,indent=2));print(df.to_string(index=False));print(json.dumps(summary,indent=2))
