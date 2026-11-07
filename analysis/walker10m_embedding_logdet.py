"""Logdet of FB tilt proxy embeddings under common uniform-z / state probes."""
from pathlib import Path
import json,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import pandas as pd
from analyze_tilt_components import observations
from metamotivo.agents.tilt import sample_init_indices

OUT=Path('results/walker10m_embedding_logdet');OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
# The exact same 50 z values used in the latest behavior-entropy probe.
z=np.stack([np.load(f'results/walker10m_mebe_entropy_z50/tilt_off_seed42_z{i:03d}.npz')['latent'] for i in range(50)])
z=torch.as_tensor(z,dtype=torch.float32)
obs,steps=observations(731)
replicas=16;k=2
torch.manual_seed(1843)
indices=sample_init_indices(.99,steps,len(z)*replicas*k)
zrepeated=z[:,None,None,:].expand(len(z),replicas,k,z.shape[-1]).reshape(-1,z.shape[-1])
features={}
for mode in ['tilt_off','tilt_on']:
 for seed in range(42,46):
  path=Path(f'downloads/ICLR_FB_{mode}/fb/walker_10000000/{seed}/best.pickle')
  agent=torch.load(path,map_location='cpu',weights_only=False);agent.to('cpu');agent._device=torch.device('cpu');agent.eval()
  for module in agent.modules():
   if hasattr(module,'device'):module.device=torch.device('cpu')
  fs=[]
  with torch.no_grad():
   for start in range(0,len(indices),512):
    states=obs[indices[start:start+512]];zs=zrepeated[start:start+512]
    actions,_=agent.actor(states,zs,.05,sample=False)
    f1,f2=agent.FB.forward_representation_target(observation=states,z=zs,action=actions)
    fs.append((.5*(f1+f2)).cpu())
  # First average the two state-conditioned embeddings per candidate, matching
  # TiltLatentSelector.states_per_candidate; keep the 16 independent pairs.
  f=torch.cat(fs).reshape(len(z),replicas,k,-1).mean(2).reshape(len(z)*replicas,-1).numpy().astype(np.float64)
  features[mode,seed]=f
  np.savez_compressed(OUT/f'{mode}_{seed}_embeddings.npz',embedding=f.astype(np.float32),z=z.numpy(),indices=indices.numpy(),replicas=replicas,k=k)
  print(mode,seed,'shape',f.shape,'rms',np.sqrt(np.mean(f*f)),flush=True)
# ONE scalar for every model, not per-checkpoint normalization.
scale=float(np.sqrt(np.mean(np.concatenate(list(features.values()))**2)))
rows=[]
for (mode,seed),f in features.items():
 x=f/scale;gram=x.T@x/len(x);sign,raw=np.linalg.slogdet(gram);sign_r,ridge=np.linalg.slogdet(gram+.01*np.eye(gram.shape[0]));eigs=np.linalg.eigvalsh(gram)
 assert sign>0 and sign_r>0
 rows.append({'mode':mode,'seed':seed,'logdet_raw_unscaled':float(raw + 2*gram.shape[0]*np.log(scale)),'logdet':float(raw),'logdet_ridge_0.01':float(ridge),'trace':float(np.trace(gram)),'min_eigenvalue':float(eigs.min()),'max_eigenvalue':float(eigs.max()),'embedding_rms_raw':float(np.sqrt(np.mean(f*f)))})
df=pd.DataFrame(rows);df.to_csv(OUT/'per_checkpoint.csv',index=False)
lines=['| metric | tilt off mean ± SE | tilt on mean ± SE | paired on − off mean ± SE |','|---|---:|---:|---:|']
for metric in ['logdet_raw_unscaled','logdet','logdet_ridge_0.01','embedding_rms_raw']:
 a=df[df['mode']=='tilt_off'].sort_values('seed')[metric].to_numpy();b=df[df['mode']=='tilt_on'].sort_values('seed')[metric].to_numpy();fmt=lambda x:f'{x.mean():.3f} ± {x.std(ddof=1)/math.sqrt(len(x)):.3f}';lines.append(f'| {metric} | {fmt(a)} | {fmt(b)} | {fmt(b-a)} |')
lines+=['','Each checkpoint is evaluated on the same 50 uniform z and 16 pairs of offline initial states per z; each pair uses the mean forward-target embedding (F1+F2)/2 and actor mean action. State indices drawn with geometric ratio .99 from the same fixed offline observation bank. The Gram is uncentered E[ffᵀ], not covariance. All eight checkpoints share a single pooled scalar RMS; no per-model normalization or orthonormal alignment is used. Values are mean ± SE across the four matched training seeds. Learned embeddings may have different coordinate parameterizations; the scalar normalization does not establish an identified common feature basis. The saved tilt Gram is not used or modified.']
(OUT/'summary.md').write_text('\n'.join(lines)+'\n');(OUT/'metadata.json').write_text(json.dumps({'shared_rms_scale':scale,'ridge':.01,'z_count':50,'state_pairs_per_z':16,'states_per_pair':2,'observation_bank_seed':731,'state_index_seed':1843,'init_geom_ratio':.99,'gram':'uncentered second moment of averaged target-F embeddings','checkpoint_seeds':[42,43,44,45]},indent=2));print('\n'.join(lines))
