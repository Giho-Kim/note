"""Decompose checkpoint tilt q(x)=||x||^2 * u^T(G+lambda I)^-1 u / N_eff.
Uses cached sphere/goal candidates, fresh geometrically sampled states, frozen
checkpoint Gram; no training or Gram update. Records reproducible candidate arrays.
"""
import json, math
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from metamotivo.agents.tilt import sample_init_indices, weighted_select

ROOT=Path('downloads/ICLR_selected')
OUT=Path('results/tilt_components')

def observations(seed=731):
    rng=np.random.default_rng(seed)
    chunks=[];steps=[]
    with np.load('datasets/walker/rnd/dataset.npz',allow_pickle=True) as ds:
        keys=list(ds.files);rng.shuffle(keys)
        for key in keys[:40]:
            ep=ds[key].item()['observation']
            # Keep all early states, matching the geometric weighting used by tilt.
            chunks.append(ep);steps.append(np.arange(len(ep)))
    return torch.as_tensor(np.concatenate(chunks),dtype=torch.float32),torch.as_tensor(np.concatenate(steps))

def metrics(norm,direction,score,mix,temperature,linear):
    norm,direction,score=[np.asarray(x,dtype=np.float64) for x in [norm,direction,score]]
    logn,logd=np.log(norm.clip(1e-30)),np.log(direction.clip(1e-30))
    var=float(np.var(logn+logd));cov=float(np.mean((logn-logn.mean())*(logd-logd.mean())))
    n=max(1,len(score)//10)
    top=lambda x:set(np.argsort(x)[-n:].tolist())
    def prob(s):
        if linear:w=s.clip(0);w=w/w.sum()
        else:w=np.exp((s-s.max())/temperature);w=w/w.sum()
        return mix/len(s)+(1-mix)*w
    fullp=prob(score)
    result={'rho_score_norm2':float(spearmanr(score,norm).statistic),
            'rho_score_direction':float(spearmanr(score,direction).statistic),
            'rho_norm_direction':float(spearmanr(norm,direction).statistic),
            'log_norm_sd':float(logn.std()),'log_direction_sd':float(logd.std()),
            'log_variance_norm_share':(float(logn.var())+cov)/var,
            'log_variance_direction_share':(float(logd.var())+cov)/var,
            'top10_overlap_norm':len(top(score)&top(norm))/n,
            'top10_overlap_direction':len(top(score)&top(direction))/n,
            'prob_tv_norm':float(abs(fullp-prob(norm)).sum()/2),
            'prob_tv_direction':float(abs(fullp-prob(direction)).sum()/2)}
    for label,s in [('full',score),('norm',norm),('direction',direction),('uniform',np.ones_like(score))]:
        enrich_n=[];enrich_d=[]
        for seed in range(30):
            torch.manual_seed(8000+seed)
            idx,_,_=weighted_select(torch.tensor(s),temperature,n,mix,linear)
            idx=idx.numpy()
            enrich_n.append(norm[idx].mean()/norm.mean());enrich_d.append(direction[idx].mean()/direction.mean())
        result[label+'_selected_norm_enrichment']=float(np.mean(enrich_n))
        result[label+'_selected_direction_enrichment']=float(np.mean(enrich_d))
    return result

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--fresh-candidates', action='store_true')
    parser.add_argument('--analysis-seeds', nargs='+', type=int, default=[9100,9101,9102])
    parser.add_argument('--paired-fb-seeds', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--observation-seed', type=int, default=731)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--paired-all-seeds', action='store_true')
    parser.add_argument('--checkpoint-seeds', nargs='+', type=int, default=None)
    parser.add_argument('--uniform-mix-override', type=float, default=None)
    parser.add_argument('--algorithm', choices=['fb','td_jepa'], default=None)
    args=parser.parse_args()
    output=args.output
    torch.set_num_threads(4);output.mkdir(parents=True,exist_ok=True)
    obs,steps=observations(args.observation_seed);rows=[]
    for path in sorted(args.root.glob('*/walker_100000/*/best.pickle')):
        if args.algorithm and path.parts[-4] != args.algorithm:continue
        if args.checkpoint_seeds and int(path.parent.name) not in args.checkpoint_seeds:continue
        a=torch.load(path,map_location='cpu',weights_only=False);a.to('cpu');a._device=torch.device('cpu');a.eval()
        jepa=hasattr(a,'agent')
        if jepa:a.device=torch.device('cpu');a.agent._model.to('cpu')
        for module in a.modules():
            if hasattr(module,'device'):module.device=torch.device('cpu')
        t=a.tilt;c=json.loads((path.parent/'config.json').read_text())
        assert not c['tilting_by_z'] and c['tilt_linear']
        gram=t.gram;alpha=c['tilt_ridge_alpha'];lam=max(alpha*float(torch.trace(gram))/gram.shape[0],c['tilt_ridge_min'])
        inv=torch.linalg.pinv(gram+lam*torch.eye(gram.shape[0]))
        print('Loaded',path,'saved step',a._name,'Gram dim',gram.shape[0],flush=True)
        effective_mix=t.uniform_mix if args.uniform_mix_override is None else args.uniform_mix_override
        seeds=[c['seed']] if args.paired_all_seeds or (args.paired_fb_seeds and not jepa) else args.analysis_seeds
        for replica,analysis_seed in enumerate(seeds):
            torch.manual_seed(analysis_seed);pools=[];labels=[]
            for kind,key in [('sphere','_candidate_z'),('goal','goal_candidate_z')]:
                if args.fresh_candidates:
                    with torch.no_grad():
                        if kind=='sphere':z=a.sample_z(size=2048)
                        elif jepa:z=a.sample_goal_z(obs,size=2048)
                        else:
                            goal_obs=obs[torch.randint(len(obs),(2048,))]
                            z=math.sqrt(a._z_dimension)*torch.nn.functional.normalize(a.FB.backward_representation(goal_obs),dim=1)
                else:
                    z=getattr(t,key,None)
                    if z is None:raise RuntimeError(f'Missing {kind} cache in {path}')
                    z=z[torch.randperm(len(z))[:2048]].detach()
                k=max(1,t.states_per_candidate);zr=z.repeat_interleave(k,0)
                ix=sample_init_indices(t.init_geom_ratio,steps,len(zr));fs=[]
                for start in range(0,len(zr),512):
                    with torch.no_grad():
                        if jepa:
                            model=a.agent._model
                            init=model._phi_rgb_encoder(model._augmentator(model._normalize(obs[ix[start:start+512]])))
                            _,f=a.agent.score_and_grad(init,zr[start:start+512])
                        else:_,f=a.score_and_features(obs[ix[start:start+512]],zr[start:start+512],step=0)
                    fs.append(f.detach())
                features=torch.cat(fs).reshape(len(z),k,-1).mean(1)
                x=t.normalized_features(features)
                norm=x.square().sum(1);u=x/norm.sqrt().clamp_min(1e-20)[:,None]
                direction=((u@inv)*u).sum(1)
                score=norm*direction/t.n_eff
                actual=a.agent.score_from_features(features,z) if jepa else a.score_from_features(features,z)
                assert torch.allclose(score,actual,rtol=0.003,atol=1e-7),'Score decomposition failed'
                pools.append((norm.numpy(),direction.numpy(),score.numpy()));labels.extend([kind]*len(z))
            arrays=[np.concatenate([p[i] for p in pools]) for i in range(3)]
            for kind in ['combined','sphere','goal']:
                mask=np.ones(len(labels),dtype=bool) if kind=='combined' else np.array(labels)==kind
                values=[x[mask] for x in arrays]
                row={'algorithm':c['algorithm'],'seed':c['seed'],'step':str(a._name),'replica':replica,'analysis_seed':analysis_seed,'observation_seed':args.observation_seed,'fresh_candidates':args.fresh_candidates,'uniform_mix_effective':effective_mix,'pool':kind,**metrics(*values,effective_mix,t.temperature,t.linear)}
                rows.append(row)
            np.savez_compressed(output/f'{c["algorithm"]}_{c["seed"]}_replica{replica}.npz',norm2=arrays[0],direction=arrays[1],score=arrays[2],pool=np.array(labels),ridge=lam,checkpoint=str(path))
            print(' replica',replica,'norm rho',rows[-3]['rho_score_norm2'],'direction rho',rows[-3]['rho_score_direction'],flush=True)
        (output/'results.json').write_text(json.dumps(rows,indent=2))
    import pandas as pd
    df=pd.DataFrame(rows);df.to_csv(output/'results.csv',index=False)
    summary=df[df.pool=='combined'].groupby(['algorithm','seed']).mean(numeric_only=True)
    summary.to_csv(output/'summary.csv')
    print(summary[['rho_score_norm2','rho_score_direction','top10_overlap_norm','top10_overlap_direction','prob_tv_norm','prob_tv_direction']].to_string())

if __name__=='__main__':main()
