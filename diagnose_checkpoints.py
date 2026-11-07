"""Evaluate local FB/TD-JEPA pickles with shared observation coordinates.

Example: MUJOCO_GL=egl python diagnose_checkpoints.py --root downloads --rollouts 2
Outputs per-checkpoint JSON and raw trajectories; errors are recorded, not hidden.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from analyze_tilt_readiness import load_observations
from evaluate_downloads import find_runs, build_z_source
from rewards import RewardFunctionConstructor
from agents.workspaces import OfflineRLWorkspace
from utils import set_seed_everywhere


def streaming_source(config, rc, seed):
    if config['domain_name'] == 'point_mass_maze':
        return build_z_source(config, rc, torch.device('cpu'))
    dataset = Path('datasets') / config['domain_name'] / config['exploration_algorithm'] / 'dataset.npz'
    rng = np.random.default_rng(seed)
    observations, reward_parts = [], {task: [] for task in config['eval_tasks']}
    n = config.get('z_inference_steps', 10000)
    with np.load(dataset, allow_pickle=True) as archive:
        keys = list(archive.files)
        rng.shuffle(keys)
        total = 0
        for key in keys:
            obs, rewards = rc.process_episode(archive[key].item())
            observations.append(obs)
            for task in reward_parts:
                reward_parts[task].append(rewards[task])
            total += len(obs)
            if total >= n:
                break
    obs = np.concatenate(observations)[:n]
    return {'observations_z': torch.as_tensor(obs, dtype=torch.float32),
            'rewards_z': {task: torch.as_tensor(np.concatenate(parts)[:n, None], dtype=torch.float32)
                          for task, parts in reward_parts.items()}}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('downloads'))
    p.add_argument('--output', type=Path, default=Path('results/coverage_gap_streaming'))
    p.add_argument('--rollouts', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--transitions', type=int, default=100000)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    sources = {}
    for folder, config, checkpoints in find_runs(args.root):
        if args.transitions and config.get('dataset_transitions') != args.transitions:
            continue
        for checkpoint in checkpoints:
            if args.limit and count >= args.limit:
                return
            count += 1
            out = args.output / folder.relative_to(args.root) / checkpoint.stem
            out.mkdir(parents=True, exist_ok=True)
            if (out/'metrics.json').exists():
                continue
            try:
                set_seed_everywhere(args.seed)
                domain = config['domain_name']
                ref = args.output / f'{domain}_reference.npz'
                if not ref.exists():
                    obs = load_observations(Path('datasets')/domain/config['exploration_algorithm']/'dataset.npz', 10000, np.random.default_rng(args.seed)).numpy()
                    np.savez(ref, mean=obs.mean(0), scale=obs.std(0).clip(1e-6), seed=args.seed)
                agent = torch.load(checkpoint, map_location='cpu', weights_only=False)
                agent.to('cpu')
                agent._device = torch.device('cpu')
                if hasattr(agent, 'agent'):
                    agent.device = torch.device('cpu')
                    agent.agent._model.to('cpu')
                for module in agent.modules():
                    if hasattr(module, 'device'):
                        module.device = torch.device('cpu')
                rc = RewardFunctionConstructor(domain, config['eval_tasks'], args.seed, torch.device('cpu'))
                source_key = (domain, config['exploration_algorithm'], config['dataset_transitions'], tuple(config['eval_tasks']))
                if source_key not in sources:
                    sources[source_key] = streaming_source(config, rc, args.seed)
                source = sources[source_key]
                # Reset evaluation environment after inference-data relabeling.
                rc = RewardFunctionConstructor(domain, config['eval_tasks'], args.seed, torch.device('cpu'))
                ws = OfflineRLWorkspace.__new__(OfflineRLWorkspace)
                ws.domain_name, ws.env = domain, rc._env
                ws.reward_functions, ws.distance_functions = rc.reward_functions, getattr(rc, 'distance_functions', None)
                ws.eval_rollouts, ws.eval_std, ws.train_std = args.rollouts, config.get('std_dev_eval', 0.05), None
                ws.model_dir, ws.diagnostic_reference = out, str(ref.resolve())
                ws.__dict__.update(source)
                metrics = ws.eval(agent, config['eval_tasks'])
                (out/'metrics.json').write_text(json.dumps({'checkpoint':str(checkpoint), 'config':config, 'seed':args.seed, 'rollouts':args.rollouts, 'reference':str(ref), 'metrics':{k:float(v) for k,v in metrics.items()}}, indent=2))
                print(f'Completed {checkpoint}', flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                (out/'error.txt').write_text(str(exc))

if __name__ == '__main__':
    main()
