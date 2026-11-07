"""TD-JEPA Walker 10M reward-direction noise, same protocol as walker_reward_direction_noise.py (FB).

Checkpoints: downloads/ICLR_PROBE_JEPA/{tilt_on,tilt_off}/td_jepa/walker_10000000/<seed>/best.pickle
Identical to the FB run: shared inference sample (results/walker10m_reward_direction_noise/
inference_data.npz), noise eps from SeedSequence([9109, task, noise_seed]), reset seed
500000+noise_seed, isotropic N(0, sigma^2 I) added to z then renormalized to |z|.
Sigma=0 is evaluated fresh with the same seeds (no saved W&B scores).
Run with the zsrl env:  python analysis/walker_jepa_reward_direction_noise.py all
"""
import argparse, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

CKPT = Path('downloads/ICLR_PROBE_JEPA')
DATA = Path('results/walker10m_reward_direction_noise/inference_data.npz')
OUT = Path('results/walker10m_jepa_reward_direction_noise')
TASKS = ['stand', 'walk', 'run', 'flip']
SIGMAS = [0., .25, .5, 1.]
NOISE_SEEDS = [42, 43, 44, 45, 46]
MODES = ['tilt_off', 'tilt_on']
SEEDS = [42, 43]


def load(mode, seed):
    a = torch.load(CKPT / mode / 'td_jepa/walker_10000000' / str(seed) / 'best.pickle',
                   map_location='cpu', weights_only=False)
    a.to('cpu'); a._device = a.device = torch.device('cpu'); a.agent._model.to('cpu'); a.eval()
    for module in a.modules():
        if hasattr(module, 'device'):
            module.device = torch.device('cpu')
    return a


def run(mode, seed, task):
    from rewards import RewardFunctionConstructor
    torch.set_num_threads(1)
    dest = OUT / f'{mode}_seed{seed}_{task}.json'
    if dest.exists():
        return
    data = np.load(DATA)
    obs = torch.tensor(data['observations'], dtype=torch.float32)
    rc = RewardFunctionConstructor('walker', TASKS, 42, torch.device('cpu')); env = rc._env
    agent = load(mode, seed); task_index = TASKS.index(task)
    z = agent.infer_z(obs, torch.tensor(data[task], dtype=torch.float32)).astype(np.float64)
    radius = np.linalg.norm(z); rows = []
    for sigma in SIGMAS:
        for noise_seed in NOISE_SEEDS:
            eps = np.random.default_rng(np.random.SeedSequence([9109, task_index, noise_seed])).normal(size=z.shape)
            znoisy = z + sigma * eps; znoisy = radius * znoisy / np.linalg.norm(znoisy)
            env.task.random.seed(500000 + noise_seed); ts = env.reset(); reward = 0.
            while not ts.last():
                action, _ = agent.act(ts.observation['observations'], task=znoisy.astype(np.float32),
                                      step=None, sample=False)
                ts = env.step(action); reward += float(rc.reward_functions[task](env.physics))
            rows.append(dict(mode=mode, checkpoint_seed=seed, task=task, sigma=sigma, noise_seed=noise_seed,
                             reset_seed=500000 + noise_seed, cosine=float(z @ znoisy / radius ** 2),
                             latent_norm=float(radius), **{'return': reward}))
    dest.write_text(json.dumps(rows))
    print(mode, seed, task, 'done', flush=True)


def summarize():
    import pandas as pd
    from scipy.stats import trim_mean
    df = pd.DataFrame([r for p in sorted(OUT.glob('tilt_*_seed*_*.json')) for r in json.loads(p.read_text())])
    assert len(df) == len(MODES) * len(SEEDS) * len(TASKS) * len(SIGMAS) * len(NOISE_SEEDS), len(df)
    df.to_csv(OUT / 'rollouts.csv', index=False)
    ck = df.groupby(['mode', 'checkpoint_seed', 'task', 'sigma'], as_index=False).agg(
        iqm=('return', lambda x: trim_mean(x.to_numpy(), .25)), cosine=('cosine', 'mean'))
    avg = ck.groupby(['mode', 'checkpoint_seed', 'sigma'], as_index=False).agg(iqm=('iqm', 'mean'), cosine=('cosine', 'mean'))
    avg['task'] = '4-task mean'
    work = pd.concat([ck, avg], ignore_index=True); work.to_csv(OUT / 'checkpoint_iqm.csv', index=False)
    se = lambda v: v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan')
    def vals(mode, task, sigma):
        g = work[(work['mode'] == mode) & (work.task == task) & (work.sigma == sigma)].sort_values('checkpoint_seed')
        assert g.checkpoint_seed.tolist() == SEEDS; return g.iqm.to_numpy()
    lines = ['| Task | σ | Tilt off IQM ± SE | Tilt on IQM ± SE | On − off ± SE | Off drop vs σ=0 | On drop vs σ=0 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    rows = []
    for task in TASKS + ['4-task mean']:
        for sigma in SIGMAS:
            off, on = vals('tilt_off', task, sigma), vals('tilt_on', task, sigma)
            off0, on0 = vals('tilt_off', task, 0.), vals('tilt_on', task, 0.)
            r = dict(task=task, sigma=sigma, off=off.mean(), off_se=se(off), on=on.mean(), on_se=se(on),
                     diff=(on - off).mean(), diff_se=se(on - off), off_drop=(off - off0).mean(), on_drop=(on - on0).mean())
            rows.append(r)
            lines.append(f"| {task} | {sigma:g} | {r['off']:.1f} ± {r['off_se']:.1f} | {r['on']:.1f} ± {r['on_se']:.1f} | "
                         f"{r['diff']:+.1f} ± {r['diff_se']:.1f} | {r['off_drop']:+.1f} | {r['on_drop']:+.1f} |")
    pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
    cos = df.groupby('sigma').cosine.mean().round(3).to_dict()
    lines += ['', f'TD-JEPA Walker 10M best checkpoints from W&B ICLR_PROBE (seeds {SEEDS}; runs still training at download). '
              'Same noise/reset protocol as the FB table. σ=0 is evaluated fresh with the same five reset seeds, so all σ '
              'share one protocol. IQM over five rollouts per checkpoint/task/σ, then mean ± SE across checkpoint '
              f'seeds (n={len(SEEDS)}; SE is only indicative, nan when n=1). Mean cosine by σ: {cos}.']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['all', 'summarize'])
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS); a = p.parse_args()
    SEEDS[:] = a.seeds
    if a.command == 'all':
        OUT.mkdir(parents=True, exist_ok=True)
        from multiprocessing import get_context
        jobs = [(m, s, t) for m in MODES for s in SEEDS for t in TASKS]  # workers re-import SEEDS; seeds passed explicitly
        with get_context('spawn').Pool(len(jobs)) as pool:
            pool.starmap(run, jobs, chunksize=1)
    summarize()
