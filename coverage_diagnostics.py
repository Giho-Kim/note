"""Common-coordinate occupancy and held-out linear reward approximation diagnostics.

The reference NPZ must contain mean and scale fitted ONCE on a shared offline
observation set. logdet is log det(I + E[xx^T]/ridge); never compare domains.
Reward gap is held-out linear reward prediction MSE, not a value-function gap.
"""
import numpy as np
import torch


def summarize(agent, observations, rewards, episodes, reference, ridge=0.01):
    obs = np.asarray(observations, dtype=np.float64)
    mean, scale = np.asarray(reference['mean']), np.asarray(reference['scale'])
    if obs.ndim != 2 or mean.shape != (obs.shape[1],) or scale.shape != mean.shape:
        raise ValueError("Reference observation dimension does not match evaluation observations")
    if not np.isfinite(obs).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Observations/reference must be finite and scales positive")
    x = (obs - mean) / scale
    gram = x.T @ x / len(x)
    metrics = {'coverage/logdet': float(np.linalg.slogdet(np.eye(x.shape[1]) + gram / ridge)[1]),
               'coverage/n_observations': len(x)}
    device = agent.device if hasattr(agent, "agent") else next(agent.parameters()).device
    with torch.no_grad():
        chunks = []
        for chunk in np.array_split(obs, max(1, (len(obs) + 1023)//1024)):
            tensor = torch.as_tensor(chunk, dtype=torch.float32, device=device)
            features = (agent.agent._model.psi(tensor) if hasattr(agent, 'agent')
                        else agent.FB.backward_representation(tensor))
            chunks.append(features.cpu().numpy())
    features = np.concatenate(chunks).astype(np.float64)
    train = np.asarray(episodes) % 2 == 0
    if not train.any() or train.all():
        return metrics
    # Scale on training episodes only; hold out whole episodes, not adjacent steps.
    mean, scale = features[train].mean(0), features[train].std(0).clip(1e-6)
    f = np.c_[(features-mean)/scale, np.ones(len(features))]
    y = np.asarray(rewards)
    penalty = np.eye(f.shape[1]) * ridge
    penalty[-1, -1] = 0
    coef = np.linalg.solve(f[train].T @ f[train] / train.sum() + penalty,
                           f[train].T @ y[train] / train.sum())
    mse = float(np.mean((f[~train] @ coef-y[~train])**2))
    metrics['approximation/reward_mse'] = mse
    metrics['approximation/reward_nmse'] = mse / max(float(np.mean((y[~train]-y[train].mean())**2)), 1e-12)
    return metrics
