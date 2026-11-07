# Norm-only and coverage/gap experiments

Supported training entry point: `main_exorl.py`, FB and TD-JEPA.

Run three fresh 100K-data trainings with identical seeds, actor LR, architecture,
training steps, and sampling settings:

- Backbone: omit `--tilt`.
- Norm-only: `--tilt --tilt_score_mode norm`.
- D-LEVER: `--tilt --tilt_score_mode leverage`.

Explicitly set `--actor_learning_rate` in ALL three: enabling tilt otherwise
changes its default. Norm and leverage must share candidate multiplier, refresh,
uniform mix, goal mixture, warmup, and linear/softmax choice. Prefer the existing
linear weighting for this ablation: common scalar normalization cancels, whereas
softmax is sensitive to norm versus leverage score scales. Norm mode uses squared
norm of the identical averaged proxy, including goal candidates. It forbids
`--tilting_by_z`. Changing a trained checkpoint's sampler does not reproduce
norm-only training, so existing checkpoints cannot establish its learning effect.

## Shared reference and training logs

`diagnose_checkpoints.py` creates `results/coverage_gap_streaming/<domain>_reference.npz`
from a fixed offline observation sample. Reuse that exact file across methods.
To enable training-time diagnostics, add:

```
--diagnostic_reference results/coverage_gap_streaming/walker_reference.npz --eval_rollouts 10
```

At each evaluation, logs include existing task return IQM plus:

- `eval/<task>/coverage/logdet`: log det(I + E[xx^T]/0.01), where x is the
  observation standardized by the shared reference. It measures observation
  occupancy spread, not learned-embedding Gram volume or exhaustive coverage.
- `eval/<task>/approximation/reward_mse` and `reward_nmse`: linear reward fit
  on backward features (FB) / psi features (JEPA), trained on even episodes and
  tested on odd episodes. This is a reward representation proxy, NOT Bellman,
  successor-feature, or value approximation error. Task policies induce different
  evaluation distributions, so cross-method gaps include distribution effects.

W&B receives these metrics. Local `checkpoint_dir/diagnostics/metrics.jsonl` includes
step/config/metrics. Compressed NPZs retain observations, rewards, episode IDs,
returns and reference path for recomputation. These evaluation transitions never
enter the replay buffer. At least two episodes are needed; two is exploratory.
Use more episodes/seeds for conclusions. Compare logdet only within the same
domain and reference; high volume alone does not establish better task coverage.

## Existing checkpoints

```
MUJOCO_GL=egl /home/core/anaconda3/envs/zsrl/bin/python diagnose_checkpoints.py \
  --root downloads --transitions 100000 --rollouts 2
```

Evaluates every matching config.json + *.pt pair, records per-checkpoint metrics
and errors, and skips completed checkpoints on rerun. `--limit 1` is a smoke run.
Use `--transitions 10000000` for the 10M set, or `--transitions 0` for all sizes. Existing TD-JEPA pickles can use this
same format (config.json beside *.pt); no TD-JEPA saved_models directory was found
locally during the initial inventory. Full norm-only comparisons require training.

Sphere-pool refresh diagnostics also log candidate/selected mean squared proxy norm,
mean score, score divided by normalized squared norm (directional component),
feature scale, maximum candidate score and candidate count under `tilt/sphere_refresh/`.
They describe the most recent sphere refresh, not goal-pool or free-competition
final selections. Raw evaluation artifacts include reference arrays for reproduction.
Run `python summarize_coverage_gap.py` for task CSV and method/domain summary.

The initial full-buffer evaluator exhausted memory on quadruped. The current
runner streams a fixed seeded set of episodes for z inference (up to the configured
inference sample count), shared across checkpoints. This is a diagnostic protocol,
not bit-for-bit reproduction of historical evaluation: inference observations may
come from outside a particular run's 100K training subset. Evaluation environments
are reset to the same seed after relabeling. Use `--output
results/coverage_gap_streaming`; do not combine with the earlier partial results.
