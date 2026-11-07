| Model | Checkpoint mean: rank corr norm² | Checkpoint mean: rank corr direction | Remove norm: TV | Remove direction: TV |
|---|---:|---:|---:|---:|
| fb (n=5) | 0.056 ± 0.070 | 0.454 ± 0.054 | 24.9% ± 2.5%p | 38.5% ± 3.1%p |
| td_jepa (n=5) | 0.167 ± 0.251 | 0.226 ± 0.262 | 27.7% ± 9.5%p | 30.9% ± 7.9%p |

Each trained checkpoint was evaluated at all five candidate seeds (42–46) and all five state-bank seeds (42–46). Candidate/state sampling results were averaged within each checkpoint first. The table then reports mean ± standard error across five independently trained checkpoints. Both algorithms use counterfactual uniform_mix=0.1. TV removal labels: removing norm compares against direction-only weights; removing direction compares against norm-only weights. TV is computed on initial candidate draw probabilities, before without-replacement depletion.
