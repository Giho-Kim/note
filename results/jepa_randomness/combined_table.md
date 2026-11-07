| 모델 | 학습 seed | 후보 seed | 점수↔norm² 상관 | 점수↔direction 상관 | norm 제거 TV | direction 제거 TV |
|---|---:|---:|---:|---:|---:|---:|
| FB | 42 | 42 | 0.103 | 0.634 | 16.2% | 39.9% |
| FB | 43 | 43 | 0.125 | 0.352 | 25.5% | 32.1% |
| FB | 44 | 44 | -0.209 | 0.528 | 31.3% | 49.7% |
| FB | 45 | 45 | 0.118 | 0.365 | 25.7% | 32.4% |
| FB | 46 | 46 | 0.123 | 0.410 | 24.6% | 39.8% |
| JEPA | 46 | 42 | 0.039 ± 0.015 | 0.419 ± 0.008 | 17.24% ± 0.23%p | 21.35% ± 0.28%p |
| JEPA | 46 | 43 | 0.013 ± 0.017 | 0.433 ± 0.016 | 17.46% ± 0.39%p | 22.07% ± 0.19%p |
| JEPA | 46 | 44 | 0.028 ± 0.019 | 0.419 ± 0.010 | 17.35% ± 0.27%p | 21.95% ± 0.19%p |
| JEPA | 46 | 45 | 0.023 ± 0.016 | 0.419 ± 0.009 | 17.39% ± 0.15%p | 22.20% ± 0.14%p |
| JEPA | 46 | 46 | 0.040 ± 0.012 | 0.414 ± 0.010 | 17.30% ± 0.25%p | 21.66% ± 0.33%p |

JEPA: mean ± sample SD across five independently sampled episode banks, per candidate seed; one trained checkpoint (seed 46). FB retains the previous one-probe-per-checkpoint results. TV describes initial categorical selection probabilities before without-replacement depletion.
