| 모델 | 학습 seed | 후보 seed | 점수↔norm² 상관 | 점수↔direction 상관 | norm 제거 TV | direction 제거 TV |
|---|---:|---:|---:|---:|---:|---:|
| fb | 42 | 42 | 0.081 ± 0.018 | 0.640 ± 0.006 | 16.5% ± 0.3%p | 40.6% ± 0.8%p |
| fb | 43 | 43 | 0.123 ± 0.009 | 0.351 ± 0.013 | 25.6% ± 0.4%p | 31.8% ± 0.3%p |
| fb | 44 | 44 | -0.217 ± 0.019 | 0.529 ± 0.018 | 31.6% ± 0.6%p | 49.6% ± 0.5%p |
| fb | 45 | 45 | 0.113 ± 0.012 | 0.373 ± 0.010 | 25.5% ± 0.4%p | 32.5% ± 0.3%p |
| fb | 46 | 46 | 0.157 ± 0.017 | 0.390 ± 0.014 | 24.8% ± 0.5%p | 39.4% ± 0.3%p |
| td_jepa | 42 | 42 | 0.982 ± 0.001 | -0.766 ± 0.006 | 64.7% ± 0.2%p | 25.5% ± 0.2%p |
| td_jepa | 43 | 43 | -0.317 ± 0.008 | 0.622 ± 0.008 | 21.0% ± 0.3%p | 44.3% ± 0.5%p |
| td_jepa | 44 | 44 | -0.376 ± 0.005 | 0.671 ± 0.005 | 21.2% ± 0.2%p | 53.7% ± 0.3%p |
| td_jepa | 45 | 45 | 0.234 ± 0.011 | 0.343 ± 0.019 | 15.4% ± 0.2%p | 17.2% ± 0.2%p |
| td_jepa | 46 | 46 | 0.355 ± 0.024 | 0.239 ± 0.021 | 15.1% ± 0.2%p | 13.7% ± 0.3%p |

All FB and JEPA rows use matching training/candidate seeds 42–46. Each checkpoint used five independently sampled episode banks with seeds 42–46. Both counterfactual selection distributions use uniform_mix=0.1. TV is for the initial candidate probabilities before without-replacement depletion. JEPA seed 46 has a saved best checkpoint although its W&B run status is failed.
