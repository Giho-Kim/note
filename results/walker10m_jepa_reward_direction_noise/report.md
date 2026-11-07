| Task | σ | Tilt off IQM ± SE | Tilt on IQM ± SE | On − off ± SE | Off drop vs σ=0 | On drop vs σ=0 |
|---|---:|---:|---:|---:|---:|---:|
| stand | 0 | 934.7 ± nan | 935.8 ± nan | +1.1 ± nan | +0.0 | +0.0 |
| stand | 0.25 | 913.4 ± nan | 939.8 ± nan | +26.4 ± nan | -21.3 | +4.0 |
| stand | 0.5 | 923.6 ± nan | 908.0 ± nan | -15.6 ± nan | -11.1 | -27.7 |
| stand | 1 | 798.7 ± nan | 693.0 ± nan | -105.8 ± nan | -135.9 | -242.8 |
| walk | 0 | 873.2 ± nan | 782.9 ± nan | -90.3 ± nan | +0.0 | +0.0 |
| walk | 0.25 | 841.3 ± nan | 718.5 ± nan | -122.8 ± nan | -32.0 | -64.5 |
| walk | 0.5 | 730.9 ± nan | 579.5 ± nan | -151.4 ± nan | -142.4 | -203.4 |
| walk | 1 | 448.0 ± nan | 200.7 ± nan | -247.3 ± nan | -425.2 | -582.2 |
| run | 0 | 415.4 ± nan | 408.3 ± nan | -7.1 ± nan | +0.0 | +0.0 |
| run | 0.25 | 403.5 ± nan | 359.5 ± nan | -44.1 ± nan | -11.8 | -48.8 |
| run | 0.5 | 358.6 ± nan | 286.2 ± nan | -72.3 ± nan | -56.8 | -122.1 |
| run | 1 | 188.5 ± nan | 169.7 ± nan | -18.8 ± nan | -226.9 | -238.6 |
| flip | 0 | 595.5 ± nan | 486.4 ± nan | -109.1 ± nan | +0.0 | +0.0 |
| flip | 0.25 | 591.8 ± nan | 476.8 ± nan | -115.0 ± nan | -3.7 | -9.7 |
| flip | 0.5 | 517.9 ± nan | 473.7 ± nan | -44.2 ± nan | -77.6 | -12.8 |
| flip | 1 | 459.6 ± nan | 279.3 ± nan | -180.3 ± nan | -135.9 | -207.2 |
| 4-task mean | 0 | 704.7 ± nan | 653.4 ± nan | -51.3 ± nan | +0.0 | +0.0 |
| 4-task mean | 0.25 | 687.5 ± nan | 623.6 ± nan | -63.9 ± nan | -17.2 | -29.7 |
| 4-task mean | 0.5 | 632.7 ± nan | 561.9 ± nan | -70.9 ± nan | -72.0 | -91.5 |
| 4-task mean | 1 | 473.7 ± nan | 335.7 ± nan | -138.0 ± nan | -231.0 | -317.7 |

TD-JEPA Walker 10M best checkpoints from W&B ICLR_PROBE (seeds [42]; runs still training at download). Same noise/reset protocol as the FB table. σ=0 is evaluated fresh with the same five reset seeds, so all σ share one protocol. IQM over five rollouts per checkpoint/task/σ, then mean ± SE across checkpoint seeds (n=1; SE is only indicative, nan when n=1). Mean cosine by σ: {0.0: 1.0, 0.25: 0.969, 0.5: 0.889, 1.0: 0.693}.
