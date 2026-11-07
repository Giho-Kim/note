# Walker 10M reward-direction noise, checkpoint seed 42

Scores are means over five noise and reset-seed pairs; same random noise vector and reset seed are used for both models. Only trained checkpoint seed 42 is evaluated.

For each task, z is inferred from a shared fixed set of 10,000 offline transitions; z′ = ||z|| (z + σ ε)/||z + σ ε||, ε ~ N(0,I). Norm is unchanged. The sigma=0 score uses the same reset seeds; changes are matched per noise/reset pair.

| task | σ=0 off/on | σ=.25 off/on | σ=.5 off/on | σ=1 off/on | σ=2 off/on |
|---|---:|---:|---:|---:|---:|
| stand | 924 / 969 | 820 / 958 | 707 / 859 | 594 / 660 | 426 / 398 |
| walk | 923 / 952 | 932 / 918 | 856 / 865 | 507 / 579 | 451 / 326 |
| run | 404 / 356 | 369 / 319 | 276 / 296 | 209 / 226 | 131 / 115 |
| flip | 664 / 581 | 548 / 505 | 343 / 465 | 260 / 373 | 231 / 242 |
| 4-task mean | 729 / 715 | 667 / 675 | 545 / 621 | 392 / 459 | 310 / 270 |

At σ=.5, per-task paired score changes relative to the same reset at σ=0 (mean ± SE over five perturbation/reset pairs):

| task | tilt off Δ | tilt on Δ |
|---|---:|---:|
| stand | -217 ± 136 | -110 ± 38 |
| walk | -68 ± 34 | -86 ± 35 |
| run | -128 ± 36 | -60 ± 33 |
| flip | -322 ± 92 | -116 ± 49 |
| 4-task mean | -184 ± 29 | -93 ± 24 |

SE is over noise/reset pairs, not training seeds; one checkpoint seed only. Results use common deterministic inference data sampled from the full RND dataset and can differ from earlier W&B scores.

![Noise response](noise_response.png)
