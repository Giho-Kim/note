# Walker 10M FB: shared uniform-latent behavior

FB best checkpoints: W&B ICLR tilt on versus ICLR_FB tilt off, same actor LR 3e-5, training seeds 42–45. Tilt on seed 46 excluded for paired analysis. Best checkpoint step was validated against optimizer step and the peak W&B eval/task_reward_iqm history. Tilt off stores replay on CPU and tilt on on GPU; tilt-specific settings also differ.

32 z vectors sampled once from the uniform sphere in dimension 50 (seed 1701), reused exactly for all eight checkpoints. Every z uses the same environment reset seed across models and training seeds. Deterministic mean actor; 1000 steps / trajectory, sampled every five steps plus terminal; no tilt selection or reweighting. All 256 saved trajectory files were checked to contain the exact same candidate vectors and matching initial seeds. Walker is planar: all torso y coordinates are zero.

Occupancy H is discrete Shannon entropy in nats over common shared torso x/z bins of 0.5m × 0.1m, with each candidate/time step equally weighted. H is not a continuous differential entropy and bin choice matters. SE is across the four matched training checkpoint seeds, not over 32 z values. Within-z entropy measures average spread over time for one latent. Candidate-position mutual information is an empirical finite-sample statistic and can have positive bias. Speed and torso-angle entropies use common 0.5m/s and 24 angle bins.

| Metric | Tilt off | Tilt on | Paired on − off |
|---|---:|---:|---:|
| entropy_xz_nats | 5.912 ± 0.431 | 4.599 ± 0.219 | -1.313 ± 0.615 |
| entropy_xz_within_z_nats | 2.965 ± 0.447 | 1.726 ± 0.217 | -1.239 ± 0.612 |
| candidate_position_mi_nats | 2.947 ± 0.028 | 2.872 ± 0.042 | -0.074 ± 0.036 |
| entropy_x_nats | 4.356 ± 0.419 | 3.161 ± 0.153 | -1.195 ± 0.556 |
| entropy_z_nats | 2.342 ± 0.059 | 2.243 ± 0.058 | -0.099 ± 0.100 |
| entropy_vx_nats | 2.307 ± 0.329 | 1.538 ± 0.099 | -0.769 ± 0.393 |
| entropy_angle_nats | 2.936 ± 0.066 | 2.703 ± 0.092 | -0.234 ± 0.129 |
| end_x_std | 54.303 ± 14.742 | 18.246 ± 1.669 | -36.057 ± 14.320 |
| end_z_std | 0.294 ± 0.031 | 0.317 ± 0.028 | 0.023 ± 0.051 |
| mean_abs_end_x | 40.213 ± 11.881 | 8.685 ± 1.333 | -31.528 ± 12.309 |

Task-conditioned W&B IQM at each best checkpoint; the task inference procedures are distinct from the random-z trajectory probe.

| Task | Tilt off | Tilt on | Paired on − off |
|---|---:|---:|---:|
| stand | 952.69 ± 10.30 | 958.85 ± 10.23 | 6.16 ± 18.19 |
| walk | 916.33 ± 10.42 | 902.97 ± 10.68 | -13.36 ± 2.89 |
| run | 364.59 ± 14.87 | 385.55 ± 24.45 | 20.96 ± 31.19 |
| flip | 597.16 ± 29.24 | 590.43 ± 19.53 | -6.73 ± 46.08 |
| overall | 707.69 ± 7.09 | 709.45 ± 5.78 | 1.76 ± 12.54 |

Paired 95% t interval for on−off xz entropy: [-3.269, 0.643] nats (only four training seeds). The experiment cannot prove equality or establish causal benefit of sampling.

Grid sensitivity (x width × z width, paired on−off):
- 0.25m × 0.05m: -1.315 ± 0.623 nats.
- 0.5m × 0.1m: -1.313 ± 0.615 nats.
- 1.0m × 0.2m: -1.250 ± 0.592 nats.

![Occupancy and checkpoint entropies](occupancy_comparison.png)
