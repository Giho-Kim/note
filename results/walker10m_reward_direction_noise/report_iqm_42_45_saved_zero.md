| Task | σ | Tilt off IQM ± SE | Tilt on IQM ± SE | On − off ± SE |
|---|---:|---:|---:|---:|
| stand | 0 | 952.7 ± 10.3 | 958.8 ± 10.2 | +6.2 ± 18.2 |
| stand | 0.25 | 910.4 ± 16.6 | 930.8 ± 12.8 | +20.4 ± 20.4 |
| stand | 0.5 | 727.8 ± 27.3 | 839.9 ± 24.8 | +112.1 ± 8.4 |
| stand | 1 | 543.4 ± 30.6 | 675.6 ± 35.0 | +132.2 ± 54.9 |
| walk | 0 | 916.3 ± 10.4 | 903.0 ± 10.7 | -13.4 ± 2.9 |
| walk | 0.25 | 895.6 ± 28.8 | 870.6 ± 21.1 | -25.0 ± 22.3 |
| walk | 0.5 | 844.4 ± 41.7 | 804.1 ± 34.7 | -40.3 ± 36.8 |
| walk | 1 | 468.2 ± 30.1 | 564.7 ± 34.5 | +96.5 ± 52.4 |
| run | 0 | 364.6 ± 14.9 | 385.6 ± 24.5 | +21.0 ± 31.2 |
| run | 0.25 | 333.3 ± 16.7 | 371.4 ± 16.5 | +38.1 ± 25.4 |
| run | 0.5 | 251.4 ± 28.8 | 317.1 ± 15.6 | +65.7 ± 26.9 |
| run | 1 | 187.7 ± 21.5 | 217.8 ± 4.6 | +30.1 ± 19.9 |
| flip | 0 | 597.2 ± 29.2 | 590.4 ± 19.5 | -6.7 ± 46.1 |
| flip | 0.25 | 536.7 ± 58.0 | 579.4 ± 27.2 | +42.6 ± 65.4 |
| flip | 0.5 | 453.6 ± 67.9 | 494.1 ± 23.8 | +40.5 ± 64.7 |
| flip | 1 | 266.3 ± 36.5 | 386.8 ± 18.9 | +120.4 ± 52.0 |
| 4-task mean | 0 | 707.7 ± 7.1 | 709.5 ± 5.8 | +1.8 ± 12.5 |
| 4-task mean | 0.25 | 669.0 ± 19.1 | 688.0 ± 4.8 | +19.0 ± 18.1 |
| 4-task mean | 0.5 | 569.3 ± 30.2 | 613.8 ± 10.6 | +44.5 ± 20.9 |
| 4-task mean | 1 | 366.4 ± 20.3 | 461.2 ± 13.6 | +94.8 ± 23.3 |

σ=0 uses previously logged W&B task IQM at each run best checkpoint. σ>0 uses IQM of five newly sampled noisy rollouts (the middle three), then mean ± SE across matched checkpoint seeds 42–45. The noise evaluation uses a shared inference sample and reset seeds; historical σ=0 evaluation used its own inference sample and rollouts, so noise-to-zero differences include protocol differences. Four-task mean is formed per checkpoint before across-seed SE.
