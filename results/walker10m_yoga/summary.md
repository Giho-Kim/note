| Task | Tilt off (mean ± SE) | Tilt on (mean ± SE) | Paired on − off (mean ± SE) |
|---|---:|---:|---:|
| arabesque | 454.6 ± 36.5 | 361.4 ± 26.4 | -93.2 ± 58.5 |
| lying_down | 649.2 ± 33.0 | 701.3 ± 53.4 | 52.1 ± 64.9 |
| legs_up | 591.9 ± 173.5 | 891.3 ± 50.3 | 299.4 ± 172.0 |
| high_kick | 328.3 ± 25.5 | 324.9 ± 4.5 | -3.4 ± 29.2 |
| one_foot | 346.5 ± 42.5 | 291.8 ± 71.3 | -54.6 ± 45.4 |
| lunge_pose | 589.4 ± 119.2 | 420.1 ± 26.6 | -169.3 ± 94.1 |
| sit_knees | 627.4 ± 132.1 | 660.2 ± 97.1 | 32.8 ± 154.3 |
| 7-task mean | 512.5 ± 23.6 | 521.6 ± 19.6 | 9.1 ± 36.1 |

IQM is 25% trimmed mean of 10 rollout returns per checkpoint/task; mean ± SE is across matched checkpoint seeds 42–45. Both methods use identical offline inference transitions and reset seeds. The inference source is a fixed stratified sample from the full 10M RND dataset, not necessarily the precise inference samples used by historical runs. Each reward is summed over the 1000-step episode.
