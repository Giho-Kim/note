| metric | tilt off | tilt on | on − off |
|---|---:|---:|---:|
| velocity_entropy_code | 5.055 ± 0.118 | 4.465 ± 0.126 | -0.591 ± 0.008 |
| gravity_entropy_code | 3.919 ± 0.023 | 3.572 ± 0.017 | -0.346 ± 0.040 |
| velocity_entropy_intended | 5.307 ± 0.138 | 4.450 ± 0.155 | -0.856 ± 0.017 |
| gravity_entropy_intended | 4.792 ± 0.011 | 4.238 ± 0.048 | -0.555 ± 0.060 |
| vx_clipped_pct | 24.637 ± 0.388 | 3.388 ± 0.204 | -21.249 ± 0.184 |
| wy_clipped_pct | 46.960 ± 0.453 | 15.761 ± 1.134 | -31.199 ± 1.587 |

2 paired training seed(s); 50 fixed uniform sphere latents per checkpoint, 1000-step rollouts and samples every 5 steps, identical initial states. The Walker is planar: v_y and projected g_y are identically zero. Velocity uses world x root speed and instantaneous root y-axis angular velocity. The projected gravity vector uses the torso frame. Code ranges mimic the FB-MEBE implementation ([-3,3] each axis); intended ranges use vx [-3,3], angular speed [-5,5], projected gravity [-1,1]. Values are discrete plug-in histogram entropy, nats, not directly comparable with the paper because our sample count differs from their larger replay-buffer sample.
