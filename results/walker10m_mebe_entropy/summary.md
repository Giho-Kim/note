| metric | tilt off mean ± SE | tilt on mean ± SE | paired on − off mean ± SE |
|---|---:|---:|---:|
| velocity_entropy_code | 4.451 ± 0.134 | 3.950 ± 0.279 | -0.501 ± 0.392 |
| gravity_entropy_code | 3.350 ± 0.203 | 2.867 ± 0.148 | -0.484 ± 0.309 |
| velocity_entropy_intended | 4.550 ± 0.231 | 4.025 ± 0.262 | -0.526 ± 0.458 |
| gravity_entropy_intended | 4.041 ± 0.299 | 3.404 ± 0.190 | -0.637 ± 0.452 |
| vx_clipped_pct | 17.522 ± 8.501 | 6.639 ± 2.468 | -10.883 ± 8.050 |
| wy_clipped_pct | 36.645 ± 10.993 | 21.720 ± 1.672 | -14.925 ± 11.261 |

4 paired training seeds; 8 fixed uniform sphere latents per checkpoint, 1000-step rollouts and samples every 5 steps, identical initial states. The Walker is planar: v_y and projected g_y are identically zero. Velocity uses world x root speed and instantaneous root y-axis angular velocity. The projected gravity vector uses the torso frame. Code ranges mimic the FB-MEBE implementation ([-3,3] each axis); intended ranges use vx [-3,3], angular speed [-5,5], projected gravity [-1,1]. Values are discrete plug-in histogram entropy, nats, not directly comparable with the paper because 1608 samples per model versus their larger replay-buffer sample.
