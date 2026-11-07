| metric | tilt off mean ± SE | tilt on mean ± SE | paired on − off mean ± SE |
|---|---:|---:|---:|
| logdet_raw_unscaled | 244.968 ± 5.877 | 235.012 ± 2.643 | -9.956 ± 5.232 |
| logdet | -109.731 ± 5.877 | -119.687 ± 2.643 | -9.956 ± 5.232 |
| logdet_ridge_0.01 | -99.223 ± 4.723 | -107.419 ± 2.242 | -8.196 ± 4.130 |
| embedding_rms_raw | 37.759 ± 3.596 | 30.585 ± 1.768 | -7.174 ± 3.040 |

Each checkpoint is evaluated on the same 50 uniform z and 16 pairs of offline initial states per z; each pair uses the mean forward-target embedding (F1+F2)/2 and actor mean action. State indices drawn with geometric ratio .99 from the same fixed offline observation bank. The Gram is uncentered E[ffᵀ], not covariance. All eight checkpoints share a single pooled scalar RMS; no per-model normalization or orthonormal alignment is used. Values are mean ± SE across the four matched training seeds. Learned embeddings may have different coordinate parameterizations; the scalar normalization does not establish an identified common feature basis. The saved tilt Gram is not used or modified.
