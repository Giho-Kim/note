# Tilt component removal: candidate seeds 42–46

Walker 100K. FB uses five distinct trained checkpoints, each probed with its corresponding candidate seed. JEPA uses ONLY trained checkpoint seed 46, probed with candidate/state RNG seeds 42–46. These five JEPA rows are sampling repetitions, not five independent training seeds.

Fresh candidates are generated for every probe: 2048 uniform-sphere latents and 2048 goal-conditioned latents drawn/projected from a fixed observation bank (40 offline RND episodes). Initial states use the saved geometric weighting and states_per_candidate averaging. For JEPA, initial observations and goal observations follow the wrapper normalization/encoding path. The saved Gram and global scale are frozen; no training or Gram updates occur. The observation bank may differ from the original 100K training subset.

Exact decomposition: q ∝ norm² × directional_weight, where directional_weight = uᵀ(G+λI)⁻¹u. Removing norm keeps only directional_weight; removing direction keeps only norm². Linear weighting and uniform_mix=0.1 are unchanged.

Metric: total variation TV(p,q)=0.5 sum_i |p_i-q_i|. This is exact for the initial categorical draw probabilities fed to torch.multinomial. It is NOT TV between full minibatch distributions or marginal inclusion probabilities after without-replacement depletion. TV=20% means 20% probability mass must be reassigned to transform one distribution into the other. Rank correlations are Spearman correlations.

| Model | Checkpoint seed | Candidate seed | Rank rho: norm² | Rank rho: direction | TV removing norm | TV removing direction |
|---|---:|---:|---:|---:|---:|---:|
| fb | 42 | 42 | 0.103 | 0.634 | 16.2% | 39.9% |
| fb | 43 | 43 | 0.125 | 0.352 | 25.5% | 32.1% |
| fb | 44 | 44 | -0.209 | 0.528 | 31.3% | 49.7% |
| fb | 45 | 45 | 0.118 | 0.365 | 25.7% | 32.4% |
| fb | 46 | 46 | 0.123 | 0.410 | 24.6% | 39.8% |
| td_jepa | 46 | 42 | 0.006 | 0.446 | 17.2% | 21.5% |
| td_jepa | 46 | 43 | 0.029 | 0.425 | 17.3% | 21.7% |
| td_jepa | 46 | 44 | 0.045 | 0.409 | 17.4% | 21.5% |
| td_jepa | 46 | 45 | 0.025 | 0.416 | 17.4% | 21.9% |
| td_jepa | 46 | 46 | 0.020 | 0.437 | 17.2% | 21.5% |

All ten probes change more when direction is removed than when norm is removed. However both changes are substantial. JEPA removal TV is approximately 17.3% for norm and 21.6% for direction, so these measurements support a combined score with a greater directional effect, not direction-only selection. Independent JEPA training-seed robustness is not measured.
