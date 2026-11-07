# Walker 100K: tilt norm versus direction

Five FB best checkpoints (seeds 42–46) and one TD-JEPA best checkpoint (seed 46), from the ICLR project. These are frozen-checkpoint diagnostics, not retraining ablations.

For x = proxy / saved global feature scale, r² = ||x||² and u = x/||x||, the exact score is q = r² [uᵀ(G+λI)⁻¹u] / N_eff. Direction means direction of the scoring proxy relative to the saved Gram, not the raw latent z angle. Global RMS normalization does not remove per-candidate norm differences.

Protocol: saved sphere/goal candidate caches, up to 2048 candidates per pool, pooled 50:50 to approximate the enabled free competition; fresh initial states from 40 fixed seeded offline Walker RND episodes with saved geometric weighting; saved states_per_candidate averaging; three replicas; saved Gram is frozen. Exact decomposition checked numerically against agent scoring. The original per-candidate initial states were not saved, so this is a recomputation rather than reconstruction of the historical minibatch.

Counterfactual scores are r² alone and uᵀ(G+λI)⁻¹u alone. Selection distributions use the saved linear weighting and uniform_mix=0.1. TV compares initial multinomial draw probabilities, not final marginal inclusion probabilities of without-replacement sampling. Selection enrichments additionally use 30 actual without-replacement draws per replica, selecting 10% of candidates.

| Checkpoint | Rank correlation: norm² | Rank correlation: direction | Top-10% overlap: norm | Top-10% overlap: direction | TV to norm-only | TV to direction-only |
|---|---:|---:|---:|---:|---:|---:|
| FB 42 | 0.117 | 0.627 | 0.2% | 37.8% | 0.399 | 0.169 |
| FB 43 | 0.146 | 0.359 | 4.0% | 34.9% | 0.321 | 0.249 |
| FB 44 | -0.200 | 0.506 | 0.4% | 34.5% | 0.483 | 0.328 |
| FB 45 | 0.152 | 0.336 | 6.0% | 32.9% | 0.329 | 0.261 |
| FB 46 | 0.172 | 0.390 | 2.5% | 33.6% | 0.393 | 0.249 |
| JEPA 46 | 0.035 | 0.431 | 7.2% | 23.8% | 0.214 | 0.169 |

Interpretation: both factors matter. Actual ranks are closer to direction-only than norm-only for all six snapshots, but direction-only also changes the distribution materially. Norm and direction weights are strongly negatively correlated (FB −0.61 to −0.94; JEPA −0.86), so high raw norm can be offset by a low directional weight. Marginal rank correlation alone is not a causal importance measure. Sphere-only versus goal-only results differ; inspect results.csv before generalizing to a single candidate family.

FB actual-selection norm² enrichment versus the pool mean: 0.87–1.01×; norm-only selection: 1.66–2.34×. JEPA corresponding values: 1.00× versus 1.28×. Thus actual tilt does not behave like a simple preference for large norms in these snapshots.

Limitations: one environment, best checkpoint only, one JEPA seed, newly sampled states not necessarily the original 100K subset. Does not establish which component causes downstream performance gains. Log-variance attribution columns in CSV split covariance equally and may be negative; they must not be interpreted as causal percentages.

![Component diagnostics](components.png)
