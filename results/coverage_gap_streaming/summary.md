# Exploratory checkpoint diagnostics

Two rollouts per task; reward gap is held-out reward regression error. No causal conclusion from these aggregates.

| Method | Domain | Checkpoints | Mean task return | Mean logdet | Mean reward MSE |
|---|---|---:|---:|---:|---:|
| D-LEVER | jaco_100000 | 4 | 4.798 | 85.78 | 0.1292 |
| D-LEVER | point_mass_maze_100000 | 5 | 320.2 | 9.82 | 0.1584 |
| D-LEVER | quadruped_100000 | 5 | 516.8 | 212.1 | 0.01143 |
| D-LEVER | walker_100000 | 5 | 552.5 | 76.55 | 0.01894 |
| FB | jaco_100000 | 5 | 12.84 | 90 | 0.7372 |
| FB | point_mass_maze_100000 | 5 | 320.4 | 9.677 | 0.02915 |
| FB | quadruped_100000 | 5 | 507.9 | 207.5 | 0.03961 |
| FB | walker_100000 | 5 | 382.8 | 76.6 | 0.014 |
