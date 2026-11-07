# Exploratory checkpoint diagnostics

Two rollouts per task; reward gap is held-out reward regression error. No causal conclusion from these aggregates.

| Method | Domain | Checkpoints | Mean task return | Mean logdet | Mean reward MSE |
|---|---|---:|---:|---:|---:|
| D-LEVER | jaco_100000 | 4 | 24.38 | 93.44 | 0.7861 |
| D-LEVER | point_mass_maze_100000 | 1 | 314.3 | 8.785 | 0.5745 |
