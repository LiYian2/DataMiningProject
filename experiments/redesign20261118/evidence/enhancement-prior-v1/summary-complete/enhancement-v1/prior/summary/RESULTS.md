# Physical-prior comparison

Nine new fits plus three exact-checkpoint main references; best and terminal remain separate.
AP contrasts pair each seed/record, then average the two records equally. Sample SD describes three seeds; adverse and zero results remain included.

| Checkpoint | Paired AP contrast | Mean | Sample SD | Positive / zero / negative |
|---|---|---:|---:|---:|
| best | physical_minus_none | -0.005180 | 0.006338 | 0 / 0 / 3 |
| best | physical_minus_shuffled | -0.000304 | 0.000497 | 1 / 0 / 2 |
| best | physical_minus_generic | -0.000985 | 0.000739 | 0 / 0 / 3 |
| terminal | physical_minus_none | -0.000603 | 0.001534 | 1 / 0 / 2 |
| terminal | physical_minus_shuffled | 0.000602 | 0.001424 | 2 / 0 / 1 |
| terminal | physical_minus_generic | 0.000031 | 0.001728 | 2 / 0 / 1 |

The CSVs retain all 52 events, normal burden, all report operating points, normal MSE, density and expected row degrees. The density-match label is recomputed per seed and checkpoint choice; an unmatched generic control is not relabeled as matched.

Expected edge differences include all 812 off-diagonal edges, with explicit physical/shuffled/generic penalty membership. Unknown-node and cross-loop exemptions can change indirectly. These diagnostics do not establish causal graph recovery.
