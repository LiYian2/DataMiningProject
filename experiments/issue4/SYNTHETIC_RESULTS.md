# Equal-update visibility sensitivity

**The mixed-sign result persisted at a fixed update count.** In the constructed four-channel task, changing the monitored target from visible to hidden increased mean whole-window AP from 0.50134 to 1.00000. This check reuses the same three paired data/training seeds and the known partner graph. Each arm underwent exactly 1,280 updates and used the terminal checkpoint. The historical study used a normal-validation plateau and selected an earlier best checkpoint. Its mixed-sign AP was 0.50013 and 1.00000, respectively. The new run used the course A40 environment; policy-to-policy numerical differences also include runtime differences.

| Relation | Equal-update visible AP | Equal-update hidden AP | Hidden minus visible AP | Original plateau difference |
| --- | ---: | ---: | ---: | ---: |
| Both bands positive | 0.82127 | 0.99998 | +0.17872 | +0.17619 |
| Both bands negative | 0.63150 | 1.00000 | +0.36850 | +0.32604 |
| Opposite signs | 0.50134 | 1.00000 | +0.49866 | +0.49987 |

All nine seed-by-sign pairs favored hidden access on primary AP. In the mixed condition, the paired AP difference had sample SD 0.00182. Mean recall at the frozen normal q95 rose from 5.32% to 100%, while normal validation MSE increased from 0.05178 to 0.83341. Across all conditions and neural arms, clean and benign alarm fractions ranged from 4.25% to 6.30%; the largest hidden-arm paired new benign alarm fraction was 4.25%, below the original 5% gate. Test windows were balanced between normal and the chosen anomaly. This is a sensitivity test on one constructed relation mechanism.

The full archive includes each training trajectory, terminal-state hash, all sign/seed outcomes, control methods, finite-sample counts, thresholds, input-exclusion checks and construction diagnostics. Compute job 13911960 ran all 18 fits and the frozen evaluator. CPU job 13912156 verified 86 archived product hashes and recomputed all 648 metric rows from saved scores and normal-calibration arrays. The original plateau-stopped runs remain separate.

[Per-pair comparison](evidence/synthetic-13911960/budget_pairs.csv) · [Summary with sample SD](evidence/synthetic-13911960/budget_summary.csv) · [Complete metrics](evidence/synthetic-13911960/metrics.csv) · [Training ledger](evidence/synthetic-13911960/training.csv) · [Independent arithmetic check](evidence/synthetic-13911960/budget_audit.json)
