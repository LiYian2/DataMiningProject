# SWaT implementation bridge: accepted results

The completed matrix shows small, metric-dependent implementation sensitivity, without an overall improvement from replacing both released mechanisms. Strict attention slightly increases point F1 under both update rules, while affiliation F1 decreases on average. Current-gradient alternating updates do not improve both metrics. The interaction changes sign across seeds. These are descriptive results under the native label protocol, not significance claims or a ranking of operational alarm systems.

The [independent audit](independent-audit/receipt.json) authenticated all twelve identities, nine new fits, three reused originals, all nine new pooled thresholds and 35 positive label runs, and recomputed the saved decisions, metrics and summaries. Its native receipt and [CPU wrapper](independent-audit-job/receipt.json) both completed successfully. A further local read-only recomputation from the original per-seed CSV matched all eight cell rows, thirty paired rows and twenty summary rows, including sample SD and sign counts.

## Four cells

Values are mean ± sample SD across the predeclared seeds 2021, 3021 and 4021. [Per-seed originals](package/summary/per_seed.csv) retain every identity; [cell summary](package/summary/cell_summary.csv) is the numerical source.

| Attention | Update | Affiliation F1 | Point F1 |
|---|---|---:|---:|
| released | released | 0.747942 ± 0.007268 | 0.087078 ± 0.003039 |
| released | current-gradient alternating | 0.744968 ± 0.008443 | 0.085659 ± 0.003793 |
| strict | released | 0.744254 ± 0.007304 | 0.087891 ± 0.002672 |
| strict | current-gradient alternating | 0.737885 ± 0.008592 | 0.086619 ± 0.004593 |

The released/released cell has the largest affiliation-F1 mean; strict/released has the largest point-F1 mean. All four point-F1 means remain below 0.09. Neither fact establishes an operationally suitable detector, and selecting a new production variant from this test matrix is outside its declared purpose.

## Paired changes and heterogeneity

The [paired summary](package/summary/paired_summary.csv) uses within-seed subtraction before aggregation. The interaction is `(strict,current − released,current) − (strict,released − released,released)`.

| Paired contrast | Δ affiliation F1, mean ± sample SD | Δ point F1, mean ± sample SD | Positive seeds: affiliation / point |
|---|---:|---:|---:|
| strict − released attention, released update | −0.003688 ± 0.004935 | +0.000813 ± 0.000485 | 1/3 / 3/3 |
| strict − released attention, current update | −0.007083 ± 0.008625 | +0.000960 ± 0.000831 | 0/3 / 3/3 |
| current − released update, released attention | −0.002974 ± 0.007114 | −0.001419 ± 0.000912 | 1/3 / 0/3 |
| current − released update, strict attention | −0.006369 ± 0.006474 | −0.001272 ± 0.002054 | 0/3 / 1/3 |
| attention × update interaction | −0.003395 ± 0.013552 | +0.000147 ± 0.001217 | 2/3 / 1/3 |

Strict attention raises point F1 in all three seeds under each update rule. Its affiliation tradeoff is not uniformly small: under current updates the 3021 change is −0.017011, compared with −0.002812 and −0.001427 for 2021 and 4021. The affiliation interaction is positive for 2021/4021 and negative for 3021; the point-F1 interaction is negative for 2021/3021 and positive for 4021. A near-zero average interaction therefore does not imply that every seed is insensitive.

The predeclared fresh-3021/4021 sensitivity retains the signs of all four mean component contrasts. For example, strict attention with released updates gives Δ affiliation −0.002660 and Δ point F1 +0.000917; the two-seed interaction is −0.006559 for affiliation and +0.000243 for point F1, with one positive and one negative seed for each. This n=2 sensitivity does not replace the three-seed primary result or establish significance.

## What the comparison identifies

All nine new fits retain the released label profile (B64, L192, 51 channels, five-epoch maximum); each actually completed five epochs and 30,925 model updates, with normal best at epoch five. The original released update rule made 305 mask steps. Current-gradient alternating made 310 mask-first steps under global K=100, with a final 25-model-update partial cycle. Its extra forward passes consume stochastic RNG. Shared seed identities and window order consequently do not establish equal mask-update budgets or bitwise-matched stochastic draws. This matrix does not test the main HAI study's synchronous Adam update.

The baseline 2021 row remains the authenticated historical A800-SXM4-80GB original (`ADMITTED`), not its later A40 replay. That replay is explicitly `DISCREPANCY`: 1,237 padded-label decisions differ, score max absolute/RMS differences are 0.1089634895/0.0006509970, and absolute affiliation-F1/F1 differences are 0.0019174614/0.0006229245. Baseline seeds3021/4021 and all nine new fits use A40. Historical provenance affects contrasts involving the released/released 2021 baseline and the interaction; contrasts entirely among the nine new cells use fresh A40 fits. The broad provenance note in the raw paired table describes the matrix reference, not a claim that each individual pair includes historical data. No hardware-causality or pure seed-variance conclusion is drawn.

The native protocol pools overlapping normal-training and test-input score energies for the 97th percentile (3% anomaly ratio), then thresholds the separate nonoverlapping test pass. It is transductive and does not use independent normal-only calibration. Its common support is 449,919 test points, 54,621 positives, 35 positive label runs and a 63-point zero-padded tail. The 35 label runs are not HAI's 52 attacks or 13 eligible localization events. New fits save both exact percentile-input arrays and final scores/decisions; the three reused originals lack those first two arrays, so their saved decision metrics are reaudited without pretending to reconstruct their native pooled threshold. This bridge provides neither normal-alarm burden nor HAI R128/R256 report-clock evidence. It must not be treated as interchangeable with the separately calibrated SWaT score/label study or cross-objective AP/ROC results.

The audit is AI-assisted independent arithmetic over authenticated saved artifacts. A human clean-checkout replay remains a separate uncompleted validation step.
