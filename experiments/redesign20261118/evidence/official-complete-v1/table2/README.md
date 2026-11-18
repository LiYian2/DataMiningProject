# Official SWaT reproduction

| Profile | Metric | Three-seed mean ± sample SD | Paper v5 Table2 |
|---|---|---:|---:|
| score | roc_auc | 0.342604 ± 0.002605 | 0.345 |
| score | average_precision | 0.154035 ± 0.007863 | — |
| label | affiliation_f1 | 0.747942 ± 0.007268 | 0.755 |
| label | f1 | 0.087078 ± 0.003039 | — |

Paper references (ROC-AUC0.345, affiliation F1 0.755) were checked against [CATCH v5 Table2](https://arxiv.org/html/2410.12261v5) on2026-11-18. They are separate published values, not additional runs.

Seed2021 uses the authenticated original A800 fit and original metrics. Seeds3021/4021 use the new fits. The per-seed table retains source mode, hardware, archive admission and full A40 replay verdicts; replay discrepancies never replace the historical result.

Score and label retain their different published configurations, native tails and metrics. The label threshold pools native train and test score distributions. This table does not claim independent normal calibration or a common-protocol comparison with HAI. Three seeds describe algorithm/training variation on this one dataset; they are not three independent plants.
