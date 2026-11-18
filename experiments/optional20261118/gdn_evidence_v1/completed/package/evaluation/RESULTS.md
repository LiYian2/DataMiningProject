# Optional causal GDN baseline

Six new fixed-budget GDN fits; three seeds, B/controller, best and terminal. All six fits and thresholds froze before test inputs; all predictions preceded labels.

Primary TIME and secondary ROBUST use independent normal calibration. The table recomputes frozen CATCH TIME on the same target timestamps (eight warm-up points excluded per continuous segment), retaining its original availability. Native GDN availability and imposed R128/R256 are separate. No pure architecture, frequency advantage, causal recovery, significance or convergence claim is implied.

| Choice | Model/score | Paired controller − B AP | Sample SD |
|---|---|---:|---:|
| best | GDN/TIME | 0.007607 | 0.001811 |
| best | GDN/ROBUST | 0.042588 | 0.022618 |
| best | CATCH/TIME | -0.004284 | 0.006350 |
| terminal | GDN/TIME | 0.005820 | 0.015134 |
| terminal | GDN/ROBUST | 0.024100 | 0.053968 |
| terminal | CATCH/TIME | -0.000535 | 0.000776 |

All per-record metrics, normal burdens, full five-quantile report grids and all 52 events remain in the CSVs. Three-seed sample SD describes training variability; no adverse/null row is dropped. Compute/transport latency is not subtracted, and test2 subminute timing remains conditional on the audited row map.
