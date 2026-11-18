# Completed industrial result consumers

Four existing committed consumers ran only after the all30 industrial inference/evaluation package completed. Package SHA256: `c3b3530e984dccf443a2beeaf9a427a19e857b948fce6e6a547a2c4c170b3766`. This is the industrial package, not the final complete main package. No model fitting, new inference, threshold selection or scientific source changes were introduced. Enhancement execution remains behind its separate final-main barrier.

CPU tsp jobs18–21 used the existing dedicated CPU queue with two slots and two threads per job. The submission snapshot observed2.44 of16 quota cores. All four native job receipts report COMPLETED/exit0.

| Consumer | tsp ID | Wrapper seconds | Preserved result population |
|---|---:|---:|---|
| comparison-tables-v1 | 18 | 56.163 | 172 per-record rows;129 per-seed AP rows;73 pooled-point appendix rows;870 best/terminal point pairs |
| diagnostics-v1 | 19 | 40.309 | 360 record/checkpoint decompositions;1200 original history rows;60 checkpoint-associated audits |
| event-sensitivity-best-v1 | 20 | 1.992 | 2184 loop readouts;2028 fixed-trigger timing rows |
| event-sensitivity-terminal-v1 | 21 | 1.977 | 2184 loop readouts;2028 fixed-trigger timing rows |

All producer output hashes and native job/submission identities were checked. Diagnostics727 and each event consumer31 recorded input identities were joined to authenticated industrial-package members. Comparison tables bind the full package SHA and their producer verifies all2919 package artifacts before reading results. This acceptance rehashes small outputs and sources while avoiding a redundant second scan of all upstream checkpoints/predictions. Full remote paths remain unchanged in copied native receipts.

## Retained method comparisons

The following values reproduce `comparison-tables/methods_ap_summary.csv` for the predeclared equal-record mean: average test1/test2 within a seed, then the three-seed mean and sample SD. PCA/LOO are single deterministic fits and retain NA for seed SD. Baselines use current-observation scores, while CATCH offline scores become available at window end; reporting-clock results remain in their original separate tables. No significance claim or performance-based reselection is made.

| Method | Input | Replicates | AP mean | Sample SD |
|---|---|---:|---:|---:|
| catch/access/frequency/hidden | controller | 3 | 0.381355 | 0.001595 |
| catch/access/frequency/hidden | copy | 3 | 0.381322 | 0.001260 |
| catch/access/frequency/visible | controller | 3 | 0.407011 | 0.009134 |
| catch/access/frequency/visible | copy | 3 | 0.406934 | 0.009367 |
| catch/main/frequency/ordinary | B | 3 | 0.358156 | 0.007854 |
| catch/main/frequency/ordinary | controller | 3 | 0.353871 | 0.012329 |
| catch/main/frequency/ordinary | copy | 3 | 0.353786 | 0.013058 |
| catch/main/shared/ordinary | B | 3 | 0.353445 | 0.012803 |
| catch/main/shared/ordinary | controller | 3 | 0.353922 | 0.012781 |
| catch/main/shared/ordinary | copy | 3 | 0.353418 | 0.012722 |
| iforest | B | 3 | 0.268161 | 0.012999 |
| iforest | controller | 3 | 0.213697 | 0.012798 |
| iforest | copy | 3 | 0.267707 | 0.010924 |
| loo | B | 1 | 0.466105 | NA |
| pca | B | 1 | 0.482952 | NA |
| pca | controller | 1 | 0.483054 | NA |
| pca | copy | 1 | 0.432664 | NA |

The terminal sensitivity remains separate from the normal-selected best result. Every signed contrast is retained below; it is not used to replace the selected checkpoint.

| Cell | Terminal minus best AP | Sample SD |
|---|---:|---:|
| access/controller/frequency/hidden | +0.003367 | 0.003234 |
| access/controller/frequency/visible | -0.016131 | 0.010562 |
| access/copy/frequency/hidden | +0.002703 | 0.002415 |
| access/copy/frequency/visible | -0.015620 | 0.010352 |
| main/B/frequency/ordinary | -0.004944 | 0.004371 |
| main/B/shared/ordinary | -0.000968 | 0.007154 |
| main/controller/frequency/ordinary | -0.001194 | 0.007280 |
| main/controller/shared/ordinary | -0.001040 | 0.007035 |
| main/copy/frequency/ordinary | -0.001901 | 0.006853 |
| main/copy/shared/ordinary | -0.000656 | 0.007280 |

## Stored score and training diagnostics

All360 saved-float32 TIME decompositions passed their frozen tolerance; the maximum normalized residual is 0.233524 (acceptance limit1). Aggregate prediction-variance fractions across these record/checkpoint rows range from 1.16162441e-05 to 0.00163075464. These are ratios of summed variance to summed TIME, not ranking-effect estimates. Train1/2, train3/4 and whole test1/2 records remain individually labeled. The complete normal training history and checkpoint-associated sampled-minibatch audits are retained; they are not full-validation graph estimates.

## Loop-only and minute-boundary diagnostics

The main detection population52 and direct-variable population13 are unchanged. The loop-only stratum retains39 events:38 have at least one mapped known P1 loop, one has no mapped loop, and five contain incomplete/unmapped portions. Mapped-loop recall has its separate denominator. No loop result receives direct-variable credit.

The fixed B/frequency, offline point-q99 available-at readout is shown below for all three seeds. Missing ranks and every no-trigger failure remain in the raw tables.

| Choice | Seed | Joint timely loop Top1 hits /39 | Missing loop-only ranks | Test2 nominal timely /38 | Same-trigger lower–upper /38 |
|---|---:|---:|---:|---:|---|
| best | 2021 | 4/39 | 13 | 6/38 | 3–12/38 |
| best | 3021 | 5/39 | 13 | 8/38 | 4–14/38 |
| best | 4021 | 5/39 | 14 | 6/38 | 2–12/38 |
| terminal | 2021 | 4/39 | 13 | 4/38 | 2–10/38 |
| terminal | 3021 | 5/39 | 13 | 8/38 | 4–14/38 |
| terminal | 4021 | 6/39 | 14 | 6/38 | 3–11/38 |

Across all retained operating points, the boundary-case files contain 198 best rows covering 17 distinct events and 186 terminal rows covering 18 distinct events. Rows repeat seeds/protocols and must not be counted as independent events. The conservative lower/upper envelope is conditional on the same saved trigger and the original label minute. It neither supplies missing exact attack seconds nor searches for a better trigger.

All original per-record/per-seed tables, negative and null values, reports, manifests and terminal wrapper evidence are copied unchanged. `evidence_manifest.json` authenticates this small archive; raw predictions, labels, prepared arrays and checkpoints remain remote.
