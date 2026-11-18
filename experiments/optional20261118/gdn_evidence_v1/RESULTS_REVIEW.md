# GDN result interpretation and acceptance

All six fits with the fixed update budget, both checkpoint choices, all predictions and evaluation completed. The original 20 jobs and the additional independent CPU audit succeeded; no GDN attempt failed and no rescue parameter or fit was introduced. The archive contains 205 original small CSV/JSON/log files, covering every score variant, record, checkpoint choice, quantile and event outcome. Model weights and bulk arrays remain remote.

For **best** checkpoints selected on normal validation, the primary TIME controller−B AP difference is **+0.007607 ±0.001811** (sample SD over three seeds), with three positive contrasts after averaging the records equally. This is driven by test1 (+0.017237, three positive seeds); test2 is −0.002022, with one positive and two negative seeds. The terminal contrast is +0.005820 ±0.015134, with two positive and one negative seed. These are descriptive results at the fixed budget, not significance or convergence claims.

Absolute AP from best checkpoints and point FPR on the normal transfer records are below. AP averages test1/test2 equally within each seed, then reports mean ± sample SD across three seeds. Normal FPR columns retain each normal record separately and report its mean across seeds. The point operating threshold is independently calibrated q99 for each model/score/choice.

| Model/score | Input | Equal-record test AP | train3 normal FPR | train4 normal FPR |
|---|---|---:|---:|---:|
| GDN/TIME | B | 0.376839 ±0.005671 | 0.27% | 5.14% |
| GDN/TIME | controller | 0.384447 ±0.006066 | 8.97% | 14.14% |
| GDN/ROBUST | B | 0.289553 ±0.039679 | 35.25% | 40.39% |
| GDN/ROBUST | controller | 0.332140 ±0.019070 | 2.61% | 19.66% |
| CATCH/TIME | B | 0.358158 ±0.007853 | 0.62% | 1.04% |
| CATCH/TIME | controller | 0.353874 ±0.012328 | 0.62% | 1.06% |

GDN has higher primary TIME AP on the equal-record average in this fixed comparison, alongside substantial record heterogeneity and increased normal burden for the controller input. The operational comparison does not isolate architecture or frequency: GDN predicts from five past samples; CATCH reconstructs windows, and model capacity, normalization and dedicated training budgets differ. CATCH rows reuse the frozen main B/controller checkpoints with the frequency mask. All point APs above use exactly the same target rows (first 8 rows omitted per segment). For the controller input, GDN/CATCH AP is 0.481370/0.362281 on test1 and 0.287524/0.345467 on test2; their ordering reverses between records.

At point q99, native GDN TIME timely counts are B 20/20/20 and controller 22/23/23 out of 52; CATCH retains its original window availability, giving B 16/18/16 and controller 16/18/17. Native availability and imposed report availability are distinct. The common-report results below use independently calibrated **report q95**, so a native-q99 versus report-q95 change cannot be attributed solely to the clock.

Best TIME on the common report clocks is shown for each seed in order 2021/3021/4021. Held-alarm fractions pool train3+train4 by supported normal point count within seed. Complete reports alone fit thresholds; partial releases remain evaluated under the frozen convention of applying the same threshold.

| Model/input | R | Timely events (/52), three seeds | Normal held-alarm fractions, three seeds |
|---|---:|---|---|
| GDN/B | 128 | 13 / 14 / 14 | 9.34%, 6.37%, 11.55% |
| GDN/B | 256 | 6 / 6 / 6 | 9.34%, 6.25%, 12.03% |
| GDN/controller | 128 | 13 / 16 / 16 | 24.03%, 30.28%, 28.33% |
| GDN/controller | 256 | 7 / 8 / 9 | 16.48%, 23.68%, 27.78% |
| CATCH/B | 128 | 27 / 29 / 28 | 4.87%, 3.64%, 5.30% |
| CATCH/B | 256 | 11 / 11 / 12 | 5.30%, 4.12%, 5.46% |
| CATCH/controller | 128 | 28 / 28 / 27 | 4.95%, 3.52%, 4.91% |
| CATCH/controller | 256 | 10 / 12 / 12 | 5.30%, 4.43%, 4.35% |

Thus the positive GDN controller AP increment does not establish an better alarms overall. On R128/q95, controller GDN is timely for 13/16/16 events, versus CATCH 28/28/27, while its normal held-alarm fractions are much larger. These are descriptive comparisons on common report clocks; compute/transport latency is not subtracted and test2 subminute timing remains conditional on the audited row map. All 52 events and 13 direct-target-eligible identities remain present; this module makes no causal localization claim.

ROBUST is the predeclared secondary score. Its best controller−B AP increment is +0.042588 ±0.022618, but its absolute AP is lower than TIME and normal false-alarm rates can be very high. In particular, best B/3021 has 90.49% pooled normal point FPR; terminal B/3021 and controller/3021 each have 100%. These adverse results remain in the package. Every software run completed successfully. Full per-seed and per-record values are in RESULT_SUMMARY.json and the untouched original tables.

Independent acceptance: the frozen read-only audit recomputed 144 point rows with sklearn, 36 normal calibrations, 288 report-score arrays and 8,624,592 ROBUST suffix points. AP differed by at most 1.11e-16; all other audited arithmetic discrepancies were 0. The first three common-support rows per segment lack earlier residuals in the saved point files, so their full causal smoothing sum cannot be recomputed from those files. The independent check covers their target maximum; the original normal fixture covers full causal smoothing. The separate stdlib audit authenticated all 205 transferred originals, all 20 original jobs, chronology, 36 threshold identities, 52/13 denominators and paired means/sample SD (maximum SD difference 6.94e-18).

An additional bounded read-only review by the protocol agent reauthenticated six native CSVs and independently checked paired effects, event denominators, normal burden and interpretation; it found no blocking numeric issue. It specifically required retaining record heterogeneity, terminal sign variability and the adverse ROBUST calibration transfer.

Package receipt SHA: `83204bf5b4ac51985ce3485c255eed7fc0c267bb41f8bbad29e4f60c76443da6`. Independent audit receipt SHA: `54d1747b8cf478617bf868d76865067f812bcb9fb31439e5cafddd7336f6502f`. The controller reached COMPLETED naturally at 11:28:10 UTC; its one read-only SSH observer exited 0. No queue capacity, existing task or main bound artifact was changed.
