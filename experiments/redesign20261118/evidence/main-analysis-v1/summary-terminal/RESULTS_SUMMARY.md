# CATCH controlled comparison summaries

Source tables were authenticated against their completed evaluator receipts.

AP contrasts pair each seed and record first. The two record APs receive equal weight within each seed; summaries then use three seeds and sample SD (ddof=1). SD is descriptive, not a confidence interval or a significance test.

| Family | Record | Paired contrast | Mean | Sample SD | Positive / zero / negative seeds |
|---|---|---|---:|---:|---:|
| access | equal_record_mean | controller_minus_copy_hidden | 0.000697 | 0.001223 | 2 / 0 / 1 |
| access | equal_record_mean | controller_minus_copy_visible | -0.000434 | 0.000558 | 1 / 0 / 2 |
| access | equal_record_mean | interaction | 0.001131 | 0.001777 | 2 / 0 / 1 |
| access | test1 | controller_minus_copy_hidden | 0.002058 | 0.002361 | 2 / 0 / 1 |
| access | test1 | controller_minus_copy_visible | -0.001063 | 0.001408 | 1 / 0 / 2 |
| access | test1 | interaction | 0.003122 | 0.003330 | 2 / 0 / 1 |
| access | test2 | controller_minus_copy_hidden | -0.000664 | 0.000344 | 0 / 0 / 3 |
| access | test2 | controller_minus_copy_visible | 0.000196 | 0.000923 | 2 / 0 / 1 |
| access | test2 | interaction | -0.000860 | 0.000652 | 0 / 0 / 3 |
| main | equal_record_mean | controller_minus_B_frequency | -0.000535 | 0.000776 | 1 / 0 / 2 |
| main | equal_record_mean | controller_minus_B_shared | 0.000404 | 0.000319 | 3 / 0 / 0 |
| main | equal_record_mean | controller_minus_copy_frequency | 0.000792 | 0.001643 | 2 / 0 / 1 |
| main | equal_record_mean | controller_minus_copy_shared | 0.000120 | 0.000503 | 1 / 0 / 2 |
| main | equal_record_mean | copy_minus_B_frequency | -0.001326 | 0.000992 | 0 / 0 / 3 |
| main | equal_record_mean | copy_minus_B_shared | 0.000284 | 0.000426 | 2 / 0 / 1 |
| main | equal_record_mean | interaction | 0.000672 | 0.002071 | 2 / 0 / 1 |
| main | test1 | controller_minus_B_frequency | -0.000033 | 0.001752 | 1 / 0 / 2 |
| main | test1 | controller_minus_B_shared | 0.000835 | 0.000694 | 3 / 0 / 0 |
| main | test1 | controller_minus_copy_frequency | 0.001470 | 0.002766 | 2 / 0 / 1 |
| main | test1 | controller_minus_copy_shared | -0.000362 | 0.000885 | 1 / 0 / 2 |
| main | test1 | copy_minus_B_frequency | -0.001504 | 0.001165 | 0 / 0 / 3 |
| main | test1 | copy_minus_B_shared | 0.001198 | 0.000411 | 3 / 0 / 0 |
| main | test1 | interaction | 0.001832 | 0.003479 | 2 / 0 / 1 |
| main | test2 | controller_minus_B_frequency | -0.001036 | 0.000249 | 0 / 0 / 3 |
| main | test2 | controller_minus_B_shared | -0.000027 | 0.000342 | 1 / 0 / 2 |
| main | test2 | controller_minus_copy_frequency | 0.000114 | 0.000571 | 2 / 0 / 1 |
| main | test2 | controller_minus_copy_shared | 0.000603 | 0.000122 | 3 / 0 / 0 |
| main | test2 | copy_minus_B_frequency | -0.001149 | 0.000818 | 0 / 0 / 3 |
| main | test2 | copy_minus_B_shared | -0.000629 | 0.000452 | 0 / 0 / 3 |
| main | test2 | interaction | -0.000489 | 0.000692 | 1 / 0 / 2 |

Table 3 uses B/frequency alarms, identical q for CATCH/LOO/LOO fit-RMS, and all 13 directly eligible events. Missing detections, late reports and missing ranks remain failures. Counts sum test1/test2; recall averages weight the 4 and 9 eligible-event populations.

| Offline clock | Readout | Timely Top1 / 13 | Timely Top3 / 13 | Timely Top5 / 13 |
|---|---|---:|---:|---:|
| available_q | catch | 1.000 ± 0.000 | 2.333 ± 0.577 | 4.000 ± 0.000 |
| available_q | loo | 3.000 ± 0.000 | 5.000 ± 0.000 | 5.000 ± 0.000 |
| available_q | loo_fit_rms | 4.000 ± 0.000 | 5.000 ± 0.000 | 6.000 ± 0.000 |
| sample_t | catch | 0.667 ± 0.577 | 1.667 ± 0.577 | 2.667 ± 0.577 |
| sample_t | loo | 0.333 ± 0.577 | 1.333 ± 0.577 | 3.000 ± 1.000 |
| sample_t | loo_fit_rms | 0.333 ± 0.577 | 3.333 ± 0.577 | 3.333 ± 0.577 |

Report-level Table 3 is retained separately for each cadence and threshold protocol; no point-threshold table is presented as a report-threshold result. Normal burden pools train3/train4 by observed seconds/reports, with per-record values retained. Report timing uses all 52 events; test2 label precision does not independently certify subminute response ordering.
