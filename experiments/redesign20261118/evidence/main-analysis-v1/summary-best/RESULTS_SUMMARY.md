# CATCH controlled comparison summaries

Source tables were authenticated against their completed evaluator receipts.

AP contrasts pair each seed and record first. The two record APs receive equal weight within each seed; summaries then use three seeds and sample SD (ddof=1). SD is descriptive, not a confidence interval or a significance test.

| Family | Record | Paired contrast | Mean | Sample SD | Positive / zero / negative seeds |
|---|---|---|---:|---:|---:|
| access | equal_record_mean | controller_minus_copy_hidden | 0.000033 | 0.001057 | 1 / 0 / 2 |
| access | equal_record_mean | controller_minus_copy_visible | 0.000077 | 0.000233 | 2 / 0 / 1 |
| access | equal_record_mean | interaction | -0.000044 | 0.000895 | 1 / 0 / 2 |
| access | test1 | controller_minus_copy_hidden | 0.000738 | 0.001763 | 2 / 0 / 1 |
| access | test1 | controller_minus_copy_visible | 0.000168 | 0.000355 | 2 / 0 / 1 |
| access | test1 | interaction | 0.000570 | 0.001516 | 2 / 0 / 1 |
| access | test2 | controller_minus_copy_hidden | -0.000672 | 0.000356 | 0 / 0 / 3 |
| access | test2 | controller_minus_copy_visible | -0.000015 | 0.000113 | 2 / 0 / 1 |
| access | test2 | interaction | -0.000657 | 0.000286 | 0 / 0 / 3 |
| main | equal_record_mean | controller_minus_B_frequency | -0.004284 | 0.006352 | 0 / 0 / 3 |
| main | equal_record_mean | controller_minus_B_shared | 0.000476 | 0.000385 | 3 / 0 / 0 |
| main | equal_record_mean | controller_minus_copy_frequency | 0.000085 | 0.000833 | 1 / 0 / 2 |
| main | equal_record_mean | controller_minus_copy_shared | 0.000503 | 0.000222 | 3 / 0 / 0 |
| main | equal_record_mean | copy_minus_B_frequency | -0.004370 | 0.007184 | 0 / 0 / 3 |
| main | equal_record_mean | copy_minus_B_shared | -0.000027 | 0.000188 | 1 / 0 / 2 |
| main | equal_record_mean | interaction | -0.000418 | 0.000812 | 1 / 0 / 2 |
| main | test1 | controller_minus_B_frequency | -0.003023 | 0.004671 | 1 / 0 / 2 |
| main | test1 | controller_minus_B_shared | 0.000811 | 0.000748 | 3 / 0 / 0 |
| main | test1 | controller_minus_copy_frequency | 0.000102 | 0.000989 | 1 / 0 / 2 |
| main | test1 | controller_minus_copy_shared | 0.000768 | 0.000117 | 3 / 0 / 0 |
| main | test1 | copy_minus_B_frequency | -0.003125 | 0.005661 | 1 / 0 / 2 |
| main | test1 | copy_minus_B_shared | 0.000043 | 0.000858 | 1 / 0 / 2 |
| main | test1 | interaction | -0.000666 | 0.000945 | 1 / 0 / 2 |
| main | test2 | controller_minus_B_frequency | -0.005546 | 0.008046 | 0 / 0 / 3 |
| main | test2 | controller_minus_B_shared | 0.000142 | 0.000546 | 1 / 0 / 2 |
| main | test2 | controller_minus_copy_frequency | 0.000068 | 0.000695 | 1 / 0 / 2 |
| main | test2 | controller_minus_copy_shared | 0.000238 | 0.000533 | 2 / 0 / 1 |
| main | test2 | copy_minus_B_frequency | -0.005615 | 0.008729 | 0 / 0 / 3 |
| main | test2 | copy_minus_B_shared | -0.000097 | 0.000790 | 2 / 0 / 1 |
| main | test2 | interaction | -0.000170 | 0.000917 | 2 / 0 / 1 |

Table 3 uses B/frequency alarms, identical q for CATCH/LOO/LOO fit-RMS, and all 13 directly eligible events. Missing detections, late reports and missing ranks remain failures. Counts sum test1/test2; recall averages weight the 4 and 9 eligible-event populations.

| Offline clock | Readout | Timely Top1 / 13 | Timely Top3 / 13 | Timely Top5 / 13 |
|---|---|---:|---:|---:|
| available_q | catch | 1.000 ± 0.000 | 2.667 ± 0.577 | 4.333 ± 0.577 |
| available_q | loo | 3.000 ± 0.000 | 5.000 ± 0.000 | 5.000 ± 0.000 |
| available_q | loo_fit_rms | 4.000 ± 0.000 | 5.000 ± 0.000 | 6.000 ± 0.000 |
| sample_t | catch | 0.333 ± 0.577 | 2.333 ± 0.577 | 3.333 ± 0.577 |
| sample_t | loo | 0.333 ± 0.577 | 1.333 ± 0.577 | 3.333 ± 0.577 |
| sample_t | loo_fit_rms | 0.333 ± 0.577 | 3.333 ± 0.577 | 3.333 ± 0.577 |

Report-level Table 3 is retained separately for each cadence and threshold protocol; no point-threshold table is presented as a report-threshold result. Normal burden pools train3/train4 by observed seconds/reports, with per-record values retained. Report timing uses all 52 events; test2 label precision does not independently certify subminute response ordering.
