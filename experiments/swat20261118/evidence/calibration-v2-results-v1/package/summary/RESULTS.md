# SWaT independent normal-calibration adaptation

All six newly trained score/label identities completed with independent fit, validation and normal-calibration roles. These are separately adapted configurations; the earlier released-profile Table 2 remains unchanged.

| Profile | Normal threshold | Test AP | Test ROC AUC | Unadjusted point F1 | Affiliation F1 | Normal-labeled test FPR |
|---|---|---|---|---|---|---|
| score | q99 (primary) | 0.137985 ± 0.005058 | 0.330899 ± 0.004207 | 0.110150 ± 0.010677 | 0.750470 ± 0.000848 | 0.020510 ± 0.001162 |
| score | q97 (secondary) | 0.137985 ± 0.005058 | 0.330899 ± 0.004207 | 0.177725 ± 0.011101 | 0.769933 ± 0.001490 | 0.064852 ± 0.001168 |
| label | q99 (primary) | 0.102834 ± 0.001376 | 0.244236 ± 0.000795 | 0.069034 ± 0.002498 | 0.723979 ± 0.006118 | 0.018507 ± 0.001021 |
| label | q97 (secondary) | 0.102834 ± 0.001376 | 0.244236 ± 0.000795 | 0.090247 ± 0.003451 | 0.731745 ± 0.006655 | 0.045068 ± 0.001593 |

Entries are mean ± sample SD over three training seeds on one fixed dataset, not significance tests or independent plants. AP/ROC repeat across thresholds because the underlying score vector is unchanged. All six seed values, both thresholds, both native/common supports and any unavailable values are retained in [point_metrics.csv](point_metrics.csv) and [point_summary.csv](point_summary.csv).

The score and label profiles retain their distinct released capacities, L=2048/192, batch=32/64, maximum epochs=3/5, loss weights and single stochastic inference pass. Both use their own newly trained fit-only StandardScaler. Normal roles are fit [0,297000), validation [299047,396000), calibration [398047,495000); two 2047-row gaps are discarded. Calibration contributes 96256/96768 complete-window score points, with 697/185 points unscored.

Native test support is 448512 points for score and 449856 for label. The corresponding 1407/63 trailing points remain unscored and are never padded. The separate common-prefix table uses 448512 points. The complete population of 35 positive label-runs comes from all 449919 test labels, including any unsupported tail. [label_runs.csv](label_runs.csv) retains coverage and offline threshold hits; these are not verified attack IDs or online report-timeliness metrics. No point adjustment is applied.

Thresholds q99 and q97 are fixed from the same independent normal vector before test inference. Strict comparisons explicitly use float64. The [calibration table](calibration.csv) records the actual normal exceedance count; nominal calibration FPR does not guarantee low test-normal burden. Undefined affiliation remains NA. Integer CSV indices are not original wall-clock timestamps, and no hourly-rate claim is made.

The adaptation changes fit amount, scaler, validation support, threshold and tail convention relative to the earlier released run. Differences therefore cannot be attributed solely to threshold leakage. q99 versus q97 within one new model is an operating-point comparison. Small, negative and null findings are retained; the six final identities were restarted only for the documented recorder correction; no test-driven configuration choice or repeated selection is performed.

[Result figure](calibration_results.png) ([PDF](calibration_results.pdf)) and [normal learning curves](calibration_learning_curves.png) ([PDF](calibration_learning_curves.pdf)) retain all three seeds. Normal best selection follows released EarlyStopping, including its last-exact-tie behavior; terminal states are audit-only. [Fit identities](fit_identities.csv) and [training history](training.csv) report actual epochs and updates. A fixed maximum epoch budget does not establish full convergence.

Producer freeze SHA256: `42ea4dfae96a0f85bea245e71e9fdf1633084d0510d6e45f6a53ddfc83cf8543`. Final MAIN receipt SHA256: `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`. Source and original arrays/checkpoints remain independently authenticated by the enclosing receipts. Large arrays and weights remain remote. This table is generated from completed producer outputs; independent saved-score replay and native/outer completion are required before final package assembly. Human clean-checkout replay remains a separate team action.

## Versioned recorder recovery

This is calibration v2. A single Python-bool conversion repairs the added validation recorder; native training, selection and scoring remain unchanged. All six admitted models start afresh from their original seeds. The three score models use the previously audited stable sampler admitted by their actual v1 released numerical failures; the label models use the released sampler. The two v1 label recording failures and all three numerical failures remain authenticated predecessor evidence. No failed/partial model is adopted, no optimizer state is reconstructed, and these restarts are not additional test-selected candidates. Root-owned retirement/cancellation records account for the other unfinished v1 attempts separately.

Previous freeze SHA256: `90b26b8aa5b58a9ffd0870d1c5323c5f3e356703e87f2b1d575c0a787f44c84a`. The independent v2 audit verifies this recovery chain before loading saved result arrays.
