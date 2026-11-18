# Optional cross-frequency partner experiment

Independent appendix; the frozen main report and its 45-identity campaign are unchanged.

30 new target-visible small CATCH fits: same/different/no reliable partner × frequency/shared × five paired data/model replicates. Each trained for exactly 1,280 updates. Best normal-validation checkpoint is primary; terminal, FREQ/JOINT, benign controls and all null/negative results remain in the CSVs.

| Condition | Arm | Perturbation | TIME AP, mean ± sample SD |
|---|---|---|---:|
| different | frequency | phase90_high | 0.054682 ± 0.006150 |
| different | frequency | phase90_low | 0.057395 ± 0.008039 |
| different | shared | phase90_high | 0.054739 ± 0.006255 |
| different | shared | phase90_low | 0.057280 ± 0.008065 |
| none | frequency | phase90_high | 0.053207 ± 0.008974 |
| none | frequency | phase90_low | 0.058573 ± 0.008659 |
| none | shared | phase90_high | 0.053085 ± 0.008833 |
| none | shared | phase90_low | 0.058519 ± 0.008654 |
| same | frequency | phase90_high | 0.053164 ± 0.008585 |
| same | frequency | phase90_low | 0.057921 ± 0.010703 |
| same | shared | phase90_high | 0.053152 ± 0.008557 |
| same | shared | phase90_low | 0.057868 ± 0.010796 |

Primary prevalence is 102/2,048 = 4.98046875%; 50% is a separate sensitivity. Every observation is an independent complete periodic 128-point record, not an industrial timestamp or event. In the no-partner condition, phase transformations preserve the normal joint law; the transformation labels do not turn them into physically detectable anomalies.

The dense per-band ridge can retain both partners, and shared CATCH retains frequency-dependent attention and unrestricted neighbor union. The privileged relation score is unavailable, recorded as NA, when no true partner exists. The power control retains its full outcomes. No result is removed for failing a performance threshold.

All seeds, initial tensors, training orders, normal data, checkpoint choices, calibration thresholds and test records are pinned by the staged receipts. TIME, FREQ and JOINT use separate normal q95 thresholds. FREQ uses complex-modulus local FFT error with patch32/stride1 geometric coverage; JOINT recomputes float64 TIME + 0.05 × FREQ. Mean squared prediction error includes Monte Carlo prediction variance.

Five descriptive paired replicates are not a significance test, a causal graph recovery claim, or evidence of universal mask superiority. Normal scaling and window RevIN remain active; the fixed update cap is not proof of convergence. Whole-record phase preservation does not establish the behavior of local boundaries, longer attacks or live deployment. This new task uses learned graphs and does not inherit outcomes from the old CPU selector, oracle-graph or target-visibility studies.

Raw values: `metrics.csv`, `benign.csv`, `paired_contrasts.csv`. Descriptive summaries: `metric_summary.csv`, `benign_summary.csv`, `contrast_summary.csv`. Normal audits: `training.csv`, `fits.csv`, `normal_calibration.csv`, `normal_mask_profiles.csv`.

Figures: `partner_results.png`, `partner_learning_curves.png`, `partner_normal_masks.png` (PDF copies available). The raw model scores and construction metadata remain under each `evaluation/<fit_id>/`; neural checkpoints remain under `fits/<fit_id>/`.
