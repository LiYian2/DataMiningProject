# Frozen channel-residual scoring experiment

Prepared after the HAI expanded diagnostic, before computing candidate test scores.
This is one bounded exploratory scoring extension, not a claim of a novel detector.
No new training, features, channel selection, weight search or use of test2.

Motivation: reconstruction errors have different normal distributions by channel.
The pilot PCA normal-test error was dominated by a few channels; expanded training
improved it, while CATCH still has sparse event coverage and higher false alarms.
Check whether equal treatment of normal-tail rarity helps relative to raw errors.

Freeze both expanded seed2021 models and all data splits. Export per-channel squared
reconstruction residuals for CATCH and PCA on reference26624, threshold26624 and
test1prefix53248 points. CATCH runs the existing stable mask, RevIN and saved RNG;
require original scalar score replay to match at atol1e-5/rtol1e-4 before evaluating
any new score. Keep inference order test then full calibration as in the saved run.

For channel j with n normal-reference residuals, let k be the number strictly less
than the current residual e_j. Set p_j=(n+1-k)/(n+1), then score=mean_j[-log(p_j)].
This fixed finite-rank tail score handles ties conservatively and needs no variance
floor. Values beyond the reference maximum saturate at log(n+1); this loses magnitude
information and may hurt performance. Channel dependence and time dependence mean
this score/p_j is not a calibrated multivariate anomaly probability or guaranteed
false-alarm control. Do not add alternative aggregators after observing test results.

Report four rows: original CATCH, channel-tail CATCH, original PCA, channel-tail PCA.
Original IF remains a separately reported baseline, with no channel decomposition.
Each candidate threshold is final normal threshold segment's99percentile, strict >.
Report every row with AP, ROC-AUC, F1, normal FPR, full event coverage, central-half
coverage and runtime. Events shorter than4097 points have no2048-trimmed interior;
the corrected report leaves that field undefined rather than using one middle point.

Success must be a useful AP/recall versus false-alarm tradeoff against both the
unmodified score and PCA; event hits alone are insufficient. If the method fails,
retain the result and stop this scoring branch. Only a useful stable candidate gets
limited seed validation. Freeze the final method before held-out test2 evaluation.
