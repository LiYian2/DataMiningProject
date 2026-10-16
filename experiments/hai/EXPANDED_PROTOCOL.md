# HAI normal-coverage expansion: fixed before expanded test scoring

Use only the existing HAI 23.05 train1 and development test1, pinned to the pilot's
official data revision. No new dataset, model grid or access to test2. Single seed
2021; PCA reconstruction, Isolation Forest and the standard CATCH score profile.
CATCH retains RevIN and uses the direct-logit numerical repair verified on the
captured SWaT failure. No HAI no-RevIN or fusion arms are selected from SWaT's
negative fusion results.

The normal-only audit chooses the largest train1 prefix divisible by 20480:
266240 points. Fix the first 80% (212992 points) as development data. The unchanged
CATCH internal 80/20 split yields fit [0,170393) and checkpoint validation
[170393,212992). PCA/IF and every scaler fit only the same first 170393 points.
This covers more normal chronology than the pilot, without joining recordings.

Reserve [212992,239616) as normal reference and [239616,266240) for thresholds:
each contains 26624 points / 13 whole 2048-sample windows. Neither segment selects
the checkpoint. All three standalone thresholds are the final segment's 99th
percentile, strict greater-than; reference scores are saved but do not select a
new method. Thirteen correlated windows cannot support a claimed 1% false-alarm
guarantee. Keep this limitation visible.

Evaluate test1's same 53248-point prefix. Report AP, ROC-AUC, plain F1, normal-point
FPR, event hits and within-event coverage, plus runtime. Do not optimize weights,
thresholds, channels or parameters with test labels. Save all model scores and
the negative results. Pilot and expanded results have different normal coverage,
calibration independence and numerical code: this is a protocol-expansion check,
not an isolated causal estimate of training size. Three-seed expansion is deferred
unless a direction is useful and stable. Freeze the final method before test2.
