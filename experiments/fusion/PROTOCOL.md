# Minimal fusion experiment: frozen exploratory design

Prepared before calculating combined test scores. SWaT findings motivated this
hypothesis, so this is explicitly exploratory, not a preregistered confirmation.
HAI test2 stays unopened until the final method and evaluation protocol are frozen.

## Entry condition

First finish the window controls, inspect the first-nonfinite diagnosis and obtain
the three-model HAI pilot. Resolve any data-quality issue that could invalidate the
mechanistic interpretation. A failed no-RevIN run is not a performance result.
Do not silently expand a numerical repair into a new architecture.

## Question

Does keeping absolute operating level complement CATCH's local reconstruction
score, and does it offer anything beyond an ordinary CATCH + PCA score ensemble?

## Initial SWaT candidates (report every candidate)

1. Existing CATCH score, PCA reconstruction and Isolation Forest baselines.
2. Global window-mean score alone: fit-standardized input, non-overlapping windows
   of 2048, average the squared per-channel window means. Repeat each window score
   over its points. This is a simple measure of DC/absolute-level displacement,
   not a claimed novel detector.
3. Equal-weight fusion of CATCH and the global window-mean score.
4. Equal-weight fusion of CATCH and PCA reconstruction score as the simple-ensemble
   comparator. Do not omit it if it beats the proposed combination.

All scores use the same evaluated timestamps. No padding of missing tails. Offline
window scores use future samples inside a window; do not claim online detection
latency. Channel standardization is fitted only on the original normal fit set.

## Calibration without test-label selection

Split the existing 98304-point normal calibration prefix into two contiguous halves
of 49152 points, both multiples of 2048. The first half sets component scales;
the second half sets each final score's threshold. Recompute standalone baseline
thresholds on that same second half for a fair comparison. Do not change the
published reproduction table or imply its thresholds equal these new thresholds.

For a nonnegative component score s, use log1p(s / max(q99_reference, 1e-12)).
Average the two transformed components with fixed weights 0.5/0.5. Set the final
threshold to its second-half normal 99th percentile, with strict greater-than.
No test-label weight search, threshold search, or selection of favorable channels.
If a component's reference q99 is zero, flag the degeneracy explicitly and inspect
normal data rather than interpreting a huge rescaling as scientific improvement.

These are empirical normal-calibrated scores, not distribution-free/conformal
false-alarm guarantees; time dependence and regime shifts matter.

The HAI pilot contains only four complete normal calibration windows. Do not copy
this split there and pretend two reference/two threshold windows give a reliable
state-score calibration. Expand normal-data coverage with a documented time/run
split before transferring this fusion protocol to HAI. Keep file boundaries.

## Evaluation and decisions

Report AP, ROC-AUC, plain F1, normal point FPR, event hit and within-event coverage,
plus runtime. Show all full-test results and duration-stratified descriptions;
never replace the main benchmark by dropping the longest anomaly. Keep the
original test prevalence visible. No point adjustment, score sign flipping using
test labels, or claiming causality from attention maps.

Start with existing seed-2021 artifacts; this is cheap CPU postprocessing. Expand
only a useful, stable direction to three seeds, and include component ablations.
A positive result must outperform or offer a clear tradeoff against the simple
fusion comparator, without merely inflating false alarms. A negative result is
retained and narrows the research question. Do not promise novelty or A+ grades.
