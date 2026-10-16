# Frozen time/frequency/joint scoring ablation

Prepared after the first time-score attack comparison and before computing new
frequency scores. This is an exploratory scoring study of already frozen models;
both attack records are development evidence. No refit, weight/threshold search,
new training data or train4 access. Report all three scores for all eight
residual-based models (seven CATCH variants plus15-target PCA), not IF.

For residual r(t,c), define time energy=r². Within each original2048-point inference
window, form256-point patches every32points. Frequency energy for one patch/channel
is mean(abs(FFT(r_patch))) over256frequency bins; repeat over its patch and average
over all covering patches. The joint energy is time+.05*frequency, matching the
upstream CATCH default joint-score weight, fixed without inspecting these new results.
Average each energy over the same15channels for the point score. No frequency score
crosses an inference-window or recording boundary. Rank the same15target channels by
event-mean energy. Each score has its own strict q99 on the identical13normal windows.

Use the original saved residuals for CATCH, and recompute PCA residuals from its
unchanged saved model/scaler where normal residuals were not saved. Verify time
scores and thresholds against the preceding real/normal screen before interpreting
the new scores. Check the frequency implementation against the upstream criterion
on a fixed random float64 fixture. For exact-zero errors use the geometric number
of covering patches as denominator: perfect reconstruction must score0. Upstream
counts nonzero patch contributions and may produce0/0 on the all-zero fixture.
Record this narrow difference and any actual zero-energy patch counts; do not call
it a root cause of any earlier training NaN or silently change official results.

Report normal train2/train3 FPR and episodes/hour, then both real attack records'
AP/plainF1/FPR/event hit/coverage. All52events remain in detection. Direct target
retrieval uses the same13partially-covered events and fixed Hit@1/3/5, Recall@k,
joint success including misses. No affected-signal proxies or new eligibility.
Future ranking stability across seeds is still conditional on a viable model.

This completes a bounded scoring-form comparison, not converged-model validation.
A scoring improvement must be assessed alongside false alarms and coverage; no
test-selected score weight or retrospective winner-only report is permitted.

## V2 replay-layout correction

Job13094295 stopped at the first exact normal-score replay assertion. The saved
float32 residual values round-trip exactly; the largest difference is8.88e-16.
The original normal inference stacks Fortran-layout windows. Saving the resulting
non-contiguous3D array packs it in C order, changing floating-point reduction order.
A single observed failing window reproduces the discrepancy with C layout and
replays bit-for-bit after restoring its original Fortran-window stack. V2 restores
that layout for normal time scores and records both differences for every model/
period. All original exact assertions remain. The failed directory is preserved;
V2 writes a separate directory. No model, data, score definition, or threshold
selection changes, and no test-label tuning is involved.
