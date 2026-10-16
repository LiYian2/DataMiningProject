# Full paired-view information audit — 2026-10-17

User explicitly requests broader exploration. The previous21 End channels were
mostly predictable from29 existing inputs; that does NOT establish redundancy
for all225 End variables or for the whole86-channel HAI view. This independent
normal-only inventory broadens the original context question, without training
another anomaly detector or adding a dataset.

Use exactly aligned HAI/HAIEnd normal train1/2/3 and previous paired boundaries.
Fit each train1/2[0,196608); validation/calibration/train3 development periods as
in the observability protocol. Train4/attacks never loaded. Fit-only scalers;
all225 End channels are audited, including constant/newly activated ones.

Predict each End value using three prespecified Ridge feature sets:
(a) current previously selected29 HAI inputs;
(b) current full86 HAI inputs;
(c) full86 at t,t-1,t-4 (258 inputs).
All fits use identical target indices4:196608 per record, no crossing, mean-MSE
ridge penalty.001, intercept unpenalized. The lagged model has3xfeatures and is
explicitly not a pure lag ablation. These models test predictable redundancy,
not physical causality, independent sensor provenance, or attack utility.

Report each variable's R2 using that evaluation period's own variance, normalized
MSE using fit scale, residual variance, bias fraction, fit constants and activation
in later periods. Undefined R2 on constant periods stays missing. List all225,
not only favorable examples. All-period minimum R2>=.99/.90 is a descriptive
redundancy criterion, not a selection using test labels. A variable with weak R2
may be noise, unobserved state, nonlinearity or misaligned semantics; it is NOT
automatically valuable context. No candidate is promoted before semantic/graph
tracing and an explicit target-preserving detector comparison.

Checks: monotone1Hz paired clocks, exact HAI row preservation, current-input order,
causal lag fixture, finite fits/outputs, no duplicate files/record overlaps, fit
sample count equality, source/scaler/model hashes. Preserve failed outputs.
One ordinaryCPU job,4cores,16GB,20min. No neural grid. Output small225-variable
tables, fitted coefficient archives and source manifests for local inspection.
