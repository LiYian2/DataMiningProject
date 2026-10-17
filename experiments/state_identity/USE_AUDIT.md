# Fixed-weight use audit (exploratory supplement)

2026-10-17. Motivated by completed00/10/01: identity improves prediction but not
coverage; visible state alone gives little validation gain and no train3 gain.
Freeze this supplement before reading the final11 results. It does not change
the main gate, select another candidate, recalibrate or train a new model.

Use the selected four checkpoints and only the four existing clean train3 atlas
windows. Reproduce saved baseline residuals exactly. For10 switch off the ID
branch; for01 switch off state; for11 switch off each separately. Restore each
flag immediately afterward. Pair RNG, retain target exclusion and unchanged
weights. Save per-target RMS prediction change, its mean/centered components and
baseline residual RMS. Save raw FFT-token RMS and added visible-state offset RMS
over all15 target views, for each original channel. Record learned adapter norms.

This checks functional use at fixed weights, not the value of training without
the feature (the main four-cell comparison answers that different question).
Disabling a trained input is a distribution change; zero/large effects are not
proof of irrelevance, causal importance or a unique training failure cause.
Amplitude ratios across nonlinear layers do not establish signal-to-noise or
causal importance. No modified threshold, attack data or train4 is used. These
four known normal windows do not establish population generalization.

Budget: one GPU task, no fitting,32 target-view forwards in total, expected under
one minute. Full source and checkpoint identities are retained. Final candidate
decision remains the unchanged summary-v1 decision, regardless of this audit.
