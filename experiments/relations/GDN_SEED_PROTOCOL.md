# Confirm the graph-mixing diagnosis, not a new detector — 2026-10-16

The seed2021 learned/self-only control differs by two orders of magnitude in
normal-validation MSE. Check whether this reflects one bad initialization. This
addendum authorizes only two additional paired seeds3021 and4021, chosen before
their results, for the same GDN and self-edge control. Spaced seeds avoid overlap
of the original per-epoch seed+epoch streams. Keep seed2021's recorded results.

Each variant gets10epochs and15360updates, matching the original completed pair,
same393206 stride1 forecast examples, batch256, Adam.001, all50 real inputs,
15-target loss, normal validation/calibration, and checkpoint selection. Initialize
both variants identically within each seed and preserve the same shuffled batches
and dropout seeds. The self-only model changes only edge support; attention
parameters stay allocated but their relative-neighbor role vanishes. This remains
an adapted GDN baseline under a finite budget, not a converged original benchmark.

Report all six normal results, individual paired differences, mean/sampleSD of
validation MSE and train3 FPR, and the same240 partial-shift cases per model/seed.
No attack predictions or test-driven selection. No new learning rates, widths,
contexts, priors, score weights or normaltrain4. Do not infer attack performance
or cross-seed real-attack localization stability from this normal-only check.

Stop and preserve any failure. One ordinary A800 job,25-minute hard cap; four new
small-model fits only. This tests whether graph mixing harms normal prediction in
this configuration. A low prediction error need not imply broad anomaly coverage.
