# Fixed paired attack evaluation — 2026-10-16

All methods and score definitions are fixed in PROTOCOL.md/GDN_PROTOCOL.md.
Download/prepare the two already-authorized HAIEnd attack views only after the
normal-model jobs complete. Use the same pinned HAI commit as normal data; verify
each official Git LFS pointer, size and SHA256. This is the same paired dataset,
not a new evaluation dataset. HAI test1/test2 have already been observed, so new
scores are exploratory. Train4 remains unread. No retraining, rescaling, threshold
adjustment or candidate elimination follows attack results.

Require exact one-second HAI/End feature timestamps and coverage of the old common
evaluation prefixes: 53,248 points for test1 and229,376 for test2. Intersect only
by exact timestamps, retain recorded row order, stop if the prefix cannot be
paired; no approximate shifts/interpolation. The older attack labels have their
previously audited row mapping (test2 label timestamps are minute precision).
Do not confuse that label precision with the feature clocks.

Use the normal-fitted50-input scaler and exactly the four CATCH input constructions.
Test noise seed is2021+record*1,000,000, independent of training noise; CATCH window
RNG is2021+record*1,000,000+window. Compare all4×3 fixed scores, PCA×3, IF, and
GDN/persistence×2 scores (20 candidates total). All thresholds and robust statistics
are loaded from the frozen normal artifacts. Models/scalers/sources are hashed.
Before attack inference, replay a normal validation segment from each neural
checkpoint and normal scores from saved residuals. Preserve any failed check.

GDN and persistence need5 history points and robust scoring needs3 further errors.
Use the common interval [8,N) for every candidate's point metrics; retain full
score arrays and explicitly count warm-up exclusions. Verify all52 event runs lie
inside that interval. Window frequency scores remain offline and use future
observations inside the fixed2048 window; they are not online delay estimates.

Write all predictions before loading labels. Report AP, ROC-AUC, fixed-threshold
precision/recall/F1, normal FPR, alarm episodes/normal-hour, all52 event hits,
event macro/median coverage and first-hit delay in row seconds (with the label
precision limitation). Event hits never replace internal coverage.

For the same13 partially direct-target-eligible events, rank event-average per-
channel score contributions for residual models: squared residual for time, fixed
frequency energy for frequency, their .05 joint combination, and the per-channel
causal robust statistic for GDN robust scoring. Report Hit@1/3/5, target recall and
detection-and-localization joint success, including misses. IF has no invented
channel attribution. No expanded/relaxed truth mapping, causal interpretation of
attention, or fully covered root-cause claim.

This stage evaluates20 candidates because the scoring forms were frozen beforehand;
report all of them, do not pick the best table entry as an independently confirmed
method. New stochastic-seed or physical-prior work requires a separate normal-only
question and a bounded protocol; this experiment does not authorize a model grid.
