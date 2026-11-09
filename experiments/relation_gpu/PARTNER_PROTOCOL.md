# Three-graph partner-task GPU diagnostic

2026-11-09. User authorized the next GPU work. Inspect the signed-relation
confirmation first, commit this separate protocol/source before fixture/formal
execution. This is one diagnostic seed, not multi-seed confirmation or a full
learned-mask grid. If the preceding pattern fails to repeat, document that result
before deciding to run this diagnostic; no architecture change is introduced.

Use the frozen partner generator with switching partners, four core channels,
zero extra nuisance, signs+,-,+,- and identical noise/active frequencies. New
seed91111 and role offsets40M/41M/42M/43M, sizes1024/256/2048/2048 for fit/normal
validation/calibration/test. Cast signals tofloat32; classical controls receive
the same observations converted back tofloat64. This larger normal-fit size
differs from the earlier classical-only task; no cross-round AP causal contrast.

Only three privileged/fixed graphs: true per-patch partner, true shared union of
partners1+2, and all-open. All are symmetric and include self edges. In FFT order
the correct partner in the eight16-bin patches is[1,1,2,2,2,2,1,1], including
negative frequencies. Target0 connects to1/2/3 other channels respectively.
Graph flexibility and edge budgets differ explicitly; the union control must
remain. True graphs expose privileged information and are not learned methods.

Use identical upstream backbone, full three-loss all-channel training objective,
optimizer order and normal-validation stopping rules from the GPU confirmation.
The training loop is copied unchanged except for the graph builder. Each graph
consumes the same full sampled-mask RNG count, including ignored samples.
No leave-one-out objective, signed-attention change or new input feature.
Three fits sequentially,180s each, no retraining if capped; report stop reasons.

Validation still selects by all-channel normal MSE. Target0 is predefined for
test scoring: compute time/frequency/joint residual scores on that channel only.
Joint is primary; retain all-channel scores as secondary diagnostics. All models
and normal-calibration q95 thresholds must precede test generation. Retain both
power-preserving sign-flip familiesA/B, clean and all three benign transforms,
plus amplitude2. Retain all seven original target-only classical controls fitted
on this run's normal data. Whole-window AP at50% prevalence; actual recall/FPR,
newly-alarming counts and conditional Wilson95% intervals, no point adjustment.

Report each graph's AP/recall on BOTH primary families, never choose its easier
family. Per-graph descriptive detectability flag requires both AP>=0.90 and
recall>=0.80, normal/benign target-joint FPR<=8%, and normal-validation plateau.
Any failure is retained, with no retuning or substitute seed. A success only
establishes a diagnostic positive control for this seed. A failure does not prove
architectural impossibility or uniquely identify an optimization/objective cause.
Neither outcome automatically launches the full learned-mask matrix.

Fixture999 checks exact graph mapping/union coverage/strict isolation, repeated
CUDA inference, finite backward and score support. Audit regenerates every split,
refits baselines, replays saved checkpoints, checks raw hashes and independently
recalculates metrics. No neural retraining for the audit. Keep earlier source and
results unchanged; archive small evidence and ignored raw models/scores.
