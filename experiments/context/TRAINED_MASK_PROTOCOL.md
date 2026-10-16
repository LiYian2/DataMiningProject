# Trained CATCH mask screen — stage 1, fixed 2026-10-15

Question: under one finite training budget, does frequency-specific channel
selection help reconstruct and detect changes in the same 15 boiler targets?
The tracking-IF/lag results motivate separating dynamic relationships from
record-level offsets. No claim that a different mask fixes RevIN's shift invariance.

## Scope and budget

Four models: frequency-specific learned mask; learned mask shared across frequency
patches; channel-independent identity mask; fully dependent all-ones mask. All use
the same 21 channels (15 fixed targets followed by six documented valve commands).
Only the 15 targets enter reconstruction loss, normal threshold and detection score.
The unchanged contrastive term still uses all 21 inputs for every variant. Context
outputs are never added to reconstruction loss or the anomaly score.
The identity control isolates channels in the attention forward pass; shared
weights and the all-channel contrastive objective remain. It is not 21 separately
trained univariate networks or a claim of complete statistical independence.

Use the original SWaT-score backbone settings: window2048, frequency patch256,
stride64, d_model128, cf_dim64, three layers, two heads, dropout.2, auxi_lambda0,
dc_lambda.005, non-affine RevIN. Initialize seed2021 identically. The stable two-logit
sampler [a,-a] is used. Each model contains identical parameters; report total and
parameters that actually receive gradients, since fixed masks do not train a mask.
Shared masks average logits across patches, sample one mask per window and repeat
it; all modes consume the same-sized Gumbel draw before selecting/broadcasting the
mask so subsequent dropout RNG is matched. Self-edges are always one.

Fit scaler only on train1[0,170393). Use every 64th admissible training window,
batch32, three complete epochs (2631 windows/epoch, 83 updates/epoch, 249 updates).
This subsampling is a screening budget, NOT the original full-training reproduction.
No architecture/window-width reduction. Use Adam with separate main/mask parameter
groups, constant lr1e-4/1e-5, both updated each batch. This clean controlled schedule
differs from upstream's intermittent mask updates and is shared by all four modes.
Shuffle with a separate epoch-seeded generator; reset forward RNG by epoch/batch.
Choose the checkpoint of minimum target-only validation MSE on complete2048-point
windows from train1[170393,212992). No attack or development-record model selection.

First one GPU preflight checks mask semantics, finite forward/backward, target-only
loss and identical parameter counts. Then train the four modes sequentially in one
ordinary GPU allocation, 90-minute hard cap. Stop on the first failure and preserve
the current batch, RNG, model and optimizer; do not continue an invalid series.
Completed modes remain saved. No automatic resubmission or hyperparameter grid.

## Evaluation

Freeze each strict q99 threshold on train1[239616,266240),13 complete windows.
Normal train2 and train3 use their exact paired timestamp prefixes truncated to
whole2048-point windows. Save point scores, target residual energies, normal FPR,
false-alarm episodes/hour, mask density and frequency variation. These records
are development evidence. Train4 and both attack files remain unread in this stage.

Use the same 16 evenly spaced complete windows per record and +/-3 original fit SD
target interventions. Recompute actual forward passes for central128 shifts,
reusing the clean-window RNG for each intervention. Report new alarm coverage,
event hit, target Hit@1/3 and joint detection/retrieval including misses; report
valve and other targets separately and the fraction outside valve[0,100] bounds.
Synthetic cases are correlated and are not verified physical attacks.

For full2048 shifts, non-affine RevIN algebra predicts unchanged reconstruction
residuals regardless of mask. Verify actual forwards on first/last selected windows
and target indices0/9, with paired RNG, absolute error tolerance5e-4. Save these
numerical checks; do not present an analytical invariance check as measured real
attack performance. No DC branch or fitting an ensemble to these outcomes.

Same global initialization digest, training-window indices/order, epochs, losses,
checkpoints, source hashes, timings and peak GPU allocation are saved. All results
are reported, including worse-than-independent outcomes. The stage does NOT finish
the proposal's full real/duplicate/noise context factorial, GDN or soft-prior study.
Only a useful signal warrants the next matched context and true/shuffled/generic
prior stage; no three seeds or train4 consumption yet.
