# Selected-target information paths — prospective pilot freeze, 2026-10-17

Four cells: visible-own, hidden-own, visible-fixed, hidden-fixed. `own` keeps the
selected target's current-window RevIN mean/stdev; `fixed` uses0/1 in the existing
fit-standardized units. `hidden` zeros the selected target's entire normalized
channel before FFT. All other channels keep ordinary RevIN. Only existing29
observations plus21 zero slots are used. This is channel exclusion, NOT a claim
to exclude all physical descendants/readout copies of that target in context.
The other14 targets remain visible; their own reconstructions do not enter that
example's reconstruction loss. Context loss remains the same all-token contrastive
term in all four arms. No loss/architecture parameter additions.

Train all four from initialization2021 with identical50-token386726720-parameter
backbone, 12epochs1152updates, batch32, Adam main1e-4/mask1e-5 and .005 contrastive
term, original relations normal fit split and scaler. For example k in each
epoch's shuffled list, target j=k mod15. Target order is independent of labels
and identical in all arms; save it alongside the permutation. Per-example loss
is mean squared error on the selected target only. This differs from the full15
target loss of reference.py; compare factorial cells primarily to each other.
Checkpoint is minimum selected-target validation MSE across the fixed12epochs;
no stopping/rescue from development probes or attacks.

Inference expands each2048-point window into15 examples, one selected target each,
then collects the15 corresponding residual columns. This takes15 input-window
equivalents per scored window and must be reported, not called equal inference
cost to ordinary CATCH. Use common seed2021+record*100000+absolute_window across
arms. Per-channel independent model views are not a single all-target forward.
Normal score is mean residual squared across15 targets; threshold pooledcal1/2q99.
Report allfive normal periods, channel MSE/bias, alarm episodes/hour and runtime.

Necessary preflight checks before training: all four give finite loss/gradients;
parameter count/state are equal; visible-own matches the unmodified same-seed
forward exactly; one-target shifts never change other supplied input values.
Using paired actual forward calls (not detached autograd), whole-window +3 on the
selected target keeps residual nearly unchanged in own-stat arms; hidden-fixed
keeps prediction exactly unchanged and returns the input change in residual.
Record floating differences; analytic tolerance5e-4 is inherited from previous
CATCH float32 invariance checks, not an exact cross-device replay promise.

After training, replay each chosen checkpoint's normal validation exactly under
the same batched inference convention, then use the existing680 HAI atlas inputs
(four backgrounds, 15coordinates plus two coordinated directions, five temporal
shapes, +/-3 RMS). Reuse exact case specs/directions; full metrics include internal
coverage, onset, post-event spillover and all-case joint localization. Per-model
synthetic comparisons are dependent diagnostics, not independent attack samples.
Training normal validation and development probes remain distinct roles.

The simple contemporaneous target-excluding Ridge in CONTEXT_PROTOCOL supplies a
strong no-deep-learning comparator (its uniformly trimmed rows are disclosed).
Historical PCA/IF and response atlas remain background, not matched factorial arms.

Decision: advance hidden-fixed only if train3 FPR<=2%, at least20 percentage-point
gain over hidden-own in both step512 and ramp512 new coverage, no >10pp mean loss
over step8/128/sine128, and interpretable cost against simple LOO/PCA. This is a
limited exploratory triage, not statistical significance or industrial validation.
If it fails, keep all cells and stop this family; no mask-ratio, scale, threshold
or seed search to rescue it. No train4 or attack access in this pilot. Any later
attack evaluation/new seeds requires a separate source freeze after reading results.

Motivation is a necessary-versus-sufficient question: exclusion guarantees input
response, while useful detection additionally needs predictability/calibration.
Masking and J-invariance are established (Noise2Self, ICML2019; DDMT2023; TSMAE2026),
as is normalization information loss (Kim et al., ICLR2026). No novelty claim for
these ingredients. Source-path closure beyond channel exclusion is future work.
