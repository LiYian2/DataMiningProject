# Complete the minimum input × relationship comparison

2026-10-17. The user asks for completion review before releasing the A40. This
round addresses a remaining original-proposal question; it does not reopen the
failed target-path, DC-readout or state×identity candidates.

## Fixed comparison and new computation

Complete a3-mask×2-input table: frequency-specific/shared/independent masks crossed
with original29 inputs plus either3 fixed End variables or zeros, in50 slots.
Keep the two existing copy3 arms as additional information controls. The original
ordinary reference2021 is frequency-zero; the previous factorial supplies
frequency-real/shared-real/frequency-copy/shared-copy. Only shared-zero,
independent-zero and independent-real require new12-epoch1152-update fits.

All train1/2 fit/validation/calibration intervals, float32 base29 values, scaler,
three End variables, loss(full15-target MSE+.005 all50-token DC), optimizers,
initialization, window2048, batch32, stride128, per-step RNG and checkpoint rule
remain exactly those in evidence_paths/FACTORIAL_PROTOCOL.md. Zero means slots
29:50 are zero. Padding is unchanged. Independent means strict diagonal attention;
trainable mask parameters are instantiated but do not affect fixed edge selection.
Equal nominal parameter count is not equal effective capacity. Shared network
parameters and the retained auxiliary objective can still transmit training-level
context effects, despite independent target forward computation at fixed weights.

The wrapper reuses the original numerical trainer without editing frozen source.
It explicitly binds a zero/real input constructor and separate preflight/freeze
paths. Every imported project source and this protocol are snapshotted per output.
MASK_FREEZE.json records source and existing-anchor hashes before any new forward.

Preflight covers all six settings: finite forward/backward, matching initial
digest and random consumption, zero blocked attention, exact diagonal/shared-mask
structure, and independent target-output invariance to only changing extra slots.
It must exactly replay validation1 of the three retained trained anchors before
new fits. Do not require equal gradient-bearing counts across fixed and learned
masks. Failures preserve actual current cell, model, batch and RNG and stop the
dependent queue; no overwrite or relaxed replay tolerance.

## Frozen outcomes and analysis

Save all five normal periods and time/frequency/joint scores with each own pooled
calibration q99 threshold. Joint remains time+.05frequency. Require selected-weight
validation1 replay and unchanged evaluation state. All240 pre-existing central128
point digital probes (8 backgrounds×15 targets×2 signs) remain in each cell.
Report actual runtime, memory, nominal/effective parameter differences and epoch
curves. These are dependent mechanism cases, not physical attacks or independent
samples. One matched training seed cannot establish equivalence or significance.

For each mask, report real−zero on each normal metric and probe metric; compare
those differences across masks. Retain existing real−copy contrasts separately.
No positive-only score or cell selection. This directly answers whether the earlier
frequency/shared-only interaction omitted a meaningful independent comparison.

After all three cells are complete, freeze every resulting checkpoint/threshold
and a separate evaluator before scoring the two already-observed attack prefixes
with the previous exact input/label/eligibility contract. Save all predictions
before loading labels, report all time/frequency/joint forms,52 events and13
partial-target eligible events including misses. The protocol authorizes this
descriptive completion for every fixed cell, not attack-selected tuning. Neither
attack record is untouched. Train4 remains unread.

This is exactly three new fits plus necessary preflight/evaluation, approximately
20–25minutes A40 time. No full context-subset grid or additional training seeds
are planned for this comparison. No superiority claim from a single seed. If a
large consistent practical advantage appears, design any repeat study separately
before running it; never promote a cell based solely on one attack AP.
