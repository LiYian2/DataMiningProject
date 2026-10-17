# CATCH target identity × visible operating state: architecture review

2026-10-17. Independent static review of the proposed new, bounded hypothesis;
no training, SSH, code changes or new data access. The earlier target-path and
DC/AC families remain stopped. This document reviews the final agreed design,
not an implementation that has already passed the checks below.

**Recommendation:** proceed with the four-arm pilot after the preflight passes.
It asks a coherent question: can a directly target-excluding CATCH predictor use
explicit target identity and the absolute operating state visible in other
channels? The small adapter is defensible as an experimental instrument. Its
ingredients alone do not establish algorithmic novelty.

## Final intervention and the comparison it supports

Keep `TargetPaths(content='hidden', stats='fixed')`: selected target j has zero
normalized content before FFT, and its output inversion uses mean 0/std 1.
Instantiate in **every** arm a learned nonzero shared mask token q, a zero-initialized
15×D residual identity table E, and a shared bias-free 2→D state projection W.
For each batch item b, frequency patch p and channel c, supply both the mask
generator and frequency Transformer with:

```text
z_new[b,p,c] = z[b,p,c]
             + 1[c == j[b]] * (q + identity_on * E[j[b]])
             + state_on * W(metadata[b,c])

metadata[b,c] = [window_mean[b,c], log1p(native_stdev[b,c])]
               if c < 29 and c != j[b], otherwise [0, 0]
native_stdev = sqrt(population_variance + RevIN.eps)
```

All statistics are in the existing fit-standardized input coordinates. No output
mean head is added. D=2×patch_size=512 gives 9,216 added instantiated parameters
(q:512, E:7,680, W:1,024); verify the expected total 386,735,936 at runtime.

| Arm | Explicit residual identity | Visible non-target state |
|---|---|---|
| 00 | off | off |
| 10 | on | off |
| 01 | off | on |
| 11 | on | on |

The common nonzero token is essential: it removes the old zero-input mask-row
restriction from all four arms, so the identity factor does not also turn that
row's weight gradient on. With E initialized to zero, identity-on/off have
identical initial forwards when the state setting matches. The native mask
weight is also initialized to zero, so even a nonzero token initially has zero
mask logits; different initial masks are **not** an expected success check.
New00 is therefore a new common-token baseline, not an exact reproduction of
historical hidden-fixed. Keep the latter as an external reference only.

The source motivates these choices directly. [TargetPaths:75](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/evidence_paths/target_paths.py:75)
sets selected statistics before normalization/zeroing and preserves them for
inversion. [CATCH:85](/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-evidence-paths/source/CATCH/ts_benchmark/baselines/catch/models/CATCH_model.py:85)
forms `z_cat` and sends that same tensor to the two modules at lines89/91.
[Mask generator:17](/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-evidence-paths/source/CATCH/ts_benchmark/baselines/catch/layers/channel_mask.py:17)
is bias-free and zero-initialized. [RevIN:37](/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-evidence-paths/source/CATCH/ts_benchmark/baselines/catch/layers/RevIN.py:37)
computes detached per-channel statistics; [Transformer:117](/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-evidence-paths/source/CATCH/ts_benchmark/baselines/catch/layers/cross_channel_Transformer.py:117)
uses a shared patch embedding. These facts explain the intervention without
asserting that the old model was entirely devoid of implicit target identity.

## Leakage and implementation risks to resolve before training

- Explicitly overwrite selected and padding metadata with zeros **before W**.
  A selected fixed std of 1 has nonzero `log1p(1)`; padding also has nonzero native
  std because of epsilon. Multiplying contaminated/NaN outputs by zero afterward
  is not a valid sanitization strategy. No global pooling, batch statistics or
  newly fitted scaler may mix the selected raw values into visible metadata.
- Each pre-hook must add its offset **out of place**. In-place mutation of shared
  `z_cat` can give the second module two additions. Capture both actual module
  inputs and assert equality; checking the adapter formula alone misses this bug.
- Native flattening is B,P,C,D→B×P,C,D. Repeat target indices per patch with
  `repeat_interleave(P)`; expand metadata as B,P,C,2 before flattening. Test mixed
  target indices, not a batch with the same j throughout. Per-forward metadata
  must be refreshed and guarded against stale targets or a changed batch size.
- Register the adapter once as a model submodule. Hooks may reference it, but
  must not create duplicate optimizer membership. Main parameters include the
  adapter at the frozen learning rate; mask-generator parameters remain in their
  existing separate group. Flags/hooks must be reinstated correctly on reload.
- Existing visible tags can contain target copies or controller-derived signals.
  This is **channel-excluding**, not source-closed prediction. A visible tag's
  mean may reveal the selected physical measurement. Keep the existing variable
  provenance audit alongside results; do not call this causal fault isolation.

## Necessary bounded preflight

1. Record all four state-dict keys, parameter counts and common initial tensor
   hashes; verify complete, disjoint optimizer groups. Commit source/protocol and
   freeze their hashes before jobs. Freeze target-selection order, training
   budget, normal-only calibration and outcome gate before seeing this round.
2. At common initial weights and paired RNG, check identity-on/off equality for
   each state setting: prediction, frequency output, auxiliary DC loss, masks
   and post-forward RNG state. All four arms must consume the same random draws.
   E is initially zero; finite backward gradients should reach selected E rows
   in ID-on, while the disabled branch receives zero gradient. Gradient tests
   establish trainability, not absence of information leakage.
3. Actually replace **only selected target values** with several finite temporal
   edits (e.g. ramp, permutation and nonuniform additive change), holding every
   other input and RNG fixed. Require bitwise equality of the entire model
   prediction, frequency output, auxiliary DC loss and both captured hook inputs.
   Cover all15 indices across heterogeneous B32 and expanded B15 batches; repeat
   on the selected checkpoint after reload. The selected cached mean/std must
   remain 0/1 and its metadata vector zero. RevIN detaches statistics, so a zero
   input gradient cannot substitute for this value-level test.
4. Verify raw input and raw `z_cat` are unchanged; mask/Transformer inputs are
   identical; token offsets occur only at selected slots; state offsets equal
   the declared W transform only on visible original channels. Check consecutive
   different batch sizes, finite gradients and exact zero attention mass on
   blocked edges. State-off offsets must be zero. A state-on output difference
   is not required: the trained model may ignore the supplied information.
5. Preserve fixed-RNG normal replay and save decomposition, all four outcomes
   and failures. Non-target whole-window shifts give state-off invariance in
   exact arithmetic, with floating-point normalization roundoff in practice.
   Positive scaling is not an exact native-RevIN invariance because of epsilon.
   Own-target residual unit response is an algebraic statement; subtraction
   roundoff and cross-target score spillover require separate reporting.

## What results would mean

Report both main contrasts and their interaction, with metric direction stated;
for a loss L the interaction is `(L11-L10)-(L01-L00)`. Retain per-target normal
errors and DC/AC decomposition so a lower pooled MSE cannot conceal a few failed
targets. Keep the frozen LOO29 and constant controls: an identity table may learn
target-specific average calibration without learning useful physical relations.

Equal instantiated parameter counts are not equal effective conditional capacity:
the identity/state branches are inactive in off arms. ID-off also retains the
missing slot, key-index-specific mask columns and distributional identity cues.
State-on jointly changes routing, Transformer features and auxiliary-loss
optimization; this factorial does not separate mean from scale or routing from
readout. Describe it as testing these precise information interfaces under one
fixed optimization budget. One seed cannot establish replication, and a negative
result does not rule out cross-channel prediction generally. Keep the declared
stop gate rather than adding a token/scale grid. The tiny adapter also does not
remove the backbone's size or the15 target-specific inference passes.

## Closest primary work and defensible contribution limit

- [TSMAE, Results in Engineering (2026)](https://doi.org/10.1016/j.rineng.2025.108590)
  explicitly uses variable masking, visible-to-masked reconstruction and learned
  vectors for masked variables in process anomaly detection. This is direct
  prior art against claiming masked industrial reconstruction or learned missing
  tokens as new. This review verified the publisher abstract/highlights, not
  implementation equivalence to this particular identity/state split.
- [Complexity- and Statistics-Guided Anomaly Detection in Time Series Foundation Models,
  ICLR2026, §3.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/d06768735ce7d11ade5baef7099b4e05-Paper-Conference.pdf)
  identifies normalization information loss and concatenates mean/std with
  features before decoding in MOMENT-Stat. Statistics augmentation and the
  normalization-blindness motivation are established. Here the selected target's
  own statistics remain excluded; only other channels' state is supplied.
- [MAE, CVPR2022](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html)
  and its [author implementation](https://github.com/facebookresearch/mae/blob/main/models_mae.py)
  establish a shared learned mask token with position information. This supports
  the common-token control, rather than novelty of the token itself.
- [DDMT (2023)](https://arxiv.org/abs/2310.08800) explicitly motivates adaptive
  masking for time-series anomaly detection partly through input/output leakage
  and weak identity mapping. Avoid a broad claim to originate that problem.

A defensible contribution, if supported, is a controlled CATCH case study that
separates explicit target identity from operating-state availability while
auditing direct target exclusion, normal transfer, stochastic inference and a
strong simple LOO predictor. A successful detector would strengthen this story;
it would still require careful comparisons before claiming a generally novel
architecture. A clean negative result remains informative about this interface
and budget, without reopening the already-stopped families.

## Implementation read-through before freeze

Read [adapter.py](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/state_identity/adapter.py)
and [pilot.py](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/state_identity/pilot.py)
as present on2026-10-17; both pass Python AST parsing. No GPU execution was
performed. No static blocker was found in the hook placement, direct target
exclusion, common initialization or optimizer membership.

Adapter line44 is out of place; lines55–56 register each consumer once. Its
`repeat_interleave` matches B×patch layout. Lines37–38 use RevIN statistics after
the selected 0/1 overwrite, then screen selected/padding metadata before W.
Thus the multiplication mask is safe for the present finite inputs and sanitized
selected statistics; it should not be generalized to unsanitized NaN metadata.
Pilot lines51–64 check reference backbone initialization and common adapter
count. Lines216–218 include the adapter once in the main optimizer group.
Preflight captures actual module inputs, matches initial ID pairs and RNG
consumption, checks gradients and blocked attention, and tests shift/waveform
replacement with two distinct target indices. Lines168–187 add the requested
post-training actual-forward waveform replacement for all15 targets. Remaining
runtime coverage is B2 before training and B15 afterward, rather than the full
B32 preflight suggested above; the training batches themselves exercise B32.

One evidence-handling fix was recommended to the owner before freezing:
`preflight()` owns its model/input/RNG locally, while `main()` still has
`model=None`. A preflight assertion failure therefore records a traceback but
cannot save those local values through the outer handler. Similarly, a
post-training exclusion failure would save the last training batch/RNG rather
than the failing seed81023 validation pair. Record phase/arm/seed/selected indices
and the actual clean/replacement inputs at those check sites (plus model digest
or checkpoint reference). This is a failure-reproduction issue, not evidence of
target leakage. The owner has been informed; this review does not claim the fix
or a successful runtime preflight has already occurred.
