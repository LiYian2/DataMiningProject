# Mask semantics diagnosis after the four-model screen

All four screen candidates finished. Normal FPR and partial-shift sensitivity are
very close despite mask densities0,.5,1. This is not evidence of a frequency-mask
advantage. Preserve the screen and its failed usefulness gate.

The original attention implementation first replaces blocked logits with
-log(1e10), then multiplies by 1/sqrt(head_dim). At head_dim64 the resulting blocked
logit is approximately-2.878, not negative infinity. A binary identity mask therefore
does not by itself establish strict channel isolation. This corrects the intended
interpretation in TRAINED_MASK_PROTOCOL.md; the original frozen document is retained.
The word `independent` in the original result folder is a nominal mask configuration,
not a verified independent-forward implementation or an assessment of the authors'
separately reported CI experiment.

Ranked hypotheses and discriminating observations:

1. Finite sentinel causes residual attention on blocked edges. Measure actual mass;
   replace only blocked pre-softmax logits with -inf during diagnostic inference.
   A strictly diagonal attention operator must make target outputs insensitive to
   changes confined to context inputs, with weights and RNG fixed.
2. Weak practical reliance on context/strong own-channel reconstruction. Compare
   output changes against normal reconstruction RMS, including the all-ones model
   where no edge is blocked; do not infer reliance from attention plots alone.
3. Limited optimization leaves masks close to their initialization. Measure actual
   effective Bernoulli probabilities sigmoid(2a), raw logits and learned weights;
   density near.5 alone is insufficient to prove absence of learned structure.

Use saved checkpoints/scalers, four deterministic windows from each of train2/train3
(indices0,5,10,15 of the earlier16-window selection). Replace all six context command
trajectories by the next selected window, retaining targets and paired RNG. No refit,
new threshold or attack/train4 access. Replay clean saved scores exactly before any
counterfactual. Report every layer's blocked mass, self-attention and context mass.
The mismatch is an influence probe, not a physically valid normal trajectory.

Also use a deterministic tiny attention-module fixture to check strict-mask zero
mass/context isolation and finite backward. The strict pre-softmax intervention is
a diagnostic inference control; it is not a trained corrected detector. Any future
training comparison needs a separate freeze and must keep old weights/results intact.
One ordinary GPU job, ten-minute cap. Preserve failures and stop if replay fails.

## V2 instrumentation after failed whole-model exact equality

Job13093462 failed the whole-model strict identity bitwise-equality assertion after
the tiny attention-module fixture and preceding checkpoint score replays passed.
Its result directory remains unchanged. No numerical difference was written before
that assertion, so its magnitude is not established from the failure alone.

V2 removes that exact-equality pass/fail condition solely to measure the differences,
and records target values at normalization, FFT patches, both spectral heads,
inverse FFT and denormalization. It also measures one float64 strict-identity case.
No tolerance is retroactively chosen and no trained result changes. All clean score
replays still require exact equality. Partial diagnostic tables are saved on failure.
