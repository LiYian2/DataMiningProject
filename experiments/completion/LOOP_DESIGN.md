# Minimal CATCH soft-loop design

2026-10-17. Helpers only; the owner supplies the frozen trainer, outcome gate,
hash inventory, queue and results. The stopped hidden/fixed, DC/AC and11 families
stay stopped. This design preserves ordinary CATCH content and own RevIN.

## Fixed prior and the wrong-knowledge control

`make_design(base_columns)` accepts the original29 names and50 total slots. The
five groups contain19 documented variables: PC5, LC3, FC3, TC6 andCC2, as listed
in `loop_prior.py`. FT02Z/FT03Z are documented conversions. Unknown aliases,
unassigned original signals, zero padding and self edges do not enter the loss.
The fullFC↔LC block is exempt in the correct prior, conservatively retaining the
documented feed-forward relationship. These are soft organizational preferences,
not a claim that all other cross-loop physical dependencies are impossible.

The correct matrix has260 directed penalized entries. The shared density universe
is all342 known-node nonself entries. Generic sparsity penalizes that whole342,
including within-loop connections; it has no engineering-group preference.
The incorrect prior uses the single NumPy RNG seed19017 to permute the19 known
node roles in the **entire correct matrix**, including its exemptions. Thus it
preserves260 entries, group sizes and the degree multiset. Its false exemptions
are part of the wrong-knowledge intervention; do not describe the actual FC↔LC
links as protected in that arm. Save the returned manifest and all matrices.

A partially incorrect grouping is not needed for the minimum current study.
Correct versus one fully permuted map tests semantic content; the weaker strength
tests strength sensitivity. This is a limited implementation of the proposal's
incorrect-grouping sensitivity, not a robustness curve over error rates. A partial
corruption would answer tolerance to a small documentation error, but only merits
another fit if the main correct prior first shows useful benefit over both controls.
No partial matrix or fit is included in this helper.

## Loss and probability

Install `LoopPrior(model, matrices, variant)` after the model is on its intended
device. The observer hooks the existing mask-generator Linear output without
changing it, adding parameters, drawing randomness or entering the state dict.
Call `penalty()` immediately after a current forward; do not reuse an old batch's
live logits. Remove the observer when finished.

The runtime sampler uses logits`[a,-a]`, so its edge probability is`sigmoid(2a)`.
The extra term is the mean of these probabilities over all batch/patch instances
and the variant's penalized entries. The training loss is the unchanged
`target_MSE + .005*DC + lambda*loop_penalty`; all original terms remain. The
normal-validation checkpoint criterion excludes the extra penalty. No attention
hard-clamping, new output branch, target hiding or residual score change occurs.

Unknown/padding exemptions concern **direct loss entries only**. The generator's
weights are shared across query rows; gradients from known rows can indirectly
change unknown-row probabilities. Never require or claim unknown outputs remain
unchanged. Whole-window own-RevIN translation invariance also remains; this method
cannot repair that sustained-offset blind spot by adding a graph prior alone.

## Strength from two fixed normal batches, before outcomes

Use a fresh ordinary frequency model at the common seed2021 initialization. Take
oneB32 batch from each of normal fit records1/2, with starts returned by
`gradient_probe_starts()`; each is a uniformly spaced member of the legal stride128
fit starts. These windows stay inside[0,196608). Seed forwards with81201/81202.
Use the normal training mode and preserved gradient flags, with no optimizer step.

For each batch, from the same graph compute the mask-generator parameter L2 gradient
norm of`base=target_MSE+.005*DC` and of the **correct** loop penalty, using
`mask_gradient_norm`. It uses `autograd.grad` rather than accumulating `.grad`.
Use retained graph for the first calculation and release it after the second.
Then `calibrate_strength` returns:

```text
lambda_primary = 0.10 * RMS(two base gradient norms)
                      / RMS(two correct-prior gradient norms)
lambda_weak = lambda_primary / 10
```

Both norm pairs must be finite and strictly positive; otherwise save the failing
batch/RNG/model and stop. No clipping, fallback λ or trial fits are allowed to
repair this preflight. Correct and shuffled arms share the sameλ; do not separately
renormalize the shuffled gradient. Save the two base/penalty losses and gradients,
source/data/model hashes, starts, RNG seeds and resultingλ; freeze the resulting
numeric strengths and outcome protocol before any fit. The ratio is an initial
gradient-scale convention, not a guarantee of a10% effect throughout training.

## Generic density matching: at most three new fits

The correct-primary selected checkpoint supplies the target density. Measure
expected `sigmoid(2a)` on **both normal validation periods**, pooled by the count
of known-edge observations. Use every ordinary validation window with the same
forward shape/RNG contract; no calibration/test/atlas metric selects the matching
strength. `density()` also reports sampled and global densities, a frequency-patch
vector and a19-query vector in manifest `known_indices` order; retain these to
expose differences hidden by the pooled number. `common_physical_expected` always
uses the correct260 matrix, including for shuffled/generic arms, so cross-arm
mechanism comparisons do not accidentally compare differently defined subsets.

The fixed controller `density_matching_step` prescribes:

1. Fit generic atλ_primary.
2. If its known342 density differs from target by at most0.005, accept. Otherwise
   multiplyλ by4 when too dense, or divide by4 when too sparse, and refit once.
3. If the two observations bracket target with the expected decreasing response,
   choose the lastλ by interpolation in logλ versus density. If unbracketed,
   take one further factor4 step in the needed direction. A flat or reversed
   response stops matching; do not reinterpret it as a successful bracket.
4. After at most3fits, accept only a tried model within0.005 of target; use smallest
   density distance then the earlier attempt as a deterministic tie break. If unmatched,
   record the closest attempt but do not call it density-matched or claim physical
   semantics beat sparsity. Keep all attempted models and outcomes in the report.

Every generic fit has the same initialization, optimizer, window order and update
budget as the correct model. Matching selects only by normal density, never by
normal MSE, FPR, synthetic coverage or attack AP. Matching pooled expectation does
not guarantee per-frequency/per-target density equivalence; report those remaining
differences. The helper rejects a fourth fit and histories that do not follow
this frozen sequence, including a fit attempted after an earlier stop. Any flat
or reversed response among the tried strengths invalidates matching, even if one
density happens to be within tolerance.

The entire budget is four core fits: correct-primary, full-shuffle-primary,
generic-first and correct-weak; at most two additional generic fits may follow.
No partial-shuffle fit or further strength grid is included.

## Required narrow checks

Before fitting: parameter count/state hash and paired forward output/RNG are
unchanged by adding an observer; correct/shuffled counts260 and degree multiset
match; all masks exclude unknown/self/padding; generic denominator342. The correct
FC↔LC block has zero penalty. Independently verify `sigmoid(2a)` equals the first
softmax probability of`[a,-a]` for finite test logits; verify loss/gradient against
an explicit edge-index calculation. No full new test suite is needed.

The owner should also retain original strict-attention, replay, finite-gradient,
unchanged-evaluation-state and failure-scene checks. Sources/protocol and computed
strengths must be committed/frozen before their respective dependent jobs. This
module does not load data, choose checkpoints, parse attacks or run experiments.

## Prior art and claim boundary

[PGRGAT2023](https://doi.org/10.1016/j.ins.2023.01.136) already uses Bernoulli graphs,
Gumbel sampling and physical soft graph regularization;
[HEIGHTS2026](https://doi.org/10.1016/j.neucom.2026.132638) models variable groups.
This experiment asks whether documented semantics help **this CATCH frequency
interface** beyond incorrect knowledge and matched generic sparsity under normal
transfer. It does not originate graph priors, prove physical causality or promise
a useful detector before the frozen outcome comparison.
