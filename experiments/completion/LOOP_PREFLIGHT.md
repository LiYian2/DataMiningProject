# CATCH soft-loop implementation and strength preflight

2026-10-17. This is a new original-proposal branch, preserving the STOP decisions
for target-path, DC-readout and state×identity candidates. Use the ordinary
29-input, 50-slot research CATCH reference, retaining its own-content/RevIN path.
It cannot repair the whole-window constant-shift invariance of that path.

The documented 19-node grouping and FC↔LC exemption are in `LOOP_DESIGN.md`.
Cross-loop penalties are a locality preference, not a claim of physical
independence. Unknown nodes, padding and self edges are not directly penalized;
shared learned weights can still change their probabilities indirectly.

Freeze this protocol, `loop_train.py`, `loop_prior.py`, the mapping design and
every imported project source before running. Use only normal train1/2 fit
data for strength calibration, and the old validation1 array for exact anchor
replay. No attack labels, train3 outcomes or train4 enter this preflight.

Build the unchanged frequency-mask model at seed2021. Require the historical
initial state digest and 386726720 instantiated parameters. Attach a read-only
hook to the actual generator Linear output `a`: the controlled sampler uses
`[a,-a]`, hence expected edge probability is `sigmoid(2a)`. The hook must consume
no random values and leave outputs/RNG unchanged. Check finite outputs and
gradients, strict blocked-attention mass exactly zero, positive prior gradient,
and preservation of the model state when gradients are inspected without an
optimizer step. Check the full shuffled matrix preserves penalty count and
sorted row/column degree sequences while differing from the correct matrix.

Take exactly two B32 batches: one per normal fit record, selecting32 indices
uniformly with `linspace(0, len(starts)-1, 32, dtype=int)` from the legal stride128
training starts. All windows remain within their record's fit interval. Use
forward RNG81201 for record1 and81202 for record2. For each
batch, compute the L2 gradient norm with respect to trainable mask-generator
parameters for (a) target15 MSE+.005 original DC loss and (b) the mean correct
physical-prior edge probability. Do not change the initial weights between
batches. Define once:

    lambda_main = 0.10 * RMS(two base gradient norms) / RMS(two prior gradient norms)
    lambda_weak = lambda_main / 10

Zero/nonfinite norms or lambda stop the experiment; there is no fallback lambda
search. This matches an initial gradient scale only, not a guaranteed ratio
throughout training. Correct and shuffled priors use the SAME main lambda.
Generic sparsity starts at main lambda and follows a separate frozen, bounded
normal-validation density rule. A second weak correct-prior arm is diagnostic
and cannot be promoted in place of the preregistered main arm.

Load the existing reference2021 selected checkpoint and exactly replay its
validation1 residual array with the hook installed. Preserve actual/expected
arrays if replay fails; do not relax tolerance. Save raw matrix/permutation
metadata, batch starts, gradient norms, lambda values, source hashes and replay
evidence. Complete preflight is an implementation check, not evidence of benefit.

After preflight, freeze the numerical lambda file and the complete training,
normal/probe evaluation, density matching and stopping protocol before any new
fit. Each fit uses the same initialization, order/RNG, 12 epochs/1152 updates,
full15-target loss, Adam rates, checkpoint rule, scaler and q99 calibration as
reference2021. No hyperparameter is selected from detection performance.
