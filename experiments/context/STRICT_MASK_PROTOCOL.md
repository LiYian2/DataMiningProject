# Strict attention semantics — matched follow-up, frozen 2026-10-15

Checkpoint diagnosis13093604 exactly replayed scores. In eight normal windows per
model (four each from train2/train3), nominal identity masks assigned mean24.376%
attention to blocked edges; strict pre-softmax exclusion made that mass exactly0.
Frequency/shared masks leaked mean3.785%/3.727%. These are target-query, head, patch,
layer and selected-window averages, not complete-record population estimates.

The tiny attention fixture passes exact isolation and finite backward with strict
masking. Full-model float32 strict-identity context influence is at most1.43e-6;
the one float64 probe is2.89e-15. Differences are already visible at RevIN reduction,
before the transformer. No claim that these floating differences are semantic
cross-channel dependence. Original failed exact check13093462 is preserved.

## Matched intervention

Retrain frequency, shared and identity controls with only blocked pre-softmax logits
replaced by -inf. Self-edges remain open. Keep the original finite-mask multiplication,
Gumbel sampler, contrastive loss, initialization, scaler, windows, per-epoch orders,
249updates, optimizer groups/lrs, target-only loss and checkpoint selection unchanged.
This is a deliberately stricter attention semantics control, not an algebraically
equivalent numerical repair or a claim that the paper intended exact zero attention.
Its gradient path for blocked attention changes; the contrastive surrogate remains.

The all-ones dependent model has no blocked logits, so this intervention is the
identity operation for it. Reuse its original saved result rather than repeat an
identical training run. Do not mix this reused comparator with another checkpoint.

Run finite forward/backward checks for all three strict controls first within the
same ordinaryGPU allocation. Check blocked attention mass exactly0 and measure the
whole-model context influence with equally contiguous inputs, to audit the layout
effect separately from strict masking. Then train three models sequentially with
the frozen budget. All sources, checks, checkpoints and failures are saved in a new
directory. One45-minute hard cap; no automatic retry or seed expansion.

Evaluation reuses the original screen function, including normal q99 calibration,
complete timestamps, paired RNG, actual partial-shift calls and full-shift invariance
checks. It does not reuse old thresholds for newly trained models. All thresholds
still come from the identical normal interval under the identical rule. Train4 and
attack files stay unread. No new context feature, graph prior, loss weight or training
coverage change is bundled into this comparison.

Gate: compare strict frequency/shared/identity and the unchanged dependent control.
If masks still have nearly identical utility, record absence of demonstrated benefit
under this finite budget; do not claim universal irrelevance or sufficient convergence.
Further soft-prior grids and three seeds require a separately justified useful signal.
