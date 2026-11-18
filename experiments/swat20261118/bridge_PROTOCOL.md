# SWaT label implementation bridge — frozen before nine new fits

This is design §12's four-cell sensitivity study: attention `released/strict`
× optimizer `released/current-gradient alternating`, seeds **2021/3021/4021**.
The released/released cell reuses three authenticated official label fits and
ORIGINAL evaluations. The remaining three cells require nine new fits. This
module neither selects the HAI main model nor establishes equivalence with its
synchronous Adam updates. It implements one explicitly specified interpretation
of alternating optimization, not an assertion about the authors' private run.
The earlier SWaT/main results are already observed; these are additional analyses.

## Unchanged native contract

Use the committed native label script and its fully resolved configuration:
51 real input/reconstruction channels, seq_len192, training FFT patch8/stride8,
batch64, d_model128, cf_dim64, d_ff128, 3 layers, 16 heads of width64,
dropout0.2, configured head_dropout0.1 (unused in the shared flatten head),
RevIN on, affine0, subtract_last0, MSE +0.005 DCL +0.005 complex-magnitude FFT
reconstruction, score TIME+0.05 FREQ, native inference patch32/stride1,
regular_lambda0.5 and temperature0.07. Keep the native independent mask draw per
patch with effective probability sigmoid(2a), fixed self-edges and zero diagonal
logit derivative. Keep native Q/K head scaling and DCL, including its original
cosine norm denominator and off-diagonal L1 density term. No new DCL clamp.

The official processed SWAT.csv SHA256 is
`a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`.
The first495000 rows are normal. Native 80/20 fit/validation means396000/99000
rows; StandardScaler fits only the396000. Native stride1 train and validation
loaders shuffle with their original global RNG, drop_last=False. There are
395809 training windows and6185 batches per epoch. Keep up to5epochs, patience3,
native mean-batch normal validation MSE and native best checkpoint selection
(equal scores save the later checkpoint). Keep all epoch validation/history
records and both best/terminal weights; primary test inference uses only the
native selected best checkpoint. This is not a fixed-update HAI experiment.

Keep both native Adam optimizers, OneCycleLR initialization, and unmodified
`adjust_learning_rate(..., lradj='type1')` after each non-stopped epoch. Native
OneCycleLR changes the starting rates, and type1 uses config.learning_rate for
BOTH optimizers, including the mask optimizer. Do not silently repair that
behavior. Record effective optimizer rates at each epoch.

## Two isolated interventions

**Strict attention:** given scaled QK scores S and native straight-through mask
M, A=softmax(S)×M followed by row renormalization. Hard blocked edges are exactly
zero; closed-edge mask logits retain the reconstruction surrogate derivative.
The diagonal stays fixed. No detached boolean exclusion, clipped score, epsilon
normalizer, or new DCL formula is introduced. Floating underflow/overflow is an
explicit preserved failure, never a silently all-zero row or a gradient change.

**Current-gradient alternating:** K=max(1,min(floor(n_batches/10),100))=100.
At global backbone-update counts0,100,200,…, clear mask gradients, freeze the
backbone, use the current cycle's first normal minibatch for a fresh native total
loss forward/backward, then step only mask Adam. Clear mask gradients again,
freeze mask parameters and restore backbone gradients. Run100 native backbone
updates with new forwards. The mask-only pass does not advance the data loader.
The counter continues across epoch/validation boundaries; only the final stop
may truncate a cycle. Full5epochs yield30925 backbone updates and310 mask steps,
with25 model updates in the final cycle. This adds one forward/backward per100
model updates and deliberately consumes extra RNG; common seed does NOT mean
matched per-forward draws, dropout or subsequent shuffled epoch order.

**Released update:** retain its epoch-local `(i+1)%100==0` mask step BEFORE the
current backward, using accumulated earlier gradients, then clear mask gradients.
The backbone still updates every batch. Residual mask gradients cross epoch
boundaries. Full5epochs give305 mask-step calls and30925 backbone updates. The
mask-update counts are not equal to the current cell. No Hessian/hypergradient
claim. Per-epoch input order hashes, effective rates, both update counters,
phase traces and measured additional mask time make this difference auditable.

All interventions are process-local exact-anchor patches; CATCH files are never
edited. Save the executed detect_fit source and hash. First attempt uses the
released sigmoid/log-odds sampler. ONLY an explicitly diagnosed nonfinite mask
from that sampler permits one restart from the same initial seed with the
existing algebraically equivalent `[a,-a]` stable sampler. Preserve the failed
attempt, mode, error and subsequent receipt. No fallback for strict denominator,
DCL, OOM, infrastructure errors or bad outcomes, and no parameter changes.

## Baseline identity and barriers

`freeze-plan` authenticates the existing six-profile/seed official registry and
completed suite, cache/raw hashes, complete config, bridge/runtime/native source
hashes and Python package versions. It binds the three label references and
writes all nine immutable commands. Training reads normal rows only. The plan
cannot authorize new test inference. Each compute task is a direct job.py child,
uses one visible GPU and exactly2 compute threads; the operator owns scheduling.

After all nine fits AND outer jobs complete successfully, freeze12 identities
(9new +3reuse), selected checkpoint/scaler/saved pre-test RNG hashes, complete
attempt histories and native metric protocol BEFORE any new attack forward.
Failed attempts cannot be hidden or replaced with another seed. Every new
inference rechecks this full block and native/source/data identity. No additional
baseline test pass is run. The historical2021 reference remains the admitted
A800 original (affiliationF1 .7563309145330859, F1 .08611474384488543), not its
A40 replay. Keep its ADMITTED/DISCREPANCY status, original and replay hardware,
all fixed replay tolerances, score deltas and1237 changed padded decisions.
The3021/4021 references remain their original A40 evaluations. A three-seed SD
is descriptive variation across these bound identities, not pure seed variance
under identical hardware. Do not attribute differences to hardware causally.

## Native test/threshold protocol and reporting

This bridge retains label's **transductive**3% threshold, NOT independent normal
calibration. Restore each completed fit's saved pre-test CPU/CUDA RNG immediately
before the unchanged native detect_label passes: overlapping fit scores,
overlapping test scores for thresholding, then nonoverlapping final test scores.
Freeze this formula in advance; its numerical threshold necessarily uses test
inputs, not test labels. Save the exact first two energy arrays and97th-percentile
threshold for independent arithmetic audit, as well as final raw scores and padded
decisions. These extra saved arrays do not consume RNG or change scoring.
The reused baselines lack saved first-two-pass energies; preserve that historical
audit limitation rather than fabricate them or rerun to replace original values.

There are449919 full test labels,54621 positives,35 positive label-runs;
nonoverlap seq192 scoring covers449856 and pads the final63 decisions with zero.
Use the native affiliationF1 and F1 definitions on this full support. Do not
import HAI's52/13 event denominators. CSV integer indices are not audited wall
clock timestamps; no new latency/seconds or deployment-FPR claim is made.

Report all12 per-seed native metric rows, all four cell mean/sampleSD, paired
strict−released within each update, current−released within each attention and
their difference-in-differences. Preserve every seed sign, original reference
origin and sampler mode. Also list the3021/4021-only pair differences separately
as a predeclared provenance sensitivity, without treating n=2 as inferential
statistics or using it to select the primary result. No cross-objective claim
against SWaT score or HAI, no best-cell selection, no significance claim.

## Interfaces and acceptance

`bridge_core freeze-plan --official-freeze FILE --official-suite FILE --out DIR`
then `bridge_core fit --plan DIR/plan.json --id label-ATTENTION-UPDATE-SEED
--threads 2`. The shared job.py wrapper supplies `--name`, physical GPU and
2-thread environment. The plan writes `fit_commands.json`; it never submits.
`bridge.py freeze-checkpoints/evaluate/summarize` completes the downstream block
without changing the frozen training source contract.

CPU fixtures must establish native released-loop equality including weights,
optimizer states and RNG; current phase isolation/current-batch gradients,
no stale gradient carry, cycle counts across epochs; strict blocked/open/self
forward and separate reconstruction/DCL gradients; native all-open attention
and DCL equivalence; unchanged native detector RNG/results under capture hooks;
identity, duplicate/missing-fit and changed-byte barrier failures. Tiny normal
fixtures are not SWaT results. An optional GPU smoke uses synthetic normal inputs
and the exact label shape/config, reports actual peak allocation, and performs
no real-data fit or attack inference. All source/config/protocol is committed
before the real plan is frozen. Large arrays/checkpoints stay outside Git;
small receipts/logs/CSV and per-file SHA manifests are archived under
`experiments/swat20261118/evidence/bridge*` after completion.
