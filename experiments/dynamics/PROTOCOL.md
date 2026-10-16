# Self history and contextual consistency — normal-only pilot, 2026-10-16

This is a bounded follow-up to the three-seed GDN diagnosis, not a new official
CATCH/GDN reproduction or a claim of an original architecture. The user approved
continued research. Both HAI attack records have already informed development;
this job reads neither attack data/labels nor reserved normal train4.

## Questions, in order

1. A frozen self-history predictor already fits normal data well. Does a learned
   contextual correction improve that fit without losing the self path?
2. Can correction alone recover sustained offsets? If s(x+c)=s(x)+c and the
   contextual correction d(u) is unchanged, then y+c-s(x+c)-d(u)=y-s(x)-d(u).
   Thus even a perfect correction cannot fix this blind spot under those premises.
   Our nonlinear self network is not assumed exactly translation equivariant.
3. Can a separate contextual residual y-g(u) provide sustained evidence with
   tolerable normal false alarms? A measured-target-only shift leaves u unchanged;
   this sensitivity follows by construction, so synthetic success alone is weak.
4. Do documented D/Z relations help beyond equal sparsity? Also stress the
   ambiguity: a command anomaly can make a healthy position look inconsistent.

## Data and self path

Reuse relations/normal-data-2021: 15 targets and the same fit-only scaler. Per
train1/train2: fit [0,196608), validation [198656,231424), calibration
[233472,266240); 2048 gaps. Causal history [t-5,t), no file-crossing histories.
393206 fit examples/epoch. Normal train3 prefix124928 is development data.

Load the seed2021 self-only GDN checkpoint from gdn-diagnosis-2021, freeze every
parameter AND BatchNorm statistics, and verify exact saved validation replay.
It is reused, not retrained or presented as an equal-total-cost new backbone.
SelfOnlyGDN allocates50 nodes, but evaluation of target i depends only on its
own history; verify this with a context intervention. The previous three-seed
diagnosis remains separate from this single-seed method screen.

## Small contextual branch and fixed controls

Use the14 existing context columns15:29 only: seven controller outputs, six
commands, PP04SP. No target histories, extra End outputs or current/future rows
enter the contextual branch. These are not guaranteed independent of the plant;
in a real closed loop a target change may also change a command.

A shared Linear(5,16)+ReLU encoder is concatenated with the raw five lags.
Each target/source edge has two affine readouts of these21 features: an absolute
target estimate and a correction estimate. A learned static15x14 logit matrix
defines the softmax mixture. Correction readout weights/biases start at zero,
so the initial corrected forecast exactly equals the frozen self forecast.
No BatchNorm, dropout, target-conditioned query or multi-hop message passing is
used in the contextual branch; these could create unintended own-target routes.
All four branches have exactly9546 allocated trainable parameters.

Four variants have paired initialization and shuffled training orders:

- dense: all14 incoming sources, no prior;
- sparse: learned top3 incoming sources, no prior;
- physical: learned top3, soft prior on six documented command-to-position pairs;
- shuffled: same top3 and prior strength, commands cyclically shifted by one in
  FCV01,FCV02,FCV03,LCV01,PCV01,PCV02 order.

Top3 is chosen from learned logits; its weights are renormalized over those three
edges. All sparse variants have exactly3 active edges per target, at every time,
so the ordinary sparse control matches realized edge count, not just parameter
count. Attention entropy/weight concentration may still differ and are reported.
The prior uses dense pre-top3 probabilities, avoiding zero gradient when a
documented edge is initially absent: Lprior = mean(-log p(command|position)) on
the six rows only. Unknown target rows have zero prior penalty. This is a positive
pair anchor, NOT a complete certified loop partition or a declaration that every
other edge is physically impossible. Manual lines581–623 document D/Z units and
meaning; no group is inferred solely from a numerical block prefix.

Train each branch for10 epochs, batch256, Adam lr.001, no weight decay, no early
termination; seed2021 and seed+epoch orders. Loss is
0.5*MSE(y,g(u)) + 0.5*MSE(y,s(x)+d(u)) + lambda*Lprior,
with lambda=.1 for physical/shuffled and0 otherwise. Select minimum mean normal
validation of the two MSE terms (excluding prior) across both records. Report all
curves and each head separately. A best final epoch is not convergence. This is
one strength and top-k, not a sensitivity grid. Shared graph/head training is an
explicit modeling choice, not a proven optimal objective.

## Scores and calibration frozen before training

Report self, corrected and contextual residual mean squared energy separately.
Also report one fixed dual score max(self_energy/q_self, cross_energy/q_cross),
where q_self/q_cross are pooled validation q99 values. Calibrate every final
score at pooled normal calibration q99, strict greater-than. No fitting from
train3 or injected examples. For dual attribution, use the winning branch's
normalized channel energies at each time; their mean exactly equals the score.
This is an empirical calibration, without an exchangeability/FPR guarantee.

Report per-record FPR, alarm episodes/hour, MSE, thresholds, graph weights/entropy,
and all residuals. Own checkpoint replay must be exact before synthetic analysis.

## Bounded mechanism probes

Eight uniformly spaced2048-point train3 windows, all15 targets, signs +/-3 fit SD,
central durations8,128,512:720 target-shift cases. Recompute the self prediction
from perturbed histories. The contextual inputs stay identical, so reuse their
exact original outputs after an actual-forward invariance check. Keep out-of-range
valve fractions; do not filter them to improve scores. Report new-alarm coverage,
first5-point and remaining-interior coverage, Hit@1/3 and joint detection/ranking.
Baseline alarms are retained; cases are dependent, not independent trial samples.

Additional semantic stress uses all six valve pairs on those8 windows,128points,
two signs and three cases: position-only, command-only, both together (288cases).
Use the same constant raw delta for all three cases, capped at min(1 percentage
point, half the available joint D/Z margin to0 or100). Preserve zero-amplitude
cases, explicitly flag them, and exclude those unmodified cases from changed-case
averages. All changed points must stay within documented bounds. These are
range-valid interventions, not certified process trajectories or real attacks.
Actual forward passes recompute both heads. Command-only alarms do not establish
a faulty target; paired-command/position changes are not labeled normal/abnormal.

## Decision and execution

One ordinary dm1 A800 job,45min cap, sequential four fits. Check current queue and
result-directory absence before submission. Any nonfinite/structural/replay failure
preserves model, optimizer, batch, RNG and traceback, then aborts the whole job.
Necessary checks cover causal histories, target isolation, exact self replay,
zero-initial correction, top3 density, correct/shuffled mapping and finite gradients.

A useful candidate needs train3 FPR<=2% AND >=10 percentage-point improvement over
self in new coverage for both128 and512, with all controls visible. This gate is a
research triage rule, not a statistical significance criterion. A physical-prior
claim additionally requires an advantage over both sparse and shuffled controls;
do not credit ordinary sparsity as physics. Only a useful direction justifies two
additional paired seeds. No attacks/train4 in this pilot; any follow-up gets a
separate frozen protocol. Preserve negative results and do not tune until a winner.

## Prior art and scope relative to the proposal

MTAD-GAT already combines forecasting/reconstruction (arxiv.org/abs/2009.02040);
DyGraphAD separates temporal and relationship changes (arxiv.org/abs/2302.02051);
DPR-GM uses documented physical graph priors (arxiv.org/abs/2607.23197). HEIGHTS
uses hierarchical variable groups (doi.org/10.1016/j.neucom.2026.132638). Our
readable conditional-mixture branch is an independent diagnostic extension;
residual connections, graph sparsity, dual scores and priors are not firsts.
This addresses the proposal's neural-prior question in a small controlled model,
but does not complete a CATCH soft-loop prior, full loop certification, a strength
sweep, CATCH seed uncertainty or final report/poster.

## Replay-only addendum before any new fit

Job13120495 stopped before training because the frozen self checkpoint failed the
bitwise historical replay. Diagnostic13120547 compared parameter gradient flags
and preflight separately. Current/source hashes and checkpoint hash match. Setting
requires_grad=False changes residuals by up to1.90735e-6 on the same A800/torch;
leaving historical flags untouched gives exact0 differences on all five periods,
with and without preflight. This identifies the trigger, not the exact CUDA kernel.
It is not a scientific detection failure and no tolerance is loosened.

The v2 run retains historical gradient flags, executes the self model exclusively
under inference_mode, never passes its parameters to an optimizer, and asserts
unchanged parameter/BN state hash and no accumulated gradients after all probes.
This still freezes its learned state. Old result/source/logs remain at
self-cross-2021; the new result is self-cross-v2-2021. Architecture, seed, data,
training budget, prior, scores and decision gate are unchanged.
