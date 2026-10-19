# Fixed alarms, propagation-aware variable retrieval: bounded development pilot

2026-10-19. This is a new attribution interface, not a revival of the stopped
conditional-scale, graph, state-identity or DC candidates. The complete old680
atlas has already informed development. This pilot is explicitly exploratory;
passing only permits freezing a new stress test. It is not new-method success,
an unseen-data result, or causal/root-cause localization.

## Question and immutable detector

Can the fixed LOO29 detector identify the perturbed target more accurately when
its known residual propagation is accounted for? Preserve the saved435 predictor
coefficients/intercepts, original float32 input/scaler, mean15 squared-residual
score, pooled-calibration q99 and strict `>` alarm rule. Do not refit the predictor,
choose another score, alter thresholds, change an event hit, or route alarms.

Inputs are the frozen `results/evidence_paths/path-ridge-v1`, original
`results/relations/normal-data-2021` train1/2/3 caches and the saved HAI680 atlas.
Only the first29 original columns enter LOO; the original21 padding slots remain
zero in probes. No attacks/labels, train4, raw files, new context or neural model.

Five normal periods are the unchanged validation1/2 `[198656,231424)`,
calibration1/2 `[233472,266240)`, and train3 `[0,124928)`. Replay all residuals,
scores, normal rows and pooled threshold EXACTLY, using historical8192-row BLAS
blocks. Probe calls retain the historical2180-row input and `changed_window`
arithmetic; all680 score curves, background curves, alarm curves, original raw
mean channel energies, case metadata/metrics and response tables must replay
exactly. CSV field equality and byte equality are recorded separately. Any
historical numerical mismatch stops with actual/expected artifacts, not tolerance.

## One candidate and four mandatory controls

Use row vectors throughout: `e = x_T - X @ B - b`, `B` has shape29×15,
`H = I15 - B[:15,:]`. A target-only perturbation row `delta` induces `delta @ H`;
the signature of target j is ROW `h_j=H[j,:]`. Every H diagonal is exactly1.

Fit only normal residual covariance and RMS on train1/2 `[0,196608)` each,
393216points, in fixed16384-row chunks. Set
`G=Cov_fit(e)+0.01*trace(Cov_fit(e))/15 * I` once. The .01 loading is fixed before
execution; no loading/whitening/shrinkage search. RMS uses the uncentered fit
second moment. All15 targets remain, and a zero/nonfinite RMS or invalid matrix
is a hard failure rather than an epsilon rescue. The predictor's intercept makes
its training residual mean near zero; nevertheless save that mean and use e
itself in every contribution, without period-specific mean subtraction.

For each point retain all five readouts:

1. **raw**: `e_j²`, the historical attribution.
2. **rms**: `e_j² / mean_fit(e_j²)`, the strong variance-weighting control.
3. **signature**: `(e h_j^T)²/(h_j h_j^T)`, unwhitened rank-one least-squares
   residual reduction. It is not squared fitted amplitude, which has a different
   denominator.
4. **inverse**: componentwise `(e @ H^-1)²`, diagnostic only.
5. **glrt**, the ONLY candidate:
   `(e G^-1 h_j^T)²/(h_j G^-1 h_j^T)`.

GLRT is a direction-matching/rank-one residual-reduction statistic under a chosen
normal error geometry. Its interpretation does not certify Gaussian errors,
distribution-free validity or a new algorithm. Contributions do not have to sum
to the frozen detector score and are never used as a replacement detection score.

Average contributions over the SAME entire injected event, then rank descending,
with original target-column order breaking ties. Do not rank paired corrupted
minus-clean residuals: a deployment does not observe a counterfactual clean input.
The clean pair is used only for exact replay and an algebraic response certificate.
Do not choose a different ranking interval after seeing results. Whole-event
aggregation uses the evaluation interval; it is not an online localization claim.

## Identifiability certificates and limits

Save H singular values/condition, G condition, all225 unwhitened/whitened absolute
signature cosines, and all14 context response signatures. In real arithmetic,
with the same original29-variable fit covariance C and ridge alpha .001,
`Omega=(C+.001I)^-1`, `D=diag(diag(Omega_TT))`, and `H=Omega_TT @ D^-1`.
Omega_TT is positive definite, so H is invertible in exact arithmetic, but that
does not exclude poor numerical conditioning or highly confusable signatures.

Also verify `e @ H^-1` equals the residual of Ridge prediction using only the14
context variables, with coefficient `(C_CC+.001I)^-1 C_CT` and the corresponding
intercept. Full inverse therefore restores a known context-only information path;
it does not create new information and can expose known normal operating bias.

A context perturbation u produces `-u @ B[15:,:]`. Because H is invertible, the
target combination `-u @ B[15:,:] @ H^-1` has the same residual response. Save this
algebraic ambiguity map; do not inject new context probes here or label the target
side a physical cause. Pairwise near-collinearity after whitening likewise limits
single-source retrieval. A favorable noiseless signature identity is not evidence
of useful ranking in real normal backgrounds.

For all680 complete perturbation waveforms verify the actual float32 displacement
against `(changed_residual-clean_residual)=delta @ H`; for every coordinate also
verify its selected-target unit response. Mathematical identities use predeclared
`atol=1e-12, rtol=1e-10`, retaining maximum absolute errors. These tolerances apply
only to algebraic rearrangement, never to old score/residual/table replay. No
pseudoinverse, coefficient clipping or tolerance widening after a failure.

## Full denominators and development gate

All600 coordinate cases (15 targets×4 backgrounds×2 signs×5 shapes) are retained.
Report unconditional rank/Hit@1/3/5 and joint detection-and-Hit@1/3/5; a missed
event contributes0 to joint metrics, including methods that rank it correctly.
Report each shape, target, background and sign, not only an overall winner.

Retain all80 coordinated cases, with their fixed directional support. Report
support size, Recall@1/3/5 and joint recall including missed cases. Save both
nominal vector support and actually changed float32 support; calculate recall
against the latter, with no data-dependent amplitude cutoff. If all15 targets
change, Recall@k is just k/15 and cannot distinguish ranking methods. There is no
unique target or fabricated root-cause label for these cases.

The sole candidate GLRT advances to **FREEZE_NEW_STRESS**, not success, iff:

- Joint Hit@1 over all600 coordinate cases exceeds raw by at least5pp (30 cases).
- The same joint Hit@1 is not below the RMS control.
- At least10 of the15 targets have nondecreased joint Hit@1 versus raw.
- No individual shape loses more than5pp versus raw (6 of its120 cases).
- All exact detector replay and algebra certificates pass.

The historical raw joint Hit@1 is501/600;584/600 events were detected, so the gate
is not blocked by the detector's coverage ceiling. These counts are expectations
from published tables, and must be actually reproduced. Controls remain published
even when stronger; never promote inverse/signature/RMS after GLRT fails. If GLRT
passes while another control is stronger, that qualifies the attribution claim
and must inform the prospective independent comparison, not a retrospective winner.

No new stress families or holdout data are evaluated in this script. A later stage
must separately freeze all model/readout assets and a generator for new backgrounds,
multi-target shifts and dropout/flatline stress before outputs are inspected. The
old680 remain development and train3 is not a fresh holdout. Train4 remains unread.

## Execution, outputs and failure handling

Parent creates `experiments/next19/LOCALIZATION_FREEZE.json` from
`python experiments/next19/localization_pilot.py --list-freeze-paths`; its exact
source/input key sets and all hashes are checked before and after execution.
The two imported pure helpers must equal the original LOO source hashes.
The parent commits the source before scheduling. New output is
`results/next19/localization-pilot-v1`, which must not already exist.

CPU only: Slurm debug,4CPU/8GiB/5minutes, no GPU requested;4 BLAS threads,
CUDA hidden,240-second internal deadline. Typical work is a393216-point
15-dimensional covariance plus680 tiny linear probe evaluations, expected seconds
to a few minutes; this estimate is not an actual timing result. No training or
neural forwards. Any numerical/replay/budget failure retains phase, current case,
completed checks/ranks and failing arrays where applicable; no automatic retry.

Save geometry and ambiguity certificates, every normal period's attribution
summary, exact replay tables, all3400 case/readout rows, full stratified summaries,
the original event-plus132-tail signed residuals (zero padding with explicit valid
lengths), all event-mean contributions/ranks, checks/gate, source snapshot and
input/output SHA256 manifest. File padding is not included in event metrics.
Actual scheduler status must accompany a successful manifest; short-job Slurm RSS
and application-reported peak RSS are different measurements.
