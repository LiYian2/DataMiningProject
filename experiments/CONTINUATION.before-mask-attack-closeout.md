# Authorized CATCH continuation — proposal extensions active

The user's latest request (2026-10-15) explicitly asks whether all proposal items
are completed and authorizes further investigation/improvements for a complete,
insightful research story. The previous bounded round is complete, but the proposal
is NOT. Its premature project-wide closeout is superseded by this phase.

Use dm1, /home/leo/.ssh/config, ~/dm; dm account history stays historical. All
training/heavy analysis runs in ordinary Slurm queues. Preserve outputs and failures,
check queue/registries before submission, no test-label tuning or large model grid.
Do not arrange four-person assignments, new chats or unapproved new datasets.

## Read first

- experiments/context/PLAN.md and PROPOSAL_COVERAGE.md
- experiments/context/jobs.json and actual remote job/output status
- experiments/context/PILOT_PROTOCOL.md and DC_PROTOCOL.md
- experiments/context/TRACKING_RESULTS.md and TRAINED_MASK_PROTOCOL.md
- experiments/next_round_jobs.json for the completed previous round
- experiments/fusion/PROTOCOL.md for historical negative fusion constraints

Current artifacts live under results/context/, local mirror under
outputs/proposal-extension/. The previous continuation is preserved verbatim in
CONTINUATION.before-proposal-extension.md. Previous reports remain historical.

## Completed new evidence

Normal audit13077858 failed on overly strict complete timestamp intersection.
Preserve results/context/normal-audit. HAI/End recording boundaries differ by1second;
V2 uses unique exact timestamps, excludes only unmatched edge seconds and confirms
original266240-point HAI prefix unchanged. No row-order join, shift or interpolation.
Audit13077965 COMPLETED20s. Paired rows train1=280799,train2=291599. Pinned official
revision2a814cebc9a66b06c9e5cd545e2d72e65d383737, verified new normal files' LFS hashes.

Audit summaries originally counted exact constants with variance==0, affected by
roundoff in PP04SP. Diagnosis13078322 corrects to21/86 HAI and159/225 End exact
fit-constant channels (nunique==1), not20/158. One End constant varies on train2:
PP04-SP-OUT. No selected context feature changes due to this correction. Preserve
the initial summaries and use constant_count_correction.json.12 explicit alarm/
mismatch tags identified; name filtering does not certify all internal logic.
42 semantic/current-name/numerical mapping hypotheses checked; numerical agreement
is not semantics, complete unit/lag certification remains unfinished.

Conditional CPU pilot13078102 COMPLETED42s. Fixed15 boiler targets,14 existing
context inputs,21 vetted continuous End block outputs compressed to15 fit-only PCs;
Ridge alpha1, matched15-dimensional duplicate/noise controls, PCA95%,IF100trees.
No real attack data. Fit170393,validation to212992,threshold239616:266240,q99strict>.
Independent normal train2 FPR: global.729%,SCADA5.829%,internal8.062%,duplicate1.196%,
noise5.799%,PCA1.072%,IF.603%. Internal context lowers mean normal MSE9.17% vsSCADA,
but does not improve reliable false-alarm control. Whole-window +/-3SD perturbations:
coverage SCADA49.37%,internal61.42%,PCA63.78%; after subtracting pre-existing alarms,
new-alarm coverage43.78%,52.94%,59.72%. No claimed new winning method.
Context-only cyclic mismatch raises alarms on unchanged targets from8.780% to98.618%
on the selected windows. Detecting inconsistency cannot identify which side failed.

Diagnosis13078322 COMPLETED27s. All6 replayed residual scores match bit-for-bit.
Two tiny negative scaler variance estimates(-7.23e-38) on exact-constant PP04SP
were mapped to finite scale1 by sklearn. All scores/scales finite; preserve warning,
no refit. Synthetic observations are correlated, not independent real attacks.

## Previous state — first context pilots completed, proposal NOT complete

All submitted jobs have finished; read context/jobs.json and queue before any new
submission. CATCH conditional-mean13078459 COMPLETED49s(A800). Saved86-input CATCH,
same15 score targets, no training. Normal FPR original1.145%,internalmean8.688%.
Full2048-shift NEW alarm coverage0%->53.016%; partial128-shift5.291%->3.644%.
SCADAmean fullnewcoverage52.36%,so additionalEnd gain is small. Copymean adds almost
nothing. Actual four full-shift calls agree within6.855e-5; partial shifts recomputed.
This does not complete a trained frequency-context-mask ablation.

All6 valve command/feedback pairs audited13078562 COMPLETED6s. PCV02D/Z samepercent
units; fitfeedbackSD.09558, only.00754% train2commands outside fitrange. Gross unseen
command range alone is not an established explanation for8%normalFPR.

Local prior13078878 COMPLETED37s. Replace6 valve predictors by one-input Ridge while
other9 targets remain identical. Physical/cyclic-shuffled/fit-correlation sparse
controls all282effective coefficients vs450dense. Train2FPR dense8.062%,physical.735%,
shuffled1.141%,generic1.450%. Full-shift newcoverage52.94%,54.36%,7.74%,53.61%.
Generic selects the same5 physical edges; onlyPCV02Z differs: truePCV02D fitcorr.096,
selectedx1001_05_SETPOINT_OUT corr-.459. This relative benefit is NOT universal physics.

Frozen paired normal train3 confirmation13079054 COMPLETED19s. Frozen model/input/
threshold hashes written BEFORE fetching values.125999paired1Hzpoints; boundary-only
intersection. All10CPU candidates reported, zero training/threshold updates. Train3FPR:
dense84.23%,SCADA74.39%,physical10.01%,generic66.26%,shuffled.113%,PCA.053%,IF.203%.
Physical fullshift newcoverage87.18%,but targetHit@1 falls99.79%(train2)->3.96%(train3).
This is a failed absolute reliability/localization confirmation, despite relative
improvement over dense/genericFPR. Preserve train3; DO NOT tune thresholds on it.

Diagnosis13079294 COMPLETED8s: all4 related models' scores AND ranks exactly replay.
PCV02Z dominates background normal error. Physical96.04% cases keep the pre-injection
top residual channel. This establishes background-error contamination of the ranking,
not a causal hardware-fault explanation. Context mismatch still yields near-total
healthy-target alarms. No stable new method justifies three-seed expansion now.

## 2026-10-15 continuation: tracking and mask screens complete, attack screen active

Tracking IF13092732 COMPLETED86s and coverage/lag13092733 COMPLETED12s, ordinaryCPU.
Fixed15targets +6 raw commands / correct Z-D / cyclic wrong Z-D / independent noise.
All100trees,max_samples256,seed2021; no threshold/feature tuning. Original IF
calibration and train2/train3 scores replay exactly. Correct tracking FPR1.348%/.594%
vs original.603%/.203%; whole-shift newcoverage3.702%/3.147% vs1.312%/1.626%.
It improves a limited sensitivity tradeoff, not a new reliable winner. Alarm episodes
increase; about30% valve perturbation points are outside0..100. Retain all cases and
the clearly labeled post-hoc entirely-in-range subset (newcoverage3.35%/2.71%).
No three-seed/training-coverage grid for this family; train4 is untouched.

All6 causal lag audits complete: fit-selectedFCV01=4s,LCV01/PCV01=8s transfer better,
FCV02/FCV03 choose search boundary16s (not proof of exact delay),PCV02=2s negligible.
Train3PCV02D is exactly12%, Zmean11.6859%,SD.00404; all short lags are identical.
The.3141pp background offset is3.29fitSD. Normal command-range coverage does not
ensure normal feedback-relation coverage. No hardware/calibration cause is established.

Trained-mask preflight13093040 COMPLETED41s: four finite forwards/backwards, same
RNG consumption and386711872totalparams, target-only loss checked. Combined A800/A40
partition submission first failed Invalid qos specification BEFORE job creation;
verified dm1ordinaryQOS and used ordinaryA800, no priority escalation.
Main13093114 submitted: four masks sequential,21inputs/15loss targets, original
2048window/backbone, same249updates each. This is a limited training screen with a
documented changed optimizer schedule, not official full-training replication.
Read actual remote results/status before following up; never resubmit blindly.
Results/context/trained-mask-screen-2021 checkpoints stay remote (large); mirror
metrics/logs/residuals only after completion. Stop at any nonfinite failure.

UPDATE: main13093114 COMPLETED243s. All masks almost identical normalFPR/partial
coverage; no frequency-mask benefit established. Critically, source uses finite
blocked sentinel -log(1e10) BEFORE head scaling. The nominal identity mask is not
strict channel isolation. Diagnosis13093462 FAILED25s on overly strict whole-model
bitwise equality; tiny attention fixture passed. V213093604 COMPLETED31s, clean
saved scores replay exactly; nominal identity blocked attention mean24.376% over
8selectedwindows x layers/heads/targetqueries, frequency/shared3.785%/3.727%.
Strict pre-softmax -inf makes blocked mass0. Wholemodel strict float32 contextdelta
max1.43e-6 vs float642.89e-15. Retain both diagnostic runs, do not call tiny floating
differences actual semantic dependence. See MASK_DIAGNOSIS_PROTOCOL.md.

Strict matched retraining13093745 COMPLETED217s: strictfrequency/shared/identity,
sameinitialization/scaler/window orders/249updates; dependent unchanged comparator
reused once. Preflight finite backward and blocked attention mass0. This is a
semantic control, not an equivalent numerical repair or a new winning detector.
Original screen and all historical reproduction outputs are untouched.

Attack metadata13093300 COMPLETED6s. All52events uniquely matched byrecord/start
minute; all label durations are manual duration+1sample, consistent with inclusive
endpoints but label convention is not independently proven. Only13events (4/9)
name any of the15scoredtargets; zero have all named targets covered. Preserve
unresolved aliases/internal-parameter discrepancies. Exacteligibletruth uses only
PIT01,LIT01,TIT01,TIT03; no automatic D->Z or FT03->FT03Z substitution.
Official pinned graph metadata fetched and hashed; seven files are Python literals,
oneJSON. Parse safely, not eval. Boundary nodes can belong to multiple graphs.

Frozen realattack comparison13093900 SUBMITTED afterok13093745: all13candidates
(7neural,5IF,1PCA), no refit/recalibration, time residual scoring, all events detection
and13partly-covered events direct-target retrieval. Read REAL_ATTACK_SCREEN_PROTOCOL.md.
test1/test2 already observed, so all NEW scores are exploratory, not holdout evidence.
No train4 access. No selection or threshold changes based on this comparison.

## Next authorized work, in order (status updated)

1. Proposal's physically defined actuator-tracking features + IF comparator, with
   raw-command, shuffled-pair and equal-dimension controls. Independently implemented;
   the cited physics paper's exact primary recipe remains unverified. DONE independently.
2. Normal training coverage, actual-unit/scaling and limited lag audit. No deletion
   of hard channels or label-tuned recalibration. DONE for the bounded six-pair audit;
   full End correspondence certification and broader normal training remain open.
3. Then one matched target-preserving CATCH context/soft-prior experiment, testing
   true/shuffled/generic sparsity and frequency-specific/shared/CI/CD alternatives
   in bounded stages. First trained4-mask screen13093114 is active; next context/prior
   stage depends on these outcomes. This new work must connect to observed mechanisms.
4. Attack-target eligibility and localization reliability, time/frequency/joint
   scoring, missed detections counted, and cross-seed stability only for viable models.
5. Keep normal train4 held for the later frozen method. Final offline replay,
   report/poster/runnable package remain to be made. No four-person allocation.

Do not confuse completion of this bounded evidence package with finishing the whole
proposal. Local outputs/proposal-extension/RESULTS_AND_NEXT_STEPS.md and STATUS.md
are current. Original outputs/next-round/ reports and failed runs stay unchanged.

## Evaluation and reporting boundaries

HAI test1 AND test2 were already inspected. The old frozen test2 comparison remains
valid for those models. Any NEW method on these recordings is exploratory, not a
fresh holdout. Current experiments use only normal records and predetermined
perturbations, which cannot substitute for real attack validation. Train3 has now
confirmed the frozen local models and becomes development information for later
architectures; only normal train4 remains reserved in this phase. Establish a new
independent evaluation design before later generalization claims; do not silently
add an unapproved dataset. HAIEnd is a paired boiler view, not an independent system.

Detailed course criteria ARE available in work/research/7-02. Project_Assessment_Rubrics(2).txt
and project guide work/research/3-03. Project(2).txt. Earlier statement that only generic
rubrics existed was incomplete. The course values full workflow, fair comparisons,
interpretation, presentation/Q&A and runnable code, not necessarily SOTA. Scientific
novelty still needs explicit differentiation from CATCH/GDN and conditional prediction.
Existing catch automation remains PAUSED; no new automation or thread was created.
