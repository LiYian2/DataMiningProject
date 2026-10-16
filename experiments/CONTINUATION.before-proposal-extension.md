# Authorized CATCH continuation — current state

The user approved an autonomous bounded research plan aimed at course A+ quality,
without promising a grade: reproducible evidence, readable scientific code, necessary
checks, negative results and honest limits. No four-person assignment is required.
Use SSH alias **dm1** with /home/leo/.ssh/config. Repository:
/hpc2hdd/home/aiaa3111_l02_011/dm. All training and heavier analysis go through
ordinary Slurm queues. dm account is out of funds; its old quota block is historical.
Do not submit on dm, duplicate active jobs, use login nodes for training or start
new chats/dataset/model grids. Read next_round_jobs.json and actual remote state.

## Current round complete — no further experiment to submit

Final HAI test2 confirmation13073043 COMPLETED45s; output
results/hai/test2-confirmation-v2-2021. All3 saved expanded-2021 models/scalers/
checkpoints and normal-trained thresholds unchanged. No test2 fitting/recalibration.
Same229376points,8403positives,38labelruns; frozen2048-prefix excludes1024normal
points,0positives. Results AP/F1/normalFPR/recall/events:
- PCA .32587/.29594/3.75657%/34.523%/19of38.
- IF .07835/.12300/2.21928%/10.377%/15of38.
- CATCH .24004/.29646/2.72431%/29.870%/20of38.
PCA keeps AP lead, but F1 is nearly tied and its normalFPR is higher than CATCH.
No general full-metric superiority or useful new detector is established.
Test2 full-event coverage median PCA.840%, CATCH.386%, IF0%; means21.865%,13.434%,
6.664%. Hit counts cannot substitute for coverage. Prevalence test1=5.60%,test2=3.66%.

First confirmation13072890 FAILED before scoring: exact timestamp assertion. Keep
results/hai/test2-confirmation-2021. CPU audit13073017 COMPLETED2s, reading timestamps
only: each file230400rows; feature timestamps unique1Hz; all label timestamps equal
feature time floored to minute. No mismatched rows. TEST2_ALIGNMENT_ADDENDUM.md
was saved before scoring; original row order retained, no label shift/interpolation
or duplicate-key join. Sub-minute order cannot be independently verified. Original
freeze and official LFS size/hash checks remain intact.

CPU report13073092 COMPLETED14s; results/hai/final-report-2021. Recomputed metrics
from saved scores for all6 model/record rows: maximum difference0. Thresholds exactly
match original expanded models. Standalone PNG/PDF plots visually checked. Local
outputs/next-round/ROUND_REPORT.md is the full synthesis and NEXT_STAGE.md maps the
claims, limits and five-minute presentation order. STATUS.md is the concise entry.

Residual-scoring13072498 COMPLETED36s, strict CATCH scalar replay maxdifference0.
CATCH channel-tail AP.24253->.12134 and PCA .69454->.62392. This branch and both
frozen SWaT fusions are negative; do not reopen them or add a seed/grid from test2.
There are no useful stable new-method candidates requiring three-seed confirmation.
Single-seed HAI evidence remains explicitly limited.

Automation catch was observed ALREADY PAUSED locally on2026-10-15 and remains
paused. This turn was user-triggered. All required bounded work is accounted for;
4096 failed evidence is retained, not an outstanding speculative rerun. The original
proposal's HAIEnd/context/structure/localization branches are NOT completed and
must not be silently started here. Current test2 is now used; future development
requires a fresh independent evaluation design rather than repeated test2 tuning.

## Newly completed expanded HAI and diagnosis

Expanded job13038180 COMPLETED in2h08m51s; results/hai/expanded-2021. Same test1
53248points/2981positives/14labelruns, seed2021. Train1 prefix266240 (~74h):
fit170393, checkpoint-validation42599, reference26624, threshold26624. Reference
and threshold segments do not select checkpoints. Each has13whole2048windows,
not a1% false-alarm guarantee. Both PCA/IF fit the same170393points as CATCH.
CATCH keeps RevIN with stable mask. Results:
- PCA AP.69454, ROC.87451, F1.69557, normalFPR.98275%, recall62.16%,12/14events.
- IF AP.18006, ROC.73136, F1.01772, normalFPR.07958%, recall.906%,3/14events.
- CATCH AP.24253, ROC.81601, F1.17847, normalFPR3.02385%, recall14.79%,11/14events.
No model training failure. Stable CATCH validation loss .26485 -> .12807 -> .10705.

CPU diagnostic13072420 COMPLETED34s, results/hai/expanded-diagnosis:
- Pilot PCA threshold26.9156 ->30.8431 when recalibrated on expanded normal threshold
  period, SAME trained model/scores: AP.35958 and F1.08821 unchanged. Expanded PCA
  AP.69454/F1.69557 needs changed fitted model/scaler, not just threshold migration.
- Pilot PCA20components ->expanded23. P2_ManualSD contributes70.77% of pilot normal
  test residual,10.74% expanded. P1_PCV02Z fitted scale .004163 ->.095581 (about23x).
  Descriptive evidence of representation/scaling change, not isolated causal proof.
- Expanded CATCH event coverage mean17.30%, median2.536%; PCA mean41.67%, median45.54%.
  CATCH-only alarms add136truepositive points and1372normalfalsepositive points
  beyond PCA; not evidence that unweighted union or another fusion is beneficial.
- Original expanded events.csv interior implementation could leave one middle point
  when event length is odd and <=4096. AllHAIevents are56–628points. Corrected report
  events_corrected.csv leaves2048-edge interior undefined; separately reports central
  half coverage. All point metrics and full event coverage are unaffected. Future
  expanded.py/fusion/evaluate.py corrected; original saved outputs remain preserved.
  The same edge-trim issue affects old short SWaT event interior fields; longest
  event numbers remain valid. Do not use one-point interior statistics in reporting.
- No reverse calibration bridge (expanded model on pilot calibration) because that
  period overlaps expanded model fit. No test2 or threshold/weight selection.

Expanded protocol changes coverage, calibration independence and numerical code
together; don't attribute pilot-to-expanded difference to a single factor. Normal
coverage audit13038110 is complete; results/hai/normal-coverage-train1.

## Completed numerical diagnosis and matching controls

No-RevIN diagnostic13005713 saved its first failure at training forward12830:
epoch2 batch518. Inputs/weights/logits finite, maximum logit17.2362709, one sigmoid
probability rounded to1, upstream log-odds sampling yielded NaN. Saved at
results/swat/full/catch-score-norevin-diagnostic-v2-2021 (fullmodel/input/RNG replay
and smallmask fixture). Epoch1 matches original train.1030876/validation.0540229.
CPU13026921 and fullA80013026922 replay COMPLETED: original mask/output/loss fail;
stable [a,-a] logits produce finite outputs/loss (.0910166949) and all calculated
parameter gradients. Scaled fixture hard masks identical, gradient difference3.49e-10.
This confirms the captured no-RevIN failure, not the window4096 failure.

experiments/swat/stable_mask.py binds the existing sampler forward without changing
parameters, initialization RNG, temperature, hard masks or diagonal. Keep [a,-a],
not [a,0]. No upstream CATCH source changed. Optimizer state was not captured, so
replay is forward/backward verification, not exact resumed optimization.

Matching full array13026956 COMPLETED (both3epochs, seed2021, same normaldata,
optimizer/loss/finite checks): task0 RevIN3h07m37s, task1 noRevIN3h07m10s.
Outputs results/swat/full/catch-score-stable-mask[-norevin]-2021.
Over the SAME446464 points/all54621 positives:
- Original CATCH AP.16355, F1.16046, normalFPR1.763%.
- Stable-mask+RevIN AP.16088, F1.15613, normalFPR1.784%.
- Stable-mask+noRevIN AP.71991, F1.27033, normalFPR66.310%.
- PCA AP.71813, F1.25709, normalFPR71.301%.
- IFseed2021 AP.72946, F1.64603, normalFPR5.128%.
Longest35900-point event interior coverage: repairedRevIN4.36%, noRevIN100%.
This is an operating-level sensitivity versus normal false-alarm tradeoff, NOT a
successful overall detector. No three-seed expansion of this high-FPR proposal now.

## Frozen exploratory fusion completed — negative result

CPU13038101 COMPLETED, results/swat/fusion-seed2021; code experiments/fusion/evaluate.py.
PROTOCOL.md unchanged. Uses ORIGINAL valid CATCHseed2021, PCA/IF, 448512 testpoints,
normalcal98304 split into49152 reference and49152 threshold (24whole2048windows
each). q99_reference scaling via log1p, equal.5/.5 fusion, q99 threshold on second
half; no test-label tuning. Every candidate reported:
model / AP / normalFPR / F1
CATCH .16311 /1.824% /.16209
PCA .71743 /71.409% /.25582
IF .72908 /8.991% /.58227
level .70492 /79.970% /.25349
CATCH+level .68673 /72.185% /.25491
CATCH+PCA .62533 /64.287% /.27586
Both fusions have lower AP than standalone PCA/IF and severe false alarms. Retain
as negative results; do NOT optimize weights/thresholds on SWaT test or expand them
to3seeds. Longest-event interior coverage100% does not compensate for large normal
FPR. Repeated window scores cause q99 threshold to equal the maximum in the24-window
level-only calibration sample (empirical calibrationFPR0), not a guaranteed1% rule.

matched_controls.csv uses446464 points and ORIGINAL whole-calibration thresholds;
summary.csv uses448512 points and NEW split-calibration thresholds. Keep tables
separate; IF's changed threshold explains different thresholded metrics. AP also
varies slightly with included normal tail. events.csv/matched_events.csv include
hit AND internal coverage; duration_groups.csv gives fixed duration descriptions.
The matched table uses a common2048-point edge trim, including window1024 row.

## Preserved window and mechanism evidence

Window1024 complete: AP.11947 vs2048 .16355 on446464 points, parameter counts
79,991,104 vs386,727,232. Not a pure context-length causal experiment. Window4096
failed with NaN in epoch2; original failed output/finiteepoch1 checkpoint preserved.
Its real checkpoint mask scan383fit+93cal windows had0saturation, logits[-1.04,.97].
Cause remains unresolved: do not attribute it to noRevIN or the captured later
maskfailure without evidence. Do not rerun its expensive training speculatively;
retain failed4096 as a limitation, not a completed performance result. The bounded
window work is accounted for as1024valid/4096failed; it does not justify withholding
the already-frozen independent CPU fusion comparison after matched2048 controls.

Longest SWaT label run has16complete2048windows: median32/51constant channels vs18
in normaltest, medianmean|standardizedlevel|4.767 vs.611; median CATCHscore167times
lower. Complete-row repeats last at most3points, not a prolonged all-channel freeze.
Processed timestamps/attackIDs unavailable: label runs are not verified attackIDs.
RevIN affine0/subtract_last0 with score_lambda0 implies windowwise constant shifts
leave paired-mask reconstruction error unchanged. Synthetic normal probe agrees;
real-data causal interpretation remains bounded, not a novelty claim.

## HAI pilot retained

Job13003199 completed: seed2021, train40960/fit32768/cal8192,test1prefix53248,
2981 positives,14labelruns. PCA AP.35958/F1.08821/FPR.0199%; IF AP.21645/F1.04469/
FPR.0756%; CATCH AP.20146/F1.16330/FPR1.3866%. Higher CATCHF1 is not overall superiority.
The new run addresses limited normal chronology/calibration; do not claim it solves
normal-regime shift before results. No test2 use until method/protocol final freeze.

## Next decisions and reporting

The bounded round is complete. Next-stage materials recommend a research narrative
on normalization invariance, normal operating coverage and cross-record reliability,
with reproduction, actual numerical diagnosis, controlled tradeoffs, negative
extensions and held-out confirmation. Do not claim a new winning method or A+ grade.
The provided course rubrics do not yet include detailed project/A+ criteria. Poster
layout and original proposal edits have not been made; no new training is necessary
for this round. See local ROUND_REPORT.md and NEXT_STAGE.md for evidence/limits.

Local completed artifacts: outputs/next-round/repaired-controls,
outputs/next-round/fusion, outputs/next-round/dm1-diagnostic,
outputs/next-round/hai-expanded, outputs/next-round/hai-test2. Historical details remain in
CONTINUATION.history-through-mask-repair.md and next_round_jobs.json.
