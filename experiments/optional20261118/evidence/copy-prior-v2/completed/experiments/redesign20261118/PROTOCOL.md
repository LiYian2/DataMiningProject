# Frozen CATCH redesign protocol — 2026-11-18

This implementation follows `docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md`
with the six review resolutions below. The task registry and source commit are
frozen before training; normal-selected L/batch/U/draw count and all analysis
choices are frozen before the first new attack evaluation. Existing attacks have
been studied previously: this is a retrospective controlled reevaluation.

## Scope and dependencies

1. Verify raw hashes, one-to-one HAI/HAIEnd alignment, label mapping, T15/B29,
   controller32 and copy32, aliases, gaps, event population, and normal splits.
   Fit the scaler on the first 60% of each train1/2 run only. Validation and
   calibration each follow their own 2047-point guard. Never cross a gap/split.
2. Freeze model semantics and pass small forward/backward, target-exclusion,
   paired RNG, schedule and numerical scoring checks. Audit normal representations
   for all three candidate L values, including RevIN effects described below.
3. Select L in {256,512,2048} using B/frequency seed9001 and 2000 updates per L;
   lower validation target MSE wins, ties select shorter L. Select common batch
   from 32,16,8 using the largest normal workload and measured memory.
4. Run all TEN normal pilot cells: main B/controller/copy × frequency/shared,
   and access controller/copy × visible/hidden, all seed9001. Each is one
   continuous trajectory, checkpoints every 200 updates. At U in {2000,4000,8000},
   require every cell's best validation MSE improvement over the preceding 1000
   updates to be below 1%; select the earliest passing U, otherwise U=8000.
   Retain learning curves and explicitly report residual nonconvergence. Pilot
   upper bound is 3×2000 + 10×8000 updates, with normal inference costs additional.
   At the final best checkpoint of all ten pilots, use the full normal validation
   window list to compare independent draw groups0..7 and8..15. Select16 draws
   for every project model if ANY cell has threshold-flip fraction>0.005 at the
   union-validation q99, or relative RMS score discrepancy>0.05; otherwise use8.
   This is a normal-only numerical rule; no attack outcome changes draw count.
5. Freeze selected normal settings. Formal main factorial has 18 fits; access
   has 12 separate fits, seeds2021/3021/4021. Official SWaT score/label has six
   independent fits and may proceed in parallel under its own source/data
   identity. Main package total: 36 formal neural fits. Access visible models
   are not main-factorial visible checkpoints.
6. Each complete block freezes all checkpoints, their best/terminal identities,
   normal calibration artifacts, and analysis catalog before attack evaluation.
   Run CPU PCA/IF/LOO fits on normal data, then freeze their own fit manifest.
   Predict complete attack records; only then read labels for metric arithmetic.
7. Produce paired AP/normal burden/event tables; reuse B/frequency outputs for
   fixed-alarm LOO inspection and report-level inspection. Rebuild independent
   historical synthetic evidence from its own frozen identities. A missing or
   unverifiable synthetic checkpoint triggers the separately logged 18-fit
   restoration task; it is not silently counted as zero work.
8. Predeclared enhanced package: B/frequency physics/group-shuffle/density-match
   adds nine fits (45 total); normal-only prior strength and density matching
   precede those fits. Also run fixed-model FREQ/JOINT scoring sensitivity and
   local/weak synthetic phase perturbations after the main package. These
   modules never replace an inconvenient main result. Tertiary extensions,
   additional SWaT independent-calibration retraining, extra copy sets, and
   extra prior permutations are outside this execution's required scope.
9. Generate reproducible figures/tables and retain the full failure ledger.
   Root commits each meaningful source/result milestone. Bulk data, models,
   and arrays stay outside Git; manifests record paths and SHA256.

## R1: clocks, support, and tails

For each continuous half-open segment [a,b), skip scoring only when b-a<L.
Offline scoring uses nonoverlapping full L windows from a. If a tail remains,
evaluate [b-L,b), emitting only the uncovered tail. Every point retains the
actual window end `available_at`; initial offline points may use later context.

Reports use q=a+L-1+kR, for R=L and R=128. Append q=b-1 only when absent from
the regular grid. The first release emits the single point a+L-1; later releases
emit (previous_q,q]. The final partial release emits only remaining points.
All emissions lie within [q-L+1,q]. Common report point support begins at a+L-1.
The first and final partial reports are retained and explicitly labeled.

R=L must reproduce offline energy AND availability exactly on common report
support, including the tail. RNG keys therefore depend on training seed, record,
window start timestamp, target view and draw, not cadence or batch grouping.
Recompute R=128 windows; never advance old long-window residuals. Figures that
compare offline event coverage to reports restrict offline support to this same
common support, while the primary offline AP retains its full valid support.

## R2: normal report calibration and partial reports

Report score A(q) is the maximum, over the newly emitted points, of the target
mean of draw-averaged squared residuals. Fit each cadence's thresholds using
COMPLETE normal calibration reports only. Use NumPy `method="linear"`
(Hyndman–Fan type7) and strictly `score > threshold`; retain tied-score counts.

Choose one SHARED main quantile for both cadences and every candidate, based
only on the smallest complete-report count: q95 if all have at least100 complete
reports; otherwise q90 if all have at least50. Fewer than50 means no supported
primary report operating point; every report-threshold result is exploratory.
This rule provides at least five nominal tail observations. It does not imply
independent observations or an accurately known population false-alarm rate.
The fixed sensitivity grid is q90/q95/q97.5/q99/q99.5. q99 stays exploratory
whenever its tail count is unsupported; an interpolated percentile is not new
tail evidence. The original point-q99 replay remains a separate threshold kind.

First and tail partial reports do not fit thresholds. Apply the same complete-
report threshold to them, mark their nominal calibration as unmatched, and
report their number/positive fraction separately. They remain real releases for
timely detection and all-event denominators. Do not describe all releases as
having the same nominal false-positive probability.

Save n, threshold, interpolation ranks/weight, actual strict exceedances,
threshold ties, largest five scores, thresholds after removing the top1/2/3,
and one-hour contiguous normal-block exceedance summaries. A fixed1000-draw,
seed20261118 resampling of entire one-hour blocks gives descriptive threshold
sensitivity intervals; all overlapping report scores in a sampled block stay
together. This is not an independent-report confidence interval.

With old contract calibration lengths54113/56273 and no gaps, corrected complete
report counts are857/428 at L256,853/212 at L512,829/51 at L2048 for R128/RL.
There are four partial reports in each comparison (two starts and two tails).
These are preflight estimates; actual prepared manifests determine the freeze.

## R3/R4/R6: model and normal-only acceptance

Strict mask forward and surrogate backward are an algorithm choice, not merely
a finite-mask numerical repair. This model uses P=softmax(QKᵀ/sqrt(d));
A=(P×M_ST)/sum_j(P×M_ST), with the hard two-class Gumbel forward and soft
straight-through derivative in M_ST, and fixed diagonal1. There is no detached
Boolean exclusion before softmax. Closed edges may therefore receive surrogate
MSE gradients. The frozen model module/code SHA is authoritative. Acceptance
separates MSE→mask from DCL→mask, including open,
closed and fixed self edges and the hidden zero-query row. Check zero blocked
mass, row normalization, fixed self edges, finite derivatives, and synchronous
Adam current-gradient updates. A single nonzero total gradient norm is not an
adequate certificate. Shared graphs must be identical across patches; frequency
uses patch-varying logits with one paired two-class Gumbel draw per node pair.

The complete ten-cell pilot resolves R4; neither access-copy nor natural B can
be omitted from the common-budget condition. The source/config freeze records
all checks and all ten learning curves. Checkpoint selection uses normal target
MSE only, ties selecting the earliest checkpoint; the common terminal U is a
predeclared sensitivity, not an attack-selected replacement.

For each L, normal diagnostics report heater-command constant-window fraction,
state occupancy and transitions; pressure/temperature window means/scales and
shape variation before and after RevIN; apply the same analysis to copy fields.
Constant0 and constant1 heater windows become the same zero representation;
constant context level shifts are removed. Therefore the main conclusion is
about the three observations AFTER the declared RevIN representation. This
diagnostic does not silently switch to RevIN-off or add target-visible state.

## Scoring and fixed-alarm inspection (R5)

TIME energy is mean_draw[(target-prediction)^2], then mean over T. Save prediction
mean, mean-prediction error and population prediction variance separately so
TIME = squared mean error + prediction variance can be checked. Do not square
only the mean prediction. FREQ sensitivity uses complex FFT modulus, local
patch32/stride1 and geometric overlap counts; perfect residuals return zero.
JOINT=TIME+0.05×FREQ. Compute each form per draw, then average.

The reference alarm is always B/frequency, independently for three seeds.
Point-q99 Table3 diagnostics use first positive sample t and its actual q.
For report tables, use the FIRST positive release q INSIDE [event_start,event_end)
under the declared cadence/threshold. It may be a positive report within an
already active episode; new-episode starts and persistent-state coverage are
separate columns. Never retry later q until localization succeeds.

At a report q, CATCH ranking is the mean energy of the final64 timestamps of
that CURRENT inference window, including partial reports. It is not a mosaic
of older released reconstructions. LOO and LOO fit-RMS use exactly those same
timestamps and q. For retrospective sample-t inspection, use trailing64 of the
offline score sequence. Ties follow frozen target-field order. Readouts share
identical alarms and q; LOO never changes the reference detector's triggers.

Retain all52 detection events and every directly eligible event (expected13),
including warmup misses, late point-score releases, missing support, and failed
rankings. Report Hit@1/3/5, Recall@k and joint timely success. Denominators do
not shrink to detected events. Labels support partial target retrieval, not
complete causal root-cause attribution. Minute-precision timing remains explicit.

Seed-pair top-k Jaccard keeps missing rankings explicit: one missing ranking
has Jaccard0; two missing rankings are counted separately and omitted from the
mean. Report comparable/both-missing counts so high agreement cannot hide misses.

Alarm state starts at q and lasts to the next report, truncated at segment end.
Consecutive positive reports form one episode; a negative report or a segment
break ends it. Report positive-release fraction, episode starts per normal hour,
and held alarm-time fraction. On attack records also count episodes whose entire
held interval is outside every attack. Do not backdate state over emitted points.

## CPU baselines and artifact interfaces

PCA fits each B/controller/copy view on normal fit rows, minimum rank retaining
95% variance, target-only reconstruction energy. IF fits300 trees/max_samples256,
three formal seeds, all input columns; score is `-score_samples`, and it has no
target-residual localization. LOO fits B minus target/direct aliases for every T.
Choose one alpha from0.001/0.01/0.1/1/10/100 by mean of the two records' normal
validation target MSE, ties choosing smaller alpha. Ridge objective uses mean
squared loss plus alpha×coefficient norm, i.e. covariance+alpha I. Fit-RMS is
sqrt(mean fit residual²); divide energy by max(RMS,1e-6)².

`evaluate.py` exports offline_schedule/report_schedule to the predictor. Prediction
files are `<record>_<split>_offline.npz` and `<record>_<split>_R<cadence>.npz`.
Point arrays: row_index,energy,available_at; report arrays: q,segment_id,
window_start,window_end_exclusive,emit_start,emit_end_exclusive,complete_report,
partial_kind,score,rank_energy. Indices remain global within the prepared record.

The evaluation catalog has `length` and `candidates`; each candidate has id,
family(main/access),input(B/controller/copy),mask,access,seed,prediction_dir.
`calibrate` consumes train1/2 calibration predictions and writes immutable
thresholds plus their input hashes. `evaluate` requires a barrier containing
allow_attack_evaluation=true and matching data_manifest_sha256,catalog_sha256,
calibration_sha256. All candidate attack prediction files must exist before
labels load. The baseline barrier similarly matches data_manifest_sha256 and
baseline_fit_manifest_sha256. Root records and commits those barrier files.

Run `python -B experiments/redesign20261118/evaluation_checks.py` for analytic
checks of clock phase, tails, common-support identity, quantiles, strict ties,
first-alarm retrieval, persistent-state timing, AP and FREQ geometry. GPU model
checks and actual run receipts are separate requirements.
