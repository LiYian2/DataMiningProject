# CATCH research continuation — broader round complete, 2026-10-17

The latest user authorized broader exploration and a complete, insightful story
beyond the narrow valve/prior family. This bounded round is complete. The whole
proposal and final course submission are NOT complete. No grade or novelty promise.

## Read first

- experiments/observability/RESULTS.md and LITERATURE_AND_STORY.md
- PROTOCOL.md, SCALE_ADDENDUM.md, INFORMATION_PROTOCOL.md,
  EXPLORATORY_ATTACK_FREEZE.md and POST_AUDIT.md in that directory
- context/jobs.json and PROPOSAL_COVERAGE.md
- Actual dm1 queue/results before submitting anything
- CONTINUATION.before-observability.md for the previous completed round

Remote: dm1 only, using /home/leo/.ssh/config, project ~/dm. dm is exhausted
historical context. Heavy analysis/training uses ordinary i64m512u or i64m1tga800u
Slurm queues. No priority changes. The existing catch automation remains PAUSED;
no monitor, chat or subagent was created. No necessary job remains in this round.

Local review bundle:
/home/leo/Documents/Codex/2026-10-11/wo/outputs/observability-extension
Remote source: experiments/observability. Remote results: results/observability.
The local bundle replays tables/figures; it is not a blank-directory training installer.

## Completed jobs

| Job | Purpose | Allocation elapsed |
|---|---|---|
|13132571|HAI CPU atlas|31s|
|13132572|SWaT CPU atlas|54s|
|13132672|Frozen CATCH/self forward atlas|52s A800|
|13132779|Residual scale controls|8s CPU|
|13133080|Full context information audit|44s CPU|
|13133086|One frozen observed-attack check|23s CPU|
|13133109|Descriptive failure/context audit|24s CPU|

All COMPLETED. Total236s (CPU184/GPU52), not cost, queue time or project wall time.
Thirteen small statistical/forecast fits, including three multi-output information
regressions; no new neural training. Old official results and failures are retained.

## Design

HAI: same15 targets and scaler; train1/2 fit[0,196608), validation[198656,231424),
calibration[233472,266240), train3 development[132,124928).
SWaT: new normal-only profile with all51 targets, fit[0,262144),
validation[264192,313344), calibration[315392,364544),
development[366592,493568). This differs from the original reproduction.

Four fixed2048-point backgrounds; step8/128/512, ramp512 and sine128 shapes;
positive/negative3-RMS changes; every fit-varying coordinate plus two deliberate
PCA directions.680 HAI and1680 SWaT input cases (40 varying SWaT targets).
39120 model/score outcomes are dependent diagnostics, not independent attacks.
All51 SWaT channels remain in normal scoring. Synthetic feasibility is not certified.

## Findings and decisions

1. CATCH coverage depends strongly on temporal shape: short step100%, sine82.81%,
   long step6.55%, ramp6.36%. JointHit1=100% hides long-step interior coverage~5%.
   CATCH/self ten full normal replays are exact and states unchanged. CATCH uses
   future observations inside its window; do not claim causal alarm latency.

2. Five-input AR horizons1/32/128 keep6d parameters. HAI step128 residual-response
   gain medians~.9/25.4/100%, but alarm coverage2.13/24.17/.78%: normal error and
   thresholds also rise. SWaT confirms the response/detection distinction. PCA
   retained-direction Q response is~1e-13; nonzero T2 response is not sufficient
   detection. All four initial fixed ensembles fail the two-dataset triage.

3. Validation-RMS scaling plus maximum PCA residual passed the weak triage:
   HAI step128 coverage78.61→86.61% (FPR.216→.912%); SWaT5.85→48.80%
   (FPR.840→.801%). Its best HAI gain10.13pp barely exceeds the10pp gate.
   Scaling/aggregation is classical, not a new detector. LOO scaling also helps
   SWaT synthetic coverage. All variants and the raw-maximum control are retained.

4. One frozen exploratory attack check completed; all attacks were already seen.
   HAI raw PCA/IF scores replay exactly. JointHit1 changes4/13→6/13, with only
   partially covered eligible targets. RMS-max AP: HAI test1 .458→.471,
   test2 .294623→.294906. Test1 FPR.211→1.349%; test2 event coverage11.50→14.09%.
   RMS-mean sometimes fares better, but do NOT retroactively select that control.
   SWaT raw-Q AP.718 falls to RMS-max.230; all PCA forms have~71% label-normal FPR.
   IF has AP.723/FPR1.443%, but hits12/35 runs and macro coverage5.31%.
   The longest SWaT run contains65.73% of positive points. No AP-only win.
   STOP the RMS-scoring lead as a general improvement; no attack-guided rescue.

5. Descriptive SWaT audit: floored channels dominate99.999997% of scaled total
   energy on label-normal test points (P20199.707%), but win the maximum on only
   13.52% of those points. AIT201/402 win57.73/27.33%; bias accounts for70.25/81.60%
   of their residual MSE. Do NOT blame all71% FPR on the floor alone. No channel
   was dropped, threshold changed or diagnostic turned into a new detector.

6. Full225 End audit:158 fit-constant variables, none activated later;67 varying.
   Selected29/full86/full86-with-lags explain44/48/48 at R2>=.99 across all five
   normal periods, and48/53/53 at>=.90. The lagged258-feature capacity confound is
   disclosed. All19 varying channels below the.99 criterion were audited temporally.
   DM-PWIT-03 is documented TK02 pressure0–10bar, absent from HAI86: R2~−.213 to.009,
   lag1~.997 and lag32~.89–.91.1020.21 has high unexplained variation but almost
   zero correlation at queried lags and opaque semantics. Neither observation
   proves useful independent information. Normal predictability also does not
   prove attack redundancy if two signals have different readout paths.

## Novelty and next work

Broader story: independent information → preserved model response → reliable
calibration/localization. DDMT masking, AFMF forecasting/masking, Garg scoring,
Ku T2/Q and Kim et al. ICLR2026 complexity/statistics-guided TFMs are direct prior
art. Do not claim RevIN blindness or statistical ensembles as first discoveries.
All new attacks are exploratory. Train4 remains unread and cannot certify attack
performance. Keep the previous strong graph-prior family stopped.

Next priorities:
1. Trace unselected structured End candidates using normal graphs, documented
   functions, units and provenance. Keep targets/new dimensions fixed against
   real/copy/noise controls; do not choose channels on attack labels.
2. Freeze ONE small CATCH information-path training contrast: target masking
   versus exclusion of target normalization statistics, matched parameters and
   budget, plus strong simple baselines. Do not launch a large grid.
3. If using context confidence/abstention, retain baseline alarms and report
   abstention/coverage. Adaptive bias removal can absorb persistent attacks.

Do not reopen train4 until a method freeze and legitimate confirmation need.
No new datasets or larger model grid are authorized. The user allows breadth
within this research question and does not want a four-person work allocation.

Open proposal work: CATCH soft-loop experiment or scope revision, CATCH seed
uncertainty and real-attack ranking stability, final6–10-page report/poster,
AI/source disclosure, clean training package and cross-member rerun.
