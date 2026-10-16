# CATCH authorized continuation — 2026-10-16

The user approved continued research toward a credible, insightful course project.
The bounded tracking/mask/attack/scoring round is COMPLETE; the entire proposal is
NOT. This is not project-wide closeout. Do not repeat completed jobs or turn every
proposal item into a large grid. Historical continuation is preserved in
CONTINUATION.before-mask-attack-closeout.md and CONTINUATION.before-proposal-extension.md.

## Active continuation — paired controller context

User requested further exploration. Normal data/provenance job13111989 completed;
CATCH four-input preflight13112258 completed. New protocol and scripts are in
experiments/relations/; outputs are results/relations/ and local
outputs/relations-extension/. Read relations/PROTOCOL.md and context/jobs.json
before acting. The prior completed package below remains historical evidence.
The active phase expands normal fit/calibration to train1+2, holds15targets fixed,
and separates genuine End context from zero/duplicate/noise controls. GDN and
matched PCA/IF are bounded comparators; normaltrain4 remains unread.

## Live checkpoint — 2026-10-16

Core paired-context, GDN, four-control CATCH, target-only normal addendum and20candidate attack evaluation are COMPLETE. All checkpoints and score replays passed. Only current necessary job is normal-only GDN three-seed diagnosis confirmation13113974 ondm1; check actualstatus before acting. Read experiments/relations/PROTOCOL.md, GDN_SEED_PROTOCOL.md and context/jobs.json. New local mirror outputs/relations-extension. Do not rerun completed jobs. Train4 remains unread; attacks exploratory. Final report/replay packaging is in progress.

## Read first

- experiments/context/STATUS.md and MASK_AND_ATTACK_RESULTS.md: current findings
- experiments/context/PROPOSAL_COVERAGE.md: actual completion and limits
- experiments/context/TRACKING_RESULTS.md: physics features and normal lag audit
- experiments/context/jobs.json AND actual remote squeue/sacct/output state
- experiments/next_round_jobs.json and fusion/PROTOCOL.md: historical completed round
- experiments/context/PLAN.md: historical reasoning, with latest-status banner

## Execution rules

Only dm1, SSH config /home/leo/.ssh/config, remote ~/dm. dm is exhausted historical
account, not current. All training/heavy analysis goes through ordinary Slurm:
i64m512u CPU or i64m1tga800u GPU. Combined ordinary A800/A40 submission once failed
Invalid qos specification before creating a job; single ordinary A800 worked.
No emergency/debug queue, priority changes, duplicate submission, new chat or
four-person assignment. Preserve failures, previous official results and checkpoints.
Use scientific, readable code and necessary checks. Stop invalid computation.

## Completed this continuation

Physics IF13092732=86s; causal lag13092733=12s; mask preflight13093040=41s;
finite-sentinel masks13093114=243s; attack eligibility13093300=6s;
mask diagnosis13093462 FAILED25s and V213093604=31s;
strict matched masks13093745=217s; all13candidate attack screen13093900=61s;
localization replay13094127=20s; scoring13094295 FAILED28s and V213094592=25s.
All are terminal. Queue empty at last read. No remaining necessary job in this
bounded round. Exact statuses/artifacts in context/jobs.json. Check before acting.

Current local mirror: outputs/proposal-extension, with metrics, residuals, logs,
protocols and standalone PNG/PDF figures. Large neural checkpoints stay remote.
Remote actual results: results/context/. Source mirror: work/remote-files/experiments.
Existing catch heartbeat was already PAUSED and remains so; no new automation.

## Findings that must survive continuation

1. Correct tracking-feature IF only modestly improves synthetic shift sensitivity
   with more normal alarms; no stable realattack benefit. Controls all retained.
   Raw command and Z-D with target feedback are invertible representations, not
   different information content. Some ±3SD valve injections exceed0..100;
   report all plus explicitly post-hoc in-range subset, never silently filter.
2. PCV02 train3 command is constant12%; feedback mean11.6859%,SD.00404, bias-.3141pp.
   Short causal lags cannot explain this stationary offset. No hardware-fault cause
   established. Fit-selected lags help other pairs; boundary16s is not exact true lag.
3. Finite -log(1e10) is applied before1/sqrt(64), leaking blocked-edge attention.
   Actual nominal identity blocked mass24.376% over8fixed windows; strict0.
   Strict frequency/shared/identity retrained with identical249updates. This is
   a semantic control, not an equivalent numerical repair or refutation of the
   authors' separately implemented CI baseline. Wholemodel1e-6 float32 layout
   effects are not meaningful context dependence; equal-layout strict check is0.
4. Seven neural variants have near-identical performance under this limited
   budget. Normal validation still improves at final epoch. Do not infer universal
   irrelevance of frequency masks or compare this15-target task directly with86.
5. All52attacks mapped, only13 partially direct-target-eligible, nonefullycovered.
   Seven CATCH time-score Hit@1=0/13 vsPCA6/13; allscore/rankreplaysexact.
   Matched4target syntheticHit@1=93.75%/100%, not realattack validation.
   Strictfrequency top1 sameaspreceding9/13, but A202 top channel also actually
   changes duringattack: do NOT assign all failure to background alone.
   A211/A215 lowvariability misses are specific cases, not allattacks flatline.
6. All8residualmodels x time/frequency/joint scores complete. Fixedjointweight.05,
   normalq99 perform; no test-label search. Strictfrequency test2AP.3190(time)
   ->.3576(frequency), but events15/38->8/38,FPR2.156%->2.981%,coverageworse.
   JointPCAAP.4475/.2872->.4961/.3106, withFPR.159%/.418%; retain simplebaseline,
   no novelmethodclaim. Scoring gains must not be attributed to learnedrelations.
   CATCHfrequencyHit@1=1/13,Hit@3=5/13 butjointdetection+Hit@3=3/13; jointscore
   Hit@1 still0/13. All24scorevariants reported.
7. Scoring firstfailure was exact reduction-layout mismatch (max8.88e-16);
   original3DFortranwindowstack restores exactscores, no tolerance relaxation.
   V2all21normalscorechecksmax0. Geometricpatchdenominatorhandleszeroresidual,
   upstreamzerofixtureNaN; actualzeroenergypatches0. Not earliertrainingNaNcause.

## Next research work, bounded order

- Certify semantics/provenance of the proposed addedEnd signals and controller
  links, including duplicates/alarms. Pinned official graphs are Pythonliteral
  dicts exceptphyJSON; parse ast.literal_eval/json, NEVER eval. A node can occur
  in multiple graph files, so filename prefix is not complete loop membership.
- Freeze one matched neural context experiment at fixed15targets: realEnd vs
  duplicate/noise context and existing-input control. Do not start a Cartesian
  context×mask×prior grid. Improve normal training coverage and use normal-only
  validation/early stopping, retaining learning curves and equal budgets.
  Current21input/249update masks do not complete the proposal's End factorial.
- Include the fixed PCAjoint scoring comparator and a bounded GDN relationship
  baseline. Separate information benefit, relation structure and score definition.
- Only if justified, one documented soft-loop prior vs shuffled/matched sparsity.
  Hard linear priors do not complete this item. Dynamic background scoring has
  prior art (Garg et al.2109.11428), so don't claim it as invented here.
- Confirm only useful/stable directions across3seeds; reserve train4 until method
  frozen. Complete executable offline replay and final6–10page report/poster/package.

## Evaluation boundaries

Both HAItest1/test2 already observed; ALL NEW method scores there are exploratory.
Old frozen test2 remains valid for those old models. Train3 confirmed only the
previous frozenlocalfamily; it is now development information. Train4 is still
uninspected. Normal transfer cannot establish realattack generalization. No new
unapproved dataset, no test-label tuning, no heldout-status reset. Keep all52events
for detection and exact13-event partialtruth denominator for localization; misses
count in jointsuccess. Attention weights are not causal truth, offline windows
are not online latency, eventhit is not internalcoverage.

Rubric and proposal are available; course values credible comparisons, explanation,
Q&A/report/code rather than a requiredSOTA. No novelty-priority or grade guarantee.
