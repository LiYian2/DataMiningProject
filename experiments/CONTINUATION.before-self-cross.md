# CATCH authorized continuation — paired-context round complete, 2026-10-16

The user authorized continued research toward credible A+ course evidence, including
bounded exploration. This round is complete; the entire proposal is NOT complete.
Do not promise a grade, first-method novelty or causal root-cause localization.

## Read first

- experiments/relations/RESULTS.md and README.md: new conclusions, evidence and replay
- experiments/relations/PROTOCOL.md, GDN_PROTOCOL.md, ATTACK_PROTOCOL.md
- experiments/relations/GDN_DIAGNOSIS_PROTOCOL.md, TARGET_ONLY_PROTOCOL.md,
  GDN_SEED_PROTOCOL.md: normal-only addenda and selection limits
- experiments/context/PROPOSAL_COVERAGE.md and jobs.json
- actual dm1 squeue/sacct/results before any action; never resubmit a completed job
- CONTINUATION.before-relations-closeout.md and context/MASK_AND_ATTACK_RESULTS.md
  for the previous mask/NaN/scoring evidence; previous records must survive

## Execution and evaluation boundaries

Only dm1 via /home/leo/.ssh/config, remote ~/dm. dm is exhausted historical account.
All training and substantial analysis use ordinary Slurm CPU i64m512u or A800
 i64m1tga800u. No debug/emergency queue or priority changes, new chats, unapproved
 datasets/model grids, four-person assignments, or test-label tuning.

Both HAI test1/test2 were observed earlier; ALL new scores there are exploratory.
Normal train1/2/3 are development information. Train4 remains unread. Normal
transfer is not real-attack generalization. Keep fixed targets and paired dimensions;
zero slots preserve parameter count but change contrastive inputs. Report event
coverage, not only event hit, and the same13 partly direct-target-covered events.
None of those13 covers every named manual target; attention is not causal truth.

Scientific code, clear documentation and necessary meaningful checks only. Preserve
old official results and every failure. The current round had no failed Slurm job.
The pre-existing catch heartbeat remains PAUSED; no new automation was created.

## Completed jobs (all dm1, ordinary queues)

13111989 normal pairing/provenance/redundancy:36s CPU
13112258 CATCH four-input finite/mask preflight:30s GPU
13112293 four CATCH context models:1303s GPU
13112414 same-fit PCA/IF:13s CPU
13112634 modern GDN + persistence:80s GPU
13112741 official End attacks download/hash/exact pairing:134s CPU
13112921 GDN exact replay/BN/self-only diagnosis:200s GPU
13112992 all20 frozen attack candidates:56s GPU
13113394 pure-target CATCH normal-only control:341s GPU
13113974 GDN two additional paired seeds:686s GPU
Total allocation elapsed2879s; GPU2696s, CPU183s. No cash/queue-time claim.
No required job remains in this bounded round. Check actual queue before new work.

## Evidence and code locations

Remote results/relations/; source experiments/relations/. Local source mirror:
/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/relations.
Local evidence bundle: /home/leo/Documents/Codex/2026-10-11/wo/outputs/relations-extension.
It has all metrics, residuals, standardized replay signals, protocols, logs, figures,
uv lock and GDN small checkpoints. Large CATCH checkpoints stay remote with SHA256.

Offline replay.py was actually run for normal, A202 detected, A209 missed and
normal-label false alarms. All four time-score reconstructions were exact. It is
an offline illustration, not online latency or an empty-directory full-training
installer. Source dependencies and original result preconditions still need a final
submission package. Main parent Git repository is initialized but unborn with an
existing staged set; this continuation did not alter that index or invent a parent
commit. CATCH upstream3647c69be5eb56649b072596cf89098e689e20c3 plus compatibility
diff is preserved; source/artifact hashes identify this round.

## Main evidence to carry forward

1. Same15 targets;14 existing context and21 addedEnd signals. Both normaltrain1/2
   use fit0:196608, val198656:231424, cal233472:266240, with2048 gaps. Scalers fit
  393216points only. Train3 prefix124928 is development; no train4.
2. Of21 End signals,18 have current29-input Ridge R2>.99 in all5 normal segments.
   Official graphs show many target-derived controller outputs. This is numerical
   predictability/data-flow provenance, not conditional-independence or complete
   alarm/function/unit certification. Lagged Ridge has4x dimensions, a confound.
3. Four50-token CATCH groups existing/real/copy/noise plus normal-only pure-target
  35zero-slot control:386726720params,1152updates each, matched initialization/RNG.
   Stable[a,-a], strict exclusion, nonaffineRevIN, auxi_lambda0, target-only loss
   plus all-token contrastive. Constant dual-Adam updates differ from upstream.
   Normaltrain3 FPR .470/.520/.520/.522%, puretarget .485%; partial newcoverage
  27.43/23.46/24.97/24.28%, puretarget25.52%. AllsyntheticjointHit1=100%, notbroad
   coverage. Pure/existingbestepoch12;othersbest8. No universal convergence claim.
   End-context swaps have RMS effect.0018–.0055 but only1extra alarm/16384points.
4. Adapted GDN port passes independent edgewise float64 forward/attention/gradient
   checks and exact normal checkpoint replay. Original vs self-only same4161params
   and15360updates, with BN controls. Three pairedseeds2021/3021/4021 show validation
   MSE .368172±.013984 vs .002253±.000066 (152.5–172.7x). Yet partialnewcoverage
  26.50±7.29% vs3.69±2.34%, normaltrain3FPR .669±.150% vs1.089±.066%, and jointHit1
  33.33±5.45% vs100%. SD is across initializations on the same data, not data-CI.
   BN fit-only recalibration barely changes original MSE. No original-PyG benchmark
   equivalence claim; self-only retains training BN coupling/all allocated params.
5. Persistence has100% synthetic jointHit1 but newcoverage1/128=.78125%: constant
   shift changes differenced residual only at onset/offset. Thus low normal MSE and
   event/localization hit may reward narrow boundary response. Do not call the
   self-only control a superior anomaly detector just because prediction improved.
6. All20 methods×2 observed attacks scored after model freeze, all25 normal replays
   exact, commonwarmup8points, all52events retained. RealEndtimeAP .3583/.3267,
   copy .3594/.3244, noise .3584/.3256: no demonstrated information advantage.
   RealEndfrequency test2AP .3651 vs time.3267 buthits10/38 vs20/38,FPR3.588 vs2.715%,
   macrocoverage26.32 vs30.14%, median0. PCA fixedjointAP .5226/.3225 vs time
   .4579/.2946, withFPR .263/1.940 vs .211/1.807%; no new learned-model claim.
   New coverage/scales/budgets prevent clean cross-round comparisons with oldtables.
7. NewrealattackHit1 CATCHtime1/13,frequency2/13,PCA4/13,GDN0/13,persistencetime3/13.
   A202100%detected but directLIT01rank6,PCV02Zrank1; latter can be a real process
   response, so wrong direct-target ranking is not proof it is irrelevant. A209
  0%coverage butnotdirecteligible. No relaxed truth aliases to improve results.
8. Valve injection bounds violation averaged31.18% amongvalvecasepoints. Keep all
   cases and flags; synthetic interventions are not verified physical attacks.

## Sensible next work

Do not expand the End/mask grid on tiny AP differences. The next bounded method
question should preserve the self-history path while constraining documented
cross-channel corrections, with shuffled and matched-density controls. The neural
soft-loop prior promised in the proposal remains open; six documented D/Z pairs
are firmer than numerical block-prefix groups. Unknown mappings must remain exempt.
Normalfit, false alarms, sustained anomalycoverage and explanation ambiguity all
need separate checks. Freeze a small protocol before new training; test labels
cannot choose priors/weights. New methods on test1/test2 remain exploratory.

The new normal-only3seed diagnosis does NOT complete CATCH uncertainty or realattack
rankJaccard. Complete those only for a justified stable direction, then reserve
train4 for final normaltransfer. Still needed: neural prior evidence or documented
scope revision, final6–10page report/poster, AIGC/source disclosure, full training
package and cross-member rerun. No need to assign the four members in this chat.

Prior lessons remain: fulltrain noRevINNaN was sigmoid saturation at logit17.236
before logodds; stablepair[a,-a] preserves distribution, [a,0]does not. Nominal
finite-mask sentinel leaked attention; strict fix was a semanticcontrol, not
proofauthors'CI was broken. FullwindowRevIN shifts can leave residuals unchanged.
Window-length performance must account for parameter-count changes. Frozenfusion
and conditionalmeans/linearpriors had negative transfer results. Do not erase them.
