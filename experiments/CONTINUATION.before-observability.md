# CATCH authorized continuation — self/cross round complete, 2026-10-16

The user asked: 那继续研究. This bounded research round is complete; the whole
proposal/final submission is NOT complete. No grade or first-method novelty claim.

## Read first

- experiments/dynamics/RESULTS.md, PROTOCOL.md, MECHANISM_NOTES.md
- dynamics/SEED_PROTOCOL.md, BASELINE_ADDENDUM.md, SIMPLE_DUAL_PROTOCOL.md
- context/PROPOSAL_COVERAGE.md and jobs.json
- actual dm1 squeue/sacct/results before any new submission
- CONTINUATION.before-self-cross.md and relations/RESULTS.md for previous evidence

Remote: dm1 only via /home/leo/.ssh/config, ~/dm. dm remains exhausted history.
All training/heavy analysis ordinary Slurm i64m1tga800u or i64m512u. No priority
changes, new datasets, large grids, new chats or team assignments. Existing catch
heartbeat is still PAUSED; no background follow-up was newly scheduled.

Both HAI attacks were observed previously. No attack data/labels or train4 were
read in this round. Normal train1/2/3 are development data. Train4 stays reserved
for normal transfer after method freeze; it cannot confirm attack detection.

## Seven ended jobs, final queue empty

13120495 FAILED33s before any training: exact historical self replay failed.
13120547 COMPLETED15s GPU: isolated requires_grad flag trigger, no training.
13120585 COMPLETED175s GPU: four small neural branches + mechanism probes.
13120792 COMPLETED25s CPU: normal channel/threshold/raw D/Z decomposition.
13121262 COMPLETED779s GPU: six additional contextual fits, two new branch seeds.
13121316 COMPLETED30s CPU: frozen PCA/IF same interventions, exact old replay.
13121353 COMPLETED24s GPU: frozen self+PCA same-rule fusion, no training.
Total1081s=18m01 allocation elapsed: GPU1026s,CPU55s, including failure33s.
Not a cash cost, queue time or pure training runtime. No required job remains.

## Locations

Source remote experiments/dynamics; results remote results/dynamics; summary
figures/tables results/dynamics/summary. Local source mirror:
/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/dynamics.
Local readable bundle /home/leo/Documents/Codex/2026-10-11/wo/outputs/dynamics-extension.
It contains all pilot normal arrays, every case table, small checkpoints, source,
logs, reference self/PCA/scaler and environment. Extra-seed large residual/score
arrays remain remote; their metrics/checkpoints/logs are local. No Git index or
old official result was overwritten. Parent Git is still previously unborn as
last verified in prior round; no new commit was claimed here.

## Frozen design

Same15targets and fit-only scaler; fit train1+2 each0:196608, val198656:231424,
cal233472:266240,2048gaps. Causal5point history; no record crossing;393206examples
per epoch. SelfOnlyGDN2021 reuses the prior4161parameter checkpoint. Frozen via
inference_mode/no optimizer/state hash, keeping historical requires_grad flags.
Changing those flags toFalse alone changes arithmetic up to1.90735e-6; original
flags give exact0 on all5periods. Source/checkpoint hashes matched. No tolerance
relaxation; failure and diagnostic preserved. Exact kernel not identified.

New context branch reads14existingcontext histories, no target histories/current
inputs/extraEnd. Two readouts: absolute target g(context) and correction d(context).
Same9546trainable parameters and15360updates perfit, zero-initial correction.
Dense14edges; sparse/physical/shuffled exactly3activeedges/target. Physicalpositive
anchor only6documentedD/Z pairs, lambda.1; shuffledcyclicone; unknown9rows exempt.
This is not a certified full loop partition or CATCH's neural soft-loop prior.

Scores:self,corrected,cross andmax(self/qself,cross/qcross),q poolednormalvalidation99;
final thresholds poolednormalcalibration99,strict>. Allbranches use fixedrules.
No model/threshold is chosen on train3/interventions/attacklabels.
720targetshifts permodel:8fixedwindows*15targets*2signs*3durations8/128/512, +/-3fitSD.
Out-of-valve-bound flags retained.288semanticcases:6pairs*8windows*2signs*3types,
positiononly/commandonly/coordinated, same capped<=1pp rawshift, allD/Z rangevalid.
Rangevalid is not full plant feasibility; cases are dependent, not trials for CI.

## Main evidence

1. Preserving self and adding correction improves normal prediction but scarcely
fixes sustained anomalies. Seed2021physical corrected train3MSE.001743vs self.001983;
128newcoverage3.06%vs2.90%, interior afterfirst5points1.43%. Event/jointHit1=100%
still hides sparse coverage. Algebra y-s(history)-d(context) stays unchanged under
constanttargettranslation if self is translationequivariant and contextunchanged.
This premise is exact for persistence, only empirically approximate here.

2. Seed2021cross FPR dense13.81%,sparse6.48%,physical69.64%,shuffled5.06%.
Physicalcross85.81%train3errorenergy isPCV02Z,98.56%ofitsMSE isbias. Meanprediction
12.040262% vs actual11.685930%; normalD~12%,trackingdifference-.314070pp. Removing
PCV02's score term whileholding15denominator/thresholdfixed changesFPR69.64to.0536%:
posthoc attributiondiagnostic only, never a proposed channel-dropping detector.
Correct D/Z correspondence is not a stable sufficient conditional model; no
hardwarefault inferred. Attentionweight.98 is not proof98%functional influence.

3. Only shuffleddual passed the initial loose FPR<=2% and >=10ppcoveragegain gate.
Dual is equivalent to two changed effective componentthresholds. Seed2021shuffled
cross threshold1.081912vs standalone.889364 (+21.65%); selfthreshold+15.08%.
This algebra matches allnormalpoints; do not credit calibration effects to physics.

4. Added contextual seeds3021/4021 reuse SAMEself2021 to isolate newbranch variance;
NOT end-to-end3seeds. physicalcrossFPR69.64/12.41/11.00% allfail2%gate. sparsecross
6.48/3.35/65.41% reverses ranking. shuffleddual128newcoverage77.65/62.41/18.69%,
normalFPR1.417/1.253/.736%; allpass loosegate buteffectsizeunstable. Coverage
52.92+-30.60%mean/sampleSD;FPR1.135+-.355%. Same-data initialization SD,notdataCI.
Somebestepochs10,notuniversalconvergence. GraphJaccard andsynthetictop1agreement
are distinct; no realattackrankingJaccard was completed in this round.

5. Frozen PCA/IF exact10normalcomponent replays and240old128cases/model. PCA normal
FPR.2161%,8/128/512newcoverage82.60/81.71/81.83%,128jointHit1=66.67%. IF FPR.1113%
but128coverage.049%,noinventedattribution. Same-rule no-training self+PCA FPR.5107%,
128coverage75.58%,jointHit1=95%; partiallocalizationgain hasdetectioncost. It shows
somecomplementarity needs no learnedcontextgraph, not an operationalbestmodel.

6. Semantic shuffles are not fault truth. Forseed2021shuffleddual,PCV02positiononly
newcoverage99.71%, commandonly98.93%, coordinated56.05%; other5pairs mostlyweak.
A healthyposition can be scored duebadcommand; no causalrootclaim. InidealZ=D,
Z+c andD-c produceidenticalresidual; common+c cancels. SimplePCA/self cannotsee
commandonlychanges, anobservationboundary,notproofcommandanomaliesunimportant.

## Decision and next work

Stop expanding this lambda/topk family; do not search more seeds/permutations to
rescue it. No new realattack evaluation or train4 use is justified by these results.
Keep PCA as a required simple baseline, and retain every negative/control outcome.
If usercontinues methodresearch, firstfreeze ONEsmall contrast on relationship
confidence/normalcontextsupport or weakerprior, including matchedshuffledcontrol;
not a broadhyperparametergrid. Adaptivebiasremoval can absorb persistentattacks,
so falsealarms andinteriorcoverage must remainjoint checks. A declaredgatepassing
is not proof of stable utility or novelty.

Still open fromproposal: CATCH-specificsoftloop experiment or explicitscoperevision,
CATCH/end-to-enduncertainty andrealattackrankingstability, final6–10pagereport/poster,
AIGC/source disclosure, cohesivefulltrainingpackage andcross-memberrerun. Current
scientificstory separates normalfit, abnormalobservability, normaltransfer and
attributionambiguity. These elementaryidentities/designpatterns have prior art;
controlled paired evidence is the contribution sofar, not a newSOTAclaim.
