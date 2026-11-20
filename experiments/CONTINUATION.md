# Both SWaT extensions complete — 20 November 2026

The [joint results](swat20261118/FINAL_RESULTS.md) close the two SWaT modules previously scheduled after the HAI/synthetic round. All **15 new fits** completed. Six models used independent normal calibration; nine new label fits joined three original baselines in the four-cell implementation bridge. Both numerical audits passed. At the primary q99 setting the independent score and label models achieved mean point F1 of 0.1102 and 0.0691 on their common prefix. Under the native label protocol, strict attention raised mean point F1 by less than 0.001 under either update rule, while mean affiliation F1 declined.

The [execution ledger](swat20261118/evidence/execution-final-v1/README.md) covers 52 successful wrappers, 10 unsuccessful wrappers and one pre-start cancellation. Each A40 reached three concurrent workers; all three dedicated tsp queues drained. The [calibration archive](swat20261118/evidence/calibration-v2-results-v1/README.md) and [bridge archive](swat20261118/evidence/bridge-v2-complete/RESULTS_REVIEW.md) retain seed-level results, the original failure lineage, source identities and shared-storage checkpoint references.

# CATCH continuation — November 18 optional HAI and synthetic experiments complete

The [optional results](optional20261118/FINAL_RESULTS.md) cover **93 new fits** (63 HAI and 30 synthetic) after the [45-identity redesign](redesign20261118/FINAL_RESULTS.md). All four modules completed training, normal calibration, evaluation and independent checks. The [ledger](optional20261118/evidence/resources-v1/optional-resources-v1.json) records 328 successful jobs and two recovered pre-training validation failures. The [terminal queue snapshot](optional20261118/evidence/resources-v1/optional-terminal-v1.json) confirms that all three dedicated queues finished. At the close of that round, the two heavy SWaT modules were scheduled separately. Independent human clean-checkout replay remains a team action.

# CATCH continuation — issue 4 experimental results, 2026-11-14

The course A40 account completed the 18-fit equal-update visibility check and the 12-fit HAI target-access × controller/copy study. Test2's small positive AP interaction appeared in all three seeds. The test1 interaction changed sign. New record-specific AP, false alarm burden, coverage and report-time retrieval results are in [the issue 4 report](issue4/RESULTS.md). The 128-step reporting candidate remains exploratory. [Measured timing and data eligibility](issue4/DATA_FEASIBILITY.md) · [Course HPC evidence](issue4/evidence/slurm.psv).

# CATCH continuation — experiment archive complete, 2026-11-11

The operating-envelope, known-relation CPU pilot, cancellation development and
confirmation, CPU neural/partner follow-ups, GPU confirmation/partner diagnostic,
sign-by-size closeout, and target-visibility diagnostic are complete.
See [the experiment index](RECENT_EXPERIMENTS.md) for each protocol, reproducibility
entry point, result, and archive boundary. All positive, negative and mixed
outcomes remain; no new experiment or compute allocation is started by publication.

The target-visibility diagnostic is the latest completed round. Its paired
visible-fixed/hidden-fixed result does not uniquely explain every historical
failure; see target_visibility/RESULTS.md for the native-bridge limitation.
Source-freeze dependencies and raw numerical receipts remain byte-identical.
Course-report updates and nonessential workflow artifacts stay local; the one
report-path experiment plan required by a freeze is explicitly retained.

The records below describe earlier rounds and are historical, not current job state.

# CATCH continuation — paired repetition and inspection round complete, 2026-10-31

The user authorized the highest-value follow-up, GitHub publication, a project
progress issue and review of member issues. All own jobs in this round finished;
no required GPU computation remains. The original proposal's question is still
whether additional industrial observations become useful anomaly evidence through
CATCH's frequency-dependent channel relationships. Do not narrow the whole
project to localization or call all proposal grids completed.

Read `repeatability/RESULTS.md`, `inspection_cases/RESULTS.md` and their protocols,
job ledgers, Slurm receipts and independent automated reviews. New C3 seeds 3021
and 4021 add exactly eight fits to the old 2021 four cells. Every fit completed
12 epochs / 1152 updates; initialization, order and actual RNG are paired within
seed and differ across seeds. Four debug A40 training jobs13429340/13429341/
13429459/13429460 completed763/722/776/723s. Evaluation13429890 completed122s,
zero training/threshold updates, exact normal replay, no train4 access.

C3 TIME AP interaction is two positive / one negative seed on both records:
test1 mean +0.000224692, sample SD0.001164996; test2 +0.000654359,
SD0.000684123 (AP0–1). This does not establish a stable positive AP interaction.
Keep test1's positive coverage interaction in all seeds, mean +0.5188pp, and
unfavorable episode interaction +0.5253 per normal hour. These are differences
of differences, not absolute effects of real context. Test2 coverage is mixed;
TIME whole-event jointTop1 is1/13 in every cell. All scores/k, both records and
all denominators remain. No extra seeds or outcome-driven threshold rescue.
M6 real−zero stays single seed; this C3 study uses real−copy. Existing CATCH
reference seeds in the inspection study are different fits with the same labels.

Fixed CATCH alarms retain34/52 detected events, only2/52 available before event
end. Under those alarms, LOO fit-RMS jointTop1 is3/13 at sample t,2/13 at report q,
1/13 before event end; reportTop5 is4/13 versus CATCH6/13. These results do not
change detection or normal FPR and differ from LOO-own-alarm7/13. Earliest A102
and longest A233 were selected by metadata before analysis. All54.61h of normal
PCV02 transfer remain: LOO25.1175% FPR, CATCH2021 1.0462%, last two blocks97.59%
and100%; no recentering/channel removal. The report explains how timing and
normal model error limit otherwise useful variable recommendations.

Inspection13429343 failed8s in plotting only; original numerical evidence is
retained. Corrected source54748e3 preserves17 numerical products byte-for-byte.
Pending debug replacement13429442 was cancelled; identical CPU work completed
as13429633 on ordinary i64m512u in19s. All25 manifest products,32 named checks
and a separate independent table audit passed. This is analysis of saved
outputs, not new confirmation. Test2 labels only independently certify minute
precision, so sample-level event times are conditional on the original audited
row mapping (`hai/TEST2_ALIGNMENT_ADDENDUM.md`). Ignoring compute/transport
makes timely-event counts optimistic upper bounds.

`reports/course/` contains the editable course report, evidence-linked figures,
poster text, five-minute talk and Q&A preparation. These are AI-assisted drafts,
not student-approved deliverables. Member rewriting, actual contribution records,
independent replay and the final poster/presentation remain. The final render has 8 main pages, 1 disclosures/reference page and 6 appendix
pages (15 total), all visually checked; source, DOCX and PDF hashes are recorded. Historical
SWaT originals are now in `swat/evidence/`; no new reproduction was run to replace
missing published tables. The review of EnjiXiong's issue #1 is recorded in
`../docs/collaboration/ISSUE_1_REVIEW.md`; the overall progress issue has a saved
body in `../docs/collaboration/PROJECT_PROGRESS_ISSUE.md`. It is published at
https://github.com/LiYian2/DataMiningProject/issues/2 (body verified byte-for-byte).

Publication uses the local authenticated GitHub checkout `work/dm-publish`,
then fast-forward bundles to dm1. No GitHub credential is placed on HPC. Preserve
main history and CATCH gitlink26ca0ae/catch-runtime. All original paper results,
failed records and STOP decisions remain. No new heartbeat/chat was created.
Next priority is collaborative understanding and independent replay, followed by
fresh operating-regime/intervention evidence if a later method is proposed;
more tuning on already observed attacks is not a substitute.

The dated completed records below remain historical evidence, not live job state.

# CATCH continuation — alarm-time and normal-transfer round complete, 2026-10-28

The user asked whether the story supports an A+ ambition, authorized clearly
valuable experiments, and requested publication via local GitHub authentication.
Read triage/RESULTS.md, STORY_AND_NEXT.md, PROTOCOL.md, STREAM_PROTOCOL.md and
jobs.json. No new heartbeat or chat was created. All own compute jobs completed.

CPU13378220 failed after42s only when serializing a NumPy bool at the final
confirmation writer. Its directory/status is retained. Repair source5983f94,
freeze099c0c1: CPU13378232 completed18s,892checks including27 byte-exact products
from the failed run. All models, thresholds, perturbations and scientific gates
are unchanged. Train4 was first parsed by the original frozen16946a9 job; the
retry is not a second fresh holdout.

Initial train4 confirmation:196608 points/54.61hours,1392-tail exclusion,832
nonzero probes. Fixed LOO fit-RMS first-alarm jointHit1 rises19->69/600 versusraw;
raw/fit-RMS/GLRT/calibration-RMS all retained. But LOO normal pointFPR25.1175%
fails the <=2% condition: confirmation STOP. Fixed CATCH13378239 completed72s,
930forwards,A40,unchanged weights/RNG anchors; train4 FPR1.0462%, weak-single
coverage0.319%. LOO's26.90% coverage includes25.00% already-alarming clean
background; new coverage2.066%, so it is not a high-quality detection victory.

Existing attacks remain development:52 events,13 partial direct-target labels.
LOO fit-RMS first-alarm jointTop1 is7/13 vs raw5/13; all three old CATCH seeds
have0/13 first-alarm Top1. No causal root-source or algorithm-firstness claim.
CPU diagnosis13378334 completed12s. PCV02 contributes90.94% of LOO false-alarm
energy; the final two of eight normal blocks have97.59%/100% FPR after a small
normal valve-position change. Opposite signed biases cancel in the full mean.

A separate declared information-availability screen13378472 completed97s,A40,
5686forwards,source746bdf2. Fixed weights,2048 historical input,report128,
normal-only recalibration,common1920-point warmup. A101 is fully warmup and stays
in the52 denominator as missed. Available-before-end events rise2->25/52;
point AP falls and validation1 FPR2.6184% fails the frozen2% guard. STOP this
cadence; do not adjust thresholds/cadence or add seeds to rescue it. This later
screen treats train4 as development, not another unseen confirmation.

All93 primary manifest products were downloaded and verified locally; small
tables, manifests, two figure pairs and failure records are tracked in triage/.
Bulk artifacts live under results/triage on dm1 and outputs/catch-triage locally.
The original paper reproduction, prior STOP records and old capsules remain
unchanged. Original proposal reductions still apply. Highest-value next work is
the final report/poster, targeted human replay and members' explanation of the
evidence; no necessary new training or GPU remains in this bounded round.

Git publication uses local work/dm-publish and the user's authenticated GitHub
account. Repository: https://github.com/LiYian2/DataMiningProject.git (private).
main preserves parent history; catch-runtime preserves24 CATCH commits and the
recorded26ca0ae gitlink. A real recursive GitHub clone succeeded. No GitHub token
was copied to HPC. Source transfers to dm1 use fast-forward Git bundles. Commit
meaningful changes and push from the local publishing checkout; keep datasets,
weights, environments and bulk arrays outside Git.

The dated completed records below remain historical evidence, not live job state.

# CATCH continuation — timing and attribution round complete, 2026-10-19

The user requested broader motivated exploration, authorizing individual debug
GPU jobs <=30min and notice before long GPU use. Four bounded jobs completed;
read next19/RESULTS.md, jobs.json, receipts and the independent source/results
reviews. No necessary compute remains in this round. No heartbeat was resumed.

Timing CPU13200110: 8s, exit0:0, source3117b71. All512 probes complete;
frequency-complex candidate passes2/12 conditions and remains STOP. Train3 new
window-q95 FPR23/61; new target-shift alarms61/480 vs oldLOO108/480. This scoring
unit differs from prior point-q99 results. No rescue by candidate/threshold swap.
Fixed CATCH diagnostic13200229: A40/38s, exit0:0, sourceb130676,637forwards,
20exact normal replays, unchanged state/flags/RNG. All480 target shifts give0 new
alarms for all3scores; common shifts give2/6/5 of32. Circular seam limits physical
interpretation. No training or independent promotion gate.

Localization CPU13200120: 7s, exit0:0, source3117b71,4699checks;600 old single
cases raw501 vs GLRT/RMS581 jointHit1, all9entrance gates pass. Old680 are development.
New CPU stress13200345: 6s, exit0:0, sourcea82e2d2,832new cases/4160rows,
1679checks. New600 singles raw12 vs GLRT/RMS122 jointHit1; all7gates pass. Detection
remains148/600, mean internal coverage6.893%; conditional82.43% is not joint20.33%.
Pairs120 jointboth2: raw5, GLRT26, RMS37. Context112 have no T15 cause label;
34 detected but only19 show newly alarming points. No causal-root-source claim.
Matched-geometry GLRT can reduce to scaled residuals; actual loaded geometry is
not strictly RMS-equivalent. GLRT-specific advantage is not established. Preserve
its literal PASS and the stronger RMS control rather than promoting a new winner.

All model/geometry/scaler/threshold objects stayed fixed in the new stress.
Train1/2 normal fit and calibration, existing train3 development only; no train4
or attack labels accessed in this round. No additional seeds/loading search,
old-gate revival, graph fits or long GPU allocation follows automatically. The
new evidence supports a practical attribution baseline and a broader story about
normal adaptation, anomaly observability, internal coverage and source ambiguity.
Source was committed before each job; old archives and historical results remain
unchanged. See next19/DELIVERY.md for final Git/source recovery once written.

# CATCH continuation — user reopened bounded exploration, 2026-10-18

The user explicitly asked for further exploration that could strengthen the
course project; the previous bounded acceptance is not a proof that no useful
research remains. Preserve the completed capsule and all previous STOP gates.
Read `reopen/README.md`, `reopen/SUPPORT_PROTOCOL.md` and `reopen/jobs.json`.
The CPU-only support diagnostic13168451 completed in8s, exit0:0, with28/28 exact
checks and all four tables. See `reopen/SUPPORT_FINDINGS.md` and its receipt.
The original predictors/thresholds remain unchanged. The14-context distance
accepts99.9416% of normal train3 despite sustained PCV02 LOO bias; it does not
certify reliable prediction. Additional review flags also add workload. This is
not an attack result or a new accepted detector. No train4 or new datasets.

Conditional-error-scale full pilot now STOP: Stage1 job13168863 completed42s,
source6bebc7c, all6 normal numeric gates pass. Stage2 job13169272 completed23s,
exit0:0, source52aa0c7. Read reopen/SCALE_RESULTS.md and receipts. All3379 exact
checks pass; four arms each680 probes complete. Of12 necessary science gates,
5post-tail checks pass and7coverage/joint-localization checks fail. Candidate real
worst normal FPR0.0092% vs original0.3418%, but step512 added coverage57.72% vs
96.13%, internal57.77% vs96.51%, jointHit@1 67% vs83.5%. Coordinated directions
improve relative to original but simple constant/rolled controls do better.
No seeds, threshold changes, candidate swaps or reference GPU atlas for this
failed candidate. Three current-reference CATCH gates remain explicitly pending,
not fabricated; known necessary failures already decide STOP.

The user-requested debug A40 graph screen13173933 completed in61s, exit0:0,
sourcea52ddfd, gpu3-9. Read reopen/GRAPH_RESULTS.md and receipt. All358 forwards,
256cases/1024target-responses complete; reference replay,24 closure and6 uninstall
checks are exact. All four scientific entrance cells fail:0/256 ratio>=0.10 each,
overall median0.0047244,maximum0.054687. Effects are small but nonzero; all doses
are nonzero. Closure proves implementation isolation, not semantic/utility gains.
STOP: no graph fits or new GPU run for this failed entrance. Original protocol,
freeze and results remain unchanged; debug execution addendum records permission.
CPU saved-prediction diagnostic13174440 also completed in9s, exit0:0,
source981942f. All3840 full-target rows complete; original1024 CSV is byte-exact.
Full-window same/opposite means0.008504/0.008296; two commands favor same-group,
two opposite-group. All full responses positive, max0.098719; keep segment
exceptions (one unknown pre and five same-group post rows exceed0.10).
Read reopen/GRAPH_RESPONSE_RESULTS.md. Explicitly post hoc, no new gate,
raw-data access, model execution or GPU allocation. No further compute remains
for these candidates; do not retune or re-run. This is not a proof that no other
well-motivated project exploration could ever help.

Three existing review agents reconsidered scientific value, conditional support
and actual structural interventions. The graph GPU screen was subsequently
explicitly authorized in debug by the user; the CPU follow-up requires no GPU.
Check existing outputs and jobs before any submission; do not repeat either run.
No recurring automation has been resumed. Commit source before jobs and actual
findings afterward; old completion/source packages stay immutable.

The dated completed round below remains an accepted historical deliverable.
Its STOP NEW GPU advice applied to that scope and is superseded only by the
user's new exploration request, not by retuning old failed candidate gates.

# CATCH continuation — research and technical delivery complete

Updated 2026-10-17 after all actual results, portable replay and local restoration.
Read `completion/DELIVERY.md`, `DELIVERY_VERIFICATION.json`,
`reviews/completion-final-acceptance.md` and `reviews/completion-portable-results-audit.md`.
The bounded research and technical evidence package have passed independent acceptance.
No further GPU research, training, inference or CPU replay is necessary. Do not submit
new grids, reopen failed gates, access train4, or restart the paused heartbeat.
The A40 container is no longer needed for this approved research round; no resource
was destroyed or released by the agent. No need to restore its disconnected endpoint.

Actual closure: CLEAN13144565 has314 unique exact checks; raw-attack13146068 has
4normal/2label/16reference exact checks and four byte-exact CSVs. Package13146283
completed in73s and portable13146376 in23s, both exit0:0. All41 portable outputs are
byte-exact; the3,010-file capsule is unchanged. Local download size/SHA and bundled
verifier pass. Both Git bundles were actually restored: parentf3d1d73, CATCH26ca0ae;
parent gitlink, clean worktrees and158 source hashes agree. Final queue check is empty.

The immutable capsule is `results/completion-package-v1/catch-completion.tar.gz`
on dm1 and `outputs/catch-completion/catch-completion.tar.gz` locally. Its source
snapshot is f3d1d73; this final delivery documentation and acceptance are later
companion records, not silently inserted into that archive. Do not change the capsule.
Git source/history and recovery details are in `completion/DELIVERY.md`.

Scientific closure preserves the negative LP main gate (8pass/8fail), small and
heterogeneous M6 effects, semantic uncertainty, old P4/DC/SI4 failures, and bounded
positive CATCH/LOO tradeoffs. No improved detector or algorithm-firstness claim.
Original proposal reductions remain in `REQUIREMENTS_EVIDENCE.md`: neither all
input grids/variant seeds/SWaT mechanisms nor valid4096 results were completed.
Report/poster/Q&A, member understanding/reruns, contribution and AIGC disclosure
remain human course deliverables. No A+ guarantee. Do not conflate these with
uncompleted GPU experiments. Formal report main text is6–10pages.

The dated notes below preserve the pre-delivery investigation and older rounds.
Their pending-status phrases are historical and superseded by the verified closure
above; frozen protocols and failed results remain unchanged.

## Completion-round notes before final delivery

### CATCH continuation — whole-project audit snapshot

Updated2026-10-17. All three missing mask fits completed in ordinary
A40 Slurm job13144453: shared-zero, independent-zero, independent-real each
12epochs/1152updates. Transfer preflight exactly replayed all old anchors;
trained independent-forward replacements are exact on the fixed checked window.
Evaluation is frozen atd339f11, with all three checkpoints and all score forms.

Soft-loop no-update preflight13144554 completed in17.21s. Output/RNG/anchor replay
are exact, blocked attention mass0, finite nonzero gradients. Pooled gradient
ratio0.1 gives main lambda0.00030057065500668816, weak one tenth. The77-source
family freeze was committed atd07f1a3 before scheduling. The complete family now
has a scientifically negative STOP, with eight passing and eight failing gates.

Clean raw CATCH/PCA/IF rerun13144565 completed in389s, exit0:0. From the six
raw normal CSVs, all314 unique comparisons are exact, including selected CATCH
tensor state,12-epoch training history,45 residual/score arrays and7 thresholds.
Full training1152updates; selected epoch11/1056updates. Independent review PASS:
completion/reviews/clean-run-results-audit.md. Scope is fixed-T15/full15-loss R50
normal scoring in the disclosed existing environment, not all tables or new OS.

Mask attack scoring/summary13144728 completed in54s, exit0:0, source d339f11;
all3new cells ×3score forms,24prediction files saved before labels,12exact normal
replay checks. Six main cells and two copy controls are in mask-summary-v1;
independent results review PASS. See completion/MASK_FINDINGS.md: effects are
small and heterogeneous; A212 gains only1/128 alarmed points, also in copy3.
No M6 seed extension or superiority claim is warranted. Soft-loop family13144730
completed14:03:28–14:28:25CST,1497s,exit0:0. Four mandatory fits and unchanged
reference completed; generic1 matched on the first attempt, actual pooled gap
2.912813062e-6. All normal FPR/MSE guards pass, but all six interior-gain and two
post128 guards fail. Physical512 interior193/107520=0.1795%;128 interior0.
The expected-density intervention is small (−0.0196944 percentage points), so
this is a bounded negative result, not evidence that physical knowledge is useless.
Independent scientific audit PASS; do not add seeds/strengths to rescue it.

CPU saved-prediction metric replay13145746 COMPLETED in25s, source dd2134a:
all four metric CSVs and label audit are byte-exact; no models, fit or threshold
changes. A second execution from the portable capsule is still required. Fresh-R50 raw-attack verification13146068 also COMPLETED in25s, source e276a7a:
4normal replays,2raw-label prefix hashes and16reference checks exact; all four
CSV tables byte-exact. It extends the successful fresh normal run using the
existing raw test prefixes and frozen rules, not a new holdout or training.
Final packaging, portable CPU replay and whole-project completion review remain
necessary. Do not mark the goal complete from empty queues or failed candidates.

The original8CPU/A40 containerb1ceecf898a3 disconnected after preflight39.
A stale login-node reverse loop briefly mapped ssh docker to mgmt-6; three
verified self-loop processes were stopped, no SSH key/config changes. Port32222
then refused connection; user was asked to restore its endpoint. Never train on
a login node or confuse its empty tsp queue with the old container. Current work
uses the previously authorized ordinary Slurm queues on dm1. If the container
returns, first verify hostname/resources and inspect Slurm to avoid duplicates.

The35-item semantic audit13144448 is complete, independently checked. See
completion/SEMANTIC_FINDINGS.md: one predeclared temperature mapping alternative
matches normal readings much better; ten constant pairs cannot identify slope
or lag. No input mapping or prior grouping was changed from these outcomes.
Current contracts, proposal coverage and prior-art claim limits are in
completion/{EXPERIMENT_CONTRACTS,REQUIREMENTS_EVIDENCE,NOVELTY_AND_CLAIMS}.md.
These remain working documents with the pending outcomes explicitly uncompleted.

New explicit persistent user goal: continue necessary research
until the parent AND independent subagents approve that no further allocated A40
exploration is needed, with novelty, sufficient work, coherent complete evidence
and practical meaning. Previous pilot STOP decisions remain intact; they do not
prove whole-project completion. Its use remains authorized when connectivity is
restored and actual GPU/CPU resources have been verified.

Independent audit: `completion/reviews/completion-scope-audit.md`. Required next
work: (1)35-item semantic status ledger; (2)three missing full fits completing the
3mask×2input minimum, exact compatible anchors reused; (3)bounded CATCH soft-loop
prior with documented groups/exemptions, shuffled and density-matched sparsity
controls and one second strength; (4)clean raw→prepare→fullCATCH/PCA/IF→score rerun;
(5)unified claim/contracts/novelty evidence and final independent completion audit.
Methods and gates must be frozen before results; preserve all historical evidence.
Train4 stays unread, failed state11/path/DC candidates are not revived. Current heavy work uses ordinary Slurm queues on dm1 while the container is
disconnected. If restored, verified dm1→docker can use tsp with one2-slotGPU
job plus at most1-slotCPU work,4threads each,total8CPU; check Slurm first. Check queue and `completion/jobs.json` before action.

This is meaningful new work, not a resumed heartbeat; old automation stays paused.
The active thread goal must not be marked complete merely because queues are empty
or a negative pilot has stopped. Final course report/poster/Q&A and member review
are separate deliverables; formal guide requires6–10pages of main text excluding
references/disclosures/appendices. No automatic claim of algorithmic firstness.

The following sections preserve the completed earlier rounds:

# CATCH continuation — completed state × identity pilot

Updated: 2026-10-17. The user approved a bounded normal-only A40 round.
All four matched cells and analyses have completed; candidate11 failed its frozen
promotion gate (8 of19 conditions pass,11 fail). STOP_FIXED_PILOT_FAILED. Do not
submit additional seeds, switch candidate, tune thresholds or access attack/train4.
The old path/DC stop decisions remain unchanged. The heartbeat remains paused.

Read `state_identity/RESULTS.md`, `STORY_UPDATE.md`, `DELIVERY_PLAN.md` and
`reviews/state_identity-results-audit.md`. Main source was committed before jobs
at98f87ae; source/data freeze is `state_identity/FREEZE.json`. Job registry is
`state_identity/jobs.json`; check actual tsp states before action. Jobs27–36 cover
preflight, four full fits, analyses/figures and a32-forward fixed-weight use audit.
No scientific GPU work remains necessary. Packaging/verification are tracked
separately. Use dm1→docker, never heavy analysis on the login node. No new chat,
automation or goal was created for this round.

Key findings: cell11 train3 MSE1.14182→0.75421 (33.95% gain) relative to new00,
but validation1/2 FPR3.381%/2.527% exceed2%; step512/ramp512 new coverage is only
4.727%/16.133%, interior4.059%/21.737%. All15 targets and four backgrounds have
lower long-shape coverage than00. State has a conditional DC benefit with ID on;
overall11–00 prediction gain is mostly AC, and interaction is not consistent
across periods. Disabling trained state/ID changes outputs (RMS.825/.716), so
functional use is established on the four fixed windows, not detection benefit
or causal importance. Train3 PCV02 residual bias is not an established cause of
validation-period false alarms. Do not replace coverage with hit rate.

Four fits each completed12 epochs/1152 updates with matched initialization,
order/RNG and386,735,936 instantiated parameters; best epochs1/12/11/12 are not
convergence proof. All direct-target replacement/replay/integrity checks passed.
New00 contains a common learned token and differs from the historical reference.
Only one training seed and four reused backgrounds; no significance claim.

Remote results: `~/dm/results/state_identity/`. Evidence package target:
`~/dm/results/state-identity-package-v1/a40-state-identity.tar.gz`; local target:
`/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-state-identity/`.
The package records Git history, code, tables, normal arrays, diagnostics and
figures. Four large weights remain remote with recorded hashes; training arrays
are in earlier artifacts. Packaging37 and isolated replay38 have completed. Local archive size118309095
and SHA2563542951f7f39a981d36211778878c8676e5a90913aba2d17649820457eb67ce9
match; all823 files/136924207 bytes passed local verification. Both Git bundles
restore successfully. Independent saved-array replay reproduced28 tables/docs
and5 PNG figures byte-for-byte, without training arrays or model forward calls.
This is not a raw-data training rerun. See `state_identity/DELIVERY.md` and the
verification JSON files. Every meaningful milestone must remain committed.

Next priority is a minimal readable raw→prepare→train→score workflow and a clean
independent rerun, then the6–10page report, poster and Q&A. The original broad
proposal is not fully complete: input×mask grid,35-point semantic certification,
CATCH-specific soft-loop sensitivities and fullSWaT mechanism replication remain
outside completed scope. Explain the justified narrowed scope. See DELIVERY_PLAN.
The story now spans information utility, target-excluding interfaces, calibration
transfer, sustained response and partial-target retrieval. Do not inflate it into
a universal algorithmic breakthrough or promised course grade.

The following section preserves the completed previous round:

# CATCH continuation — completed A40 round

Updated: 2026-10-17 02:35 CST

## Execution and current status

Git workflow correction on 2026-10-17: the user explicitly requires commits after
meaningful progress. Both dm and dm1 root repositories had no commits; CATCH's
official history was intact. The original staged snapshot is now root commit
`7892db1`, and existing CATCH runtime changes are commit `26ca0ae` on `dm-runtime`.
The accumulated research is recorded in the following root commit. Read
`AGENTS.md` and `experiments/GIT_WORKFLOW.md`: commit frozen code/protocol before
new jobs, then commit results documentation and ledgers after each milestone.
Use `git log` for the current head. Git bundles and pre-change metadata are stored
at the path in `results/git-recovery-latest.json`. The completed A40 evidence
archives remain immutable and predate this Git correction.

The user allocated an 8-CPU A40 container accessed with `ssh dm1` then `ssh docker`.
The container and dm1 share `/hpc2hdd/home/aiaa3111_l02_011/dm`.
Use `/home/leo/.ssh/config`. The old dm account is exhausted; do not use it for
new jobs. The user's container allocation supersedes Slurm-only scheduling for
this round. Never train or perform heavy analysis on the dm1 login node.

Container: `b1ceecf898a3`; cgroup CPU quota: 8; memory: 104857600000 bytes;
GPU: A40, 49140 MiB. Python 3.13.16, Torch 2.13.0+cu126. A single full CATCH job
measured 99–100% GPU use, about 270 W, 7.74 GB allocated / 9.84 GB reserved, and
0.274 seconds per update. After the initial one-slot measurement job, tsp capacity
was 3, with GPU jobs taking 2 slots and CPU jobs 1; each process had 4 threads.

All 26 scientific jobs (tsp IDs 0–25) and packaging job 26 completed with exit 0.
The final queue snapshot has `run=0/3`. Eleven full fits used 4074.64 seconds of
summed tsp wall time: three ordinary references, four target-path cells and four
context × relationship cells. Each fit ran 12 epochs / 1152 updates. No remaining
scientific jobs are necessary for this round. Do not resubmit existing outputs.

Current registry: `experiments/evidence_paths/jobs.json` (packaging is a separate
field, not a scientific job). Frozen source and protocols are under
`experiments/evidence_paths/`. Existing catch heartbeat remains paused; this round
did not create a new chat, automation or goal. No further seed grid is justified
by the completed findings below.

## Verified local and remote evidence

Local bundle: `/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-evidence-paths/`.
Start with README.md, RESULTS.md, CLAIMS_AND_EVIDENCE.md and PROPOSAL_COVERAGE.md.
STORY.md sets the argument and prior-art boundaries; REPRODUCE.md distinguishes
integrity checks, table replay, model evaluation and raw-data retraining.

Remote canonical scientific results: `~/dm/results/evidence_paths/`.
Remote data archive: `~/dm/results/evidence-paths-package-v1/a40-evidence-paths.tar.gz`.
The companion `a40-evidence-paths-review.tar.gz` in the same directory contains
final readable reports, plots and the final manifest. Extract both archives into
one directory to reconstruct the local evidence bundle.
Archive bytes: 1141845903.
Archive SHA256: 1e1afaea598a5ae62f81d0b890deb86fd151bf8f26276b6ee990a89199bdd5b4.
The archive was downloaded, verified and extracted. All 4185 included files
(1578034000 bytes) passed local SHA256/size checks; 26 output status files and
complete reference/factorial/inference event tables were checked. Local table
and figure regeneration succeeded. Final document hashes are separate from the
immutable source inventory. `tsp-completed.txt` supersedes the older in-package
`tsp-final.txt`, captured while packaging was running.

Eleven neural checkpoints remain remote, about 1.55 GB each; none was overwritten
or downloaded in this bundle. Their hashes were copied from completed training
manifests, not rehashed during packaging. Historical prepared fixtures are
included only as declared; this is not an independent clean raw-data rerun.

## Scientific conclusions and stopping decisions

1. The fixed extra-three-context Ridge screen improves TIT01 MSE by 42–75% across
   five normal periods, but train3 FPR rises from 0.28% to 2.60%. Exact anchor replay
   and source attribution show return-tank temperature alone gives 41–71% benefit;
   pressure alone gives 0.04–3.04%. Low predictability of a source did not imply
   target relevance. This CPU screen refits scales after dropping 2048 rows per
   period; it is not a pure architecture comparison with ordinary CATCH/LOO29.
2. Ordinary CATCH references 2021/3021/4021 completed with exact normal replay and
   full observed-attack scoring. Time AP means are 0.349/0.314, event coverage
   48.6%/30.0%. On 13 partially covered direct-target events, top1 seed agreement
   averages 94.87%, yet joint detected/top1 success is 1/13 for time, 2/13 for
   frequency. Best epochs 11/12/11 are near the budget boundary, not convergence
   proof. Frequency scoring is separate from frequency-specific relationships.
3. Matching-scale LOO29 Ridge has 435 parameters, test1/test2 AP 0.662/0.286 and
   coverage 28.2%/11.1%. Eleven events are detected by every CATCH time seed and
   missed by Ridge, with substantial internal coverage. Neither dominates all
   useful criteria. No attack-selected fusion was fitted.
4. Four content/statistics path cells completed. Hidden-fixed train3 FPR 0.768%
   passes the 2% gate, but its long-step/ramp coverage gains of 15.17/16.31 pp fail
   the frozen 20 pp requirement. STOP this candidate family. It uses selected-
   target loss and 15 input-window equivalents at inference, not measured 15× wall
   time. Added normal MSE is almost entirely window-mean error. Other-channel
   levels are removed by RevIN; hidden zero queries have zero raw mask logits and
   no explicit identity token. These interface limitations are consistent with
   failure, not a unique causal explanation or a theorem against all masking.
5. The real3/copy3 × frequency/shared factorial completed all four matched fits,
   replays, 240 fixed step probes per cell and all observed-attack comparisons.
   Largest absolute AP interaction: 0.001274. Time coverage interaction: +0.656 pp
   on test1, −0.094 pp on test2. Every real/copy event-hit pair is identical across
   all 52 events at each mask/score; all aggregate partial-direct retrieval
   contrasts are zero. A subagent independently recomputed all 60 detection
   contrasts. No useful candidate is promoted. One seed cannot prove equivalence
   or zero effect; reference seed SD is not factorial uncertainty.
6. Fixed-checkpoint inference bases 2021/3021/4021 preserve the original threshold.
   Reference-stream outputs exactly replay. Time test2 AP ranges 0.31842–0.31888;
   top1 agreement is 100% on all 13 partial-direct events for all score forms.
   This is conditional inference sensitivity, not additional training seeds,
   ensemble results or population uncertainty. On all 52 events, time top1 does
   change for one event; do not generalize the 13-event statement to all 52.
7. The no-new-fit CATCH-shape + LOO-mean readout passes AC-MSE improvement checks,
   but train3 FPR 7.726% fails its 2% gate. STOP before atlas/attack scoring. The
   mean source alone excludes the target; the CATCH shape still uses it. Threshold
   crossing diagnostics preserve all original choices and signed conditional
   DC/AC cross terms. PCV02 accounts for 90.59% of residual energy on added alarms.
8. Raw-unit audit of all 15 targets places PCV02 in context: train3 average valve
   position 11.686%, fit average 11.925%, and the entire train3 range lies below
   fit minimum. LOO mean overprediction is 0.297 percentage points versus fit SD
   0.123 points; ordinary CATCH mean bias is nearly zero. Following normal levels
   has value, while the same path can reconstruct a suspect level. These are
   approximate inverse-float32 values, not a known physical cause of the shift.

## Claims, unresolved delivery, and future work

All new attack evaluations use already-observed recordings and are exploratory.
Normal train3 is development data, not an untouched confirmation set. Train4
remains unread. Only 13 of 52 events have partially covered direct target labels;
none has complete root-cause truth in the 15-target task. Preserve all misses and
within-event coverage. Digital probes are not physically certified attacks.

The defensible contribution is a controlled industrial study separating target-
relevant information, response preservation, normal transfer and retrieval
reliability. It includes CATCH strengths and rigorous negative results. No new
superior detector was established. Prior art includes Noise2Self, DDMT, RevIN-
related work, Dish-TS, SAN and FAN; source access limits and links are in reviews.
Do not claim first masking, statistics prediction, DC/AC decomposition or causal
localization. Do not promise a course grade.

The original proposal is not literally complete. Its broad input × mask grid,
all 35 semantic correspondence certifications, CATCH-specific soft-loop prior
and full SWaT counterpart remain undone and should be explicitly scoped down.
The formal 6–10-page report, poster/Q&A, accurate source/AI disclosure, a clean
raw → preparation → training → scoring entry point and independent cross-member
rerun are still separate deliverables. The audit contains an 8.5-page report
outline. Packaging and precise score replay do not replace these tasks.

The most motivated future method question is an explicit normal-state model
plus a target-excluding prediction path with retained level information and
explicit target identity. It is not yet implemented or validated. It needs a new
frozen hypothesis and matched controls before consuming train4 or more compute;
do not silently reopen failed gates, delete PCV02, tune on attack labels or expand
to unrelated datasets/models. No further experiments are pending in this round.

Earlier official reproduction, numerical failures, SWaT/PCA/Isolation Forest and
relations/dynamics/observability bundles remain intact. Historical continuation
is in `CONTINUATION.before-a40-information-paths.md`; prior coverage is in
`context/PROPOSAL_COVERAGE.before-a40.md`. Three user-authorized subagents completed
audits in local `work/reviews/a40-*.md`; this is not a human independent rerun.
