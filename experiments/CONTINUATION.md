# CATCH continuation — state × identity pilot in preparation

Updated: 2026-10-17. The user approved one bounded normal-only A40 follow-up.
Read `state_identity/PROTOCOL.md` and its frozen `FREEZE.json` before acting.
New results live in `results/state_identity/`; old evidence_paths results and
archives remain immutable. Cell11 is the sole prospective promotion candidate;
all four matched cells will be reported. No attack/train4 access. Source/protocol
must be committed before preflight, followed by committed job and result records.
Use the authorized dm1→docker allocation, tsp3 with one2-slot GPU job at a time.
The old heartbeat remains paused. See `state_identity/jobs.json` when submitted.

The following section records the completed previous round, not the new queue:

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
