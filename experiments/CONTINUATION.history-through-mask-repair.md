# Authorized continuation

The user approved following the research sequence and investigating interesting,
bounded side questions, aiming for A+ quality. No team work allocation is needed.
Prioritize reliable evidence, readable scientific code, necessary checks only,
and an honest, cohesive research story. Do not treat the desired grade as a reason
to hide negative results, overclaim novelty, or tune using held-out test labels.

## Active execution host: dm1 (user-authorized migration)

The user explicitly switched new work to SSH alias dm1 because dm has no remaining
funds. Use /home/leo/.ssh/config; repository is
/hpc2hdd/home/aiaa3111_l02_011/dm. Existing environment, code and results have been
synchronized by the user. The old dm quota blocker below is HISTORICAL and must
not block work on dm1. Do not submit further jobs to dm.

Migration verification: Python and five core package versions match the original;
run.py, provenance.py, controls.py and first_nonfinite.py hashes match the local
reviewed code. Official commit is unchanged. dm1's existing dataset-directory
provenance snapshot verifies 2214 files; use
.cache/provenance/norevin-diagnostic-dm1-datasetdir.json, not the older v2 snapshot.
Historical artifact paths inside manifests remain historical; runtime paths derive
from the current repository root. No completed experiment is being rerun.

Diagnostic v2 13005713 has finished with the expected captured mask failure; see
latest evidence section below. It was submitted on ordinary i64m1tga800u queue,
1 GPU, 4 CPUs, 48 GB, 4-hour cap. Output:
results/swat/full/catch-score-norevin-diagnostic-v2-2021.
Inspect logs/first-nonfinite-13005713.{out,err} and status/first_nonfinite artifacts
before taking further steps. Preserve captured failure; this diagnostic may end
FAILED intentionally when the first nonfinite value is saved. Do not confuse
captured scientific failure with successful completion or a launcher failure.

## First stage currently in progress

- SWaT window 4096: job 12998205_2 cancelled after NaN was discovered in epoch 2.
  Invalid for performance comparison. Epoch-1 checkpoint is preserved.
- Window 1024 complete, worse AP/F1 than 2048 on the same 446464 points, seed 2021.
- Full control summary 12998225 completed and explicitly reports the two invalid runs.
- HAI three-model pilot: 13003199 COMPLETED in 21m56s; all three models have valid scores.
- HAI CPU-only baseline preview: 13003656 completed, same frozen data/protocol, output
  results/hai/pilot-baselines-2021. Full GPU pilot may recompute these cheap baselines.
- NaN capture check 13003237 passed. Full diagnosis 13003230 FAILED before training
  because git was unavailable on the compute node. Original failed artifacts retained.
  Provenance handling is fixed. v2 job 13005713 is now submitted on dm1.
  The earlier rejection on dm is historical; see active host instructions above.
- Window/constant-signal audit: CPU job 13003668 completed, output results/swat/window-state-audit.

Actual status must always be rechecked; these are job identities, not promises of
completion. Use experiments/next_round_jobs.json and Slurm. Do not submit duplicates.

## Interesting bounded question

Longest SWaT label run shows several channels with a sustained level displacement
but accurate reconstruction and a near-zero score in its middle. Check per-window
constancy, train-constant versus newly constant channels, and complete-row repeats.
A plant operating state, an attack consequence, and a logger freeze are different
explanations; processed SWaT lacks original timestamps/attack IDs, so do not assign
provenance that cannot be verified. The audit is descriptive and never relabels data.

## NaN workflow

The actual upstream mask generator fails for a finite activation of 20: float32
sigmoid rounds to 1, log-odds becomes infinite and sampling yields NaN. The direct
logit formulation passed a component stress test. This has NOT yet identified the
first failure in full no-RevIN training. First replay the captured failure. Only
then apply a targeted numerical repair, retain a matched baseline, and test a
bounded run. Preserve original reproduction results and failed artifacts.

## Next stages

After stage-one evidence is available, implement the small CPU experiment in
experiments/fusion/PROTOCOL.md and report every candidate. Do not skip the CATCH+PCA
comparator. HAI needs more normal calibration windows before state-score fusion.
A useful direction then gets a bounded three-seed comparison and normal-regime
coverage check, followed by frozen HAI test2 evaluation. No broad test-set search.

Use only normal Slurm queues; never run training on login nodes. Avoid launching
large speculative grids. Monitor failures promptly, stop non-finite training,
and save the first failure before modifying code. Keep resource/runtime records.

## New completed evidence

HAI pilot seed 2021, 53248 points with 2981 positives: PCA AP 0.35958, ROC-AUC
0.87107, F1 0.08821, normal FPR 0.000199; IF AP 0.21645, ROC-AUC 0.77396,
F1 0.04469, normal FPR 0.000756. CATCH AP 0.20146, ROC-AUC 0.74964,
F1 0.16330, normal FPR 0.013866, 3/14 label runs hit. Higher CATCH F1 comes
with higher false alarms and does not establish overall superiority. Baseline
normal-only thresholds are more conservative on test normals than nominal 1%;
investigate normal regime coverage before formal HAI conclusions. Do not
retune using test labels. Preserve this fixed small pilot result.

SWaT longest event contains 16 complete 2048-point windows. Median constant
channels is 32/51 (21 beyond the 11 fit-constant channels), versus 18/51 (7 beyond
fit-constant) in fully normal test windows. Median mean absolute standardized
level is 4.767 versus 0.611, yet median CATCH window score is 1.94e-5 versus
0.003241, about 167 times lower. Complete-row equality lasts at most 3 samples
in the evaluated test prefix; no evidence of a prolonged all-channel logger
freeze. This does not exclude partial acquisition faults or verify attack identity.

For affine=0, subtract_last=0 and score_lambda=0, the code implies a useful exact
property: adding a constant vector c to every time step of a window leaves its
RevIN-normalized input unchanged; with matched stochastic masks, reconstruction
shifts by c and reconstruction error is unchanged. This explains the synthetic
probe, but connecting it causally to real attacks still requires the controlled
experiments. It is not a novelty claim. Window variance also scales the residual
after denormalization, making low-variation windows worth auditing.

Hourly continuation automation `catch` is active in the current thread. Keep
updates quiet when nothing actionable changes.

## 2026-10-13 12:22 UTC heartbeat: second numerical failure

Window-4096 training also developed NaN with RevIN ENABLED. First logged NaN is
epoch 2 iteration 800; heartbeat found it at iteration 5100 and stopped job
12998205_2 immediately. The complete no-RevIN/window4096 runs are both invalid.
Do not interpret either as a model performance comparison or drop the failure
from reporting. This observation rules out claiming instability is unique to
disabling RevIN. It does not identify the exact root cause.

Epoch 1 had train loss 0.0921685 and validation loss 0.0375549. The 6.4 GB
checkpoint remains under results/swat/full/catch-score-window-4096-2021; it was
not overwritten by the epoch-2 NaN. A bounded CPU mask-only scan of normal
fit/calibration windows is job 13004156, output results/swat/checkpoint-mask-scan.
The scan checks actual saved mask weights, but a negative scan cannot rule out
other windows or later optimization-driven saturation. Do not call a CPU mask
scan an exact replay of the original first failing training step.

HAI pilot code now stops on a non-finite model output and preserves a failure
artifact; its checkpoint selector rejects non-finite validation loss. Valid
forward/optimization values are unchanged. Existing original SWaT reproduction
results were not modified. HAI and the instrumented no-RevIN replay are still
pending as of the initial heartbeat check. Keep stage-two fusion gated until
valid stage-one evidence and numerical diagnosis are available.

## Historical dm check: queue empty, submission blocked (superseded by dm1 migration)

HAI job 13003199 and checkpoint scan 13004156 completed. Diagnostic 13003230
failed before any training because the compute node lacked git. This failure
contains no evidence about the original training NaN. No diagnostic v2 job is queued.

The bounded mask scan found zero saturated probabilities and zero nonfinite masks
in 383 normal fit windows and 93 calibration windows from the window-4096 epoch-1
checkpoint. Logits span approximately [-1.04, 0.97], far from saturation. This
negative evidence weakens the immediate mask-saturation explanation at that saved
state; it does not rule out later weight updates, unsampled windows or other causes.
Do not apply the candidate mask repair as a proven full-training fix.

Provenance repair: experiments/swat/provenance.py captures Git metadata on the login
node and verifies all 2213 relevant CATCH source-file hashes on the compute node.
The source check passed with PATH empty (no git available). Training math unchanged.
Snapshot: .cache/provenance/norevin-diagnostic-v2.json. The original failed directory
is retained; the next attempt uses catch-score-norevin-diagnostic-v2-2021.

Slurm rejected submission with AssocGrpSubmitJobsLimit. Read-only sacctmgr showed
user aiaa3111_l02_010 association ID 3122 under root has GrpSubmitJobs=0; the parent
root row has no displayed limit. This is a scheduler policy block, not GPU scarcity.
Do not change accounts, evade limits, cancel other users' work or use a login node
for training. The user needs the cluster operator/course administrator to restore
submission access. On subsequent heartbeats check quota and queue first; do not
repeat failed submissions while the same zero quota persists. Keep quiet if unchanged.

Once access is restored, verify no v2 output/job already exists, then from ~/dm:

```sh
/opt/slurm/bin/sbatch --export=ALL,CATCH_PROVENANCE_FILE="$PWD/.cache/provenance/norevin-diagnostic-v2.json",CATCH_DIAGNOSTIC_RUN_NAME=catch-score-norevin-diagnostic-v2 experiments/swat/diagnostics/first_nonfinite.sbatch
```

Record the returned job ID immediately. Source hash changes require a new provenance
snapshot before submission; do not overwrite prior evidence. Keep the fusion entry
gate until numerical diagnosis and valid matched controls are resolved.

## 2026-10-13 15:24 UTC check on dm1

Diagnostic 13005713 is RUNNING on gpu1-29 (50m40s at check). Environment and
provenance loading succeeded; finite logged losses through epoch 1 iteration
10700. No first_nonfinite artifact yet. The original failure occurred in epoch 2;
this progress does not establish that instability is resolved. Continue this
existing job and inspect its first captured failure before any numerical patch.

## Latest: captured no-RevIN failure and verified minimal repair

Job 13005713 intentionally FAILED after 1h05m47s on first nonfinite mask output:
training forward 12830 = epoch 2 iteration 518 (12312 batches per epoch). Inputs,
mask weights and logits were finite; maximum logit 17.2362709 yielded one sigmoid
probability exactly 1. The upstream log-odds round trip produced a NaN mask. Epoch-1
losses match the earlier run (train .1030876, validation .0540229). The complete
failure_replay.pt and small mask_failure.pt are preserved in diagnostic-v2 output.

CPU fixture job 13026921 and full A800 replay job 13026922 COMPLETED. Original code
reproduced NaN on the captured fixture; direct logits produced finite outputs and
gradients. Full replay restored captured model/input/pre-forward RNG: original mask,
reconstruction, frequency output and contrastive loss nonfinite; repaired outputs
and combined training loss finite (0.0910166949), no nonfinite parameter gradients.
Scaled fixture (input * .25) hard masks agree under paired RNG, max input-gradient
difference 3.49e-10. This identifies this no-RevIN failure, not merely a synthetic
risk. It does NOT identify the window4096 failure or establish full-run stability.
No optimizer state was captured, so replay is a forward/backward check, not an
exact resumed optimization trajectory.

Implementation experiments/swat/stable_mask.py binds the existing mask module's
forward to sample from [a, -a], algebraically equivalent to the original pair of
log-odds for p=sigmoid(a). Do not change to [a, 0]: that would change its effective
distribution. Keep hard sampling, temperature and diagonal; no new parameters or
initialization RNG. Official CATCH files and previous results remain unchanged.

Matched full controls now submitted on dm1 as array 13026956, tasks 0=RevIN and
1=no-RevIN, max_parallel=1, same seed2021 and full data/3 epochs/optimizer/loss.
Both arms use stable mask and the same finite-value hooks. Task outputs:
- results/swat/full/catch-score-stable-mask-2021
- results/swat/full/catch-score-stable-mask-norevin-2021
Logs logs/stable-mask-13026956_{0,1}.{out,err}. Each has a 5-hour time cap. Check
queue and artifacts before acting; do not submit duplicate controls. Compare both
arms over the same 446464 prefix. Separately compare repaired RevIN against original
score-2021 to expose any effect of numerical arithmetic on training dynamics.

Wait for useful complete results before expanding. If another numerical failure
occurs, preserve its first_nonfinite.json/replay and diagnose it rather than masking
NaNs. Window4096 root cause is still unresolved; do not report failed 4096 training
as a performance comparison or attribute it to this cause without direct evidence.
Fusion protocol remains unchanged and unexecuted while matched controls are pending.
