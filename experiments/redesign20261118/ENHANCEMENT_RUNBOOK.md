# Final-main-gated enhancement runbook

This adapter adds orchestration and authenticated reporting only. It leaves
`physical.py`, `prior_train.py`, `secondary_control.py`, `secondary_inference.py`,
`e_only_if.py`, `synthetic_replay.py`, and their scientific protocols unchanged.
The existing historical `synthetic-replay-v1` result remains a separate artifact.
No enhancement command has been run as part of preparing this runbook.

## Audit and fixed scope

The existing physical implementation matches design §11.1: B29/frequency,
19 known nodes, 260 directed cross-group penalty edges with unknown nodes and
FC/LC links exempt; fixed shuffle seed 19017 preserves the edge count and degree
multisets; generic sparsity covers all 812 off-diagonal probabilities. It uses
`sigmoid(2a)`, normal MSE selection over the three prescribed strengths, then
normal all-edge density matching over five prescribed factors. Exact ties choose
the smaller strength, and mismatch above 0.005 stays explicitly unmatched.
Eight seed-9001 pilots each use 2,000 updates. Nine new formal fits use common U
and seeds 2021/3021/4021; three existing B/frequency fits and their exact-checkpoint
predictions are reused. Initial state and order/target chains are checked.

Both normal-selected best and common-U terminal are retained. The inference
adapter completes all normal predictions and expected-graph diagnostics before
normal calibration and the attack freeze. Both choices' attack predictions
precede label access. Existing summary tables retain per-seed/per-record metrics,
all 52 events, direct-eligible 13 denominators in evaluator products, normal MSE,
gradients, both checkpoint choices, all 812 edge differences, and adverse/null
contrasts. This is a soft process-group prior, not causal graph recovery.

E-only IF already implements the three exact added fields, all normal fit rows,
three seeds, 300 trees / max_samples 256, independent normal calibration, native
point availability, and the separate common report clocks. Its existing L=256
matches the actual selection. The new adapter rejects any different main L
instead of silently changing this frozen producer. It adds no localization or
new scaler. Existing point/report event ledgers preserve all 52 events.

The local-phase producer already implements 45°/180° × 32/128 points, all three
relation conditions and three paired replicates, both archived neural arms and
all classical methods/forms. Starts are paired across angle/condition/method.
It replays all 18 archived terminal checkpoints and original score arrays first,
checks whole-window phase180 equivalence, then reuses the original normal q95.
There is no new fit or threshold selection. The primary neural panel has
2 × 2 × 3 × 2 × 3 = 72 all4-JOINT cells; all forms and baselines make 432 raw rows.
Local switching can change boundaries and spectral magnitudes.

Two orchestration gaps are closed in the new adapter: the shared generic package
barrier also serves pre-case analysis and intentionally does not demand a final
main package; local-phase had no native main-receipt input. The adapter requires
`status=COMPLETED`, `scope=complete_main_package`, and
`final_main_package=true`, then authenticates the complete artifact list before
freezing or invoking any enhancement. Every later invocation rechecks the same
main receipt SHA, source hashes, common selection and input identities. The
local-phase execution receipt additionally binds its exact command, GPU job,
source, final main SHA and every output byte. No shared case gate is changed.

## Freeze and execution

Root commits and syncs these files before any freeze. Run from the shared remote
worktree with its existing `.venv`; use fresh output/job names. These are future
commands, not instructions to execute before the final main package exists:

```sh
PY="$PWD/.venv/bin/python"
MOD=experiments.redesign20261118
R="$PWD/results/redesign20261118"
MAIN="$R/main-package-receipt.json"
E="$R/enhancement-v1"
"$PY" -B -m "$MOD.enhancement_control" freeze --main-package-receipt "$MAIN" --package-dir "$E"
"$PY" -B -m "$MOD.enhancement_control" plan --package-dir "$E"
```

`freeze.json` records source/common/input/main identities, paths and exact counts.
`commands.json` is a frozen inspection plan. **Do not bypass the adapter by
executing its displayed producer commands directly.** Use `enhancement_control
run` for every stage. It preserves failed/partial folders; a repeated completed
stage skips only after authenticating its execution receipt and output hashes.
A successful submission command is only submission evidence, not completed fits.

On the authenticated allocated container, these metadata/submission stages call
the existing secondary controller. The three `*-submit` stages really enqueue
jobs into the existing per-physical-card tsp queues; none changes queue capacity.
Wait for all required producer and durable job receipts between dependent stages:

```sh
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage physical-submit
# Wait for all three physical pilots.
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage physical-select
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage generic-submit
# Wait for all five generic pilots.
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage physical-freeze
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage formal-submit
# Wait for all nine formal priors and their final density receipts.
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage formal-audit
"$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" --stage prior-freeze
```

Prior fit paths remain the existing `results/redesign20261118/secondary/` paths;
the adapter does not relocate or overwrite them. `prior/worker_plan.json` now
lists the unique candidate/checkpoint workers. Best=terminal with the same SHA
requires one worker. All no-prior predictions are reused; those candidates need
only a normal expected-graph worker, and have no attack worker.

Schedule each `prior-normal` entry via the existing one-GPU/two-thread `job.py`
wrapper. For example, the first card's existing tsp socket can submit the command
below; root records its returned tsp ID in the usual durable submission ledger:

```sh
NAME=enhance-prior-normal-physical-2021-best-v1
TS_SOCKET=/tmp/catch-redesign-20261118-gpu0.sock tsp -N 1 -L "$NAME" \
  "$PY" -B -m "$MOD.job" --name "$NAME" --gpu 0 --threads 2 -- \
  "$PY" -B -m "$MOD.enhancement_control" run --package-dir "$E" \
  --stage prior-normal --candidate prior-physical-2021 --choice best --job-name "$NAME"
```

The wrapper alone controls GPU binding; producers see `cuda:0` within the chosen
single-card visibility. Do not assign CUDA indices manually inside the command.
For an authorized Slurm job use `job --gpu slurm`, preserving scheduler visibility.
The adapter requires the live wrapper's direct-child PID, hostname, two-thread
environment, and one GPU; non-Slurm compute is limited to container hosts already
authenticated by the main training job receipts. It rejects login-node execution.

After every normal worker is verified, run `prior-calibrate` in a two-thread CPU
job (`job --gpu cpu`), then metadata stage `prior-freeze-attacks`. Schedule all
`prior-attack` workers through the same GPU wrapper. After all choices finish,
run CPU stages `prior-evaluate-best`, `prior-evaluate-terminal`, then
`prior-summarize`. The adapter takes `--job-name NAME` for each compute stage.
Use unique jobs and the CPU tsp socket `/tmp/catch-redesign-20261118-cpu.sock`.
These producers retain all report operating points and the full localization and
score-sensitivity tables; they are authenticated even when the consolidated
summary does not duplicate every table.

After the same final gate, run CPU stages `e-fit` then `e-attack`, each under its
own two-thread CPU job. `e-fit` writes models and normal calibration only;
`e-attack` persists all three seeds' predictions before opening labels/events.
Run `local-phase` under one GPU / two threads with a fresh job name. It necessarily
includes a fresh original historical replay gate in its separate output folder;
it cannot append to or substitute the completed original `synthetic-replay-v1`.
The historical code sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and its own unchanged
batch size 128. Do not alter it to optimize this small replay.

Finally, after all three module receipts and their jobs finish:

```sh
"$PY" -B -m "$MOD.enhancement_control" assemble --package-dir "$E"
```

## Products and completeness

`runs/<stage[-candidate-choice]>/receipt.json` binds command, source, final main
SHA, wrapper identity and output hashes. Stage logs survive failures. The final
`enhancement-package-receipt.json` has:

- `status=COMPLETED`, `scope=complete_enhancement_package`,
  `final_enhancement_package=true`;
- the exact final main path/SHA and its authenticated artifact list, adapter
  freeze/source hashes, and physical/E-only/local-phase component receipt hashes;
- 36 main + 9 prior = 45 formal neural identities, 8 additional normal pilots,
  3 additional CPU fits, and zero new synthetic neural fits;
- every unique normal/attack worker and CPU/GPU compute stage has both a completed adapter run and a completed outer job-wrapper receipt with matching identity and exit code zero;
- full input and output SHA inventories, with no loaded label/prediction arrays
  during assembly and no dropped adverse/null outcomes.

`summary/` copies the verified raw and already summarized physical, E-only, and
phase tables. `methods_with_e_only_per_record.csv` appends all E-only rows to the
complete existing main method table, with its timing distinction explicit.
`RESULTS.md` uses the existing physical paired means/sample SD, E-only AP summary,
and all phase primary cells; it does not invent new statistics or choose results.
The module coverage table makes absent seeds, records, checkpoints or phase cells
an error. Raw outputs and omitted-from-display forms remain in the final hash
inventory. No file from a fixture is a scientific result.

## Work and resource accounting

At the actual common U=8,000 and L=256, this adds 16,000 pilot + 72,000 formal
updates, 440 scheduled normal validation checkpoints, and 17 post-fit exact
selected-checkpoint density passes. Each fit uses one GPU and two CPU threads,
the selected main batch, and the unchanged base model. Current ordinary main
jobs observed 23.35–24.04 seconds per 200 updates with two official co-loads;
applying that rate only as a work-equivalence gives about 2.85–2.94 worker-hours
for 88,000 updates before the extra prior penalty/density overhead. That is not
an enhancement benchmark or an ETA; co-load and source/input checks change cost.

There are at most 18 new prior checkpoint identities (9 if every best=terminal),
plus 3–6 reference graph identities. New prior prediction covers six record/split
pairs and three output modes. Existing support metadata gives 5,611 unique
windows per checkpoint at R128/R256; offline and reports share forwards. Thus
new inference has 50,499–100,998 physical windows, each with the frozen draw count,
and 12–24 normal expected-graph passes. These are ordinary B windows, without the
15-target access multiplier. The 18-checkpoint maximum writes about 14 GiB of
uncompressed numerical NPZ content before training checkpoints, receipts, and
filesystem overhead; allow additional space. Exact reuse reduces storage.

Normal-only acceptance on A40 measured roughly 162 MB peak allocated GPU memory
and 1.3 GiB process RSS for B inference; full-record assembly and input hashing add
host memory/I/O. Use the existing single-card queue with two threads; a 16 GiB host
memory request is a conservative Slurm envelope if this route is later authorized,
not a measured maximum. Do not add a new timing experiment to choose parameters.

E-only needs no GPU: three 300-tree CPU fits and normal/test scoring. Its runtime
has not yet been measured and must be recorded by its jobs. Original full
historical GPU replay took 64.89 seconds on A40; adding the four phase families
increases the neural evaluated windows from 14,592 to 22,784 per checkpoint.
A several-minute replay allocation is reasonable, with no promised finish time.
The small model is separate from the industrial architecture.

Every operation has a complete artifact check. For physical/prior stages and
E-only attack, the adapter checks final semantics and the frozen receipt SHA, then
the immediately invoked existing producer performs its full package barrier
before work; this avoids an extra adapter scan. Freeze, assembly, E-only normal
fit and local-phase retain full adapter checks. Skipping a verified completed
run also requires the full adapter check because no producer executes. Repeated
checks inside one adapter invocation reuse inference_control.sha, whose cache
requires unchanged inode/size/mtime/ctime; no persistent cache is introduced.
Existing producers can still repeat their own checks, so shared-storage SHA I/O
can dominate short workers and remains part of actual resource accounting. Root schedules only after the final main package exists.

## Local verification

`python -B -m experiments.redesign20261118.enhancement_checks` uses temporary,
explicitly tagged fixture paths and stubbed producer validators. It checks final
vs analysis gates, artifact mutation, cross-main binding, exact populations,
local-phase adapter/job provenance, adverse/zero preservation, and incomplete
execution rejection. It neither submits a task nor reads actual HAI attacks or
loads a real checkpoint. Existing producer checks remain separate.
