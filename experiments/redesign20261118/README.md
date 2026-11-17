# CATCH redesign: reproducible execution

This directory implements the [18 November design](../../docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md)
and its [review](../../docs/collaboration/EXPERIMENT_REDESIGN_REVIEW_2026-11-18.md).
[PROTOCOL.md](PROTOCOL.md) defines the frozen scientific choices; the
[paper/code contract](../../docs/collaboration/CATCH_PAPER_CODE_CONTRACT_2026-11-17.md)
distinguishes the paper, released implementation, numerical adaptations and
CATCH-based study model. Earlier proposed seeds/extensions do not override the
November18 protocol. This is a retrospective controlled reevaluation: historical
attacks have been studied before. Implementation availability is not result completion;
see [PROGRESS.md](PROGRESS.md) and the individual completion receipts.

## Environment and data

Use the committed parent checkout and recorded CATCH submodule, including its
runtime compatibility history; [Git recovery instructions](../GIT_WORKFLOW.md)
cover portable bundles and the private submodule. From the repository root:

```sh
git submodule update --init --recursive
uv sync --frozen
PY="$PWD/.venv/bin/python"
MOD=experiments.redesign20261118
R="$PWD/results/redesign20261118"
PREP="$R/prepared-v2"
PKG="$R/inference/all"
```

`.python-version` pins Python3.13.16; `uv.lock` pins dependencies, including
Torch2.13.0 with the CUDA12.6 wheel. [RUNBOOK.md](RUNBOOK.md) records the verified
two-A40 container, shared uv environment, drivers, isolated remote checkout and
dedicated tsp sockets. Record actual hardware/software in each replay receipt;
do not infer cross-hardware bitwise reproducibility. GPU work uses an allocated
compute device; the login node is only for submission. Queue concurrency follows
measured capacity in the runbook, not an implicit fixed slot count.

HAI/HAIEnd23.05 acquisition was verified at official commit
`2a814cebc9a66b06c9e5cd545e2d72e65d383737`. The downloader verifies pinned Git-LFS
SHA256 and size for all twelve feature CSVs and the accompanying labels/metadata.
[DATA_CONTRACT.md](DATA_CONTRACT.md) specifies exact fields, one-to-one clocks,
gaps, scaler, splits and all52/direct13 event populations; the preparation record
is [PREPARATION_RESULTS.md](PREPARATION_RESULTS.md). For a fresh data directory:

```sh
RAW=/path/to/pinned-hai
"$PY" -m "$MOD.download" --out "$RAW" --workers 4
"$PY" -m "$MOD.data" --raw-root "$RAW" --raw-manifest "$RAW/redesign_download_manifest.json" --out "$PREP"
"$PY" -m "$MOD.data_checks" --data-dir "$PREP" --out "$R/data-checks-v1"
```

SWaT uses the course-provided historical CATCH dataset archive, not a claimed
public download. Authenticate the transferred archive before extraction:
SHA256 `e9b55f70c6c196a6464627a8daad1f6d2ed15e5da4c8fb8c98c53752ba59f232`.
The required `dataset/anomaly_detect/data/SWAT.csv` SHA256 is
`a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`.
`"$PY" -m "$MOD.official" prepare` creates the audited `.cache/swat` conversion.
A different version is not interchangeable. Raw data, environments, weights and
bulk arrays stay outside Git; preserve their manifests and integrity hashes.

## Checks, pilots and thirty HAI fits

Commit the implementation, configuration and protocols before computation.
Compute payloads below run through `job.py`; the `*-submit` controllers already
use that wrapper. One direct submission on the allocated container is:

```sh
TS_SOCKET=/tmp/catch-redesign-20261118-gpu0.sock tsp -L UNIQUE_JOB_NAME -N 1 \
  "$PY" -m "$MOD.job" --name UNIQUE_JOB_NAME --gpu 0 --threads 2 -- \
  "$PY" -m "$MOD.train" --data-dir "$PREP" --out "$R/pilots/window-L256" \
  --input B --mask frequency --access ordinary --length 256 --updates 2000 \
  --seed 9001 --batch-size 32 --threads 2
```

Use a distinct job/output identity for every attempt. Preserve failures and
supersession records. A submission ledger is not completion evidence: wait for
native `status=COMPLETED` and successful job receipts before dependent stages.

```sh
"$PY" -m "$MOD.data_checks" --self-test
"$PY" -m "$MOD.model_checks" --device cpu --out "$R/model-checks.json"
"$PY" -B experiments/redesign20261118/evaluation_checks.py
"$PY" -m "$MOD.comparison_checks"
"$PY" -m "$MOD.implementation_checks"
"$PY" -m "$MOD.diagnostics_checks"
"$PY" -m "$MOD.learning_curve_checks"
# Allocated GPU: largest-shape acceptance, before choosing the common batch.
"$PY" -m "$MOD.model_checks" --preflight --device cuda:0 --length 2048 --batch-size 32 --out "$R/preflight.json"
```

Repeat the window-pilot payload for L512 and L2048 with the same seed9001,
2000 updates and corresponding `pilots/window-L<L>` directories. The current
launcher uses the accepted batch32; changing it requires a newly validated
contract. Then execute these explicit dependency stages:

```sh
"$PY" -m "$MOD.campaign" select-window
"$PY" -m "$MOD.campaign" budget-submit --updates 2000
# After all ten pilots complete:
"$PY" -m "$MOD.campaign" budget-select --updates 2000
# If chosen=false, extend ALL ten existing trajectories, then select again:
"$PY" -m "$MOD.campaign" budget-submit --updates 4000
"$PY" -m "$MOD.campaign" budget-select --updates 4000
# If still chosen=false, repeat budget-submit/budget-select with --updates 8000.
"$PY" -m "$MOD.campaign" mc-submit
# After all ten normal diagnostics complete:
"$PY" -m "$MOD.campaign" mc-select
"$PY" -m "$MOD.campaign" formal-submit
```

L minimizes equal-run normal validation MSE, ties shorter L. The shared U is the
first of2000/4000/8000 at which **every** cell improves less than1% over its last
1000 updates, otherwise8000. Checkpoints occur every200 updates; best means
lowest normal validation MSE, ties earliest. The terminal checkpoint is retained.
Full normal validation compares independent draws0–7 and8–15: any cell with
union-q99 flip fraction>0.005 or relative RMS discrepancy>0.05 selects16 inference
draws for all project cells; otherwise8. Validation itself retains eight draws.

| Formal family | Cells and identity | Fits |
|---|---|---:|
| Main mask | B/controller/copy × frequency/shared × seeds2021/3021/4021 | 18 |
| Target access | controller/copy × visible/hidden, frequency, same three seeds | 12 |
| Published SWaT | score/label × same three seed identities, separate native protocols | 6 |

The36 identities comprise thirty new HAI fits, four new SWaT3021/4021 fits and
two admitted historical SWaT2021 fits. CPU baselines and all pilots have separate
cost accounting. Access models are separate fits and evaluate all15 target views.

**Formal execution decision:** training physical-window batch32, validation
outer batch32/model-example cap32, and prediction model-example cap32 are retained.
No batching wrapper is adopted. [VALIDATION_BATCH_PROTOCOL.md](VALIDATION_BATCH_PROTOCOL.md)
records the separate normal-only investigation; its `benchmark` and
`audit-selection --batch-size 512` commands do not change the formal policy.

## Checkpoints, calibration and HAI evaluation

The controller freezes all30 fits and both best/terminal catalogs. Normal
prediction covers train1/2 calibration plus train3/4 evaluation; baselines use
normal fit/validation/calibration only. Execute each dependent line after its
required workers complete; `--dry-run` shows a submission plan.

```sh
# Metadata/normal-only case selection must precede any new HAI attack prediction.
"$PY" -m "$MOD.cases" register --data-dir "$PREP" --out "$R/CASE_REGISTRY.json"
"$PY" -m "$MOD.inference_control" freeze-checkpoints --block all --package-dir "$PKG" --data-dir "$PREP"
"$PY" -m "$MOD.inference_control" normal-submit --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" baselines-submit --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" calibration-submit --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" freeze-attacks --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" attack-submit --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" evaluation-submit --package-dir "$PKG"
"$PY" -m "$MOD.inference_control" complete --package-dir "$PKG"
```

Source, prepared inputs, checkpoints, prediction arrays and native receipts are
SHA-bound. All eligible test predictions precede label-based evaluation.
Main alarms use TIME; FREQ/JOINT and calibration-RMS remain separate predeclared
score sensitivities. Point q99 and report thresholds are different protocols.
Reports use actual q=a+L−1+kR, R128/RL, full tails and strict `>`; only complete
normal reports fit thresholds. The common primary is q95 with at least100
complete reports at each cadence, else q90 with at least50, else exploratory.
Partials retain real timing but their threshold is nominally unmatched.
The independent fit scaler and retrospective use of later normal train2 must be
disclosed; this is not a chronological deployment trial.

## Official SWaT identities and replay

[HISTORICAL_OFFICIAL_PROTOCOL.md](HISTORICAL_OFFICIAL_PROTOCOL.md) is authoritative.
On the original archive host, create a source transfer manifest with
`historical_official source-manifest --archive ARCHIVE --data-cache OLD_CACHE --out TRANSFER.json`.
After transferring every listed file, admit score2021 and label2021 separately:

```sh
"$PY" -m "$MOD.historical_official" admit --archive SCORE_ARCHIVE --source-manifest SCORE_TRANSFER.json --out "$R/score-2021-admission.json" --device cpu
"$PY" -m "$MOD.historical_official" admit --archive LABEL_ARCHIVE --source-manifest LABEL_TRANSFER.json --out "$R/label-2021-admission.json" --device cpu
# GPU payload, once for each profile=score,label and seed=3021,4021:
"$PY" -m "$MOD.official_control" fit-auto --profile score --seed 3021 --out "$R/official/score-3021"
"$PY" -m "$MOD.historical_official" freeze \
  --admission "$R/score-2021-admission.json" --admission "$R/label-2021-admission.json" \
  --fit "$R/official/score-3021" --fit "$R/official/label-3021" \
  --fit "$R/official/score-4021" --fit "$R/official/label-4021" --out "$R/official-freeze.json"
# After the exact six-identity freeze, GPU payloads:
"$PY" -m "$MOD.historical_official" replay --profile score --freeze "$R/official-freeze.json" --out "$R/replay-score2021"
"$PY" -m "$MOD.historical_official" replay --profile label --freeze "$R/official-freeze.json" --out "$R/replay-label2021"
# Once for each of the four fresh fit directories:
"$PY" -m "$MOD.historical_official" evaluate-fresh --fit "$R/official/score-3021" --freeze "$R/official-freeze.json"
"$PY" -m "$MOD.historical_official" suite --freeze "$R/official-freeze.json" \
  --replay "$R/replay-score2021" --replay "$R/replay-label2021" --out "$R/official-suite.json"
```

Use `official_control fit-auto`, whose numerical fallback starts a separate
process; a recorded nonfinite failure alone permits the algebraically equivalent
mask repair. Retain released/stable attempts. Current duplicate2021 attempts
have explicit supersession records and are not completed fresh fits.
Historical ADMITTED status and A40 replay VERIFIED/DISCREPANCY are separate:
fixed score tolerances, metric deltas, changed decisions, origins and hardware
remain visible; replay drift does not overwrite original archived metrics.
Native label thresholds use train+test scores and native tails remain padded;
these are descriptive published-profile results, not independent normal calibration.

## Tables, figures, cases and extensions

Normal learning curves need only completed metadata. Use the complete remote
U8000 pilot directories, including each `config.json`, or the complete formal30
checkpoint freeze; an archived subset is insufficient. Both commands require a
fresh output directory and produce the full history CSV, ten-panel PNG/PDF/SVG,
caption and SHA receipt:

```sh
"$PY" -m "$MOD.learning_curves" --pilot-root "$R/pilots/budget" --out "$R/learning-curves-pilot"
"$PY" -m "$MOD.learning_curves" --checkpoint-freeze "$PKG/checkpoint_freeze.json" --out "$R/learning-curves-formal"
```

Every200-update point and formal seed is retained, with the original earliest
normal-selected minimum marked. Ordinary and target-access objectives have
separate panel groups; no cross-objective MSE claim is implied. The pilot caption
reports the frozen plateau rule and distinguishes the U8000 cap from convergence.
No model or attack array is read and no new selection rule is applied. Both
receipts and their plots are required roles in the main-package specification.

Register cases from event metadata and normal train3 **before** new attack
evaluation. [CASE_PROTOCOL.md](CASE_PROTOCOL.md) fixes earliest eligible,
longest eligible and the first qualifying heater transition; missing transitions
stay unavailable. All case plots use best B/frequency seed2021 and full extents.

```sh
"$PY" -m "$MOD.cases" pipeline --out "$R/figure1"
# Requires complete archived synthetic GPU replay under its distinct old protocol.
for choice in best terminal; do
  "$PY" -m "$MOD.results_summary" --evaluation "$PKG/evaluation-$choice" --block all \
    --synthetic-replay "$R/synthetic-replay-v1" --normal-diagnostics "$R/data-checks-v1/normal_representation.json" --out "$R/summary-$choice"
  "$PY" -m "$MOD.event_sensitivity" --package-receipt "$PKG/package_receipt.json" \
    --checkpoint-choice "$choice" --out "$R/event-sensitivity-$choice"
done
"$PY" -m "$MOD.figures" --summary-dir "$R/summary-best" --out "$R/figures-best"
"$PY" -m "$MOD.comparison_tables" --package-dir "$PKG" --out "$R/comparison-tables"
"$PY" -m "$MOD.diagnostics_summary" --package-receipt "$PKG/package_receipt.json" --out "$R/diagnostics"
"$PY" -m "$MOD.official_summary" --suite "$R/official-suite.json" --out "$R/table2"
"$PY" -m "$MOD.implementation_table" --checkpoint-freeze "$PKG/checkpoint_freeze.json" \
  --official-freeze "$R/official-freeze.json" --out "$R/a7"
```

`results_summary`/`figures` produce mask, access, synthetic, report-burden and
fixed-alarm Table3 outputs with all raw seeds/records. Primary AP first averages
the two records within each seed; uncertainty is sample SD across three seeds.
`comparison_tables` retains best/terminal pairs, baseline comparisons, normal
MSE/time/parameter receipts and a separately pooled-point AP appendix. A7 joins
effective configs and source identities without loading models or result arrays.
`diagnostics_summary` retains360 record/checkpoint TIME decompositions, zero-energy
variance fractions as NA, and the full stored normal training-audit history.
Its best/terminal-associated mask audits are sampled training minibatches,
not full-validation graph estimates; more draws do not remove the predictive
variance component. Table3 retains all13 direct events; loop-only and
minute-boundary diagnostics remain separate populations/protocols.

Measure all ten selected-best seed2021 cells with the frozen draw count,
one physical window, actual model-example cap32, two threads, five warmups and
fifty measurements. Use an otherwise idle allocated GPU and retain measured
co-tenancy. For each cell, substitute its catalog checkpoint and frozen values:

```sh
"$PY" -m "$MOD.cost" --data-dir "$PREP" --checkpoint SELECTED_CHECKPOINT --draws FROZEN_DRAWS \
  --device cuda:0 --threads 2 --model-batch-size 32 --cadence FROZEN_L --components time \
  --input-stage raw --raw-root "$RAW" --out "$R/cost-formal-CELL-2021-v1"
"$PY" -m "$MOD.baseline_cost" --data-dir "$PREP" --baseline-dir "$PKG/baselines" \
  --raw-root "$RAW" --threads 2 --out "$R/baseline-cost-debug-v1"
```

Use the actual frozen `baseline_dir` if it differs from the controller default
shown above. The [cost contract](BASELINE_COST_PROTOCOL.md) separates cached raw
input scaling from file loading and retains all13 baseline costs. Pilot timings
are not formal-model timings. Exact required paths are frozen in
[main_package_spec.json](main_package_spec.json).

After all ten formal cost measurements finish, create the common cost table:

```sh
"$PY" -m "$MOD.cost_summary" --spec experiments/redesign20261118/main_package_spec.json --out "$R/cost-summary"
```

This normal-only consumer verifies all raw fifty-request measurement files and
preserves ten neural identities plus all thirteen baseline identities. It reports
median/p95 processing time, peak allocated/reserved GPU memory, hardware and
request scope; CPU GPU-memory entries remain unavailable. Separately instrumented
stages are not added to the uninstrumented main total. Baselines keep their native
contemporary score availability. The CSV/Markdown and receipt are required
additional artifacts of the main package.

The controller's `package_receipt.json` is an **industrial intermediate**.
The assembler authenticates all required receipts, best/terminal summaries,
diagnostics, Table2/A7, Figures1–5, both event sensitivities, ten neural and
thirteen baseline costs. First create `main_analysis_before_cases`, explicitly
`final_main_package=false`; the case command consumes that analysis receipt.
Then add the cases and reviewed `results/redesign20261118/RESULTS.md` to create
the distinct `complete_main_package` receipt. This avoids a case/package cycle:

```sh
SPEC=experiments/redesign20261118/main_package_spec.json
"$PY" -m "$MOD.main_package" --spec "$SPEC" --out "$R/analysis-main-package.json"
"$PY" -m "$MOD.cases" plot --data-dir "$PREP" --registry "$R/CASE_REGISTRY.json" \
  --main-package-receipt "$R/analysis-main-package.json" --catalog "$PKG/catalog-best.json" \
  --calibration "$PKG/calibration-best.json" --evaluation "$PKG/evaluation-best" --out "$R/cases"
# After case completion and the reviewed RESULTS.md:
"$PY" -m "$MOD.main_package" --spec "$SPEC" --final --out "$R/main-package-receipt.json"
MAIN="$R/main-package-receipt.json"
```

Only after this final main gate, the [physical block](PHYSICAL_PROTOCOL.md) adds exactly
nine fits, reusing the three B/frequency references. Use the strict adapter and
exact commands in [ENHANCEMENT_RUNBOOK.md](ENHANCEMENT_RUNBOOK.md) to freeze,
schedule and authenticate all three predeclared enhancement modules. It requires
`final_main_package=true`; the intermediate industrial or pre-case receipts do
not authorize these stages. The unchanged producer stages and scientific rules
remain documented in [SECONDARY_INFERENCE.md](SECONDARY_INFERENCE.md). Both
checkpoint choices, adverse/null contrasts and all812 edge diagnostics are
retained. No causal graph-recovery claim follows from those matrices.

[E-only IF](E_ONLY_IF_PROTOCOL.md) adds three CPU fits and its native point and
separate report-clock evaluation through the same final-main adapter.
[SYNTHETIC_REPLAY.md](SYNTHETIC_REPLAY.md) gives archive audit/full GPU replay and
the later `--include-local-phase` sensitivity commands; CPU audit alone cannot
replace neural replay. These and fixed-model score sensitivities are predeclared
secondary work. The final enhancement receipt joins all three complete modules
and their successful job wrappers to the exact main package. No tertiary
experiment or extra SWaT calibration fits are implicit.

After both final packages, [RESOURCE_LEDGER_PROTOCOL.md](RESOURCE_LEDGER_PROTOCOL.md)
describes the execution inventory. It keeps native wrapper durations, failed and
superseded attempts, continuous pilot segments, and same-container GPU interval
coverage separate. Summed concurrent worker hours are not exclusive GPU time.
Missing measurements and the ledger's own live wrapper remain explicit.

## Human replay and AIGC record

Keep actual authorship, data-access responsibility, code review, independent
replays and figure/report verification in the course contribution record.
AI/Codex assisted protocol auditing, implementation, orchestration and automated
checks; its outputs require the team's review and disclosure. Automated agents
and synthetic checks do not constitute another human member's independent
replay. That remains a named human deliverable, with their environment, commands,
source/data hashes, outputs and discrepancies recorded. Leave unperformed work
explicitly pending rather than attributing it to a team member.
