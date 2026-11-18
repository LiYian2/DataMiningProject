# Fixed copy-source and prior-permutation follow-up

This implements redesign §11.3 and the two additional shuffles in §11.1. The
completed main/enhancement results were already known when this follow-up was
specified. Its source and exact interventions must be committed before any new
fit; these records are not newly unseen validation data. No copy set, permutation,
strength, score or checkpoint will be selected from the new attack results.

The authoritative numerical contracts remain [PROTOCOL](../redesign20261118/PROTOCOL.md),
[physical protocol](../redesign20261118/PHYSICAL_PROTOCOL.md), and
[secondary inference](../redesign20261118/SECONDARY_INFERENCE.md). Existing model,
trainer, inference, predictor, evaluator and prepared arrays are not edited.

## Frozen interventions

The original redundant slots copy `P1_FCV01D/P1_FCV02D/P1_FCV03D`. Add exactly:

| Identifier | Three copied fields, in slot order |
|---|---|
| `copy_lc_pc` | `P1_LCV01D`, `P1_PCV01D`, `P1_PCV02D` |
| `copy_cross_loop` | `P1_FCV03D`, `P1_LCV01D`, `P1_PCV01D` |

Each source is an existing non-target command field in B. D commands and Z valve
positions are distinct measured quantities, not name aliases. Numerical equality
on normal data is recorded, not used to choose or replace sources. Append exact
already fit-standardized B values: first 29 slots, first 15 targets and source
scales remain unchanged. All models have the original 32 canonical slots, paired
initial weights/noise and window order. There are two masks × three training
seeds per set: **12 new fits**. Sets overlap; they are not independent samples
from a population of copy choices.

Add shuffled-prior seeds **19018 and 19019**, alongside original 19017. Permute
the original physical penalty matrix only within its 19 known nodes, fixing the
10 unknown nodes. Preserve all 260 selected directed edges, diagonal exclusion
and row/column degree multisets. Known-node exemptions move with their permuted
roles. The full off-diagonal density denominator remains 812. A coincident edge
set causes refusal without replacement. Both new shuffles use the previously
normal-selected physical strength **0.02**, with no new search or retuning:
three training seeds each, **6 new fits**.

All 18 fits retain L=256, U=8000, batch cap32, eight prediction draws, synchronous
Adam and the frozen loss/optimizer settings. Train1/2 fit/validation/calibration
boundaries and train3/4 normal evaluation are unchanged. Validation every200
updates selects the earliest minimum normal T-MSE; terminal8000 is also retained.
This fixed budget is not a convergence claim. Compare exact initial-state and
window-order chains with the matching original copy or B fit.

Reuse exact original best/terminal checkpoint predictions: copy block has
B/controller/original-copy × two masks × three seeds (18 references), and prior
block has none/physical/generic/original-shuffle × three seeds (12 references).
The resulting catalogs contain 30 copy and18 prior candidates per checkpoint
choice. B references occur in both comparisons but are not additional fits.

## Scoring, reporting and analysis

The unchanged predictor infers each offline/R128/R256 window union once. TIME
scores, float64 report/rank aggregates, partial report policy and release clocks
are identical to the main study. New copies are generated directly from the
authenticated B array; receipts identify that input and transform, not the old
`copy.npy`. Exact R=L replay is required.

Every candidate/choice gets its own train1/2 normal calibration. Offline TIME
uses point q99; R128/R256 use their own complete-report calibrations, primary
q95 with the original support rule. Partial reports apply the complete threshold
and remain explicitly unmatched. The six offline raw/calibration-RMS ×
TIME/FREQ/JOINT thresholds are independently calibrated by the frozen evaluator;
those score sensitivities do not change the primary TIME alarm or add independent
FREQ/JOINT report claims. Retain all52 events and all13 directly scored-target
events, including misses and late/absent releases, normal burden and both records.

Primary copy statistics are seed-paired controller−copy and copy−B AP, and
`(controller−copy)_frequency − (controller−copy)_shared` for each fixed source
set. Compare each with original-copy, without picking the favorable set. Prior
statistics are physical−each comparator and physical−the within-seed mean of
three fixed shuffles. Permutations remain nested within training seed; they do
not create nine independent seeds. Average test1/test2 contrasts equally within
seed, then report mean, sample SD and signs across three seeds. SD is not a CI.
Keep per-record values, both choices, null/adverse results and normal diagnostics.
Expected edge differences retain all812 off-diagonal entries for every paired
comparison; normal training diagnostic trajectories remain explicitly minibatch
estimates, distinct from full normal-validation graphs. Expected edge changes do
not establish causal graph recovery.

## Stages and queue commands

Run from the remote repository root using its pinned uv environment. These
commands use the existing dedicated single-GPU tsp sockets and CPU socket,
two CPU threads per payload, and leave queue capacity unchanged. GPU0/1 retain
their physical device mapping through the existing `job.py` wrapper. Do not
launch a payload directly alongside its submitted job.

```bash
P=results/optional20261118/copy-prior-v2
R=results/redesign20261118
PY=.venv/bin/python
M=experiments.optional20261118.copy_prior_evaluate

# After Git commit/sync: authenticate completed reference packages and freeze
# exact inputs, sources and 18 new identities. Hashes may read existing bytes;
# this stage parses no attack prediction values and performs no model forward.
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" -B -m "$M" freeze \
  --package-dir "$P" --data-dir "$R/prepared-v2" \
  --main-receipt "$R/main-package-receipt.json" \
  --enhancement-receipt "$R/enhancement-v1/enhancement-package-receipt.json"

# Submit all18 fixed fits. The immutable plan alternates GPUs; an operator may
# choose another GPU before first submission if actual resources require it.
"$PY" -B - "$P" <<'PY'
import json, subprocess, sys
from pathlib import Path
p=Path(sys.argv[1])
for job in json.loads((p/'fit_plan.json').read_text())['jobs']:
    subprocess.run([sys.executable,'-B','-m','experiments.optional20261118.copy_prior_evaluate',
        'submit','--submit-stage','fit','--package-dir',str(p),'--candidate',job['candidate'],
        '--gpu',job['gpu']],check=True)
PY

# Wait for all18 native and outer job receipts COMPLETED/exit0 before each
# dependent stage. A running or failed prerequisite causes explicit refusal.
"$PY" -B -m "$M" submit --submit-stage freeze-checkpoints --package-dir "$P" --gpu cpu
```

After the checkpoint-freeze job completes, submit the `normal` rows of
`prediction_plan.json`. After normal completion, submit `calibrate` then
`freeze-attacks`, waiting for each CPU job. Only then submit its `attack` rows.
Both choices with identical checkpoint bytes share one canonical prediction job.

```bash
# Run once with STAGE=normal after checkpoint freeze; then with STAGE=attack
# only after the complete calibration and attack-freeze jobs succeed.
STAGE=normal
"$PY" -B - "$P" "$STAGE" <<'PY'
import json, subprocess, sys
from pathlib import Path
p=Path(sys.argv[1])
for job in json.loads((p/'prediction_plan.json').read_text())['jobs']:
    if job['stage'] != sys.argv[2]: continue
    subprocess.run([sys.executable,'-B','-m','experiments.optional20261118.copy_prior_evaluate',
        'submit','--submit-stage',job['stage'],'--package-dir',str(p),'--candidate',job['candidate'],
        '--choice',job['choice'],'--gpu',job['gpu']],check=True)
PY

"$PY" -B -m "$M" submit --submit-stage calibrate --package-dir "$P" --gpu cpu
# Wait for calibrate completion before this command.
"$PY" -B -m "$M" submit --submit-stage freeze-attacks --package-dir "$P" --gpu cpu
# Wait, then rerun the preceding Python block with STAGE=attack.

# After ALL new attack predictions in BOTH blocks/choices have completed:
for BLOCK in copy prior; do
  for CHOICE in best terminal; do
    "$PY" -B -m "$M" submit --submit-stage evaluate --package-dir "$P" \
      --block "$BLOCK" --choice "$CHOICE" --gpu cpu
  done
done
# Wait for all four evaluations before summary.
"$PY" -B -m "$M" submit --submit-stage summarize --package-dir "$P" --gpu cpu
```

Submission names are deterministic `opt-copyprior-STAGE[-BLOCK][-ID][-CHOICE]-v2`.
Repeat submission returns the identical recorded job; another command/GPU under
that name is refused. `job.py` receipts remain under `$R/jobs`, with original
submission ledgers under `$R/submissions` and copies under `$P/submissions`.
Scientific artifacts live only under `$P`. Failed/incomplete outputs are retained
for diagnosis; this workflow does not silently retry, rename, overwrite or retune.
Any approved recovery needs its own explicit receipt before resuming dependencies.

The calibration barrier requires all18 fits and every distinct selected/terminal
normal prediction, plus authenticated original references. New attack inference
then requires completed calibration/outer jobs. Evaluation requires all new
test predictions across both blocks before label parsing. Completed original
packages authorize exact reference reuse but cannot bypass these new-fit barriers.

Local synthetic checks (no real model/data/attack artifacts):

```bash
python3 -B -m experiments.optional20261118.copy_prior_checks
```

The source freeze, fit/prediction plans, calibration and attack freezes, native
and outer job receipts, full evaluator CSVs, normal graphs, paired summary and
`summary/receipt.json` form the follow-up audit trail. Bulk arrays/checkpoints stay
outside Git; commit only source, protocol, ledgers and small verified evidence.

The v1 source-freeze attempt failed before creating any new fit: it unnecessarily
required unused reference `steps.jsonl` logs to be direct final-package members.
The completed packages authenticate every consumed reference fit/status/config
and full normal history. The v2 reader uses those bindings and does not read
reference step logs. The original failed receipt and controller journal remain;
no scientific setting changed and v2 uses a new package and job-name suffix.
