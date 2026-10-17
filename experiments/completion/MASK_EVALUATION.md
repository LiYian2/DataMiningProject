# Frozen evaluation of the missing mask/input cells

This is an evaluation and small-table completion of `MASK_PROTOCOL.md`, with no
new fitting, threshold search, cell selection, or train4 access. Both attack
prefixes have already been examined. This round cannot provide a fresh test or
establish a cross-seed interaction.

## Fixed cells and sources

| Mask | Zero extra inputs | Three real extra inputs | Copy3 auxiliary |
|---|---|---|---|
| Frequency-specific | `results/evidence_paths/reference-2021-v1` | `factorial-frequency-real-2021-v1` | `factorial-frequency-copy-2021-v1` |
| Shared across frequencies | `results/completion/mask-v1/shared-zero` | `factorial-shared-real-2021-v1` | `factorial-shared-copy-2021-v1` |
| Strict diagonal | `results/completion/mask-v1/independent-zero` | `results/completion/mask-v1/independent-real` | Not fitted |

The abbreviated factorial paths are under `results/evidence_paths/`. The primary
comparison has six cells; the two existing copy cells remain an explicitly
separate auxiliary comparison. Only the three new completion checkpoints require
attack prediction. The five retained cells reuse their saved attack results;
reference uses training seed2021 only, not the three-seed average.

All eight cells have seed2021, 50 slots, the original29 inputs and15 scored
targets, window2048,12 epochs/1152 updates, and the same initial state and backbone
configuration. The numerical training and normal-only checkpoint selection rules
are unchanged. Strict diagonal attention blocks cross-channel forward access at
fixed weights; shared network weights and the all-channel contrastive objective
remain. Equal instantiated parameter count does not establish equal effective
capacity. The independent input-replacement checks in the training preflight and
selected-checkpoint records must pass before evaluation.

## Freeze before prediction

The parent launcher creates `experiments/completion/MASK_EVALUATION_FREEZE.json`
after all three training folders report `COMPLETED`, before launching this
evaluator. This file is separate from the already-frozen training protocol.

```json
{
  "schema_version": 1,
  "source": {
    "experiments/completion/mask_evaluate.py": "SHA256",
    "experiments/completion/mask_summary.py": "SHA256",
    "experiments/completion/MASK_EVALUATION.md": "SHA256",
    "experiments/evidence_paths/evaluate_factorial.py": "SHA256"
  },
  "candidates": {
    "shared-zero": {
      "directory": "results/completion/mask-v1/shared-zero",
      "checkpoint_sha256": "COPY FROM COMPLETED TRAINING MANIFEST",
      "files_sha256": {
        "status.json": "SHA256",
        "manifest.json": "SHA256",
        "backbone_config.json": "SHA256",
        "cell_config.json": "SHA256",
        "thresholds.json": "SHA256"
      }
    }
  }
}
```

Include **all three** candidate entries: `shared-zero`, `independent-zero`, and
`independent-real`. The abbreviated example shows one entry. The five listed small
files per candidate are mandatory; additional same-folder small-file hashes are
allowed. Do not add `checkpoint.pt` to `files_sha256`. Copy its already-recorded
digest from `manifest.json`; do not rehash large weights on the login node.

The evaluator checks actual checkpoint bytes once inside the allocated A40 job,
then verifies the loaded tensor state against the training manifest and checks
that checkpoint file size, modification time, and inode remain unchanged. This
does not claim a second full byte rehash at the end. All imported project source
is snapshotted, with the existing `MASK_FREEZE.json` checked. Normal cache, scaler,
attack source, event-eligibility and label-file bytes are hashed before prediction;
hashing a label file does not parse its values. The runtime freeze also records
normal residual/score hashes, thresholds, configurations and evaluation RNGs.

## Prediction, then labels

`mask_evaluate.py` imports the old evaluator's exact timestamp-pairing helper,
energy transform, model controls, strict attention, and event calculation. It
uses the completion wrapper's zero/real input constructor. Old source files are
not edited.

- HAI test1 uses its first53248 rows; test2 uses its first229376 rows. Both are
  exact multiples of2048. Labels must reconstruct the same14+38 event intervals.
- Original29 values must match the old attack cache exactly. Real extra slots
  29:32 are the timestamp-paired `DM-PWIT-03`, `DM-HT01-D`, and `DM-TWIT-04`,
  transformed by the frozen extra scaler fitted on normal train1/2 only. Slots
  32:50 remain zero; the zero condition sets slots29:50 to zero. No new mapping,
  alias resolution, lag, scaler fit, or context substitution is introduced here.
- Each selected checkpoint must reproduce its saved validation1 residuals and
  all three scores **exactly** on A40. RNG is
  `2021 + record*100000 + absolute_start//2048`. A mismatch saves actual residuals
  and fails; no tolerance relaxation or threshold adjustment is permitted.
- Attack RNG is `2021 + record*1000000 + window`. Save six residual arrays and
  eighteen score arrays across all three cells and both records before reading
  event eligibility or binary labels. `prediction_status.json` records this
  barrier. File hashes and unchanged model state are checked.
- Time, frequency, and joint=`time + .05*frequency` are all retained. Each cell
  keeps its own previously saved normal pooled-calibration99th-percentile
  threshold, with strict `score > threshold`. This evaluator never recalibrates.
- Point metrics exclude the common first8 rows. Event intervals are unchanged
  and start after that warmup. Report AP, ROC AUC, precision/recall/F1, normal FPR,
  false-alarm episodes per normal hour, event hit rate, and macro/median internal
  event coverage. A first-hit row offset is descriptive: the model sees future
  observations within an offline window, so this is not online latency.
- Rank15 targets by mean per-channel contribution over the **whole event**,
  without filtering to alarmed rows. Retain all52 events for each cell/score.
  The partial-localization denominator is always all13 eligible events
  (test1:4; test2:9), including misses. Report Hit/Recall@1,3,5 and joint
  detection-plus-Hit/Recall, with zero joint credit on a miss. None of the52
  events has every named target covered by the15 scored channels; these are
  partial direct-target checks, not verified causal root-cause localization.

New evaluation output is `results/completion/mask-attacks-v1`, created with
`exist_ok=False`. It contains18 metric rows,468 event rows,9 all13-localization
rows and18 record-localization rows, plus residuals, scores, replay, source,
input, label and state audits. Any failure preserves the partial folder and a
phase-specific failure status. Do not overwrite it for a retry.

## Complete small-table comparison

`mask_summary.py` reads CSV/JSON only, verifies all eight training configurations
and initial digests, and writes a new `results/completion/mask-summary-v1` folder.
It requires both old attack evaluations and the new one to be complete. Saved
thresholds must match the normal and attack metric tables. Per-event coverage
must reproduce the aggregate event metrics; all13 localization is recomputed
from the saved rankings/truth/hits and checked against existing aggregate tables.

The combined tables preserve120 normal-score rows,600 channel-error rows,
1920 synthetic cases,48 attack-metric rows,1248 event rows,24 all13-localization
rows, and48 record-localization rows. The240 synthetic cases per cell are the
existing8 train3 backgrounds ×15 targets ×2 signs, with ±3 standardized-unit
shifts in the central128 rows. Retain preexisting and newly introduced alarm
coverage, event hit, target Hit@1/3, joint Hit@1/3 and out-of-valve-range fractions.
These dependent digital probes are not physical attacks or240 independent data
replicates. Aggregate by all240, target, background and sign; denominator checks
are240,16,30 and120 respectively.

For every reported normal MSE/FPR/score, probe, attack and localization metric:

1. Primary within-mask effect is **real − zero** for each of the three masks.
2. Primary interactions are the differences between those effects, in the fixed
   order frequency−shared, frequency−independent, shared−independent.
3. The existing **real − copy** effects and their frequency−shared interaction
   go into `contrasts_copy_auxiliary.csv`, separate from `contrasts_main.csv`.

Signs stay raw; the tables also state whether lower or higher is preferable.
Threshold and mean-score contrasts are descriptive because each cell has its
own calibration. Event detection and all13 partial-localization contrasts retain
individual events as well as aggregate tables. No best cell, best score, p-value,
equivalence assertion, or interaction confidence interval is produced. Earlier
three-seed reference variability cannot be used as factorial uncertainty.

The reference's old `channel_mse.csv` lacks bias and residual variance. Those
fields stay missing for that cell; only MSE has a full eight-cell error contrast.
Recorded training cost and checkpoint digests are copied from manifests, without
loading weights. All96 epoch-history rows are preserved, and initial-probe
gradient-bearing parameter counts come from the existing preflight tables; these
counts are not treated as an estimate of effective statistical capacity.
Input/output CSV/JSON hashes and source copies make the summary
traceable; the summary does not certify a clean from-raw rerun.

## Commands and verification boundary

After the separate source/checkpoint freeze, run on the allocated container:

```bash
.venv/bin/python experiments/completion/mask_evaluate.py
.venv/bin/python experiments/completion/mask_summary.py
```

The summary also accepts `--root /path/to/project` and `--out /new/output/path`
for a complete local copy preserving the `results/` layout. The only built-in
small fixture is `mask_summary.py --self-check`, which checks contrast signs,
strict Boolean handling, and a13-event denominator containing misses. Syntax and
small-table fixture checks do not establish successful GPU replay or evaluation;
only completed runtime manifests do. No new training is authorized by these
commands or by a favorable exploratory attack result.
