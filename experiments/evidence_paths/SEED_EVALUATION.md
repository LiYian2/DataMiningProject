# Three-seed reference evaluation — frozen design, 2026-10-17

This evaluates only `reference-{2021,3021,4021}-v1`, each trained on the allocated
A40 with the unchanged existing-context CATCH recipe. All have 50 tokens, the same
first15 scored targets, existing29 observations and21 zero slots, 386726720
parameters,12 epochs and1152 updates. It evaluates no information-path pilot and
does not select a seed or score form. No train4, training or threshold fitting.

Run only after all three reference statuses are COMPLETED, inside the allocated
container reached through dm1 then docker:

```sh
cd /hpc2hdd/home/aiaa3111_l02_011/dm
.venv/bin/python experiments/evidence_paths/evaluate_references.py
```

The parent agent manages tsp queue placement and actual container paths. This
script does not submit work. Its output is a new directory
`results/evidence_paths/reference-attacks-v1`; an existing directory causes an
immediate failure. Failed outputs must be preserved, not deleted for a rerun.

## Order and replay contract

1. Require all three complete A40 fits with the intended seeds, updates, parameter
   counts and common evaluation RNG. Check their checkpoint digests against the
   training manifests and require identical backbone configurations. Freeze the
   three checkpoint/threshold files, model configurations, normal inputs/scaler,
   paired attack-feature arrays, existing event-table digest, and source inventory.
   Copy imported local source files and the complete CATCH implementation into
   the output, plus reference training metadata/protocol snapshots. Label arrays
   and the event CSV are not parsed at this stage.
2. On A40, replay each saved validation1 residual array exactly using the existing
   `relations.train_catch.residuals_for` function. Normal RNG is
   `2021 + record*100000 + absolute_window_start//2048`, common to all training seeds.
   Recompute time/frequency/joint normal scores and require exact equality too.
   Preserve the original `requires_grad=True` flags; use eval/inference_mode and
   no optimizer. A failure saves the actual replay array and stops, without a
   tolerance relaxation. Hash all model parameters and buffers before/after
   inference and require equality with no gradients.
3. Predict the previously frozen test1 prefix53248 and test2 prefix229376, with
   `existing` inputs. Attack RNG is `2021 + record*1000000 + window`, common to all
   seeds. Save six residual arrays and all18 score arrays, check frozen inputs
   again, then persist the prediction-status barrier and output digests.
4. Only then parse the event eligibility CSV and label arrays. Require all52 event
   intervals to reconstruct labels exactly:14 events in test1,38 in test2, with
   four/nine partially direct-target-eligible events respectively. No threshold,
   score weight or candidate can change after labels are loaded.

`normal_scores.csv` is included in the required frozen input inventory. The exact
numerical replay contract is the saved validation1 residual and score arrays.

## Fixed scores and metrics

Reuse `relations.train_catch.energies` exactly: mean squared target residuals for
time; the existing256-point/stride32 frequency residual score; joint=time+.05×frequency.
Each of the nine candidates retains its own previously saved normal-calibration
q99 threshold, using strict `score > threshold`. No attack threshold fitting or
point adjustment. Exclude the first8 points of each record to match the historical
common comparison interval. Preserve all complete2048-point windows.

Report per record/candidate AP, ROC-AUC, precision/recall/F1, label-normal FPR,
false-alarm episodes per label-normal hour, event hits, and mean/median within-event
coverage. A false-alarm episode is a contiguous run in `alarm AND label-normal`;
attack intervals break such runs. Mean event coverage weights each event equally.
First-hit row offset is a descriptive offline metric, not causal online latency:
CATCH can see future points inside its window.

For every event, rank the15 channels by mean contribution over its complete event
interval, with stable target-order tie breaking. Keep ranks for misses too. On the
13 partially direct-target-covered events, report Hit@1/3/5, Recall@1/3/5, joint
detected-and-Hit@k, and detected-and-Recall@k. Recall divides by the named direct
targets that are actually in the fixed15-target scoring set. Misses count as zero
joint success; all13 stay in the denominator. No event has complete recorded root
truth, and a high residual on another channel can be real process propagation.

For each of all52 attacks, each score form and k∈{1,3,5}, compute top-k set Jaccard
for all three unordered training-seed pairs. Save detection flags and eligibility
alongside each value. Summarize both all52 and the partial-direct13 subsets without
conditioning on detection. Stable wrong ranks remain possible: Jaccard is not a
localization accuracy metric. The three seed-pair overlaps are dependent.

Report every seed and mean/sample-standard-deviation for the fixed metrics, using
the same inference random stream to isolate checkpoint/training variation.
This does not measure inference-seed variation or data-sampling uncertainty.
No best-seed/score selection, confidence claim from three seeds, or reuse of the
many dependent synthetic cases as independent real attacks is permitted.

## Outputs and interpretation

- `source_freeze.json`, `source_inventory.json`, copied `source/` and `frozen_inputs/`.
- `replay.json`, `normal_replay/`, `model_state_checks.json`.
- Six residual arrays and18 scores, `prediction_status.json` with their hashes.
- `label_audit.json`,18-row `metrics.csv`,468-row `events_and_localization.csv`.
- `localization_all13.csv`, `localization_by_record.csv`, across-seed summaries.
-1404-row `ranking_jaccard_by_event.csv`, plus all52/partial-direct13 summaries.
- `manifest.json` and `status.json`; failures preserve their phase and traceback.

Both attack recordings have already been observed in earlier research. This is an
exploratory reproducibility/uncertainty assessment, not an independent attack
confirmation. Normal best epochs at the budget boundary remain evidence of a
limited training budget, not proof of convergence. Historical A800 training and
official reproduction outputs remain untouched.
