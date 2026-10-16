# Four-cell frozen evaluation contract — 2026-10-17

Implements the prospective attack section of `FACTORIAL_PROTOCOL.md`; training
code and protocol remain unchanged. All four factorial cells must be COMPLETED.
This is one matched training seed2021, not a seed expansion or new detector pilot.

The launcher freezes `evaluate_factorial.py` and this file in
`FACTORIAL_EVALUATION_FREEZE.json` (basename→SHA256), then schedules the evaluator
inside the allocated A40 container. The script also verifies the existing training
freeze and every training source inventory. It performs no download, SSH, queue
submission, fitting, threshold change, train4 read or score selection.

```sh
cd /hpc2hdd/home/aiaa3111_l02_011/dm
.venv/bin/python experiments/evidence_paths/evaluate_factorial.py
```

Output: `results/evidence_paths/factorial-attacks-v1`, created with
`exist_ok=False`. Any failed directory and replay evidence must be retained.

## Ordered contract

1. Freeze all four checkpoints and existing q99 thresholds, equal backbone
   configurations, initialization digests, training/preprocessing source hashes,
   frozen extra scaler, original base scaler, paired raw feature sources and
   evaluation source. Require A40, matching PyTorch version,1152 updates and the
   fixed386726720-parameter recipe in all four training manifests. The existing
   event CSV is hashed here but parsed only after all predictions are saved.
2. Build both attack inputs using exact existing column names and timestamps:
   test1's first53248 rows and test2's first229376. The original paired-data
   manifest authenticates raw HAI/End files. Verify the HAI prefix reproduces the
   original scaled29 cached columns exactly. Retain those cached values, transform
   `DM-PWIT-03`, `DM-HT01-D`, `DM-TWIT-04` with the prepared extra scaler into29:32,
   and leave32:50 zero. No scaler is refit. `copy` uses measured0:3 in29:32 via the
   unchanged training adapter. Missing names/alignment/hash disagreements stop;
   no aliases, nearest joins, new attack mappings or rows are invented.
3. For each cell, require exact A40 validation1 residual and all three score
   replays before its attack inference. Use the unchanged normal helper/RNG,
   preserve requires_grad flags, and save actual residuals if replay fails.
   Predict both recordings with common RNG2021+record×1000000+window. Save all
   eight residual arrays and24 time/frequency/joint score arrays before parsing
   any labels. Preserve model parameters/buffers and confirm no gradients.
4. Only after the32-file prediction barrier, parse existing event eligibility and
   labels. Require all52 intervals to reconstruct the stored labels exactly, with
   14/38 events and4/9 partially direct-target-eligible events. Use the same8-point
   warmup exclusion, strict score>threshold, no point adjustment and no selection.

## Fixed reports

-24 candidate/record metric rows: AP, ROC-AUC, precision/recall/F1, label-normal
  FPR, false-alarm episodes per normal hour, event recall, mean/median event coverage.
  False-alarm episodes are runs in alarm AND label-normal, broken by attack periods.
-624 event rows, including all misses and unlocalizable events. Rankings use mean
  channel contribution across the complete event and stable target-order ties.
- Joint detected-and-Hit@1/3/5 and detected-and-Recall@k, plus ordinary Hit/Recall,
  on all13 partially eligible events and by recording. Misses remain in the joint
  denominator. Recall uses only named direct targets present in the fixed15.
- Signed real−copy differences within each mask, then
  `(frequency-real−frequency-copy)−(shared-real−shared-copy)`, for each record and
  score form. Report all four constituent values. Detection and localization
  contrasts are separate tables. FPR/alarm burden prefer lower values; other
  reported performance metrics prefer higher. Raw signs are never reversed.

All twelve cell/score combinations are retained. No positive AP interaction is
presented alone when false alarms or coverage worsen. These are descriptive
one-seed contrasts on already-observed attacks, with no significance or new
holdout claim. The13 eligible events have partial target coverage, not full causal
root truth. Offline window predictions include future samples; first-hit row
offset is descriptive and does not establish online detection latency.

The output includes source snapshots, frozen input metadata, new paired feature
arrays and hashes, exact replay checks, prediction barrier, label audit, model
integrity checks, metrics/events/localization/contrast tables, runtime and status.
