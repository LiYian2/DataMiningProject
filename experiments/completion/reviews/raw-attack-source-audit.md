# Raw attack lane: independent source audit

2026-10-17. **PASS for source readiness after the resolved path fix; actual
execution is still required.** I reviewed the new `reproduce/attack.py`,
`attack_metrics.py`, `attack.sbatch`, `ATTACK_PROTOCOL.md`, contract and assets
against the normal recipe and historical `evidence_paths/evaluate_references.py`.
I did not SSH, fit a model, run inference, read raw attack data or execute the
new scoring functions. Checks here used source and small existing metadata/tables.

The lane correctly extends the already executed fresh normal fit to original
attack feature CSVs and original label CSVs. It is a representative R50 CATCH
seed2021 reproduction, not a new holdout or fresh rerun of every model.

## Resolved finding and entry dependencies

The initial final-source check used the recipe's `ROOT` for every file even when
`--root` supplied another runtime/data root. That could fail a valid relocated
run or check the wrong runtime copy. The author fixed it: recipe paths resolve
under `HERE`; runtime and lock files resolve under the supplied root. I inspected
the corrected code. No model, score or threshold changed in that repair.

The normal comparator writes `COMPLETED` when its comparison has finished, even
if `comparison.all_exact` is false. A caller must not equate these two states.
The new attack lane does not require that historical comparator: this is
appropriate for a reader generating a new normal run without old result trees.
Instead it binds the fresh preparation/run/checkpoint, verifies the source and
runtime contract, replays fresh normal predictions exactly, and finally requires
the fixed reference state, thresholds, predictions and tables to match. For the
owner's particular normal run, the separate actual 314/314 result remains the
evidence for full normal/baseline equality.

I independently checked that all six normal helper/configuration files checked
by `freeze()` match the executed fresh run's source ledger. All 12 runtime pins
also match. The updated entry additionally binds `pyproject.toml`/`uv.lock` to
that ledger and freezes the three prepared arrays. This audit did not inspect
remote installed packages; the job checks recorded runtime versions itself.

## Numerical and label contract

| Stage | Reviewed behavior and historical match |
|---|---|
| Active inputs | Ordered T15 + existing14 HAI columns. Raw CSV parsing uses the same pandas runtime, then float64 columnwise standardization and C-contiguous float32. A fitted 50-column scaler is used without refitting. |
| Inactive slots | Remaining21 raw slots are filled with fitted means and explicitly zeroed after transformation. StandardScaler is columnwise, so inactive HAIEnd attack values cannot affect active29. No HAIEnd attack file is needed or read. |
| Data support | Full feature files are authenticated by byte size/SHA and unique1Hz timestamps. Prefixes are53248/229376, determined by2048 divisibility; excluded tails are752/1024 rows. |
| Model | Only the fresh normal checkpoint is loaded; literal config, parameter count, updates and selected-state digest are bound. Original frequency control and strict blocked-edge attention are retained. All parameter gradient flags stay true, evaluation uses inference mode, and before/after state hashes must match. |
| Normal replay | Sixteen validation1 windows replay the fresh residual array and three score arrays, with dtype and exact value equality. A failure saves the actual residuals and stops before attack inference. This is four checks, not the previous314-check whole-normal comparison. |
| RNG/layout | B1/2048 windows, C-float32, Torch threads4 and original deterministic settings. Normal seed is2021+record×100000+absolute_start//2048; attack seed is2021+record×1000000+window. There are138 attack forwards. |
| Residual/scoring | Observation−prediction on target15. Saving float32 directly is numerically identical to historical finite float32→float64→float32 round-trip. Float64 squared residual, FFT256/stride32 geometric cover and joint=time+.05frequency use the frozen normal implementation. |
| Calibration | Fresh normal pooled-calibration q99 thresholds are read unchanged; strict score>threshold. No training, calibration or score selection occurs in the attack stage. |
| Prediction barrier | Two residuals and six scores are persisted and hashed before label or eligibility parsing. Source snapshots/hash checks copy metadata bytes earlier; they do not use label values in the model. This is control-flow separation, not an OS sandbox or previously unseen-label claim. |
| Label reconstruction | Original label dtype is saved before boolean conversion and must reproduce the frozen prefix NPY hash. Test1 uses exact seconds. Test2 uses original row order with every label timestamp matching feature.floor('min'); no duplicate-minute join or inferred second ordering. |
| Point evaluation | Original first8 rows are excluded, with no point adjustment. AP, ROC, precision/recall/F1, normal FPR, normal hours and contiguous false-alarm episodes preserve the historical expressions and support. |
| Event/retrieval evaluation | All52 intervals must reconstruct the raw prefix labels exactly. All events get full-interval, stable target rankings; misses remain. The13 partial direct-target events define Hit/Recall and joint detection/retrieval denominators at k=1,3,5. |

The event metadata's unresolved aliases remain unresolved. The added check that
`manual_targets ∩ T15 == direct_scored_targets` holds for all52 rows of the
versioned asset. Fourteen/38 events and4/9 eligible events split by record are
preserved. None has complete named-target coverage; this remains partial direct
target retrieval, not causal root-cause localization. First-hit offsets use
offline whole-window predictions and must not be called online latency.

## Comparison assets and acceptance

All six asset SHA256s match `attack_contract.json`. I independently reconstructed
the four reference tables by retaining the original historical CSV lines with
seed2021; all four assets are byte-identical to those filtered lines. They contain
6 metric rows,156 event rows,3 all13 rows and6 by-record rows. Their original
multi-seed source hashes match the available local historical files.

The expected reference is parsed only after new predictions and metrics exist.
There are16 final checks: selected-state digest, three thresholds, eight NPY
file hashes and four exact CSV DataFrame comparisons. CSV parsing uses
`float_precision='round_trip'` and `assert_frame_equal(check_exact=True)`, retaining
column/row order and dtype checks. CSV byte equality is separately recorded;
`all_exact` currently requires field equality, not that extra byte flag. Actual
acceptance should inspect the four byte flags too before claiming byte equality.
No tolerance or alignment adjustment is allowed after a failure.

The job refuses an existing output directory and writes a phase-specific failed
status on error. Its normal Slurm A40 request is one GPU,4 CPUs,16GB and5 minutes;
the launcher contains no SSH or resubmission. Runtime/source/input hashes are
rechecked before completion. The reviewer did not validate scheduler execution
or the timing estimate; those require the actual receipt and artifacts.

## What remains to be verified by the real run

Require a successful scheduler receipt, `status=COMPLETED`, all four normal
replays exact, two raw-label prefix hashes exact, unchanged model/flags and
inputs/sources, all16 final checks true, and the four table byte flags observed.
Rehash the available small manifests/tables and compare them with frozen source
assets; do not infer success merely from an exit code or printed boolean.

Together with the existing normal clean run, success would establish a staged
raw-normal→fresh CATCH fit→raw-attack prediction→original-label metric chain in
the disclosed existing environment. The reader must obtain the pinned raw
files, preserve the locked source/import tree, run the normal recipe and then
this entry. No historical numerical arrays or trained weights are required;
expected historical metadata are deliberately versioned comparison assets.

This attack lane scores CATCH only. PCA/IF clean reproduction currently covers
normal fitting/scoring; it is not extended to fresh attack scoring by this
script. Neither this lane nor the CPU saved-prediction metric replay certifies
all exploratory models, a fresh environment installation, an independent
algorithm implementation, cross-device determinism or new attack generalization.

Reviewed source hashes are recorded below; a later change requires review of
the changed portion before treating this verdict as applicable.

| File | SHA256 |
|---|---|
| attack.py | dec8dcfd28539c69d2e948f776fc01c93f6281c61e7410cbeeb9be4d9313680c |
| attack_metrics.py | f3c32d96a9f3a7d75509ec1c1751dbc3a5aa5935e6cd8a9f123a9b7f4bedfdee |
| attack.sbatch | 875a4e08543ac8f726d89fbe6ba1b03b73f6ce75b55ff8df9e763ed47c0c0107 |
| ATTACK_PROTOCOL.md | 626ec139d79ef7ba8397ee1106e9a1deee99d9d952e75da0a3e61f407fda3d12 |
| attack_contract.json | e879e71a6c398a9d80502c030ec4ebb076f48c6cefb510803e03be59e5b783e8 |
