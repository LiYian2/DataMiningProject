# Calibration downstream execution

The root scheduler owns the already submitted six fits. `calibration_post.py` never submits fits, changes capacity, interrupts tasks or changes a scientific choice. It is a lightweight administrative process in the allocated container; GPU/CPU work is always a direct child of the existing two-thread durable job wrapper, submitted through `secondary_control.checked_submit`.

After the root announces all six fit submissions, launch one controller under a durable log/session:

```sh
.venv/bin/python -B -m experiments.swat20261118.calibration_post \
  --package-dir results/swat20261118/calibration-v1 \
  --control-dir results/swat20261118/calibration-v1-post-control
```

`--plan` only validates and displays downstream commands. Polling defaults to 60 seconds and is never below20. The control directory must be outside the scientific package. A filesystem lock prevents simultaneous controllers. Source hashes, initial freeze/plan identity, commands, per-task immutable intent, submission ledger and journal persist. Restarting checks the same identities and recovers existing submissions; it never retries a failed scientific attempt or overwrites partial output. A missing submission acknowledgement with an already existing job requires explicit receipt reconciliation, not duplicate execution. Completed final acceptance is verified on restart.

Order is six fit native+outer completions → CPU `freeze-models` → six GPU `calibrate` → CPU `freeze-tests` → six GPU `evaluate` → CPU `calibration_summary summarize` → CPU independent `audit calibration` → CPU `calibration_summary complete`. Calibration and evaluation use an alternating 0/1 card assignment, three tasks per card; existing queue capacity remains unchanged. Both metadata freeze stages and every compute predecessor require native plus outer terminal success. No attack values are read by this administrative controller. A real failure stops the chain and preserves all evidence.

The independent audit command is:

```sh
.venv/bin/python -B -m experiments.swat20261118.audit calibration \
  --package-dir results/swat20261118/calibration-v1 \
  --out results/swat20261118/calibration-v1/independent-audit \
  --job-name swat-calibration-independent-audit-v1 --threads 2
```

It requires the completed summary and its predecessors, not a final package, so there is no circular gate. The final assembler binds both its receipt and successful outer job. It authenticates the final MAIN identity, original data/cache, frozen producer files, six fits, normal thresholds/RNG, saved predictions, summary and audit. Its own outer job is checked only after it exits; the controller's `completion_acceptance.json` binds that finished job, the other completed jobs and the immutable `package_receipt.json`. It does not self-hash a RUNNING outer receipt.

`summary/` contains `point_metrics.csv` (24 raw rows), `point_summary.csv` (descriptive mean/sample SD, with available/unavailable counts), `label_runs.csv` (420 raw rows), `label_run_counts.csv` (12 raw identity/quantile counts), `label_run_summary.csv`, `calibration.csv` (12 rows), `training.csv`, `fit_identities.csv` (6 rows), two PNG/PDF figures and `RESULTS.md`. No null, negative or failed case is replaced by zero or dropped. AP/ROC are repeated across thresholds because they use the same score vector. The full-support and common-prefix tables remain separate.

The final receipt is `calibration-v1/package_receipt.json`, scope `complete_swat_independent_calibration_package`, `final_calibration_package=true`, six formal fits. The receipt is accepted only with its `complete_job` outer COMPLETED/exit0 and the controller acceptance. Original small files are later copied unchanged to `experiments/swat20261118/evidence/calibration-v1/`, with original input CSVs for figures and a complete hash inventory. Checkpoints and large arrays remain remote. The frozen producer protocol and all older packages are unchanged.
