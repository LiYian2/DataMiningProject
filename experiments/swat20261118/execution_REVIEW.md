# SWaT execution-ledger closure review

The ledger is metadata-only and runs directly in the container after both scientific blocks and their independent audits finish. It does not submit tasks, change queue capacity, inspect scores, or rerun models.

The four actual producer/audit endpoints are:

- `results/swat20261118/calibration-v2/package_receipt.json` — `complete_swat_independent_calibration_package`, six fits; require its `complete_job` outer completion.
- `results/swat20261118/calibration-v2/independent-audit/receipt.json` — calibration audit, linked to that package's freeze and summary.
- `results/swat20261118/bridge-v2/summary/receipt.json` — `swat_label_implementation_bridge`, 9 new + 3 original identities; this is the bridge producer receipt, not a nonexistent bridge `package_receipt.json`.
- `results/swat20261118/bridge-v2/independent-audit/receipt.json` — bridge audit, linked to that exact checkpoint freeze and summary.

```bash
.venv/bin/python -B -m experiments.swat20261118.execution \
  --completed-receipt results/swat20261118/calibration-v2/package_receipt.json \
  --completed-receipt results/swat20261118/calibration-v2/independent-audit/receipt.json \
  --completed-receipt results/swat20261118/bridge-v2/summary/receipt.json \
  --completed-receipt results/swat20261118/bridge-v2/independent-audit/receipt.json \
  --cancelled-before-start results/swat20261118/calibration-v1-recorder-retirement/cancelled-before-start.json
```

The original closure accepted any four completed receipts without checking their roles or mutual SHA identities, and could not recover after writing the CSV but before writing the completion JSON. The revised metadata consumer verifies these links, the small summary/audit outputs and critical outer receipts. It binds the scientific manifests without needlessly rehashing all weights again. Each campaign submission is joined to its exact wrapper, dedicated socket and tsp task ID. Both the retained listing and `tsp -s ID` must report `finished`. The original signed E-Level is retained, and both E-Level and wrapper exit are compared modulo 256. Actual A40 records retain `-15`; unsigned 241 is accepted as the equivalent representation. This does not assert that tsp must display 241. Failures and superseded wrappers remain visible and charged. A bridge sampler restart within one wrapper is already included in that wrapper's elapsed time; its native attempt receipts remain in the scientific package and their durations are not added a second time.

Every submission is discovered at closure, so the late `swat-calibration-score-2021-fit-stable-v1` job is counted separately from its failed released attempt. Native `job.py` already writes string GPU IDs; there was no demonstrated zero-GPU-hours error in the actual receipts. Explicit normalization additionally accepts an integer GPU field and is covered by a fixture.

Outputs retain the full three queue listings, the per-job CSV, a PREPARED checkpoint and the final completion JSON. Only the campaign's bound IDs must be terminal; unrelated jobs are not stopped or treated as campaign failures. A retry authenticates the same inputs and reuses byte-identical artifacts, completing missing files before publishing the final marker. Conflicting outputs or changed inputs fail closed; no evidence is overwritten. `--out-dir` allows a distinct reviewed closure directory if a genuinely different campaign state must be retained. A local file lock prevents concurrent closure writers.

Resource interpretation remains wrapper wall time: summed worker-hours and the union of occupied intervals are distinct. They exclude historical reused training, queue waiting and persistent controller daemons; they are not exclusive-device GPU-hours. Zero-length and adjacent half-open intervals are handled explicitly.

## Existing concurrency evidence

The archived [third-worker admission](evidence/execution/third-worker-admission.json) measured the initial score+label pair at 25,105 MiB per A40. The [three-worker comparison](evidence/execution/three-worker-comparison.json) measured 41,446/35,038 MiB, with normalized aggregate throughput only +0.89%/+0.59%. Available device memory was 49,140 MiB in the [preflight](evidence/execution/resource-preflight.json). This supports the existing policy of two heavy workers per card as the measured third-worker wave drains: the observed aggregate improvement is small and the third worker substantially reduces memory headroom.

This is a short, workload-specific observation before full validation/checkpoint phases. GPU0 uses a native-label rate as an approximate reference for the added strict/current worker, and its earlier baseline overlaps a smoke run. It does not establish a statistically significant gain, an optimal full-campaign makespan, or guaranteed future memory/CPU headroom. No new concurrency experiment or queue mutation was performed for this review.

Seven synthetic checks cover the actual four-receipt schemas, failed-to-stable discovery, mixed GPU field types, signal exit normalization, task-level tsp mismatches, full snapshots with unrelated queued work, interval boundaries, interrupted publication/retry, altered outputs and altered prepared resource totals. All files are temporary fixtures; no real completion ledger was generated.

A separate narrow check authenticates the two archived early bridge wrapper receipts against their captured live tsp metadata and runs the parser on those exact original lines. See [signed exit evidence](evidence/audit-execution-v1/signed_exit_check.json). The probe only ran `tsp -l/-s/-i` and read these two receipts/submission descriptors; it performed no queue/process mutation or model/array read.

## Recorder-repair version and pre-start cancellation

The final calibration producer is now `calibration-v2`; its exact summary/complete wrapper module is `calibration_v2_summary`, and its independent audit is `audit_calibration_v2` (no positional subcommand). Closure requires the audit's successful recovery verification, the same previous freeze and selected-mode map, three preserved released score numerical failures, two label recorder failures, and six fresh fits. Existing v1 wrappers and the new v2 wrappers are all discovered from the immutable submissions at closure, so changing the selected scientific package does not discard failed or superseded work. The original bridge auditor remains unchanged.

The sole non-wrapper exception is the authenticated administrative receipt SHA `35bdc70631f947e20106d80c0952c4c21e3c9401a9e40a4221e8276c4f04c2f6` for GPU1 task 391, `swat-calibration-label-4021-fit-v1`. Its original queued row and successful removal, submission SHA, missing wrapper/logs, and confirmed unaddressable ID are required. Closure rechecks the ID is absent and that `tsp -s 391` still reports the expected missing-job error. The ledger records `CANCELLED_BEFORE_START`, zero charged seconds, and no fabricated start/end/host/exit. Other missing wrappers remain errors; failed or terminated workers retain their actual wrapper elapsed time. This exception requires explicit `--cancelled-before-start`, and cannot authorize further cancellations.

The eleven execution checks now include this exact archived administrative receipt, rejection of changed receipt/submission bytes, a wrapper appearing after supposed cancellation, a reappearing queue ID, and v2 summary/audit/fresh-fit command identities. Independent metadata recovery tests exercise the five original failure admissions and six fresh fits without reading result arrays.
