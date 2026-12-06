# Recorded resource inventory

This reporting consumer runs after both final scientific packages. It reads only
execution metadata from the direct `R/jobs/*/receipt.json` directories and the
preserved `R/official/*/superseded.json` administrative records. Progress/evidence
copies are never recursively scanned. Both final receipt identities and their
artifact hashes are authenticated; model/prediction arrays are never parsed.

Future command, under the existing two-thread CPU job wrapper:

```sh
.venv/bin/python -B -m experiments.redesign20261118.resource_ledger \
  --results-dir results/redesign20261118 \
  --main-package-receipt results/redesign20261118/main-package-receipt.json \
  --enhancement-package-receipt results/redesign20261118/enhancement-v1/enhancement-package-receipt.json \
  --out results/redesign20261118/resource-ledger-v1
```

Outputs are raw `native_inventory.json`, `jobs.csv`, category/trajectory tables,
per-container-GPU interval coverage and merged intervals, missing-runtime rows,
`accounting.json`, `RESOURCE_LEDGER.md`, and a hash-authenticated `receipt.json`.
This is an additional final-report artifact. It does not alter the frozen main
specification, package receipts, scientific fit counts, models, or scheduling.

Native `seconds` supplies worker runtime for completed/failed wrappers only.
Concurrent durations are summed as worker-hours. Separately, the union of native
start/end intervals is computed within each same-container hostname/index binding
for wrapper GPU 0/1. This union is neither exclusive GPU usage nor measured GPU
activity, billing, CPU utilization, or energy. Slurm local CUDA indices are not
merged into physical GPU identities. GPU-selected CPU-only baseline benchmarks
retain their allocation mode but are classified as CPU workload.

Superseded records must exactly match the preserved native receipt and authenticate
the historical admission. They resolve the old RUNNING status as SUPERSEDED, with
native duration NA. Their observed tsp runtime snapshot and administrative end
remain separate columns, never added to completed worker totals or interval
unions. Missing native values are explicit NA in CSV and null in JSON. No duration
is extrapolated from the current time. Failed jobs remain visible and counted.

Continuous pilots group by their --out trajectory while retaining every wrapper
continuation segment. Requested update budgets are metadata, not inferred actual
training counts. Nested producer attempts are not added twice to wrapper time.
Queue waits, manual work outside job wrappers, and pre-campaign historical fitting
are outside the inventory. The ledger's own live enclosing wrapper is marked
ACCOUNTING_SELF_RUNNING and has no invented completion runtime.

Each native receipt is captured with one read_bytes operation and parsed/hashed
from those same bytes. Terminal and authenticated superseded receipts enter the
strict input hash inventory. Live/unknown receipts are observations: their source
path, captured SHA, observation UTC and exact original text are preserved inside
the hashed native_inventory.json output, but their mutable source paths are not
claimed as permanent inputs. Finishing the outer ledger job therefore cannot
invalidate its already captured inventory.

`status=COMPLETED` means the inventory was assembled, with both final packages
bound. `native_duration_accounting_complete` separately states whether every
wrapper has a native runtime; unresolved/missing/superseded rows remain explicit.
The existing two superseded attempts make full native-duration coverage false.

Verification uses `python -B -m experiments.redesign20261118.resource_ledger_checks`:
ten tagged temporary metadata tests cover concurrency union versus sums,
continuation trajectories, final receipt identity/tampering, supersession, failed
and missing jobs, own-wrapper accounting and later completion, known model_checks classification,
and Slurm/CPU distinctions. No real
resource ledger, model, training, GPU task, or measurement is executed by them.
