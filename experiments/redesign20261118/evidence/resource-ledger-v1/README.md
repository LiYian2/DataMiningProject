# Resource ledger acceptance and provenance

The single authorized `resource-ledger-v1` ran through `secondary_control.checked_submit`, CPU tsp48, the existing two-thread `job.py` wrapper, and no GPU workload. Both the native ledger and its outer job completed successfully (outer exit 0). No second ledger was generated, and no original ledger or scientific result was rewritten.

The original readable output is [RESOURCE_LEDGER.md](RESOURCE_LEDGER.md), with [receipt.json](receipt.json), [accounting.json](accounting.json), all CSVs and the full [native_inventory.json](native_inventory.json). The latter captures every native job body, source path, observation time and byte SHA. Only the direct remote `R/jobs/*/receipt.json` directories were inventoried; archived progress copies and nested producer times were not scanned as extra jobs.

| Recorded quantity | Result |
|---|---:|
| Native job directories | 520 |
| Effective COMPLETED / FAILED | 516 / 1 |
| Known native wrapper runtimes | 517 |
| Missing native runtimes | 3 |
| Unexplained outcomes / unclassified jobs | 0 / 0 |
| Known GPU-workload worker time, summed | 76.764425549 h |
| Known CPU-workload wrapper elapsed time, summed | 0.579297567 h |
| GPU-selected wrapper elapsed time, summed | 76.770957980 h |
| Slurm GPU-selected jobs excluded from container unions | 19 |

The sole failed job is `hai-prepare-v1`; its native runtime is retained. GPU workload is a command/workload classification, not a measurement that the GPU remained active throughout each wrapper. CPU wrapper elapsed hours are not consumed CPU-hours; no multiplication by thread count, utilization estimate, energy estimate or billing estimate is made. The GPU-selected total additionally includes the CPU-only baseline benchmark that reserved a GPU allocation.

| Same-container binding | Union of recorded terminal-wrapper intervals | Sum of known wrapper times | Included / omitted intervals |
|---|---:|---:|---:|
| `f71de4630dd3/container-index-0` | 10.312219554 h | 32.361852148 h | 221 / 1 |
| `f71de4630dd3/container-index-1` | 13.851983293 h | 44.020363974 h | 230 / 1 |

These unions describe coverage by known wrapper intervals on each container hostname/index binding. They are not exclusive physical-GPU hours, compute-active hours, total campaign wall time or allocated-resource billing. Other workloads can coexist inside those intervals. Slurm local CUDA indices do not establish a cross-job physical-card identity and are not merged into these unions. Missing and superseded intervals are omitted, not reconstructed from an administrative timestamp.

The three missing runtimes are explicit:

- `official-label-2021-v1`: preserved native RUNNING receipt, authenticated effective SUPERSEDED; native seconds NA. The separate tsp observation is 4,067.827393 seconds.
- `official-score-2021-v1`: preserved native RUNNING receipt, authenticated effective SUPERSEDED; native seconds NA. The separate tsp observation is 4,067.568359 seconds.
- `resource-ledger-v1`: ACCOUNTING_SELF_RUNNING at inventory capture, native seconds NA. Its outer job subsequently finished in 70.164776421 seconds; this later duration is preserved in `jobs/resource-ledger-v1/receipt.json` and is not added back into the original snapshot totals.

The two superseded tsp observations are not native completion durations and are not included in worker totals or interval unions. Their original administrative records are archived under `official/`. The own-wrapper observation is preserved as its exact original RUNNING body and captured SHA in the hashed inventory output. Its mutable source path is excluded from the strict input inventory; completing the wrapper did not invalidate the ledger. All other 519 native receipts are strict terminal or authenticated-superseded inputs.

The category tables preserve execution scope. There are 30 completed HAI formal training wrappers, nine prior formal wrappers and four current official training attempts; the two superseded official attempts remain separate. These wrapper counts do not replace the scientific identity registry, which also includes historical models. Ten continuous budget-pilot trajectories contain 30 continuation wrapper segments. The inventory also retains three window pilots, eight prior pilots, ten normal MC jobs, 347 neural inference workers, ten formal cost debug jobs, nine GPU normal-debug jobs and one CPU normal-debug job. Full category hours and all other CPU/admission/replay stages remain in `category_summary.csv`; no producer attempts are added a second time. Pre-campaign historical fitting, unwrapped manual work/transfers and queue waiting are outside this inventory.

[Independent acceptance](selection/resource-ledger-v1-acceptance.json) verified both final package identities and all 4,215 strict input hashes, all nine native output hashes, 520 raw receipt snapshots, category/trajectory totals and an independent endpoint-sweep calculation of each container interval union. It verified that all strict hashes remain valid after the ledger's outer job completed. `native_duration_accounting_complete=false` is correct: COMPLETED means this authenticated inventory exists, not that every job cost was measured.

The bound final package SHAs are main `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523` and enhancement `1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283`. The native ledger receipt SHA is `cffcac8b2b9fb2275de1103f4aad8be1ff727182f79f6ef75801f68f2ef2e078`; independent acceptance SHA is `309bf55ce3df87e923e9f59ca97220d50df25dc1b69a6f43075461dbf676c1d0`.

This archive preserves 19 original files, 3,572,432 bytes, including the original remote archive inventory; every transfer was checked for exact size and SHA. The native ledger outputs are at the archive root; completed job, submission, intent/acceptance and supersession originals retain their relative subdirectories. `evidence_manifest.json` authenticates all originals plus this separately identified explanatory README. No arrays, model parameters, performance arrays or new measurements were loaded to construct or independently check the resource inventory.
