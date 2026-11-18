# Recorded execution resources

Native job directories: 520; known wrapper runtimes: 517; missing runtimes: 3.

Known GPU-workload worker hours (sum of concurrent process runtimes): 76.764426.
Known CPU-workload wrapper hours: 0.579298. These are elapsed times, not CPU-hours consumed.

| Container GPU binding | Covered wrapper interval union (h) | Sum of known wrapper times (h) | Omitted intervals |
|---|---:|---:|---:|
| f71de4630dd3/container-index-0 | 10.312220 | 32.361852 | 1 |
| f71de4630dd3/container-index-1 | 13.851983 | 44.020364 | 1 |

The union describes time covered by natively completed wrapper intervals on the same container hostname/index binding. It is not exclusive GPU use, GPU compute-active time, allocated-resource billing, or energy. Container index stability is limited to that container allocation; no cross-host identity is inferred. Slurm worker durations remain separate because local CUDA indices do not establish a stable physical GPU mapping.

Superseded attempts retain their original RUNNING receipt and authenticated administrative outcome. Native completion runtime remains NA; the observed tsp runtime snapshot and administrative end timestamp are separate columns and never added to totals. Failed jobs with native runtimes remain included. Unexplained RUNNING, missing receipts, and missing durations remain explicit, without extrapolating to the current time. The ledger's own still-running enclosing wrapper, when present, is explicitly marked ACCOUNTING_SELF_RUNNING; its duration is also NA. Live/unknown receipts are captured once as original text plus observation UTC and byte SHA in the authenticated native_inventory.json output; their mutable source paths are excluded from strict input hashes. Terminal and administratively superseded native receipts remain strict inputs. CSV missing values are written as NA.

Continuous pilots are grouped by their --out training trajectory and retain every continuation wrapper segment. Maximum requested update budget is not a claim about actual updates executed. Nested producer attempts are not added again to the enclosing wrapper runtime. Queue waiting, unwrapped manual commands/transfers, and historical model training before this campaign are outside this inventory. GPU-selected CPU-only baseline benchmarks are marked CPU workload while retaining their GPU wrapper allocation mode.

Native duration accounting complete: False. Ledger status COMPLETED means this authenticated inventory was produced; it does not mean every cost was measured.
