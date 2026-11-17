# Observed S3/S4 throughput, normal-training workloads

Read-only capture: 2026-11-17T19:21:12.604067+00:00; container docker-16c2a40. No jobs were submitted, interrupted, or reordered by this audit.

S3 stable workload: one official + two access workers per physical GPU. S4 measured workload: two official + two access workers per physical GPU. Each worker has two numerical threads.

| GPU/profile | Access 200 updates S3 → S4(s) | Validation S3 → S4(s) | Official aggregate iter/s S3 → S4 | Official gain | Access aggregate loss |
|---|---:|---:|---:|---:|---:|
| score/visible | 70.735 → 110.605 | 53.105 → 82.517 | 2.222 → 2.693 | +21.2% | −36.0% |
| label/hidden | 77.101 → 122.192 | 58.701 → 92.233 | 1.282 → 1.525 | +18.9% | −36.9% |

Access windows: updates 2600–3600 inclusive (six adjacent 200-update intervals per controller/copy cell) from the U4000 continuation; visible S4 updates 5000/5200/5400 and hidden 5000/5200 from the same U8000 trajectories. The S3 checkpoints end 18:45:47–18:54:46 UTC; S4 chosen checkpoints end 19:12:11–19:15:52 UTC. Intermediate 4200–4800 rows retain the transition through 1 official + 2 access + 1 ordinary B.

Official S3 score 3021 uses iterations 2000–3100 (12 logged 100-step windows); label 3021 uses 1200–1800 (7 windows). S4 score 3021 uses 5600–5800 and 4021 uses 200–400; label 3021 uses 3100–3200 and 4021 uses 100–200. Source hashes, exact rows and reconstructed time boundaries are in JSON. The first label 4021 interval is retained explicitly; its 1.3101 s/iter is within 0.2% of the next interval 1.3121.

The later resource sample (2026-11-17T19:21:12.658131+00:00 to 2026-11-17T19:21:17.659538+00:00) used 8.34 CPU cores against a 16-core cgroup quota. Throttled-period delta=0; throttled-time delta=0.000000s. Eight compute processes remain, four per GPU. GPU and process snapshots are retained in JSON. Configured capacities at this later sample are {'0': '3', '1': '3'}; parent reduced admission to S3 after the initial comparison, without pausing the eight active workers.

Both GPUs were already 100% busy; the initial S4 snapshot drew 289/287 W against 300 W limits and used 21,750/32,218 MiB of 49,140 MiB. Together with zero observed CPU quota throttling and 8.34/16 cores used in the initial 5 s sample, the evidence supports GPU shared workload as the dominant observed constraint. It does not independently identify kernel contention versus memory bandwidth or rule out all host scheduling effects.

Equal-weight work-progress proxy: normalize each active task rate by its own S3 rate, then sum. S3=3 per GPU; S4=2.491(score/visible) and2.451(label/hidden), a 17.0%/18.3% decrease. Official and study updates have different work, so raw updates are never summed. This descriptive proxy is not a final makespan claim.

Minimal scheduling implication: avoid automatically refilling a fourth slot; let existing workers drain naturally under S3 admission. No stop/restart is justified by this short remaining access trajectory. Remeasure the future 2 official + 1 study mixture before drawing another throughput conclusion.
