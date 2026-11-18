# Normal queue balance observation

The bounded read-only inspection at 2026-11-18 02:28:18 UTC found a persistent difference between the assigned normal queues. GPU0 had completed all 100 normal tasks, with its final task ending at 02:25:19 UTC. GPU1 had completed 72 of 108, with two running and 34 queued. Both queue capacities remained four.

| Physical GPU | Normal complete / running / queued | Active official fits | GPU utilization | Memory used / total (MiB) |
|---|---:|---:|---:|---:|
| 0 | 100 / 0 / 0 | 1 score | 100% | 11,523 / 49,140 |
| 1 | 72 / 2 / 34 | 2 label | 100% | 34,398 / 49,140 |

The passive five-second CPU sample used 5.334 of the 16 quota cores and recorded no throttling. The two active normal workers on GPU1 each used about 494 MiB of device memory. These are timestamped observations of existing jobs, with no added compute probe.

Root decided to retain S4 and the original task assignments. The remaining official label fits were treated as the main-package critical path. Increasing GPU1 concurrency could delay those fits, while cross-card migration would require additional dispatch provenance and job-device auditing. No measured overall benefit justified either change. The same normal, calibration, attack and evaluation gates continue. Reassessment is reserved for actual GPU idle time or a verified main-package bottleneck.

No task, output identity, source file, worker or queue was changed. The snapshot retains original job timestamps, task identities, complete queue listings, GPU/process queries and CPU counters. No prediction scores or labels were read. The decision does not claim a measured final-makespan comparison.
