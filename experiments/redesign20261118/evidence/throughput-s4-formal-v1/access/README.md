# Natural formal S4 throughput

This immutable snapshot compares two official workers plus two access workers per card after the authorized S4 capacity change with the earlier formal S3 mixture of the same two official workers plus one controller access worker. No extra workload was introduced.

Sampling was fixed before these windows completed: copy intervals end at600–2000 after two warmups; controller contributes the first eight complete200-update intervals starting after same-card copy checkpoint400. Thus no selected interval straddles the capacity switch or copy warmup.

| GPU / official profile | Study aggregate updates/s S3 → S4 | Change | Official aggregate training iterations/s S3 → S4 | Change |
|---|---:|---:|---:|---:|
| 0 / score | 2.1045 → 3.7105 | +76.3% | 3.0569 → unavailable | unavailable |
| 1 / label | 1.8746 → 3.3678 | +79.7% | 1.7046 → unavailable | unavailable |

| GPU | S3 controller block / validation median (s) | S4 controller block / validation median (s) | S4 copy block / validation median (s) |
|---|---:|---:|---:|
| 0 | 95.045 / 72.246 | 108.288 / 82.479 | 108.216 / 82.350 |
| 1 | 106.705 / 82.150 | 118.481 / 91.207 | 118.581 / 91.284 |

The passive CPU counter sample covers 2026-11-17T21:33:59.923704+00:00–2026-11-17T21:34:04.924420+00:00: 8.462/16 cores, 0 throttled periods, 0.000000s throttled. Each job retains two numerical threads. GPU memory, utilization, process lists and precise query times are stored separately.

Official rates use complete native100-step windows inside the intersection of the two study windows. The first100 steps following an epoch boundary are excluded from rates because their native timer includes preceding validation; their duration remains in the reconstructed timeline. All retained and excluded intervals are recorded where a valid trailing training-speed anchor is available. If either worker lacks a valid anchor or three complete training blocks in the fixed intersection, the profile aggregate is reported unavailable; windows are never moved to obtain a rate. Rounded native speeds and stdout mtimes make these wallclock boundaries approximate.

These are observed co-scheduled training rates, not a measured final-package makespan. Official epoch validation, changing job mix and later prediction work remain outside the rate comparison. Resource snapshots are timestamped separately and do not represent averages across the full study windows. No capacity change or new experiment was performed by this capture.
