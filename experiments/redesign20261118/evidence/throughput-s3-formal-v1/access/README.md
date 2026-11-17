# Current S3 versus historical S4, matching official-worker count

This comparison uses **two official workers on each GPU in both states**: current S3 has one access worker, historical S4 has two. The earlier one-official/two-access workload is excluded. All observations come from existing training; queue capacity remains S3.

| GPU / official profile | Study aggregate updates/s S3 → S4 | Study change | Official aggregate iterations/s S3 → S4 | Official change |
|---|---:|---:|---:|---:|
| 0 / score | 2.1045 → 3.6165 | +71.8% | 3.0569 → 2.6925 | -11.9% |
| 1 / label | 1.8746 → 3.2736 | +74.6% | 1.7046 → 1.5251 | -10.5% |

Current study samples are the eight adjacent 200-update intervals ending600–2000. Historical visible samples end5000/5200/5400 for both controller/copy; hidden samples end5000/5200. Each worker rate is total completed updates divided by the sum of those interval durations, then rates of simultaneous workers are summed. Official rates use same-profile pairs of native logged100-step windows within the matching study wallclock range. Their rounded-speed/stdout-mtime reconstruction is approximate; the first100 steps after an epoch boundary are excluded because their timer includes validation.

| GPU | Current study window UTC | Current 200-update mean / validation mean (s) | Historical S4 200-update mean / validation mean (s) |
|---|---|---:|---:|
| 0 | 2026-11-17T20:42:08.543678+00:00 – 2026-11-17T20:54:48.815330+00:00 | 95.034 / 72.240 | 110.605 / 82.517 |
| 1 | 2026-11-17T20:45:12.317383+00:00 – 2026-11-17T20:59:25.832064+00:00 | 106.689 / 82.144 | 122.192 / 92.233 |

Current passive CPU sample: 2026-11-17T21:01:37.452725+00:00–2026-11-17T21:01:42.453466+00:00; 6.343/16 cores used, 0 throttled periods, 0.000000s throttled. Historical S4 sample: 2026-11-17T19:21:12.658131+00:00–2026-11-17T19:21:17.659538+00:00; 8.345/16 cores, no observed quota throttling. These samples have their own time intervals; they are not means across the full timing windows. Workers have two configured numerical threads; CUDA/runtime auxiliary threads are not counted as extra numerical threads.

Current GPU snapshots at21:01:42 UTC use22,332/32,440 MiB of49,140 MiB, with both GPUs100% busy. The historical S4 snapshot at about19:21 UTC used21,750/32,218 MiB. Different native epoch/checkpoint state prevents attributing this memory difference solely to concurrency. Exact GPU/process queries and timestamps are retained.

On the measured two-official mixture, S4 improves study aggregate throughput substantially while reducing official aggregate throughput. The equal-task normalized work-progress proxy increases by 16.0%/17.9% (score/label GPUs), but this is not a final makespan measurement. The evidence favors S4 if advancing the remaining study work is the binding objective; it favors S3 for protecting official progress. There is no measured dominance for the full package because inference throughput, epoch validation costs, and the changing critical path are not controlled here. No capacity change was made.

Current formal seed2021 and historical pilot seed9001 run at different updates, and official3021 has crossed into epoch2. All tensor shapes, L256, batch32, eight validation draws, and two numerical threads match. Full per-worker samples, retained official intervals, formulas, and source hashes are in `comparison_to_s4.json`.
