# Official GPU layout: retain current attempts

Read-only assessment captured 2026-11-17T19:36:39.046743+00:00. Progress reference: 2026-11-17T19:31:06.339547+00:00. No task was stopped, reordered or submitted.

Recommendation: retain score/score on GPU 0 and label/label on GPU 1, preserve both 4021 fits, and do not add a mixed-profile probe now. The pending 30 formal fits and selected/terminal full-record inference can occupy the earlier-released score GPU; official-only imbalance is not proof of whole-campaign idle time.

Published budgets: score L2048/batch32 gives 12,312 updates per epoch × 3 = 36,936. Label L192/batch64 gives 6,185 × 5 = 30,925. Both use patience 3 checked after validation at epoch boundaries. Score cannot early-stop before its 3-epoch ceiling; label may stop at epoch 4 or 5. Historical admitted fits completed 3/5 epochs, which does not guarantee current stopping decisions.

Observed rates: early solo score 0.265121 s/iter; label 0.480786 s/iter. Without access workers, paired score 0.567100 s/iter (three 100-step windows, 18:29:12–18:32:03 UTC); paired label 1.022000 s/iter (one 100-step window, 18:29:04–18:30:46 UTC). The label estimate is particularly limited. Current 0.743/1.312 rates include access workers and are unsuitable for an overnight no-access extrapolation.

The separate arithmetic below is deliberately conditional: no future study work, no validation/checkpoint/setup costs, and equal time sharing with unmeasured mixed-profile efficiency. Each 4021 restart loses all its progress. It is a sensitivity illustration, not an ETA or statistical interval.

| Label epochs 3021/4021 | Keep training-only(h) | Swap/restart training-only(h), central assumption | Hypothetical saving(h) |
|---|---:|---:|---:|
| 4/4 | 6.32 | 5.86 | 0.45 |
| 4/5 | 7.14 | 6.63 | 0.52 |
| 5/4 | 7.19 | 6.69 | 0.50 |
| 5/5 | 8.07 | 6.69 | 1.38 |

If both labels run five epochs, chosen mixed-time sensitivity multipliers 0.9–1.2 give hypothetical savings 0.22–1.92h. If either label stops after four, the central saving is only about 0.45–0.52h and a 10% mixed slowdown can eliminate it. Unknown validation service times and subsequent study load further prevent an actual critical-path claim.

The 19:31 snapshot has score 3021/4021 at 7000/1600 and label 3021/4021 at 3900/900. Restarting 4021 discards about 40 worker-min at the observed shared rates, not 40 exclusive GPU-min. The decision does not discard work based on an unmeasured mixing assumption.

A proposed short-data probe also changes a published rule: mask optimizer stepping is min(len(train_loader)/10,100). Cutting the loader to 200 updates changes this from 100 to 20. A valid throughput-only investigation would retain original loader length/configuration and bound only its measurement/run interval. No such probe is implemented or scheduled.

Reassess only if measured whole-campaign progress later establishes an actual resource gap; the future two-official-plus-one-study mixture also remains unmeasured.
