# Paired C3 training-seed repetition

Completed 2026-10-31 under the frozen [protocol](PROTOCOL.md) and
[source/input inventory](FREEZE.json). Eight new fits add seeds 3021 and 4021 to
four historical seed-2021 cells; no extra seed, context or threshold was selected
from these results. The two observed attack records remain development data.

## Primary result

For each seed and record separately,
`I = (AP_frequency,real − AP_frequency,copy) − (AP_shared,real − AP_shared,copy)`.
The primary TIME-score interaction has two positive seeds and one negative seed
on **each** record. Values below use the AP 0–1 scale, not percentages.

| Record | Seed 2021 | Seed 3021 | Seed 4021 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| test1 | +0.000512115 | +0.001219074 | -0.001057113 | +0.000224692 ± 0.001164996 |
| test2 | +0.001274204 | +0.000768545 | -0.000079672 | +0.000654359 ± 0.000684123 |

The mean interactions correspond to +0.02247 and +0.06544 percentage points.
Their sample SDs are 0.11650 and 0.06841 points. These repetitions do not establish
a stable positive AP interaction; three training seeds do not demonstrate
statistical equivalence, significance or generalization to new industrial data.
The [figure](figures/paired-interaction.png) shows every seed, not just the means.

An interaction is not an absolute benefit of real context. For example, in
seed 3021 / test1, frequency real−copy AP is −0.000477 and shared real−copy is
−0.001696: the positive interaction results from two negative contrasts.
[Raw four-cell metrics](evidence/evaluation-v1/summary/metrics_all_seeds.csv) and
[all contrasts](evidence/evaluation-v1/summary/detection_contrasts_all_seeds.csv)
are retained alongside the TIME, FREQUENCY and JOINT results.

## Coverage, burden and localization

The following are the same difference-in-differences, not real−copy effects alone.
Point-FPR rows use labelled-normal points within the observed attack record;
the five separate normal periods remain in `normal_all_seeds.csv`.

| TIME interaction | test1 mean ± sample SD | test2 mean ± sample SD |
|---|---:|---:|
| Macro event coverage (pp) | +0.5188 ± 0.1407 | +0.0055 ± 0.0950 |
| Normal-point FPR within attack record (pp) | -0.0053 ± 0.0760 | +0.0041 ± 0.0145 |
| False-alarm episodes / normal hour | +0.5253 ± 0.2712 | +0.2607 ± 0.2770 |
| Event recall (pp) | +0.0000 ± 0.0000 | +2.6316 ± 4.5580 |

Test1 coverage interaction is positive in all three seeds (range +0.3745 to
+0.6556 pp), so the AP sign change must not be described as every metric failing.
However, its false-alarm-episode interaction is also positive in all three seeds
(range +0.2149 to +0.7163 per normal hour). This does not mean every real arm
increases episodes: seed 3021 decreases episodes in both masks, by different
amounts. Test2 coverage has mixed signs; its event-recall interaction comes only
from seed 3021. Event hits do not substitute for internal coverage.

TIME whole-event joint Top1 is **1/13 in all 12 cells**: real−copy and its
frequency/shared interaction are zero. All 13 partially named-target events
remain in the denominator. Whole-event rankings are not first-alarm inspection
or verified physical root causes. Other k and all score variants remain in the
[localization tables](evidence/evaluation-v1/summary/localization_all13_all_seeds.csv).
Detection retains all 52 events (14 + 38); test2 timing remains conditional on
[the audited row-order mapping](../hai/TEST2_ALIGNMENT_ADDENDUM.md).

Across these TIME cells, normal-development train3 FPR ranges 0.4130–0.4699%;
labelled-normal FPR inside attack records ranges 2.2762–3.3248%. These populations
must not be conflated. No train4 was used in this round, and these values do not
reopen any earlier STOP decision.

## What was verified

Each of eight new cells completed 12 epochs / 1,152 updates with 386,726,720
parameters. All four cells share initialization, every epoch order and actual
pre/post-forward RNG trace within a seed. The new seeds differ from one another;
preflight reproduces the historical 2021 initializer. Seed 3021 chooses epoch 12;
seed 4021 chooses epoch 11 by normal validation, while still completing epoch 12.
Evaluation randomness is fixed at 2021 for all training seeds.

The training review checks 9,216 RNG records, 96 order arrays and 77 source
inventory entries. The evaluation freezes all eight weights before loading
labels, obtains exact normal replay for each cell, and verifies candidate hashes
again afterward. All four candidates' predictions in each seed precede label
parsing. It fits no model, changes no threshold and reads no train4 data.

Four training jobs took 763 / 722 / 776 / 723 seconds (limits 20 min each);
the single evaluation took 122 seconds (limit 10 min). All exited 0:0 on A40
Slurm debug allocations. See [job ledger](jobs.json), [Slurm receipt](sacct.psv),
[training review](TRAINING_REVIEW.md) and [results review](RESULTS_REVIEW.md).
Those are automated independent agent reviews, not student reproduction.

## Decision and evidence boundary

The highest-value gap is now closed: the C3 interaction is no longer supported
only by one training seed. The result is small, metric-dependent and not
uniformly positive. Keep the modest test1 coverage interaction and its burden
tradeoff; do not promote a new detector, add favorable seeds, tune on these
attacks or infer that frequency relationships are generally useless.

This is C3 **real−copy**, not M6 real−zero. M6 remains single seed. The three
reference CATCH models used in the separate fixed-alarm inspection study are
also different fits. The next work in this round is evidence-linked course
presentation and a member's independent replay, not another GPU search.
