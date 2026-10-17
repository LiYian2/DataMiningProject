# Independent audit of the completed mask/input comparison

2026-10-17. This audit reads the actual saved small tables, manifests and source
for `mask-attacks-v1`, `mask-summary-v1`, the three new mask fits and five retained
anchors. It independently recomputes contrasts and event/localization aggregates.
It does not execute models, fit anything, access SSH, change frozen files or
recompute AP from the large score arrays.

**Verdict: the six-cell comparison and two separate copy controls are complete
for the declared one-seed scope. The saved results support small, heterogeneous
effects of the three additional real inputs, and a distinction between event
hit, sustained coverage and direct-target retrieval. They do not support selecting
a better detector, a stable interaction claim or an equivalence claim. No further
M6 GPU fitting is warranted by this evidence.**

## Independent integrity and completeness checks

- All 84 summary input hashes, 16 output-table hashes, two summary-source hashes
  and 71 evaluator source-snapshot hashes match the local files. Original rows
  from every selected anchor/new cell match the combined observations after the
  documented column renaming. The reference selection is seed 2021 only.
- There are six primary cells: frequency/shared/independent × zero/real extra
  inputs. Frequency-copy and shared-copy remain auxiliary. All eight appear in
  120 normal-score rows, 600 channel-error rows, 1920 digital-probe rows, 48 attack
  metric rows, 1248 event rows, 24 all13 localization rows, 48 localization rows
  by record, eight training-asset rows and 96 epoch-history rows.
- I recomputed **all 7776 main contrasts** and **all 3888 copy contrasts** directly
  from their uncontrasted source tables. Every real−zero effect, all three ordered
  pairwise differences of effects, real−copy effect and its frequency−shared
  interaction agrees. Every metric/stratum has its complete required contrast
  set. Raw signs have not been reversed to favor a model.
- Each cell/score has all 52 events, with the identical 14+38 event intervals and
  4+9=13 eligible partial-target events. I checked every saved 15-channel ranking,
  truth set, Hit/Recall@1,3,5 and corresponding joint value against its definition.
  Misses retain zero joint credit. All13 and per-record aggregates agree with
  the event rows; macro/median coverage, event-hit counts and recall agree with
  the detection table. Point confusion-count algebra and common eight-row warmup
  also agree. AP/AUC themselves were not independently recalculated from arrays.
- All 1920 probes retain their eight-background ×15-target ×two-sign grids.
  Their hit/joint definitions and the all240, per-target, per-background and
  per-sign summaries independently reproduce the saved tables. All 40 normal
  MSE rows agree with the mean of their 15 channel MSEs and TIME mean score.

The new attack evaluator reports COMPLETED after 47.0 seconds of its own runtime;
the summary is also COMPLETED. Its 12 normal replay checks (three models ×
residual/TIME/FREQUENCY/JOINT) are exact, with maximum difference 0.0. Every new
model retains its state digest and has no parameter gradients. Six residual and
18 score arrays were saved before parsing labels, and both label arrays exactly
reconstruct the declared event intervals. Recorded training/threshold updates
are zero. These runtime records and their producing assertions are consistent;
this small-file audit does not independently rerun the GPU replay or rehash large
checkpoints/score arrays.

Evidence: [summary manifest](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/mask-summary-v1/manifest.json),
[new evaluation manifest](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/mask-attacks-v1/manifest.json),
[all event observations](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/mask-summary-v1/events_and_localization.csv).

## Effects and the observations that matter

TIME is a compact display here; all three scores were audited, without choosing
a winning score. Each model retains its own normal-calibration q99 threshold.

| Primary cell | Train3 MSE | Test1 AP | Test2 AP | Test2 events hit /38 | Test2 mean event coverage | Digital-probe coverage |
|---|---:|---:|---:|---:|---:|---:|
| frequency-zero | 0.016746 | 0.342481 | 0.318715 | 20 | 30.0955% | 19.4141% |
| frequency-real | 0.016914 | 0.346063 | 0.320085 | 21 | 29.9678% | 20.1270% |
| shared-zero | 0.018107 | 0.346649 | 0.319606 | 18 | 29.9186% | 21.1426% |
| shared-real | 0.018301 | 0.348081 | 0.319529 | 18 | 30.0079% | 21.6276% |
| independent-zero | 0.019266 | 0.363671 | 0.322848 | 19 | 29.6960% | 22.5130% |
| independent-real | 0.019344 | 0.363370 | 0.323531 | 19 | 29.7622% | 22.4707% |

The largest absolute AP interaction over **all three scores, both records and
all three mask pairs** is 0.003883008934179, for test1/TIME frequency−independent.
This is less than 0.4 percentage point on AP's 0–1 scale. TIME real−zero AP changes
are +0.003582/+0.001369 for frequency, +0.001431/−0.000077 for shared and
−0.000301/+0.000683 for independent on test1/test2. Coverage signs vary by record.
The main result is the complete bounded comparison, not the favorable sign of
one small contrast.

Real inputs slightly increase normal reconstruction MSE for **every mask in all
five saved periods**: +0.35% to +1.38% relative to its zero counterpart. The
independent model has worse normal reconstruction but higher TIME AP than
frequency in these attack prefixes. That does not make it uniformly better:
at zero extra inputs, test1 hits drop from 14/14 to 13/14 and mean event coverage
falls from 48.5320% to 47.5381%; test2 also trades higher AP against fewer hits and
lower coverage. Normal reconstruction quality, point ranking and event coverage
are empirically distinct here.

Normal train3 FPR is about 0.38–0.45% across the eight cells/three scores, whereas
the normal portions of the two attack prefixes have FPR about 2.50–4.58%. Thus a
small AP improvement does not establish the same alarm burden in the operating
period. This observation does not by itself identify the cause of that difference.

### Exhaustive event-hit difference: A212

I enumerated all `3 masks ×3 scores ×52 events =468` real/zero pairs. Exactly one
pair changes hit status: **frequency/TIME/test2 A212**. It spans rows
[51903,52031), length 128. Real coverage is **1/128 =0.78125%**, versus zero for
zero-extra. The frequency-copy control also alarms on exactly one row. The first
alarmed row is offset 84; because inference uses future-containing offline windows,
this must not be called online latency.

This is an exhaustive difference, not a selected success example. A212 is outside
the 13 partially covered direct-target events. Although frequency-real gains one
event hit, its test2 macro coverage declines from 30.0955% to 29.9678%. Counting
events alone would therefore overstate the benefit, and the copy control prevents
attributing this one-row crossing uniquely to additional real information.

### Digital probes and localization answer different questions

All eight cells hit **240/240** central 128-point digital shifts and rank the
injected target first on all 240. Nevertheless, mean coverage is only 19.4–22.5%.
No selected injection interval has preexisting alarms, so old-probe coverage and
new-alarm coverage coincide. The real−zero coverage effects are +0.7129pp,
+0.4850pp and −0.0423pp for frequency/shared/independent. Their pairwise differences
are +0.2279pp, +0.7552pp and +0.5273pp respectively. Frequency/shared effects have
the same positive sign in all eight backgrounds, but these are dependent probes
from one model, not eight independent training replicates.

Both copy controls have slightly greater digital coverage than their real-input
counterparts: real−copy is −0.3385pp for frequency and −0.2116pp for shared. A
small increase versus zero therefore cannot be attributed simply to novel useful
information. These old M6 probes report the complete injection interval, not the
soft-loop experiment's trimmed interior, and do not contain its post-injection
alarm guard. In every cell, 30 of the 96 valve probes have some injected values
outside the stated 0–100 valve range. They remain useful bounded digital
interventions, not physically validated attacks.

For the real events, **all 3456 main localization contrast rows are zero**. This
includes individual eligible events, per-record and all13 aggregates, all three
scores and Hit/Recall/joint metrics at k=1,3,5. Each within-mask real/zero pair has
the same direct-target metrics. TIME and JOINT detect 12/13 eligible events but
their joint Hit@1 is only **1/13**; FREQUENCY detects 9/13 and its joint Hit@1 is
**2/13**. The missing eligible event A211 remains in the TIME/JOINT denominator;
FREQUENCY additionally misses A204, A208 and A215. This leaves a substantial
retrieval limitation even where an event is detected.

Zero metric contrasts are **not identical full rankings**: 226/468 real/zero
event/score pairs change their complete 15-channel ordering, including 57/117
eligible event/score pairs. Coarse direct-target Top-k agreement cannot certify
explanation stability. The evaluation covers partial named direct targets for
13/52 events, not complete causal root-cause truth.

## Control validity and remaining identification limits

The eight cells share seed 2021, initial tensor-state digest, backbone
configuration, 50 slots, original 29 inputs, 15 scored targets, 2048-point windows,
12 epochs and 1152 updates. All 96 saved epoch rows complete that budget and all
eight select epoch 11 by the unchanged normal validation-MSE rule. This confirms
the declared budget; selection near its end does not prove convergence.

The nominal parameter count is 386726720 in every cell. Initial gradient-bearing
counts are 369948992 for frequency/shared and 369923392 for independent: the
25600-parameter difference must remain visible. Those counts are not a calibrated
measure of statistical capacity. The fixed diagonal model is a structurally
meaningful control, not an equal-capacity theorem.

The paired normal/attack inputs preserve original29 exactly; three extra End
channels occupy slots29:32 and the other18 slots remain zero. Zero-extra is
therefore **not target-only**. Existing original context may include target
descendants; this is not source-closed causal inference. Copy3 is an auxiliary
redundant-information control, not a noise or unrelated physical-channel control.

Both trained independent checkpoints pass the documented fixed-window,
same-checkpoint, same-RNG replacement of zero/real extra context with exact target
output equality. Their separately trained real/zero models can still differ:
shared weights and the all-token contrastive objective remain. Their nonzero
normal/AP changes do not violate the isolation check. Consequently, these
differences of effects are descriptive training-pipeline interactions, not pure
causal estimates of direct context information access. Model-specific q99
calibration is another part of that pipeline; unchanged calibration rules do not
mean identical numeric thresholds.

All attacks were previously observed. Prediction-before-label parsing protects
the frozen execution, but does not create a fresh holdout. One matched training
seed cannot establish stable mask/context interactions or equivalence. The old
reference's three-seed spread is not factorial uncertainty.

## Recommendation and cross-check of the findings note

Stop this M6 family at its declared scope; retain the complete tables and the
negative/small effects. A new mask, input or scoring grid is not justified. Nor
is there a useful detector candidate here to promote into three-seed validation
on the basis of the already-seen attack AP. The separately frozen soft-loop prior
addresses another hypothesis and should be judged by its own normal/probe gate.

If a future paper instead makes a central, quantitative claim that frequency
routing systematically benefits more from added context, it would need at least
two further fully matched seeds of the six primary cells before making that
claim. Twelve extra fits would cost roughly 67 GPU minutes at the observed
334-second fit time, plus evaluation. The present sub-0.4pp AP interactions,
mixed coverage signs and unchanged direct-target metrics do not justify that
cost now. This is a recommendation to avoid an unsupported claim, not to assert
the true effect is zero.

I also checked
[MASK_FINDINGS.md](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/MASK_FINDINGS.md).
Its principal numbers and limits are correct, including eight-cell probe hit
rates, coverage range, A212 and the distinction between Top-k metrics and full
rankings. No correction is required. The full-ranking change count and valve
probe range qualification above are useful optional additions. The remaining
proposal reductions (target-only/noise full crossing and full SWaT mechanism
replication) should remain explicit rather than be called completed by M6.
