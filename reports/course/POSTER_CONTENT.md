# Poster content and five-minute talk draft

**AI-assisted working material, not a finished student submission.** The bounded experiments below are complete; Group 23 must still verify, rewrite and rehearse the account. Member approval and an independent human rerun are not claimed.

## Title and authors

**When Channel Relationships Become Useful Alarms**
*A controlled study of CATCH, additional industrial observations and variable inspection*

Group 23 · AIAA3111
Boyi Zhang (50013590), Enji Xiong (50012443), Weifeng Chen (50013332), Weiran Chen (50026341)

## One question and one answer

**Question:** Can extra industrial observations, used through CATCH's frequency-dependent channel relationships, improve anomaly detection and variable localization?

**Current answer:** Extra telemetry can improve normal prediction without adding sustained attack evidence. Paired frequency interactions are small and metric-dependent, including positive coverage alongside unfavorable burden interactions. Residual scaling improves some variable retrieval, but deployment also requires reliable alarms and timely scores. This controlled positive and negative evidence does not introduce an accepted new detector.

Use the original proposal question across the top. Avoid a title focused only on localization, a catalogue of all jobs, a claim that HAIEnd is an independent dataset, or “more experiments means more novelty.”

## Panel 1 — Trust the reproduction

**Display:** `figures/overview-swat.png` (poster-size version); use the compact report version only for a small panel.

**Takeaway:** Reproducing a published metric is not the same as obtaining a useful normal-calibrated alarm.

- SWaT score ROC: **0.34666 ± 0.00123**, paper reference **0.345**.
- SWaT label affiliation F1: **0.73798 ± 0.01598**, paper reference **0.755**.
- These are different released profiles. Means and sample SD use seeds 2021–2023.
- Common calibration, seed 2021: CATCH-score AP **0.163**, FPR **1.76%**; PCA AP **0.717**, FPR **71.45%**; Isolation Forest AP **0.729**, FPR **5.11%**.

**Diagnostic inset:** A long level anomaly motivated a RevIN check. A full-run replay located sigmoid/log-odds saturation; equivalent logits fixed that numerical failure. Removing RevIN improved sensitivity but raised FPR to **66.31%** on the matched prefix. Show this tradeoff, not a “fixed CATCH wins” headline.

## Panel 2 — Does more telemetry add information?

**Display:** `figures/overview-hai-information-relations.png`; the optional `overview-workflow.png` is a discussion aid if space permits, not another data result.

**Takeaway:** Dimensionality, normal predictive value and anomaly evidence are distinct.

- HAI/HAIEnd are synchronized views of the same experiments.
- An early 21-field audit finds **18/21** predictable at **R² > 0.99 in all five normal periods**.
- Later real3 context is separately selected: pressure, heater command and return temperature. It is **not** the three exceptions above.
- M6 retains 29 original inputs plus 21 slots. Single-seed TIME real3−zero AP effects under frequency masks are **+0.358 / +0.137 percentage points** on test1/test2; event coverage changes are **+0.170 / −0.128 points**.
- One extra hit is only **1/128** points, also obtained by the copy control.

**Completed C3 inset:** Use `../../experiments/repeatability/figures/paired-interaction.png`. Eight new full fits add seeds 3021/4021 to the historical 2021 four cells. C3 estimates the real3−copy3 effect under frequency minus shared relationships; it is not M6 real−zero.

| Primary TIME AP interaction (0–1 scale) | test1 | test2 |
|---|---:|---:|
| Seed 2021 | +0.000512 | +0.001274 |
| Seed 3021 | +0.001219 | +0.000769 |
| Seed 4021 | −0.001057 | −0.000080 |
| Mean ± sample SD | +0.000225 ± 0.001165 | +0.000654 ± 0.000684 |

Both records have two positive/one negative AP interactions. **Not all outcomes are negative:** test1 coverage interaction is positive in all seeds, mean **+0.5188 percentage points**; the false-alarm-episode interaction is also positive in all seeds, mean **+0.5253/h**, which is unfavorable. Test2 coverage averages **+0.0055 points** with mixed signs. These are differences of differences, not absolute real-context changes, and sample SD is not population uncertainty. Preserve the other scores and complete per-arm tables; do not choose a new primary score after inspecting them.

## Panel 3 — What does an operator receive?

**Display:** Verified `figures/case-A102-report.png` and `figures/normal-pcv02-report.png`. Keep `figures/case-A233-report.png` as the predetermined long-case counterpart for discussion; it is not extra independent evidence. Do not crowd all figures into the poster.

**Takeaway:** Detection, inspection, normal reliability and availability have different winners.

| Outcome | Verified observation | Interpretation |
|---|---|---|
| Detection, old support | CATCH 34/52; LOO 23/52; intersection 22 | LOO is not a universal replacement |
| LOO's own-alarm joint Top1 | Raw 5/13 → fit-RMS 7/13 | Readout improvement at LOO's alarm times |
| Fixed CATCH alarms, all three saved seeds | LOO fit-RMS 3/13 at sample t, 2/13 at report q, 1/13 before end | Detection is unchanged; timing limits inspection utility |
| Initially unread normal prefix | LOO FPR 25.12%; CATCH 1.05% | LOO fails the prespecified ≤2% condition |
| Common-warmup timely availability | Offline CATCH 2/52 → report128 25/52 | Better timing, but AP falls and validation FPR fails |

**Normal case:** PCV02 contributes **90.94%** of LOO false-alarm residual energy. The last two of eight complete blocks have **97.59% / 100%** FPR alongside modest valve-position prediction bias. All 54.61 hours stay visible. The figure describes model error, not the physical cause.

**Verified real cases:** A102 (earliest eligible, 199 seconds) and A233 (longest eligible, 2,052 seconds) were selected from metadata before outcomes. For seed 2021, A102's first in-event positive is at +50 seconds but available at +443; CATCH/LOO fit-RMS ranks change from **6/1** at t to **5/13** at q. LOO predicts a pressure rise while the observed target remains low through much of the event. This is a retrospective inspection gain that arrives late. A233's report at +1,495 seconds remains inside its longer interval; ranks change **6/4 → 2/1**. CATCH already alarms before the A233 annotation, so t is not a new episode onset. Keep late reports and misses in all 13 denominators. These are inspection examples, not early warning, new holdouts or causal root-source identification.

## Bottom strip — Contribution, limits and reproducibility

**Contribution:** An auditable empirical chain from extra information and architectural access to sustained anomaly evidence, variable inspection, normal transfer and score availability. Numerical repair and specific retrieval gains are useful; failed hypotheses establish the boundaries.

**Limits:** Two paired HAI views; observed attack records; only 13 partially covered direct targets; digital perturbations; M6/LP remain single-seed while C3 now has three paired training seeds; explicitly reduced proposal grid. No new SOTA or algorithm-firstness claim for LOO, residual scaling or historical windows.

**Evidence:** Frozen protocols, code, complete denominators, failed runs, manifests and portable replay are in the repository. Link a short repository/evidence QR code only after publication; do not expose credentials or make raw restricted data public. The final report appendix supplies path-by-path evidence navigation.

**References to print compactly:** CATCH [Wu et al., ICLR 2025]; evaluation/diagnosis [Garg et al., TNNLS 2022]; rigorous anomaly metrics [Kim et al., AAAI 2022]; RevIN [Kim et al., ICLR 2022]; HAI official dataset/manual; LOVO [Farber & Al Rashdan, Sensors 2025]. Full verified links are in `Report.md`.

## Five-minute talk track

### 0:00–0:35 — Industrial motivation and question

“An industrial controller contains more information than the usual sensor table. CATCH learns relationships within frequency patches, so our original question was whether extra controller observations could improve detection and variable localization. We studied SWaT and paired HAI/HAIEnd views. The paired views describe the same experiments; they are not two independent datasets.”

### 0:35–1:25 — Reproduction and the first diagnostic turn

“We first kept the two released SWaT protocols separate. The score result closely matches the paper; the label result matches for seed 2021 but is lower for the other seeds. A common normal-calibrated comparison told a different operational story: high AP could coexist with very high false alarms. A long level anomaly then motivated a normalization check. We captured a real training failure, verified a minimal numerical repair, and ran a matched no-RevIN control. Sensitivity improved, but false alarms became unacceptable. That turned our question from ‘can a score increase?’ to ‘what anomaly information is preserved, and at what normal cost?’”

### 1:25–2:25 — Information and relationship controls

“Additional dimensions are not necessarily additional information. Eighteen of an early set of 21 controller fields were almost predictable from the existing inputs. We separately selected three meaningful signals and compared real, copied and empty context with controlled masks. The new C3 repetitions test whether real context gains more than copies under frequency-specific rather than shared relationships. AP interaction is positive in two seeds and negative in one on each record. Yet test1 coverage interaction is positive in all seeds, alongside an unfavorable false-alarm-episode interaction. The conclusion is a small, metric-dependent tradeoff, not that every result is negative or relationships never help.”

### 2:25–3:35 — Detection and inspection are different

“CATCH detects more real events than the leave-one-variable-out predictor. At LOO's own alarms, fixed RMS scaling improves joint Top1 from five to seven of the 13 eligible events, including misses. Holding CATCH alarms fixed gives a different answer: RMS retrieves three targets at the scored samples, two at reporting, and only one before the event ends. In A102, the pressure target ranks first under RMS at the positive sample, but the score arrives after the event and its current rank is 13. Inspection gains depend on when an operator can use them; detection itself has not improved.”

### 3:35–4:25 — Normal drift and the clock

“The initially unread 54.61-hour normal record is the important limitation: LOO spends 25% of the time in false alarm. A modest valve-position prediction bias dominates the last two blocks, and the full-record mean hides it through cancellation. Separately, the original offline CATCH scores arrive before only two events end. Keeping weights fixed and reporting every 128 seconds raises that to 25, but loses AP and fails a normal-FPR condition. Both failed conditions stay visible.”

### 4:25–5:00 — Contribution and honest boundary

“Our contribution is a controlled account of when relationship information becomes useful anomaly evidence. Normal prediction, event hits, internal coverage, target retrieval and timely availability answer different questions. We have a reproducible repair and a measurable retrieval improvement, with clear failure boundaries. We do not claim a new best detector or physical root causes. A stronger next stage requires a newly held-out operating regime and a frozen method, rather than more tuning on these observed attacks.”

## Q&A preparation

**What is novel if LOO and RMS already exist?** The claim is the controlled, dataset-specific evidence connecting CATCH's information paths, additional controller observations, sustained response, normal transfer and availability. Numerical compatibility and established scoring ideas are not claimed as new algorithms. Explain the contrasts and what they rule out; do not substitute the number of experiments for novelty.

**Did CATCH reproduce?** The released SWaT score profile closely matches its reference across three seeds. The label profile's seed 2021 matches closely, while the other two are lower; its mean is 0.73798 versus the 0.755 reference. This does not certify every paper result, every wrapper baseline or bitwise equivalence to the original software/hardware. Show both protocols and the separate common-calibration panel.

**Why is the baseline AP high but FPR terrible?** AP evaluates score ordering across thresholds. Normal-calibrated FPR evaluates one fixed threshold under a possibly shifted normal distribution. Neither implies the other. A validation q99 rule does not promise 1% FPR in future normal operation.

**Why not remove RevIN?** The matched experiment increases sensitivity and makes FPR unacceptable. It also does not isolate RevIN as the sole reason for all cross-model differences. The saved first-non-finite replay supports a specific numerical fix; it does not explain every failed run.

**Are the three real context channels the three nonredundant early fields?** No. The early 18/21 audit and later real3 selection use different field sets and studies. Name the later pressure, heater-command and return-temperature fields explicitly.

**Does the small M6 effect prove channel relationships do not help?** No. It bounds a fixed single-seed real−zero comparison. Completed C3 uses real−copy and a frequency−shared interaction. Its three paired training seeds give two positive/one negative TIME AP interactions per record, but test1 coverage interaction is positive in all three. This is metric-dependent training variability, not independent datasets, equivalence or a universal null result. FREQUENCY/JOINT results remain available; test2 FREQUENCY AP interaction is positive in all three, but it cannot replace the prespecified TIME outcome.

**Does the positive episode interaction mean real context always raises false alarms?** No. It is the real−copy difference under frequency minus the corresponding shared difference. For seed3021/test1, frequency-real reduces episodes by 0.1433/h while shared-real reduces them by 0.3581/h, giving I = +0.2149/h. Keep the per-arm values alongside the interaction and distinguish episode count from normal-point FPR.

**How can normal prediction improve while anomaly detection gets worse?** A model can copy a changed input or normalize away a level difference; a better normal mapping can also fail under a new normal relation. Use the matched controls, not only a CATCH-versus-LOO comparison. Parameter counts, objectives and temporal support differ across models.

**Why not report detection-conditioned localization accuracy?** It discards misses. Our joint metric retains all eligible events. Only 13 events have usable direct-target annotation; the other 39 cannot be given fabricated root-cause labels. A high rank identifies an inspection lead, not a causal source.

**Why does fit-RMS give 7/13 in one table and 3/13 or 2/13 in another?** The 7/13 result is at LOO's own first alarms. With CATCH alarms held fixed, readout at its first positive sample gives 3/13, and current readout when that score becomes available gives 2/13; requiring availability before event end leaves 1/13. All three saved CATCH seeds show these RMS counts. These are different clocks and alarm schedules, not inconsistent measurements or a detection improvement.

**Why not pick a new threshold after train4 fails?** That would change a frozen confirmation into a development choice. The failure motivates a future method and genuinely new confirmation source. RMS only changes rankings and cannot fix an alarm vector.

**Why does a method with fewer alarm episodes have worse burden?** Its false alarms can be long continuous intervals. Compare time in alarm and episode rate together. The all-record PCV02 case makes this visible.

**Are the synthetic changes realistic attacks?** They are controlled digital telemetry interventions that isolate response properties. They are not closed-loop plant attacks, independent plants or complete operational ground truth. The real-record findings are reported separately.

**Is report128 online?** Its input is historical, but our experiment is a fixed retrospective screen. Window completion gives an optimistic lower bound on availability delay, so the number of events served before their end is an optimistic upper bound. It is not measured end-to-end latency; inference and transport costs are omitted. The candidate remains STOP because its normal-FPR gate fails.

**Did you complete everything in the proposal?** No. The full input×mask grid, a broad strength sweep, a valid 4096-window SWaT result and three seeds for every variant were reduced. C3's four fixed cells now have three paired seeds, with eight new fits completed; this does not turn M6/LP or every historical branch into three-seed results. The scope ledger records the distinction.

**What did each member do, and can the team reproduce it?** Answer from actual contribution logs and member reruns, not this AI-assisted draft. Before assessment, each member should independently explain a full path from protocol through source and raw outputs to a figure. Record the command, source revision, environment and result of the agreed human replay.
