# Poster 英文文案工作稿

配合 [叙事方案](POSTER_NARRATIVE.md) 和 [证据索引](POSTER_EVIDENCE.md) 使用。文案经独立 subagent 精简，并与 2026-11-14 在线 report 核对，供组员改写和排版。正文与图注约 430 词，数值表与作者信息另行安排。

---

# Do Additional Controller Observations Improve Anomaly Detection?

*Controlled CATCH comparisons in HAI*

## Motivation

Industrial signals can remain individually plausible while their relationships change. Controller observations may reveal these changes. CATCH models channel interactions across frequency patches. We ask when relationship information improves anomaly discrimination and when an anomaly score becomes a timely alarm.

## Evaluation

We reproduced CATCH on SWaT, then studied synthetic relationships and synchronized HAI/HAIEnd records. Initial comparisons under frequency-specific and shared masks found small, seed-dependent controller effects, motivating target-access diagnosis. Normal data supplied fitting, model selection and calibration. Industrial comparisons crossed visible/hidden targets with three controller fields or target copies, fixing 15 monitored targets, 50 input slots and the frequency-mask procedure across three paired seeds.

The synthetic task separates whether informative relationships exist from whether reconstruction exposes their disruption. The industrial task then tests how target access changes detection and the incremental value of controller signals.

## Relationship information

Synthetic anomalies reversed relationships while preserving individual-channel power spectra. On the same data, pooled and bandwise regression both achieved AP 1.00000 for matching frequency signs. With opposite signs, their APs were 0.50070 and 1.00000.

The neural comparison fixed the known graph and target statistics, with 1,280 updates per model. Hiding targets before normalization and FFT raised mixed-sign AP from 0.50134 to 1.00000, while normal validation MSE increased from 0.05178 to 0.83341. All nine sign-by-seed pairs improved.

## Industrial utility

Controller-minus-copy AP effects were small and varied across records and seeds. With real context, hiding targets increased AP on test1 and decreased it on test2. Both records showed fewer false-alarm episodes and lower event coverage. These comparisons distinguish added context from target exclusion.

## Report timing

The original reference checkpoint produced 33/52 offline event hits. Under the 2,048-second reporting grid and common warmup, the perfect-score clock ceiling was 5/52, and actual timely alarms reached 2/52. The reporting schedule limits how often improved scores can become timely alarms.

## Implication

These three fields showed no consistent detection benefit. Target exclusion restored synthetic sensitivity; reporting constrained timely alarms. Industrial evidence covers two previously examined records and three training seeds. Transfer remains unverified.

---

**Figure 1.** Same synthetic windows, whole-window AP, 50% anomalies, three paired seeds. Panel A compares pooled and bandwise regression. Panel B uses the known graph, fixed target statistics and equal updates.

**Figure 2.** Two previously examined HAI records. ΔAP = real − copy (0–1 scale). The table uses real context. Alarm metrics use normal-only q99. False-alarm episodes are per labelled-normal hour. Coverage averages all 14 test1 or 38 test2 events. Points show three paired training seeds.

**Figure 3.** Original checkpoint and q99. Reporting every 2,048 seconds, with 1,920 points of warmup. All 52 events remain. The ceiling assumes perfect scores. Test2 times follow the audited row mapping.
