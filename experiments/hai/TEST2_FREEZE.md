# Final HAI confirmation protocol — freeze before test2 download/scoring

Decision after development test1: no proposed fusion or channel-tail scoring branch
survived the useful-tradeoff requirement. Preserve these negative results. Confirm
the three original expanded-protocol detectors rather than inventing a winning
extension. This is a single-seed confirmation of the current experimental package,
not three-seed evidence, a new SOTA claim or a grade guarantee.

Frozen models: the saved expanded-2021 PCA reconstruction (23 components, full SVD,
95% explained variance), Isolation Forest (100 trees, max_samples256, seed2021),
and CATCH official SWaT score profile (3 epochs, seed2021, RevIN retained, verified
direct-logit mask repair). Load existing scalers/checkpoints, without fitting or
updating anything on test2. Reject changed provenance. CATCH restores saved
expanded inference_rng.pt immediately before iteration over the test2 loader.

All models were fit on train1[0:170393); CATCH checkpoint selected on
[170393:212992). Scores use their existing model-specific scale. Thresholds are
copied verbatim from expanded-2021/*/metrics.json, estimated from normal
train1[239616:266240), strict greater-than. No recalibration, reversal of score sign,
alarm merging, point adjustment, ensemble selection or channel selection.

Fetch only hai-test2.csv and label-test2.csv from official repository revision
2a814cebc9a66b06c9e5cd545e2d72e65d383737. Validate Git LFS digest/size, schema,
timestamps/1Hz continuity, feature names, train/test time separation, binary labels
and label alignment. Evaluate the largest complete2048-point prefix for every model;
record discarded tail size and positives without changing that rule. Never join
recordings or pad incomplete windows.

Report every model: AP, ROC-AUC, precision, recall, plain F1, normal FPR, label-run
hits, full/central-half event coverage, false-alarm episodes/hour and inference cost.
An event's2048-trimmed interior is undefined at duration<=4096. No event-hit score
substitutes for coverage. These label runs are not automatically distinct attack IDs.

Main confirmation question: does expanded PCA's development advantage over CATCH
and IF on AP/F1 with fewer false alarms persist in a held-out recording? Report
mixed or reversed rankings without changing methods. Correlated points within one
test recording are not independent replications. A threshold learned at normal1%
does not guarantee test-normal1%. All scores and failures remain preserved.

After unblinding, produce the bounded experiment report and decide whether the
current round is complete. No further test2-guided changes are part of this round.
