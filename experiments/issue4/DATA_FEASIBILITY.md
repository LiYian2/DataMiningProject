# Data availability and reporting-candidate decision

The fixed release is HAI/HAIEnd 23.05, upstream revision `2a814cebc9a66b06c9e5cd545e2d72e65d383737`. The official file tree lists exactly train1–4 and test1–2 for each view. The course account contains paired files for train1–3 and test1–2, and HAI train4 without the paired End file. The End file for train4 exists upstream, but it describes the same previously examined normal run and adds no independent event. The original reporting candidate uses base29 and padded zero slots. Its independence decision does not depend on having End data.

| Record | Time support checked (2022, 1 Hz features) | Previous and current role |
| --- | --- | --- |
| train1 | Aug 4 18:00:01 through Aug 7 23:59:59 | Normal fitting, disjoint normal validation and calibration. Present in both views. |
| train2 | Aug 13 07:00:01 through Aug 16 15:59:59 | Same roles as train1; windows never cross runs. Present in both views. |
| train3 | Aug 19 16:00:01 through Aug 21 02:59:59 | Observed normal development. 124,928 complete-window points for evaluation. |
| train4 | Evaluated prefix Aug 22 17:00:01 through Aug 24 23:36:48 | Previously evaluated independent normal transfer, now observed. 196,608 points from 198,000 rows. Normal-only; no new attack evidence. |
| test1 | Evaluated prefix Aug 12 16:00:01 through Aug 13 06:47:28 | Observed, paired, labeled attack data. 53,248 points; 14 events, four direct-target eligible. |
| test2 | Evaluated prefix Aug 17 00:00:01 through Aug 19 15:42:56 | Observed, paired, labeled attack data. 229,376 points; 38 events, nine direct-target eligible. Labels have minute precision; sub-minute alignment uses the verified row order. |

Small tails from a previously accessed file are not independent operating regimes. Field order, array hashes and past data roles are bound by the repeatability freeze and event catalog. Headers on dm1 confirm all 29 base variables, all 15 targets and all three controller fields in the paired files. Earlier 18/21 redundancy evidence addresses a different field set. The three fixed fields are a water-tank pressure, a heater command and a return-tank temperature, selected using the normal audit and process documentation. Their relationship to anomaly evidence is tested directly here.

## Earlier releases

I inspected the official train1 headers from each earlier release before evaluating any scores. In 20.07 (2019 acquisition) and 21.03 (2020), nine exact inputs of the frozen reporting model are absent, including target P1_TIT03, P1_PP04SP and seven internal tags. In 22.04 (2021) all 15 monitored targets appear, but none of the seven exact base29 internal tags appear. The manual lists older B-code tags; the project correspondence audit does not certify an equivalent mapping with matching units/definition for all seven. These releases also lack a contemporaneous HAIEnd release. Imputation or unverified renaming would change the input experiment. No compatible unused complete normal **and** attack recording was identified in the course assets or verified upstream releases.

**P2 decision.** Retain the 128-sample, nominal 0.5% setting as exploratory. Keep the failed original q99/2% screen. Replay the original budget tables on the course account. For additional hardware context, time 16 preselected batch-one A40 releases per cadence on normal validation1 after four warmup releases, recording host-to-device transfer, inference, score release to host and score computation with explicit CUDA synchronization. The input sequence, original seed-2021 checkpoint and sampling seeds are frozen. Compare each resulting residual array with its historical reference. Timing measures model service, not transport or operator reaction. A future independent transfer test requires compatible unseen recordings or an independently validated cross-version mapping.

Sources: [HAI release inventory](https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737), [22.04 published schema](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-22.04/summary/summary%28train1.csv%29.txt), [mapping audit](../context/LOOP_MAPPING_NOTES.md), [selection of the three fields](../evidence_paths/CONTEXT_PROTOCOL.md), [test2 alignment](../hai/TEST2_ALIGNMENT_ADDENDUM.md).
