**Predeclared case readout evidence**

This extract uses the frozen `CASE_REGISTRY.json` and completed best-checkpoint evaluation tables only. The reference is `main-B-frequency-2021`, ordinary access, primary TIME score. This numerical extract was prepared before rendering and reads no remote prediction arrays. Rendering subsequently completed and its original receipt is `cases/case_receipt.json`; root visual review is recorded separately in `VISUAL_QA.md`. This extract does not replace either check.

The earliest directly eligible event, test1 A102, is detected and timely under point-q99 and both primary report-q95 cadences. Its first positive point is index 5710, but that reconstruction becomes available only at index 5887. At that actual release, all three readouts rank the directly annotated target P1_PIT01 first. The earlier sample-time diagnostic is different: CATCH ranks it first, while LOO and LOO fit-RMS rank it 13th and 15th. This difference must not be erased by labeling both rankings simply “at detection.”

For the longest directly eligible event, test2 A233, both report cadences also provide timely alarms. R128 first releases a positive report at index 197247, versus 197375 for R256. Earlier reporting does not give a better direct-target ranking in this case: P1_LIT01 is ranked 7th/9th/8th by CATCH/LOO/LOO fit-RMS at the R128 trigger, outside Top5 for all three. At the R256 trigger, ranks are 5th/6th/5th; CATCH and LOO fit-RMS reach Top5, while LOO does not. These are two preselected examples, not additional aggregate evidence or causal root identification. Test2's minute-precision labels do not independently establish exact physical onset or subminute response ordering.

All trigger indices below are the stored zero-based prepared-record indices, not CSV line numbers. Event intervals are half-open. The CSVs do not contain trigger wall-clock timestamps, so none are reconstructed here.

| Frozen case | Record / event | Direct scored target | Prepared interval | Label duration | Other named targets, outside direct score support |
|---|---|---|---|---:|---|
| `earliest_eligible` | test1 / A102 | P1_PIT01 | [5700, 5899) | 199 points | P1_B2016 |
| `longest_eligible` | test2 / A233 | P1_LIT01 | [197160, 199212) | 2052 points | P1_LCV01D; P2_VTR02 |

A233 is marked `mixed_process=True` and “Combined boiler/turbine event” in the registry. Neither case has `all_named_targets_scored=True`; the single direct-target ranking must not be presented as coverage of every named attack variable.

**Stored alarm outcomes.** OE denotes `offline_events.csv`; RE denotes `report_events.csv`. Line numbers are physical one-based file lines, including the header. Report rows are selected by `threshold_kind=report`, `quantile=0.95`, `primary=True`; these are distinct from report replays of the point-q99 threshold.

| Case | Protocol | Offline `detected` | `timely` | `clock_possible` | `first_positive` t | `first_report` q | `reports_in_event` | Source line |
|---|---|---|---|---|---:|---:|---:|---|
| A102 | Point q99, offline | True | True | not stored | 5710 | 5887 | not stored | OE:211 |
| A102 | Primary report q95, R128 | not stored | True | True | not stored | 5887 | 2 | RE:2527 |
| A102 | Primary report q95, R256 | not stored | True | True | not stored | 5887 | 1 | RE:2611 |
| A233 | Point q99, offline | True | True | not stored | 197160 | 197375 | not stored | OE:256 |
| A233 | Primary report q95, R128 | not stored | True | True | not stored | 197247 | 16 | RE:2774 |
| A233 | Primary report q95, R256 | not stored | True | True | not stored | 197375 | 8 | RE:3002 |

For the four report rows, a stored first positive release inside the event is the detection evidence; there is no separate `detected` column to quote. Each has `first_report_partial=False` and `new_episode_in_event=True`. `reports_in_event` counts release opportunities, not the number of positive reports. Stored held-alarm event fractions are 0.06030150753768844 for A102 at either cadence, 0.9576023391812866 for A233/R128 and 0.895224171539961 for A233/R256. Offline `event_coverage` is 0.507537688442211 for A102 and 0.9717348927875243 for A233; it is a different quantity.

**Fixed readout ranks.** Each rank is the one-based position of the case's direct target in the stored semicolon-delimited `ranked_targets`, not a newly computed model score. C/L/N mean `catch` / `loo` / `loo_fit_rms`. OL denotes `offline_localization.csv`; RL denotes `report_localization.csv`. Every triple uses the same trigger within its row; no later trigger was searched for a better rank.

| Case | Protocol / ranking clock | t or q used | C rank | L rank | N rank | Stored timely Top5, C/L/N | Source lines, C/L/N |
|---|---|---:|---:|---:|---:|---|---|
| A102 | Point q99 / `sample_t` | t=5710 | 1 | 13 | 15 | True / False / False | OL:106 / 107 / 108 |
| A102 | Point q99 / `available_q` | q=5887 | 1 | 1 | 1 | True / True / True | OL:109 / 110 / 111 |
| A102 | Primary report q95 / R128 | q=5887 | 1 | 1 | 1 | True / True / True | RL:650 / 651 / 652 |
| A102 | Primary report q95 / R256 | q=5887 | 1 | 1 | 1 | True / True / True | RL:722 / 723 / 724 |
| A233 | Point q99 / `sample_t` | t=197160 | 8 | 4 | 2 | False / True / True | OL:178 / 179 / 180 |
| A233 | Point q99 / `available_q` | q=197375 | 5 | 6 | 5 | True / False / True | OL:181 / 182 / 183 |
| A233 | Primary report q95 / R128 | q=197247 | 7 | 9 | 8 | False / False / False | RL:848 / 849 / 850 |
| A233 | Primary report q95 / R256 | q=197375 | 5 | 6 | 5 | True / False / True | RL:1010 / 1011 / 1012 |

The frozen normal-transition case supplies metadata only: train3, segment 0, switch index 1898, target P1_TIT01, command DM-HT01-D, anchor 1660926699000000000 ns and context [1660925931000000000, 1660927467000000000) ns. The command's saved standardized plateaus are −1.0323903560638428 before and +0.9686259031295776 after. The registry selected this transition from normal command data. No target trajectory, score curve, trigger, ranking or false-alarm interpretation is asserted here.

The local evidence base is `experiments/redesign20261118/evidence/`; all four CSVs are under `inference/all/complete/evaluation-best/`. Exact quoted columns are:

| File abbreviation | Identity / protocol columns | Outcome or ranking columns, one-based |
|---|---|---|
| OE | `id` 1; `attack_id` 7; `record` 8 | `detected` 14; `first_positive` 15; `first_report` 16; `timely` 17; `event_coverage` 20 |
| RE | `id` 1; `cadence` 7; `threshold_kind` 8; `quantile` 9; `primary` 10; `attack_id` 11; `record` 12 | `clock_possible` 18; `reports_in_event` 19; `timely` 20; `first_report` 21; `first_report_partial` 22; `new_episode_in_event` 23; `held_alarm_event_fraction` 24 |
| OL | Same identity columns as OE; `clock` 22; `readout` 23 | `ranked_targets` 24; `timely_hit_at_1` 27; `timely_hit_at_3` 31; `timely_hit_at_5` 35 |
| RL | Same identity/protocol columns as RE; `readout` 25 | `ranked_targets` 26; `timely_hit_at_1` 29; `timely_hit_at_3` 33; `timely_hit_at_5` 37 |

The four CSV byte hashes match their local archive manifest, the completed industrial package artifact inventory and the best evaluation receipt's `table_sha256` entries. The case registry matches its committed HEAD bytes. This verifies the consumed local evidence; no assertion is made that all bulk remote artifacts were rechecked for this extract.

| Authenticated input | SHA256 |
|---|---|
| `CASE_REGISTRY.json` | `19ff9eed0e905f83bfdc5ac1007229559eb113de8c044c960bc4d97f3e7a1d1c` |
| `inference/all/complete/package_receipt.json` | `c3b3530e984dccf443a2beeaf9a427a19e857b948fce6e6a547a2c4c170b3766` |
| `evaluation-best/evaluation_receipt.json` | `ee7e6ac908c558499f92e7ad0919e63c34180cf80a39206a4e08e7821511565b` |
| OE | `3785a132ab9eb37e7e48b63b4461a150d1bafa0cdabd011f399effbe0f7653e6` |
| OL | `698b3038f21e7631045e093174579ec9e0995d56bba712ede0d0e60166472a86` |
| RE | `5408e86d43eaba708b03db81bb4388444fef58ecb8d4d4dcbb007b84a76210ef` |
| RL | `c4e66d9a37f7c792ca8a2d6a14106416e4682301b59c585f2cd6df3baa35a8d4` |

The CSVs do not store trigger timestamp columns, an offline `clock_possible` field, or a report-level `detected` field. All requested readouts are present for both attack cases; no missing rank was imputed. Normal-transition interpretation in the main report comes from the separately authenticated and visually inspected figure, not from this metadata-only extract.
