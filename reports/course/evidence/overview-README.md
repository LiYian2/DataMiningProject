# Overview figures: sources and interpretation

These figures redraw existing frozen results. They do not run models, parse raw
time series, change thresholds, or add an independent experiment. Run from the
repository root with Python, NumPy, pandas and Matplotlib:

```sh
python reports/course/build_overview_figures.py
```

The four `overview-*` source CSVs are byte-identical small originals from the
local evidence archives; original paths, sizes and SHA256 values are recorded
in [overview-source-manifest.json](overview-source-manifest.json). SWaT uses the
separately published [SWaT evidence](../../../experiments/swat/evidence/README.md).
[overview-figure-manifest.json](overview-figure-manifest.json) binds all plotted
inputs, derived tables, the drawing source and the PNG/PDF outputs.
The [validation record](overview-validation.json) records18 derived M6 AP,
coverage and FPR differences checked against the historical contrast table,
plus input/output hash checks and visual inspection of all three original figures
and both compact report layouts.

| Figure | Purpose and limits |
|---|---|
| `overview-workflow` | The proposal's main question and separate comparison lanes. Arrows organize evidence; they do not describe one combined new model. HAI and HAIEnd are paired views, not independent generalization datasets. |
| `overview-swat` | Published CATCH-score ROC and CATCH-label affiliation results show each of seeds2021/2022/2023 and the paper reference recorded in the frozen protocol. Bottom panels separately show common-q99 AP and normal FPR; PCA has one deterministic fit. No error bars or cross-dataset comparison. |
| `overview-hai-information-relations` | Early21-field predictability uses current29 inputs and all five normal evaluation periods. M6 uses later real3 fields and one matched training seed2021. TIME real−zero AP and event-macro-coverage effects are computed from the original48-row table. Their scale or direction cannot establish equivalence, significance or general failure of relationships. |
| `overview-swat-report` | Compact6.4-inch print version of the same SWaT data, with8–9-point labels. Score/label protocols remain separate; IF means Isolation Forest and PCA is one deterministic fit. |
| `overview-hai-report` | Compact6.4-inch print version of the same HAI evidence, with three stacked panels and8–9-point labels. Its report caption must retain the different field sets, five normal periods and single-seed2021 limits. |

The low-R² three fields in the early21-field audit are **not** M6's later real3
fields. The latter are `DM-PWIT-03`, `DM-HT01-D` and `DM-TWIT-04`, selected through
a separate normal-only information study. Real3 and zero both retain base29 with
21 extra input slots; this is not a target-only comparison. Frequency scoring
and frequency-specific relationship masks are different concepts: the M6 plot
uses TIME scoring throughout and varies the relationship mask.

M6 thresholds use each arm's own pooled-normal q99 under the same calibration
rule. Test1/test2 remain separate, with14/38 events and misses included in macro
coverage. The saved metrics and normal-score tables retain AP, normal false
alarms, event counts and coverage; the figure is not an AP-only selection claim.
Copy controls and any new paired-seed repeatability study remain separate.

Rebuilding updates only the overview PNG/PDF files, derived overview CSVs and
their manifest. Source CSVs and original experiment records are not modified.
The original larger versions retain extensive scope notes for poster/standalone
viewing. Use the compact `*-report` figures at about6.27–6.5 inches wide in a
report so labels remain readable; their concise panels rely on the report caption.
