# Frozen case registry and Fig.1

These explanatory cases do not select models, thresholds, targets or favorable
outcomes. Freeze the registry from the prepared event metadata and normal train3
data before any new HAI attack evaluation. The plotting command requires the
complete main-package receipt and all of its artifact hashes before reading any
prediction or test feature. The full success/failure ledgers precede case plots.

The two attack cases are the earliest directly eligible event and the longest
directly eligible event. Earliest order is actual `feature_start_ns`, then record
and attack ID. Longest uses `label_duration_points` descending, breaking ties by
the same earliest order. Preserve the actual prepared start/end row fields and
original feature timestamp extent. Plot the entire event with three L of context
on both sides; missing feature support remains blank. If both rules choose the
same event, keep both registry entries and disclose the repeated event.

The normal case is the earliest DM-HT01-D change in train3 for which the complete
[t−3L,t+3L) interval lies in one continuous segment and both [t−L,t) and [t,t+L)
are exactly constant, distinct plateaus. Selection uses the frozen standardized
command values; no predictions or residuals enter this rule. If no candidate
qualifies, record the case as unavailable and do not substitute another segment.
The normal target is predeclared P1_TIT01, with a separate heater-command panel.

Reference is selected-best B/frequency/ordinary seed2021, common L256. Attack
panels show every directly scored target in frozen TARGETS order. Plot actual
targets and offline mean predictions in fit-standardized target units; locate
values at observation t and explicitly show actual availability q. Offline TIME
score uses the draw-averaged squared errors, with normal point-q99 threshold.
For both R128/R256, locate report maxima at actual q, distinguish complete and
partial releases, and show the common supported primary report threshold plus
the original point-q99 replay threshold. If normal counts support no primary,
display the predeclared report q99 as exploratory. Never pick a later favorable
report, seed or score form for a case.

Plotting verifies that the completed main package authenticates the frozen
registry, selected-best catalog, normal calibration, evaluator receipt, full
offline/report event ledgers and every plotted prediction. The evaluator must retain all52/direct13 event
population and all six operating points per cadence. The registry source/data
identity is checked again. Case plots supplement the complete tables; they do
not replace unsuccessful events or establish causal effects.

Fig.1 is a static pipeline generated from frozen data/model constants, with no
model-result input: T15/B29/controller32/copy32; the exact three copy sources;
18 mask fits and 12 separate access fits; the six official context fits; normal
selection and fixed-alarm CATCH/LOO/fit-RMS readouts; L256/R128/R256 clocks. The
source/config hashes and PNG/PDF/SVG artifact hashes are recorded.

```sh
python -m experiments.redesign20261118.cases register --data-dir PREPARED --out CASE_REGISTRY.json
python -m experiments.redesign20261118.cases pipeline --out FIGURE1
python -m experiments.redesign20261118.cases plot --data-dir PREPARED --registry CASE_REGISTRY.json --main-package-receipt MAIN_RECEIPT --catalog catalog-best.json --calibration calibration-best.json --evaluation evaluation-best --out CASE_PLOTS
```
