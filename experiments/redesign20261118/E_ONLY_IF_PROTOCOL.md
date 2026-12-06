# Predeclared E-only Isolation Forest

This secondary CPU experiment asks whether the three added observations alone
contain useful anomaly information. It follows the complete main36-fit package.
Normal-only fitting may be prepared earlier; every test read waits for the
authenticated main-package completion receipt. It neither changes main settings
nor establishes a physical/causal effect of adding these observations to CATCH.

Inputs are exactly `DM-PWIT-03`, `DM-HT01-D`, `DM-TWIT-04`, columns29:32 of the
authenticated fit-standardized controller32 array. No B field, target residual,
label or event metadata enters model fitting. Existing fit-only scales are
applied unchanged; there is no RevIN or new scaler. Retaining absolute E levels
is a different representation from the CATCH context path and is disclosed.

Fit one IsolationForest per seed2021/3021/4021, with300 trees,max_samples256,
max_features1.0,bootstrap=False,contamination="auto". Fit both normal fit splits
completely; never cross a split/gap when defining comparison support. Validation
scores are diagnostic only; there is no hyperparameter or checkpoint selection.
Calibration uses train1/2 calibration splits only. Score is `-score_samples`.

L=256 is fixed to the main selection. Offline metrics use the same full valid
point support: omit only continuous segments shorter than256. Native IF scores
are available at their observation time. This native timing must not be called
CATCH's window-release timing. For report comparisons impose the same common
history support and q=a+255+kR clocks, R128/R256, with initial singleton and final
partial releases. Report score is max of newly emitted scalar scores; stored
aggregates remain float64. No neural windows are reused or fitted.

Point threshold is normal calibration q99, strict `>`. Report thresholds use
complete calibration reports only, NumPy linear quantiles, and the same frozen
q90/q95/q97.5/q99/q99.5 sensitivity grid. Primary is one shared q95 when both
cadences have at least100 complete reports, otherwise q90 at at least50;
otherwise all report operating points are exploratory. Counts are identical
across the three fixed-seed models; verify them and retain per-seed receipts.
Partials use the complete-report threshold but are nominally unmatched, excluded
from fitting, and reported separately. Actual exceedances, ties, order ranks,
largest-score sensitivity and one-hour block diagnostics reuse evaluate.py.

All52 events remain in each detection denominator, including warmup misses.
Report timing, episode starts, held-state burden and completely false episodes
reuse the main clock definitions. There is no target localization for E-only IF.
Preserve each seed/record AP; give equal-record AP per seed, then mean/sample SD.
Interpret comparison with B/controller IF and CATCH as an explanatory standalone
baseline, respecting their different inputs and temporal access.

Commands:

```sh
python -m experiments.redesign20261118.e_only_if fit-normal --data-dir PREPARED --out E_FITS --threads 2
python -m experiments.redesign20261118.e_only_if attack --data-dir PREPARED --fit-dir E_FITS --main-package-receipt MAIN_RECEIPT --out E_RESULTS
```

The attack command first calls secondary_control.package_barrier. The receipt
must have statusCOMPLETED and a nonempty unique artifact list; every listed
SHA256 is verified before any test input opens. E normal models, thresholds,
source files and prepared-data identity are separately authenticated. All three
seeds' complete test predictions are persisted before labels/events are read.
Results expose native point timing and imposed report timing separately. No
training, submission or commit is performed merely by preparing this module.
