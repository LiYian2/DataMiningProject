# Documented correspondence is a hypothesis, not interchangeable data

The original35-item ledger is now complete, including unresolved items. Slurm
ordinary CPU job13144448 completed successfully in20s; the audit itself took
16.84s, with no detector training, attacks or train4. Sources were committed at
89dcc58 before execution. Full evidence is `results/completion/semantics-v1/`;
`semantics/COMPLETED_MANIFEST.json` records six raw-file/source hashes and versions.

## The temperature-table conflict has numerical support

The manual's DM-TIT02 row names P1_TIT03 but describes the heating-water tank.
The HAI table assigns that description to P1_TIT02. We froze the latter as the
ONE alternative before reading the new audit outcomes; no all-column search was
performed. Identity RMSE in degrees Celsius over full paired normal records,
using the same8-point boundary margin for every comparison:

| Manual/candidate mapping | Train1 | Train2 | Train3 |
|---|---:|---:|---:|
| DM-TIT02 → P1_TIT03 (original table) | 7.95028 | 8.31963 | 7.78463 |
| DM-TIT02 → P1_TIT02 (description alternative) | 0.009904 | 0.009025 | 0.008459 |

The alternative's train3 correlation is0.999989 and pooled-fit affine slope is
0.999975; the original table's train3 correlation is0.77022. The original's
empirical lag optimum is+8s, the search boundary; it does not identify a physical
latency. The alternative selects0s. These data strongly support a documentation
mapping inconsistency. They do not independently certify wiring or sensor
identity. Preserve the original table and the explicit alternative. No existing
experiment's input mapping, saved result or loop membership was silently changed.

## Constants and rare discrepancies need different treatment

Ten of the original35 pairs are constant in the audited normal periods and
cannot identify affine or lag correspondence. Seven are equal constants; three
(`PIT01_HH`, `SOL01D`, `SOL03D`) are524320 in HAI versus0 in End. Their mismatch
and range violations are facts; no status-bit or communication explanation is
established. An intercept-only affine fit would hide this mismatch, so the audit
correctly leaves its coefficients and affine-success fields undefined.

Conversely FCV02D agrees exactly on about97.4–98.1% of normal timestamps but has
identity RMSE4.42–6.17 percentage points and maximum discrepancy85. A high equality
fraction does not make the two views interchangeable at every time. The finite
lag sweep's best fit is0s; it does not establish the reason for rare differences.

P1_B2016 is absent; the sole predeclared `x1001_15_ASSIGN_OUT` candidate remains an
unverified alias despite close numbers. GATEOPEN and P4_ST_GOV have different
documented ranges and unspecified units; fitted scaling is descriptive evidence,
not permission to equate their raw values. All36 candidates (35 original plus
the temperature alternative), all17 fit lags and all nine periods are retained.

## Implication for the research story

Extra controller columns can be derived, nearly duplicated, constant, differently
scaled or ambiguously documented. Column count therefore does not measure new
physical information. The completed ledger provides a concrete integration
decision: preserve uncertain columns as separate observations and do not use an
unverified correspondence to assert physical constraints or localization truth.

The upcoming loop prior uses independently documented HAI control groups and a
conservative FC↔LC exemption; it does not use this numerical temperature fit to
create graph edges. This audit supports the data-governance part of the story,
not a claim that a revised detector has improved. All normal records here were
already development data. Detector improvements require their frozen comparisons.

Primary provenance: the pinned official manual URL and printed page/line evidence
are in `semantics/manual_correspondences35.json`. The normal numerical results
are in `candidate_summary.csv`, `pair_period_metrics.csv` and `fit_lag_sweep.csv`.
