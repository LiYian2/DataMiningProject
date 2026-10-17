# 35 documented correspondences: frozen normal-only audit

2026-10-17. This closes the proposal's named correspondence-audit ledger; it
does not promise that all35 rows are physically certified. Use only HAI/HAIEnd
23.05 normal train1/2/3. No attack files/labels, train4, model checkpoints or old
result directories are dependencies. Parent freezes and runs this CPU job in the
allocated container; do not perform the raw-data audit on the login node.

## Fixed questions and metadata

`manual_correspondences35.json` contains the35 original manual correspondences.
For every row it records both documented meanings as short Chinese paraphrases,
units, ranges, printed page, source-text line and pinned official manual URL.
`degC` denotes the manual's Celsius unit; `null` means unspecified, not unitless.
The provided layout-text hash and original35-list hash are retained. No large
copy of the manual is bundled.

Two ambiguities stay explicit:

- Original `P1_B2016` may be absent from current CSV. The only allowed fallback
  hypothesis is `x1001_15_ASSIGN_OUT`; exact original name takes precedence if
  present. Keep `unverified_alias_hypothesis` even if values agree. The old HAI
  meaning/unit/range is a reference, not independently certified for this alias.
- The End table maps `DM-TIT02` to `P1_TIT03`, yet calls it heating-water-tank
  temperature. The HAI table calls `P1_TIT03` main-tank temperature and `P1_TIT02`
  heating-tank temperature. Preserve the original row and evaluate exactly one
  additional, predeclared `DM-TIT02`/`P1_TIT02` candidate. The main ledger remains
  35 rows; the candidate ledger has36. No broad column/correlation search.

`GATEOPEN` and `P4_ST_GOV` have unspecified units and different documented ranges;
do not silently equate them. Values such as524320 in nominally small-range tags
are reported as range/document mismatches. Do not guess encoding or alarm-state
semantics. Same numerical values and low affine error do not certify physical
identity, independent sensing or absence of derived copies.

## Raw data and alignment

Whitelist only these six paths under `--dataset-root`:

```text
hai-23.05/hai-train1.csv       haiend-23.05/end-train1.csv
hai-23.05/hai-train2.csv       haiend-23.05/end-train2.csv
hai-23.05/hai-train3.csv       haiend-23.05/end-train3.csv
```

Hash all six files before analysis and retain bytes/path/schema. Require86/225
feature names, consistent per-view headers, unique monotonic1-Hz timestamps, and
finite values in the selected correspondence columns. Load only the selected
columns. Align by exact timestamps; unmatched timestamps are allowed only at
record boundaries and are all recorded. Require the existing HAI prefix to remain
unchanged. Never join recordings to estimate lag or cross a role boundary.

## Fit and descriptive evaluation

Fit on paired train1 and train2 `[0,196608)` only. For every candidate compare all
integer lags−8…8s, where positive lag means `End(t−lag)` predicts `HAI(t)`.
At every lag use the same HAI indices `[a+8,b−8)` within each role segment. This
removes8 points at both ends and yields393184 pooled fit pairs, with no borrowing
from validation/calibration or another record. Raw fit intervals contain393216
points. This is a correspondence audit and does not refit any detector scaler.

For each lag fit `HAI = slope * End + intercept` by ordinary least squares.
Choose the minimum FIT RMSE; numerical ties within
`1e−12*max(1,min_RMSE)` prefer smallest absolute lag, then signed lag. Report the
entire17-point fit curve and tie count. A unique empirical minimum is not evidence
of physical latency, especially for autocorrelated data. No lag selection on other
periods, and no attack-informed mapping choice.

If either pooled fit signal has range≤`1e−12*max(1,max(abs(values)))`, affine and
lag correspondence are unidentifiable. Report exact and near-constant flags and
identity error, but leave coefficients/affine errors and selected lag undefined.
An intercept-only zero error is not a successful equivalence test. Multiple lag
minima are explicitly marked non-identification, even when zero lag is selected
by the deterministic tie rule. Two constant records at different levels may give
a nonconstant pooled fit but no temporal lag identification; the tie record
remains essential.

Report nine periods per resolved candidate: full paired train1/2/3, fit1/2,
validation1/2 `[198656,231424)`, calibration1/2 `[233472,266240)`. All comparisons
use the same8-point margins. Full train1/2 includes fitting data and is labeled
accordingly; normal train3 is known development data, not a new holdout.

At zero lag report raw identity RMSE/MAE/max error/signed bias, exact equality
fraction, correlation where identifiable, each signal's min/max/mean/std and
fraction outside its documented range. Report fixed zero-lag affine errors and
fixed selected-lag identity/affine errors. Normalize affine RMSE only by the
nonconstant pooled-fit HAI standard deviation; do not substitute tiny epsilons
for missing identification. Keep all original/manual-conflict alternatives.

## Outputs and interpretation

- `manual_semantics.csv`:35-row original ledger, meanings/units/ranges/sources.
- `resolved_candidates.csv`:36 frozen candidate resolutions with all caveats.
- `fit_lag_sweep.csv`, `pair_period_metrics.csv`, `candidate_summary.csv`: complete
  numerical evidence, including constants/missing columns instead of forced fits.
- `raw_inputs.json`, `alignment.json`, `manifest.json`: raw six-file SHA256,
  metadata/source/freeze hashes, periods, Python/NumPy/pandas versions and runtime.
- `RESULTS.md`: concise original35 overview; it does not replace semantic review.
- `status.json`: failed runs retain traceback and completed partial evidence.

All semantic-certification flags remain false: numerical evidence supports or
challenges the documented correspondence, while the investigator resolves the
meaning. The audit completes the explicit status ledger even when some rows stay
unresolved. It must not silently change feature mappings in frozen experiments.

## Execution and necessary checks

Freeze source before the full job by creating `FREEZE.json` with SHA256 entries
for `audit.py`, `PROTOCOL.md`, and `manual_correspondences35.json`; either a direct
filename→hash object or a `sources` object is accepted. Parent records the Git
commit separately. The full CLI verifies the freeze and uses a new output
directory (`exist_ok=False`). No old training/manifest files are required.

```sh
python -B experiments/completion/semantics/audit.py --self-check
python -B experiments/completion/semantics/audit.py \
  --dataset-root dataset --output results/completion/semantics-v1
```

`--self-check` uses only small synthetic arrays and metadata: signed lag,
identical lag support, an exact affine relationship, and different constants
cannot be mistaken for a certified affine match. It performs no raw-data audit.
Full raw-data runtime validation is performed only by the parent's queued CPU
job. No test framework or detector/model changes are introduced here.
