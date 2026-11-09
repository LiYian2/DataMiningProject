# Task 2: partner switching with honest shared-graph controls

The user authorizes this next task. This CPU stage tests feature selection for a
predefined monitored target, channel0. It is not CATCH training, unknown-channel
localization, or proof that frequency-varying binary masks are necessary.
Retain the shared top-two and dense controls even if they match the band selector.

## Construction

128-sample full periodic Gaussian records; four equally powered8-bin bands
4..11,20..27,36..43,52..59. Signs +,-,+,- balance pooled covariance. Noise SD0.2,
expected per-channel time variance1. Core channels0..3 share the same marginal
Gaussian spectral law. In fixed, target0's partner is1 in every band. In switching,
partner is1 in the first two bands and2 in the last two. Apply the partner sign
to its whole complex coefficient including noise. Other channels are independent.

Switching permutes channels1/2 in the last two bands of the fixed construction;
the monitored target is exactly unchanged. Nuisance settings add0 or16 independent
channels to the4-channel core (4 or20 channels total). Separate indexed RNG streams
make the core records identical across these two sizes. Matched conditions have
the same marginal law but not identical per-channel spectra for channels1/2.
Both conditions use the same monitored-target spectra.

Primary anomalies flip target0's sign only in the first two bands (flip_A), or
only in the last two (flip_B). They preserve each channel's spectral magnitude
and its process law, while breaking only the selected partner relations. They
are paired full-record modifications, not spliced local events. Metadata fixes
target/bands before scoring. Keep amplitude2 as a secondary positive control.
Benign controls: jointly rotate all active coefficients90 degrees; flip target
and its correct partner together in each band; negate independent channel3.
Truth is used to define the task/control and audit, not to fit learned selectors.

## Seven baselines and comparison boundaries

All scores monitor target0 only, predefined for every method. This avoids dilution
of its score when nuisance count grows. It is not directly comparable to A2's
all-channel score. All predictors exclude target0 from inputs. Compute normal-fit
complex coherence between target and every candidate separately in each band.

1. target_power: normal-trained standardized log-power deviation.
2. pooled_ridge: one regression across all bands and all candidate neighbors.
3. band_top1: choose the largest coherence separately in each band, then fit a
   single-neighbor signed complex ridge in that band.
4. shared_top1: choose ONE neighbor by mean absolute coherence across the four
   bands, allow it in every band, fit separate coefficients per band.
5. shared_top2: the same shared graph with TWO highest-ranked neighbors, allowing
   the learned union of partners. Coefficients remain band-specific.
6. band_dense: all3 or19 candidates in every band with separate coefficients.
7. known_relation: privileged true signed-pair discrepancy.

Coherence ranks are normal-only; stable index breaks exact ties. Ridge penalty0.01,
fit residual scaling, no tuning. Shared_top1 and band_top1 have one active input
per band; their different selection flexibility is the experiment. Shared_top2
has more connections, and dense has many more. A win over shared_top1 alone is
an advantage under a one-neighbor constraint, NOT unconstrained superiority.
Shared_top2/dense success is an important valid outcome, not a reason to remove
them. Shared masks in CATCH also retain band-varying attention, so shared_top1
must never be described as an exact CATCH shared-mask implementation.

## Sequence and acceptance

Development seeds61111/62222/63333, confirmation71111/72222/73333. Offsets20M/22M/
24M separate fit/calibration/test; fixture999 is excluded. Per cell:256 normal
fit,4096 normal calibration,4096 test backgrounds. Conditions and nuisance sizes
are paired within replicate. These are three draw/fit repeats, not six or twelve
independent datasets. All12 normal-only fits/thresholds in a phase precede its
test generation. Freeze and commit before formal development. If ALL development
gates pass, commit evidence/decision before running unchanged confirmation; if
any gate fails, retain it and STOP this version, with no seed/parameter rescue.

Normal q95 (`linear`, strict >), whole-record AP at50% anomaly prevalence, recall,
clean/benign FPR, newly alarming fraction and conditional Wilson95% intervals.
Retain each family/replicate, mean/sample SD and paired band-minus-shared1,
band-minus-shared2 and band-minus-dense AP differences. No significance claim
from three repeats. Do not treat paired conditions/families as independent.

Prespecified construction gates, for each replicate/condition/nuisance cell:

- Every method: clean/benign FPR<=8%, additional benign alarms<=2%.
- Both primary families: band_top1/shared_top2/dense AP>=0.95 and recall>=0.90;
  known AP>=0.99 and recall>=0.95; power/pooled AP in[0.40,0.60].
- Fixed partners: shared_top1 meets AP>=0.95/recall>=0.90 on both families.
- Switching partners: shared_top1 covers at least one family (maxAP>=0.95) and
  misses the other (minAP<=0.60). Report which family, rather than selecting one
  favorable family after seeing the choice.
- Learned band_top1/shared_top2 and dense include the true partner in every
  band. Shared_top1 contains it in all4 fixed bands or2 switching bands.
- Spectral preservation<1e-10, known-score benign invariance<1e-10; unchanged
  core under nuisance addition and unchanged target across conditions.

These are diagnostic task criteria, not generic research standards. No minimum
performance decline with extra nuisance channels is required. If dense/shared2
are equally robust here, report no nuisance-isolation advantage in this setting.
The large sign changes and high signal/noise make this a designed control, not
a realistic attack benchmark or robustness claim.

## Resources and artifacts

CPU2 BLAS/OpenMP threads,180s phase wall limit. No neural or GPU dependencies.
Keep normal/test signal array hashes and complete generators, fitted parameters,
raw scores, selection identities, thresholds and all outcomes. Archive small
evidence in Git and raw NPZ files under ignored results/. Refit/replay the saved
data and scores with independent AP/count checks. Confirmation is fresh draws
from the same generator, not external data or an independent human replication.
