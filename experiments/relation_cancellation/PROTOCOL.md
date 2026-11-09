# A2: signed band cancellation — CPU task validation

Frozen before formal development or confirmation data are generated. User scope:
implement the smallest signed-cancellation task and CPU baseline acceptance,
then inspect results. Do not start partner switching, nuisance-count sweeps,
CATCH training, GPU/SSH/HPC jobs or any B/C extension. Preserve A1's failure.

## Hypothesis and matched control

Can band-conditioned linear relationships supply anomaly evidence that is lost
by a single pooled linear predictor? This is a controlled task, not a new method,
an industrial benchmark, or a claim that frequency-varying binary masks are
necessary. Two matched normal conditions use the same random draws:

- stationary: channel1 follows channel0 in both low and high frequency bands;
- opposing: channel1 follows channel0 in low band and its negative in high band.

There are4 channels: one related pair0/1 and two independent nuisance channels2/3.
Records are128 time samples long. Positive-frequency bins4..27 and36..59 have
equal counts and equal expected power. For each active bin, use independent
circular complex Gaussian latents and measurement noise SD0.2. Pair coefficients
are `z0 = a*(S+0.2*e0)`, `z1 = sign*a*(S+0.2*e1)`; nuisance coefficients use
independent latents with the same marginal variance. Scaling gives expected
per-channel time variance1. Opposing flips the entire high-band channel1
coefficient, including noise. Thus matched conditions have identical per-channel
spectral magnitude before roundoff. Complete real records with irfft; no splice.
All baseline data use float64, unlike the earlier float32 neural pilot.

Primary anomaly: negate channel1 in the time domain, flipping both band relations.
This preserves every per-channel squared sample and spectral magnitude, and the
single-channel process law under the symmetric Gaussian construction. Secondary
amplitude control: multiply channel1 by2. Benign controls: negate both pair
channels, negate nuisance channel2, or jointly rotate all active coefficients of
all channels by90 degrees. These preserve the normal joint law and are NOT
positive anomaly labels. Every alteration is fixed by metadata, never by scores.

Let v=128/(2*48) and rho=1/(1+0.2^2). Normal active-bin covariance is diagonal v,
with pair covariance +v*rho in low band and +/-v*rho in high band. In opposing,
the equally weighted pooled covariance is v*I, so population pooled ridge
coefficients are zero. Separate-band coefficients for the partner are
`+/-v*rho/(v+0.01)`. Negating channel1 exchanges the two Gaussian mixture
components. Consequently, ignoring frequency labels loses the distinction in
the pooled bag of coefficient vectors in distribution; a shared additive
per-bin score cannot acquire a population separation from those vectors alone.
This does not cover arbitrary time-domain/lag-aware detectors or shared masks
with content-dependent per-patch attention. In stationary, pooled ridge should
succeed, ruling out a generally broken pooled baseline.

The related pair stays the same in both bands. Even a successful result cannot
establish the necessity of changing channel connectivity. It tests signed
frequency conditioning, not the later partner-selection hypothesis.

## Models, splits and sequence

Four fixed scores: normal-trained log-power standardized deviation; complex
leave-one-channel-out ridge with pooled coefficients; identical ridge with one
set of coefficients per band; privileged known signed-pair discrepancy.
All learned methods receive normal fit records only. The band ridge is supplied
the partition but not the pair or signs. Its parameter count is twice pooled
ridge (24 vs12 complex coefficients); the matched stationary control and
population calculation support interpretation but do not equalize capacity.
Known relation is a privileged construction control, not a fair learned rival.
All regressors retain every channel, ridge0.01 and fit-residual variance scaling.

Development replicates11111/12222/13333 and confirmation21111/22222/23333 use
disjoint fit/calibration/test seed offsets2000000/4000000/6000000. Within each
replicate, data conditions share underlying draws; all methods share actual
records. Each cell has1024 normal fit,4096 normal calibration and4096 clean test
records, with paired transformed copies. No neural initialization varies here.
Fixture seed999 is excluded from both phases.

1. Run fixture correctness checks. Commit source/config/protocol/FREEZE.
2. Execute development. Complete all6 normal-only fits and calibrations before
   generating any development test records. Retain all results.
3. If every development gate passes, commit its evidence/decision, then run the
   unchanged confirmation with the predeclared new seeds. The runner verifies
   the development manifest, source freeze and gate before entering confirmation.
4. If development fails, STOP this version; do not tune it and call its test data
   fresh. Any future revision requires a separate version and new confirmation.
5. After confirmation, stop and report both phases regardless of the outcome.

Source and test-generation order are recorded programmatically. Parameters,
seeds, thresholds, sample counts and gates cannot be changed after development.
This confirmation is a fresh draw from the same synthetic generator, not an
independent factory, external dataset, or independent human replication.

## Metrics and acceptance

Every method/cell has its own normal-calibration q95 (`linear`, strict `>`).
5% is a nominal per-record false-positive rate, not a guaranteed realized rate.
Report counts and marginal95% Wilson intervals for alarm fractions; these
intervals condition on the fitted model/threshold and do not include calibration
uncertainty or provide simultaneous familywise coverage. Also retain the exact
normal-law FPR for the known score: Gamma(shape48, mean0.10256410256410257).
This is diagnostic only; do not replace calibration thresholds with oracle ones.

For primary and amplitude anomalies, compute AP against paired clean examples,
50% anomaly prevalence, and recall at the fixed threshold. For benign cases,
report FPR and newly-alarming fraction among all4096 paired backgrounds. Report
each replicate, mean/sample SD, paired band-minus-pooled differences and their
opposing-minus-stationary interaction. Three replicates do not justify a general
significance claim. Paired families/conditions are not independent new datasets.

The following are construction acceptance criteria, not generic standards or
proofs of practical effectiveness. Each must hold in every relevant replicate:

- All methods: clean and each benign FPR<=8%; each benign newly-alarming<=2%.
- Both conditions: band ridge AP>=0.95 and recall>=0.90; known AP>=0.99 and
  recall>=0.95; power AP in[0.49,0.51] on relation_flip.
- Opposing: pooled AP in[0.40,0.60] and band-minus-pooled AP>=0.35.
- Stationary: pooled AP>=0.95 and recall>=0.90.
- Numerical construction: all phase/sign spectra differ by<1e-10; the primary
  power score is exactly identical to clean; benign known score changes<1e-10;
  matched conditions preserve per-channel spectral magnitude.

Amplitude results are retained as a secondary positive control, with no winner
selection or additional pass condition. High AP on this designed anomaly is not
evidence of robustness across realistic anomaly types or unseen regimes.

## Resources and artifacts

CPU only,2 BLAS/OpenMP threads,180s wall limit per phase. No torch dependency.
Finite fixtures only before the first freeze. No grid search or automatic retry.
Normal records and altered data are reproducible from source/seeds; store logical
array SHA256s, model arrays, raw scores, thresholds and compact evidence. Do not
store repeated bulk signal copies in Git. Run a separate audit of reconstructed
data, model fits, scores, counts, AP, summaries, gates and immutable source hashes.
Small evidence, result figures, readable conclusions and jobs ledger are committed.
