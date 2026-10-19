# Timing relationships with unchanged channel values and power

Frozen before execution, 2026-10-19. This is a new normal-only development pilot,
not a reopening of the failed graph, scale, DC, state/identity or soft-prior gates.
The user authorized short debug GPU jobs individually limited to 30 minutes;
this first job requests **CPU only**, four cores, 8 GiB, ten minutes (internal
540-second deadline). No attack data, train4, new dataset or neural training.

## Question and practical motivation

Industrial sensors can retain plausible individual readings yet lose temporal
alignment with related channels. Does a frequency-dependent **complex** relation
model detect such discrepancies better than contemporaneous or shared relations?
The proposal's frequency-dependent channel-relations question remains useful
even if its earlier CATCH variants have not improved the frozen benchmarks.
This pilot isolates relative timing while exactly preserving each channel's
sample multiset and Fourier magnitude. It does not simulate every property of
a physical clock fault: circular wraparound is artificial and must be disclosed.

CATCH already studies frequency-specific dependencies
([paper](https://arxiv.org/abs/2410.12261)); covariance/signature methods such as
[MSCRED](https://arxiv.org/abs/1811.08055) and phase-based anomaly methods such as
[Pi-Transformer](https://arxiv.org/abs/2509.19985) are relevant prior art.
[iCSNN](https://arxiv.org/abs/2610.06630) also uses inverse cross-spectra for
synthetic supervised classification, a different task. The proposed pilot is
not an algorithm-firstness claim. Its possible contribution is a controlled
industrial evaluation and an explicit boundary of amplitude versus timing evidence.

## Fixed data and fitting

Use only `results/relations/normal-data-2021`: the existing standardized 29 real
channels, first 15 fixed targets and 14 context channels. Records train1/train2
each contribute `[0,196608)` to fit: 393216 points, 192 disjoint windows of 2048.
Validation is `[198656,231424)` and calibration `[233472,266240)` in each record;
the gaps and original scaler are unchanged. Evaluate train3 `[0,124928)`.
The five normal periods have 16/16/16/16/61 windows, respectively.
Train3 has already been inspected in earlier work: it is development, not a
new independent holdout. No sample is chosen using its outcome.

First replay all five old LOO residual arrays **exactly**, with the original
8192-row BLAS chunks. Failure saves the mismatch and stops. Source, input files,
original LOO coefficients and thresholds are hash-frozen before the job. The old
thresholds are preserved for provenance, not reused for this new window metric.

Fit four linear operators using the orthonormal real FFT. Each target is predicted
from the other 28 channels, with its own coefficient identically zero. Subtract
only the global 29-vector fit mean; restore the target fit mean after prediction.
There is no per-window target-dependent normalization or AC intercept.

- `shared_real`: one real matrix, pooled Parseval covariance; equal to a
  contemporaneous ridge model with the same covariance and regularization.
- `shared_complex`: one complex matrix shared across frequencies. Its real-block
  least squares objective is the **actual reconstructed time-domain MSE**:
  DC and Nyquist have no imaginary output. For shared covariance `S=R+iI` and
  endpoint covariance `E`, solve `[[R,-I],[I,R-E]] + lambda*identity` with
  RHS `[Re(S_oj),Im(S_oj)]` for each target excluding itself.
- `frequency_real`: a real matrix per frequency.
- `frequency_complex`: a complex matrix per frequency; the **only candidate**.
  DC and Nyquist coefficients are real. All inverse FFT endpoints are explicitly real.

For each frequency or pooled covariance use fixed
`lambda = 0.01 * trace(covariance).real / 29`; a wholly zero covariance uses
lambda 1. No search. Complex covariance is `F.conj().T @ F / n`; prediction is
`F @ W`, with no extra conjugation. The real block of the pooled covariance
must match direct time covariance to 1e-11. Complex controls require their own
endpoint-correct objective; silently discarding an optimized imaginary endpoint
prediction would make that comparison invalid.

Controls also include the original fitted `time_loo` (435 parameters including
15 intercepts, existing mean-loss ridge 0.001), and `power_profile`: normal-fit
mean/SD of `log1p(abs(FFT)^2)` for each target/frequency, with SD floor 1e-6.
The latter must be invariant to every circular shift; it is a diagnostic, not a
competing predictor. The four new operators have 420, 840, 430500 and 860160
real coefficient parameters, respectively, plus the 29-vector global mean.
Frequency-specific operators are circular multichannel time-domain filters.
Capacity is **not** matched across shared/frequency arms; no pure representation
effect, causal frequency advantage or new neural method can be inferred.

## Calibration and interventions

All six scores are mean squared residual over a complete 2048-point window and
15 targets (power-profile score instead averages frequency/target discrepancies).
For each arm fix the 95th percentile of its pooled **32 calibration-window**
scores, strict `score > threshold`. This is a new matched window-level contract,
not an improvement comparison against old pointwise 99th-percentile results.
It is coarse empirical calibration, not a population false-alarm guarantee.

Use eight train3 windows with indices `[1,9,17,25,34,42,50,59]`, each with shifts
`[-64,-16,16,64]`. Shift each of 15 targets separately (480 cases), then all 29
channels together (32 null controls): **512 cases, six arms, 3072 rows**.
Unmodified channels must remain exact; each modified channel's sorted samples
must remain exact and Fourier-magnitude relative error below 1e-12. Retain
zero-dose cases caused by constant signals in every denominator, reporting them
separately. Common shifts must preserve every linear/power score; any target
shift must preserve the power-profile score, to relative error below 1e-10.

Report alarm rate, **new-alarm rate** (corrupt alarm and paired clean non-alarm),
score change, realized RMS dose, target rank and joint detection/localization.
Break down by all targets, four shifts and eight backgrounds; do not retain only
favorable directions. For the five prediction arms save complete timeline scores
and target contributions. Also compare clean/corrupt energy in the 128 samples
within 64 of the circular seam and outside them. A large raw seam energy fraction
alone is not evidence of an added seam effect; report the paired change.
No inference of temporal causal attribution follows from these residuals.

## Predeclared next-stage gate

Only `frequency_complex` can advance; all conditions are necessary:

1. Normal window FPR <=10% separately on validation1, validation2 and train3.
   These denominators are only 16, 16 and 61; uncertainty remains explicit.
2. New-alarm rate on all 480 targeted cases improves by at least five percentage
   points over **each** of `time_loo`, `shared_real`, `shared_complex`,
   `frequency_real`: at least 24 additional new alarms in each comparison.
3. At least ten of 15 targets have new-alarm rate no worse than `time_loo`.
4. At each shift, new-alarm rate is no more than five points worse than `time_loo`:
   count difference >= -6 among 120 cases per shift.

Integer count comparisons implement exact boundary rules. Passing means only
`ELIGIBLE_FOR_NONCIRCULAR_CONFIRMATION`; a separate frozen noncircular timing
experiment and stronger deployment checks would still be needed. Failure is
`STOP`, with no candidate substitution, threshold retuning or automatic seed grid.
Fixed-CATCH evaluation of this independently motivated failure mode may still
proceed as a bounded diagnostic; it cannot rescue a failed linear candidate.
Integrity failure stops dependent execution and preserves the scene.

## Evidence and interpretation

Fresh output only: `results/next19/phase-cpu-v1`. Save operators, thresholds,
normal/case tables, exact intervention specifications, certificates, per-target
and timeline arrays, all gate conditions, versions, runtime, maximum RSS, source
commit and complete input/source/output hashes. Save status and partial records
on failure. Existing official reproductions, negative gates and completed
archives stay unchanged. Synthetic detection is not measured real-attack benefit;
correlated cases do not support naive binomial confidence intervals.
