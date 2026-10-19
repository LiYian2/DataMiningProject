# Phase pilot: independent source and numerical audit

Reviewed 2026-10-19. **PASS TO FREEZE/RUN the bounded CPU pilot.** No remaining
blocking issue in the final source/protocol. This is implementation acceptance,
not a finding that the candidate passes its scientific gate. No real arrays,
attack data, train4, remote commands, model training or GPU were used in this
review; checks were static or small synthetic calculations.

Reviewed files under `work/remote-files/experiments/next19/`:

| File | SHA-256 |
|---|---|
| `phase_pilot.py` | `01acb3660053563459d2f43db41856db7731917ab099853b49747e6ff1b1795e` |
| `PHASE_PROTOCOL.md` | `2e82066857e25ee67b410359bb3829b5137ba5c4b8b15767497bfd8b6d312384` |
| `phase_cpu.sbatch` | `032442391ace6c3054347f8e64dc17e1e367227a9696bd01fae39d55aea98881` |

## Resolved before freezing

The initial shared-complex control optimized complex endpoint error although
`irfft` discards imaginary DC/Nyquist predictions. That was a substantive
fairness problem. The final helper (Python lines 98–114, used at 135) solves
`[[Re S, -Im S], [Im S, Re S-E]] + lambda I`, where `E` contains the endpoint
covariance. It therefore optimizes the actual reconstructed real-time MSE.
All prediction endpoints are explicitly real (147–149). The final helper agrees
with a directly constructed real-time Ridge design, including the imaginary
filter basis, within **1.46e-15** maximum coefficient error in the small synthetic
fixture. The independent derivation also matched the Gram/RHS and first-order
conditions to floating-point precision.

The shift gate now uses count differences `>= -6` of 120 (197–203), preventing
floating-point subtraction from rejecting an exact -5 percentage-point boundary.
The four overall improvements use `>= 24` of 480 (189–193). The paired clean
seam/away score changes were added (291–300); a large raw seam fraction alone
cannot establish a new seam artifact.

## Implementation contracts checked

- **Complex regression and exclusion:** covariance is `F.conj().T @ F` and
  prediction is `F @ W`, with matching axes and no extra conjugation (123,
  81–95, 147). Each of 15 targets excludes its own column during each solve and
  retains exact zero self coefficients. Synthetic changes to a target's own
  waveform preserved its reconstructed prediction to numerical precision
  (maximum **8.89e-16**, measured by recovering the prediction from residuals).
  Other channels may be physical or derived descendants: this is channel
  exclusion, not proof of causal/source closure.
- **Mean, endpoints and Parseval:** centering uses only the frozen fit-wide
  29-vector mean; target fit means are restored after inverse FFT (117–149).
  There is no target-dependent window mean/SD path. The pooled real covariance
  is checked against direct time covariance at runtime (126–127). In the small
  synthetic check the difference was **3.02e-14**, and shared-real FFT prediction
  matched the corresponding contemporaneous affine Ridge prediction within
  **7.11e-15**. Frequency-complex endpoints have exactly zero imaginary
  coefficients; the shared-complex endpoint objective is corrected as above.
- **Existing LOO replay:** lines 231–240 preserve the original 8192-row blocks,
  float64 operands, coefficient/intercept and subtraction order used by
  `evidence_paths/path_ridge.py`'s `predict`/`residuals`. All five saved residual
  arrays must be exactly equal before new fitting; a mismatch saves both arrays
  and fails. Actual data replay remains a job-time prerequisite. Subsequent
  2048-row window evaluation is a new contract, not a claim of byte equality
  with old point-score evaluation.
- **Intervention and complete denominators:** eight predetermined backgrounds
  times four signed shifts times 15 targets give 480 target cases; 32 all-channel
  common shifts give 512 total, hence 3072 arm rows. All windows stay inside
  train3. Zero-dose cases are retained and flagged. Exact sorted sample values,
  untouched columns and Fourier magnitudes are verified (161–176). In synthetic
  checks, all six full-window scores under all four common shifts differed by
  at most **5.40e-16** under the script's normalized error; target-shift power
  discrepancy was at most **1.12e-16**. Runtime invariance remains mandatory.
- **Calibration and gate:** each arm uses its own new q95 over 32 calibration
  windows, with strict `>` (249–263). Candidate FPR is checked separately over
  16/16/61 normal windows, equivalent to at most 1/1/6 alarms. Every overall
  contrast, target count and shift check uses all its declared cases; the sole
  candidate is `frequency_complex` (179–205). There is no replacement winner or
  post hoc threshold selection. The protocol lines 106–125 match the code.
- **Evidence and execution:** input/source freeze verification precedes fitting
  and is repeated before finalization (217–240, 320–328); outputs are fresh-only.
  Failure status, current phase/case, partial rows and LOO mismatches are
  preserved. The launcher requests CPU4/8 GiB/10 minutes and hides CUDA; the
  program has an internal 540-second deadline and no automatic continuation.
  AST parsing and `bash -n` passed.

## What a result can establish

The full-period marginal and Fourier-magnitude controls isolate a useful
relative-timing discrepancy under circular interventions. Common shifts are a
negative control for the window score, not proof of realistic sensor-clock
behavior. The seam diagnostic cannot by itself remove wraparound artifacts;
passing only permits a separately frozen noncircular confirmation.

Frequency-specific complex filters have 860160 real coefficients, versus 430500
for frequency-real, 840 for shared-complex and 420 for shared-real; all new
operators additionally use a 29-vector fit mean. These are explicitly unmatched
capacities. A gain cannot establish a pure frequency representation effect or
new algorithm, and these full-window circular filters are not causal online
predictors. The original LOO has 435 total affine parameters and a different
pre-existing regularization convention; the new shared-real control is necessary
to interpret that comparison. The power profile is an invariance diagnostic,
not the candidate.

Calibration is coarse and empirical; 32 correlated calibration windows do not
provide a population false-alarm guarantee. The 480 interventions share only
eight backgrounds, and train3 has already been inspected. New-alarm rate
deliberately counts no gain when a clean window already alarms. Synthetic
detection/localization and the preserved target ranking cannot be interpreted
as real-attack performance or root-cause identification. The earlier STOP
decisions remain unchanged. The declared CPU budget is a cap, not a measured
runtime prediction; a timeout must remain FAILED rather than trigger silent
sample reduction or automatic retries.
