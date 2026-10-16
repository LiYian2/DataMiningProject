# Observation geometry and temporal memory — exploratory freeze, 2026-10-16

User authorized broader exploration beyond the six-valve prior. This round asks
which changes a detector can observe, independently of normal prediction quality.
The earlier strong-prior family remains stopped. This is a new mechanism study,
not retrospective preregistration or a claim of a new state-of-the-art algorithm.

## Ranked hypotheses and falsifiers

1. Historical copying absorbs persistent faults. Keeping a five-point linear
   predictor's parameter count fixed but moving its last input from t-1 to t-32
   and t-128 should extend its initial response, often at a normal-error cost.
   If coverage does not follow the history gap, that proposed explanation fails.
   A fitted coefficient sum near one predicts weak constant-offset sensitivity
   after all five inputs are affected; this is measured, not assumed.
2. PCA reconstruction discards variation inside the retained subspace. A fitted
   principal-direction displacement should have tiny residual response, while
   T-squared responds. A useful extension must also survive normal transfer;
   an algebraically nonzero response is not sufficient detection performance.
3. Blind spots depend on temporal shape and spatial direction, not a particular
   valve. Compare steps, gradual ramps, oscillations, single-channel and coordinated
   shifts with equal standardized RMS energy. Reuse HAI CATCH/self checkpoints to
   test actual neural behavior; repeat simple mechanisms on SWaT separately.

## Data and chronology

HAI: existing first15 fixed targets and scaler, fit train1/2 each[0,196608),
validation[198656,231424), calibration[233472,266240). Development train3 prefix
124928. HAI baseline PCA/IF reused unchanged. Preserve run boundaries.
SWaT: new normal-only profile, not the old published reproduction. Fit[0,262144),
validation[264192,313344), calibration[315392,364544), development[366592,493568).
All51 columns and a new fit-only StandardScaler; all points precede normal_end495000.
No labels or attack-period features loaded, no train4. Its development interval is
not an independent new-day confirmation; it was within earlier reproduction data.

All forecasts use five own-channel inputs ending at t-h, h in{1,32,128}.
Fit target indices start132 in EACH fit record, same training rows at every h.
No history crosses a file boundary. Normal evaluation starts max(period_start,132).
HAI PCA fits use their original full fit rows; the AR drops132 rows/record, disclosed.
SWaT PCA95%/full-SVD and IF100/max_samples256/seed2021 fit the stated full fit slice.
Leave-one-channel-out (LOO) ridge predicts current y_j from current other targets;
it is offline/contemporaneous, with zero self coefficient, not a causal forecast.
Each ridge minimizes mean squared error + .001 times squared coefficient norm;
unpenalized intercept, no hyperparameter search. AR has6d parameters at every h;
LOO hasd*d allocated (d(d-1) weights plusd intercepts), capacity not matched to AR.
Persistence t-1 is included. Deterministic ridge/PCA need no artificial seed repeats.

## Scores and finite improvements

Primitive scores: mean squared AR-h errors, persistence errors, LOO errors,
PCA Q residual, PCA T2/d, IF negative score_samples. T2 is a classical comparator,
not a novel proposal. Each primitive threshold is pooled normal calibration q99.
HAI Q/IF old thresholds must replay exactly. Normalize components by validation q99
and compare FOUR fixed max composites: Q+T2, AR1+AR128, Q+AR128, and Q+T2+AR1+AR128.
Each composite gets its own calibration q99. No weight/threshold selection on the
development periods or perturbations. Empirical calibration, no conformal guarantee.
Save the implied component thresholds so a fusion benefit cannot be mistaken for
architectural evidence. Positive energy attribution is defined for residuals;
T2 uses the squared original-coordinate whitened projection (a diagnostic allocation,
not causal truth). IF has no fabricated channel attribution. Composites use the
pointwise winning component energy. All15/51 channels stay in normal scoring.

## Controlled response atlas

Four uniformly spaced COMPLETE2048-point development windows, with132 preceding
points retained for forecasts. When development begins at zero, use windows1..last
to ensure history. Each changed window gets identical baseline/background.
Fit-nonconstant targets are eligible for synthetic single-channel changes; do not
pick favorable sensors. Constant channels remain in normal detection scores.
Five temporal shapes: step8,step128,step512,ramp512,sine128(period32). Event centers
are identical. Each shape has RMS1 and is multiplied by +/-3 fit standard deviations.
Thus ramp/sine peak amplitudes differ; save amplitude/energy. These are mathematical
stress probes, not simulated physically feasible plant attacks. Save fraction outside
fit range; do not infer faults from that flag. No clipping (which changes direction).

Spatial directions: every eligible coordinate, first retained PCA component, and
the normalized projection of the coordinate with greatest residual-subspace norm
onto the discarded subspace. L2 norm1; equal total standardized input energy across
directions, not equal per-channel amplitude. PCA directions are deliberately
constructed diagnostics, not an unbiased test benchmark. Store vectors and names.

Report total/preexisting/new alarm coverage, event hit, onset(first5) and interior
(after132) coverage when defined, post-event132 new alarms, per-target/shape results,
and normalized residual-change energy. For single-target changes, report Hit1/3 and
joint success over ALL cases; coordinated shifts have no unique target Hit truth.
Per-case detection does not replace within-event coverage. Correlated windows/cases
are descriptive, not independent samples for confidence intervals.

HAI frozen CATCH existing-context and self-GDN2021 get the same atlas and original
thresholds, with exact historical checkpoint replay before interventions. Same CATCH
RNG per background/changed window, context29:50 zero as originally trained. CATCH
uses future points within2048; causal timing claims are restricted to AR/persistence.
Self requires historical requires_grad flags, eval+inference_mode, no optimization.

## Compute, checks and decision

Only dm1 ordinary Slurm. One CPU job/dataset (<=30min each,4cores,16GB), one A800
checkpoint job(<=45min,4cores,1GPU). No new neural training in this initial atlas.
Necessary checks: causal indexing fixture, LOO self invariance, analytic persistence
shift support, PCA subspace identity in float64, finiteness, historical Q/IF and neural
replay, model/scaler/source hashes. Preserve a failed directory and stop on mismatch.

All candidates reported; no best-seed selection. Advancement requires a useful
tradeoff on BOTH datasets (normal FPR<=2%, at least10pp gain over the relevant simple
component on one predeclared shape, no >10pp average loss on other single-target
shapes). This is a research triage rule, not significance/utility proof. A candidate
passing permits a separately frozen exploratory real-attack check; it does not
authorize repeatedly opening train4 or claim unseen attack generalization.
If none passes, retain the negative results and prioritize changing the information
path (e.g. target-excluding normalization/masked reconstruction), not weight grids.

## Literature and broader roadmap

- CATCH, ICLR2025, arXivv5: https://arxiv.org/abs/2410.12261 . Frequency-patched
  reconstruction motivates the neural atlas; original results stay separate.
- DDMT (2023): https://arxiv.org/abs/2310.08800 . Masking to reduce weak identity
  mapping/information leakage already exists; do not claim this general idea is new.
- Ku, Storer and Georgakis (1995), dynamic PCA:
  https://doi.org/10.1016/0169-7439(95)00076-3 . Lagged PCA, Q and T2 have long precedent.
  Primary publisher abstract retrieved through indexed result; full text unavailable.
- Garg et al.: https://arxiv.org/abs/2109.11428 . Model and residual scoring must be
  separated; generic score combinations and dynamic scoring are established work.

The broader story has three linked, independently testable parts: (1) extra channels
must add independent evidence; (2) the model/loss/normalization must retain it;
(3) calibration and attribution must remain reliable under normal regime change.
Current valve and graph findings serve as cases, not the whole thesis. Potential
contribution is a paired information-path audit and an evidence-motivated architectural
repair, subject to results. A new title or combining familiar scores is not novelty.
Next options include CATCH target-excluding normalization, normal-support abstention
with retained baseline alarms, and real-attack rank stability. Choose discriminating
experiments after this atlas; no new datasets/large model grid in this round.
