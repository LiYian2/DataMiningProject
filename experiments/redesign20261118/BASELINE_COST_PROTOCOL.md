# Cost of existing fitted baselines

This normal-only reporting benchmark covers the existing PCA3, Isolation
Forest9, and LOO1 models. It performs no production fitting or hyperparameter
selection and reads no attack label arrays. The complete original 13-candidate
normal-fit manifest, model bytes, fit receipts, and prepared-data identity must
match before any model is loaded.

## Request boundary

One already-arrived, cached **physical-unit L=256 window** is transformed with
the original fit-only scaler and B/controller/copy view. The unchanged
`evaluate._baseline_scores` then scores all 256 points. A report returns the max
of the last R point scores (default R=256, optionally R=128), plus the mean target
residual energy over the final 64 points and stable descending target order where
available. Preprocessing is exactly `cost.preprocess`; setup checks it against
the original float32 prepared values for every selected window and view.

PCA reconstructs the full input and uses only the fifteen scored targets for
residual scoring and ranking. LOO
produces those target prediction residuals and additionally normalizes the
trailing energy by the saved fit-RMS squared values, with a second stable target
order. LOO's normalization/second-order stage is timed separately within its
reported total. Isolation Forest retains negative whole-input `score_samples`
and provides **no target-residual ranking**. No attribution is invented for it.

These baselines are contemporaneous point models. A score at time t uses only
the row at t. The imposed L-point window is a batching convention for comparing
report-computation cost, not a history requirement or additional native score
availability delay. No new clock semantics enter baseline evaluation.

## Timing and setup

Each candidate receives five warmups and the same fifty validation windows:
equally spaced indices in the train1-then-train2 full nonoverlap-plus-tail list
used by `cost.py`. The default numerical thread ceiling is exactly two CPU
threads, matching formal neural profiling. BLAS/OpenMP and Torch limits are
recorded. The original evaluator's joblib context is retained; current sklearn
Isolation Forest uses default sequential scoring for these small batches. Its
training `n_jobs` value does not justify forcing a new inference parallelism
setting. Actual backend/effective defaults are included in the receipt.

The timer includes raw-window copying/scaling/view creation, native point
scoring, finite/readout checks, report max, and the applicable target rankings.
Four wall-clock boundaries identify preprocessing, inference/scoring, readout,
and total, matching the neural benchmark's unhooked timing convention. LOO has
two extra clock reads to identify its additional fit-RMS stage. All values stay
on CPU; GPU transfer/return-to-host time is explicitly not applicable.

CSV reading, timestamp joining, source/data hashing, input-equivalence checks,
and model/scaler loading occur before warmups and timed requests. Setup duration
and per-model deserialization times are recorded separately. Output hashing and
artifact writing also occur outside the request timer. Python module import
startup is excluded and not assigned an invented setup duration.

The formal neural comparator additionally computes its frozen stochastic draws
and access views, device transfer, and neural reconstruction; its profiling
wrapper includes raw target ordering. Every cost result records its source SHA,
input/scaler/model SHA, exact selected window identities, CPU/host/software,
thread pools, and observed machine load. CPU latencies on an A40 host remain CPU
measurements. No exclusive-host claim follows from the GPU model name.

## Outputs and training cost

Each candidate has `measurements.csv` and `receipt.json`. The top-level
`receipt.json` and `method_cost.csv` retain median, linear-interpolated p95 and
maximum request latency, stage summaries, origins, hardware, thread count and
scope. All thirteen identities remain separate; no favorable seed is selected.
Optional `--candidate` arguments permit scheduling subsets while still checking
the complete original fit manifest.

PCA/IF historical training times are copied only when present in the original
fit receipt, with their original estimator-construction/fit scope. They exclude
fit-data assembly, normal scoring and calibration. The original LOO fitting and
normal-alpha-selection duration was not saved: its training time is explicitly
**unavailable**, never estimated from another model or current inference.

Run `python -m experiments.redesign20261118.baseline_cost --data-dir PREPARED
--baseline-dir FITTED_BASELINES --out NEW_DIR [--cadence 128]` on the authorized
compute node. Defaults are L256, two CPU threads, five warmups and fifty measured
windows. `--self-test` uses only small synthetic estimators and temporary files,
marks fixture output as `synthetic_fixture`, and runs no production model fit or
scheduler submission.
