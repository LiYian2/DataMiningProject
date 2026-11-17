# Validation batching: retain cap32

**Decision: no execution change. Formal training and prediction retain cap32, and the frozen training/inference core and pilot resume contracts remain unchanged.**

The normal-only benchmark covered four U4000 access-pilot snapshots, each at its originally selected and terminal checkpoints. All runs used the same 432 full validation windows, eight fixed draws, outer batches of 32 physical windows, and two CPU threads on isolated A40 allocations on `gpu3-9`. The larger caps refer to model examples, including fifteen access views per window; cap512 therefore processed at most 480 examples per draw.

| Cell | Scope | Cap32 seconds | Cap128 seconds | Cap512 seconds | Cap128 speedup range | Cap512 numeric gate |
|---|---|---:|---:|---:|---:|---|
| access-controller-hidden | validation | 13.786 | 12.592 | 11.782 | 1.095–1.095× | pass |
| access-controller-hidden | prediction | 14.720 | 13.328 | 12.460 | 1.104–1.105× | pass |
| access-controller-visible | validation | 13.701 | 12.381 | 11.683 | 1.092–1.121× | FAIL |
| access-controller-visible | prediction | 14.513 | 13.117 | 12.255 | 1.105–1.108× | FAIL |
| access-copy-hidden | validation | 13.816 | 12.625 | 11.782 | 1.094–1.095× | pass |
| access-copy-hidden | prediction | 14.752 | 13.351 | 12.522 | 1.104–1.106× | pass |
| access-copy-visible | validation | 13.576 | 12.424 | 11.621 | 1.092–1.094× | pass |
| access-copy-visible | prediction | 14.488 | 13.121 | 12.299 | 1.103–1.106× | pass |

Seconds are the mean of two full passes at different fixed checkpoints, with one measured pass per cap/checkpoint/scope after warmup. These are direct benchmark observations, not repeated-run uncertainty estimates.

Cap128 passed every predeclared component and MSE tolerance, with unchanged exact stable target orders and report argmax indices across all eight selected/terminal checkpoint cases in both scopes. Model tensors, gradients, and Python/NumPy/Torch CPU/CUDA RNG state remained exactly unchanged. Passing numerical tolerances is not bitwise output equivalence.

Cap512 failed the predeclared numeric gate for controller-visible. At the selected update 400 checkpoint, one mean-prediction element exceeded tolerance; at the terminal update 4000 checkpoint, one TIME-energy element and one mean-error-energy element exceeded tolerance. The same failures appear in validation and prediction scopes. MSE and discrete ranks/argmax remained within their respective checks, but the component failures were retained and the tolerance was not relaxed. Details are in `numeric_gate_failures.json`.

Across all settings the peak Torch-allocated GPU memory was about 0.16 GB at cap32, 0.54 GB at cap128 and 1.86 GB at cap512. All before/after snapshots observed no other compute processes on their allocated GPUs. Batch32 validation was about 13.5–13.9 seconds here; comparing it directly with 52–60 second checkpoints under mixed production load would confound batch size with co-tenancy and scheduling.

The isolated cap128 validation saving extrapolates to only 582.8 GPU-job seconds (9.7 GPU-job minutes) across 12 formal access fits with 40 validation calls each, using the observed per-cell average differences. This is a validation-only estimate, not a campaign wall-time forecast. It does not justify a new formal-only execution wrapper, an additional contract, and further current-U8000 acceptance work in this round.

## Partial checkpoint-selection audit

Two controller-cell full U4000 history audits were already running when the keep-cap32 decision was made and were allowed to finish naturally. Both completed successfully across all 20 checkpoints: controller-visible retained update 400, controller-hidden retained update 1600, and both retained the plateau decision. Every per-record/equal-record MSE comparison and model/gradient/RNG state check passed. Terminal details are in `audit_summary.csv` and `decision.json`. Copy-cell history audits, U8000 audits and a Gumbel-cache implementation were not submitted or started. This package must not be described as a full four-cell or U8000 selection proof.

## Integrity and retained evidence

- Frozen benchmark implementation: `da582a3e4f6ca18e74e6f68da4c7bbd7d09632bd`.
- Benchmark Slurm jobs: controller-visible 13989810, controller-hidden 13989811, copy-visible 13989833, copy-hidden 13989834.
- Full-history audit Slurm jobs: controller-visible 13989865, controller-hidden 13989866.
- `benchmark_rows.csv` contains all 48 cap/checkpoint/scope rows; `benchmark_summary.csv` provides the eight cell/scope summaries.
- Each cell folder preserves its benchmark, job, submission and snapshot receipts plus stdout/stderr. Audit evidence is under `audits/`.
- `remote_inventory.json` records original remote paths and SHA256 for every copied artifact. `MANIFEST.json` records this local package.
- Bulk normal score/readout NPZ arrays remain at the remote result paths named by the receipts, outside Git. Original snapshots, pilots, result arrays and failed numerical comparisons remain preserved.
- No attack-label arrays or attack-performance metrics were read, and no production fitting was performed by this benchmark.
