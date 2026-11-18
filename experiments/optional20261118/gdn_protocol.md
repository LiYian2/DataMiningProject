# Optional GDN: six causal prediction fits

This independently frozen §12 module adds B29/controller32 × seeds2021/3021/4021.
It does not alter the completed main or enhancement packages or their producers.
The author-source identity and MIT license remain in `experiments/relations/`:
GDN revision `9853899da860682669a134e4af315d036aab4eca`. The previously checked
modern dense port is imported unchanged. This is an adapted GDN baseline, not a
bitwise official benchmark reproduction or a pure frequency/architecture contrast.

## Fixed normal training

Use prepared-v2's exact fit-only scaler, target-first15 column identities,
chronological fit/validation/calibration segments and gaps. B has29 actual nodes;
controller has32. No zero padding, new scaling or feature selection. Every input
at target timestamp t is exactly `[t-5,t)`; current/future targets and contexts
are excluded. Histories never cross a split, record or discontinuity. The model
uses width5, dim64, detached-embedding cosine top5 with exactly one self edge,
both BatchNorm layers, embedding gating, dropout.2 and the unchanged output head.
Only T15 mean squared standardized prediction error receives supervised loss.

Each fit receives exactly15,360 Adam updates, lr.001, no weight decay, batch256
(the final permutation batch may be smaller), with no early stopping or search.
This is the inherited verified GDN finite budget, not the compact CATCH U8000
budget and not evidence of convergence. Ten full validation checks occur at
updates1536,3072,...,15360. Select the lowest equal-record validation T15 MSE;
exact ties retain the earlier checkpoint. Save both normal-selected best and
common-budget terminal. Input-order identities pair B/controller within each
seed; node counts and initialization shapes differ and are not called identical.
Epoch permutations and dropout seeds are fixed independently of validation.
Normal train3/train4 are processed only after checkpoint selection has finished.

Two threads and one GPU per fit/attack worker. A live named `job.py` wrapper must
be the direct parent and must match the running command, threads and device.
No runtime, capacity or numerical-batching optimization is selected on outcomes.

## Scores, support and clocks

Primary TIME is the mean over15 squared residuals. Secondary ROBUST preserves
the earlier adapted GDN score: targetwise median/IQR of absolute errors from
normal validation after checkpoint selection, `(abs(error)-median)/(IQR+.01)`,
a four-point causal average and maximum over targets. Each score has its own
normal calibration thresholds. No statistics come from attacks.

For all point comparisons, discard the first8 target rows of each continuous
split segment (5 history +3 smoothing) and segments shorter than the common
L256. This deliberately gives TIME and ROBUST the same target support; the first
5 forecasts are never invented. Every CATCH comparison is recomputed from its
frozen B/controller frequency prediction arrays on exactly these same row indices.
Its TIME point q99 is independently recalibrated on this optional common support;
this does not replace any main result. The CATCH report scores and availability
are reused exactly. All original52 events remain in denominators, including
unsupported/warm-up points; thirteen direct-target-eligible events are counted
but this module does not claim a causal localization improvement.

GDN native scores are available at t after x[t] arrives for residual scoring,
although model input stops at t-1. CATCH retains its window-release availability.
R128/R256 are separately imposed common reporting clocks at a+255+kR, including
the first singleton and terminal partial release. Their score is the maximum
newly emitted point score, and trailing64 target values are retained. These are
reporting aggregates; GDN does not need256-point history for prediction. Point
q99 and complete-report quantiles .90/.95/.975/.99/.995 are separate. Partials
are excluded from threshold fitting and retain nominally unmatched diagnostics.
One shared report q95 is primary when every cadence has at least100 complete
normal reports, else the existing frozen count rule applies. Threshold comparison
is strictly `>`; no test-label adjustment or report merging.

## Stages and barriers

1. Commit all named source/config/protocol files. `freeze` authenticates the
   completed final main receipt and every listed artifact, prepared manifest,
   all30 main checkpoint block, both six-cell CATCH reference catalogs, and the
   optional source hashes. A fresh output directory is mandatory.
2. `fit-submit` enqueues exactly six jobs through the existing campaign/job
   wrapper. Each saves training/checkpoints, both choices' robust statistics,
   all normal predictions, independent calibration and learned-edge lists.
3. After all six native **and outer job** receipts complete, `freeze-attacks`
   rechecks the fixed budget, paired input-order hashes, every normal artifact,
   all finite threshold grids and both choices. It authenticates final main
   again. No optional test feature array has been loaded for inference yet. Artifact SHA authentication reads bytes without inspecting label or performance values.
4. `attack-submit` runs six workers; both choices' test1/test2 predictions are
   persisted without reading labels. No reference model is refit.
5. Only after all six prediction jobs complete, `evaluation-submit` can load
   test labels. It checks exact point support and q/emit/partial report clocks
   across GDN and CATCH, reports all records/seeds/choices/scores/quantiles, all52
   event coverage and native versus imposed-clock timeliness, normal point FPR,
   false episodes and held-alarm burden. AP differences pair seed and record;
   test records are averaged equally. Sample SD describes three training seeds.
6. `complete` authenticates all receipts and writes the optional package receipt.
   Failed/partial directories and submission intents are retained; no implicit
   resume, hyperparameter rescue or fresh job identity is created.

Typical explicit metadata commands (root syncs committed source first):

```sh
R="$PWD/results/redesign20261118"
P="$PWD/results/optional20261118/gdn-v1"
bash experiments/optional20261118/gdn_stages.sh freeze "$P" --data-dir "$R/prepared-v2" --main-receipt "$R/main-package-receipt.json" --main-inference-dir "$R/inference/all"
bash experiments/optional20261118/gdn_stages.sh fit-submit "$P"
# Inspect status and wait for all six completed native + wrapper receipts.
bash experiments/optional20261118/gdn_stages.sh freeze-attacks "$P"
bash experiments/optional20261118/gdn_stages.sh attack-submit "$P"
# Wait for all six completed prediction receipts.
bash experiments/optional20261118/gdn_stages.sh evaluation-submit "$P"
# Wait for completed CPU evaluator + wrapper.
bash experiments/optional20261118/gdn_stages.sh complete "$P"
```

`python -B -m experiments.optional20261118.gdn_checks` runs normal-only CPU
fixtures and a tiny training/checkpoint smoke. Fixtures cannot be admitted as
formal packages. No local test opens project attack arrays or starts a GPU job.
All jobs use the existing queues; their capacities are never changed by this module.
