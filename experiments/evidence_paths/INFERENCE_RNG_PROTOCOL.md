# Fixed-checkpoint inference RNG audit — 2026-10-17

This bounded audit uses **only the trained checkpoint `reference-2021-v1`**.
Inference bases2021,3021,4021 define three fixed random streams;3021/4021 are not
training seeds in this experiment. The previously saved base2021 predictions in
`reference-attacks-v1` are reused by hash. Generate only two additional streams,
without training, ensemble averaging, a best-stream choice or threshold changes.
This is exploratory analysis of previously observed attacks, not a new holdout.

Before submission, freeze this protocol and `inference_rng.py` as basename→SHA256
in `INFERENCE_RNG_FREEZE.json`. The script checks both before inference. It also
verifies the checkpoint, three thresholds, actual CATCH/scoring implementation,
raw normal/attack arrays, prior base2021 predictions and metadata. Event CSV and
label arrays are hashed as bytes initially; parsing waits until all predictions
are saved. Never access train4 or load another trained checkpoint.

## Fixed inference and replay

- Use the allocated A40, original PyTorch version, eval/inference_mode, the existing
 29 observations plus21 zero slots,2048-point windows and first15 scored targets.
 Retain `requires_grad=True` parameter flags as in the original exact replay.
 No optimizer or backward pass is created.
- First replay validation1 `[198656,231424)` exactly at base2021 through the
 existing `residuals_for` helper. Save actual residuals and all three score arrays;
 require exact equality with the trained reference's saved originals. Stop and
 retain evidence on any mismatch; no tolerance relaxation.
- Normal RNG is `base + record*100000 + absolute_window_start//2048`.
 Evaluate normal train3 `[0,124928)` for each new base, and retain the base2021
 saved reference residuals/scores as the normal baseline.
- Attack RNG is `base + record*1000000 + window`. Evaluate the same frozen
 test1 prefix53248 and test2 prefix229376 rows, in original float32 input units.
 Copy base2021 attack residuals/scores from the prior run and verify their hashes;
 do not substitute predictions from a checkpoint trained with seed3021/4021.
- Save nine residual arrays and27 scores, covering three streams and train3 plus
 both attack records. Check all model parameters/buffers unchanged and gradients
 None, and persist the all-predictions barrier before parsing labels.

The only manipulated factor is the inference random stream of one checkpoint.
The learned Gumbel mask remains stochastic in evaluation. This differs from the
previous training-seed audit, which held the inference stream common while
changing fitted checkpoints. Three streams provide a bounded sensitivity screen;
their sample standard deviation is neither a confidence interval nor uncertainty
over the population of attacks.

## Fixed scoring, metrics and reuse of reviewed code

All streams retain the same original `reference-2021-v1` time/frequency/joint
thresholds. Reuse `energies`: time is mean squared residual, frequency is the
existing256-point/stride32 residual-frequency score, joint=time+.05×frequency.
Strict score>threshold decisions; no new calibration, warmup change or point
adjustment. Train3 normal FPR uses all124928 normal points as before. Attack
metrics use the common8-row warmup exclusion.

Call the unchanged, hash-verified `evaluate_references.score_saved_predictions`
and its `ranking_stability` implementation. A small `scoring_bridge` supplies the
three inference streams under the helper's historical `seed` key and maps every
threshold entry to the one trained checkpoint's limits. The bridge never loads
model checkpoints. Formal tables rename that key to `inference_base`, add
`training_seed=2021`, and rename pair columns and across-stream filenames. The
temporary helper module output directory is restored after the call; no source
file is edited. Legacy CSV tables are replaced with these unambiguous formal
tables; the bridge retains prediction links and an explicit schema/hash mapping.

Preserve the existing definitions of per-record AP, ROC-AUC, precision/recall/F1,
normal FPR and false-alarm episodes per normal hour, event hit and internal
coverage, and all52 event rankings. Report Hit@1/3/5, Recall@1/3/5 and joint
detection/localization metrics on all13 partially direct-target-covered events,
including misses. No event has complete causal root truth. The reused base2021
metric and event/rank tables must exactly reproduce its prior results.

For each score form and k in{1,3,5}, compute top-k set Jaccard for all three
unordered inference-base pairs, first for all52 events and then for the eligible13
subset. Never filter on successful detection. Retain both-stream detection flags
and truth eligibility with each event. Stable wrong rankings remain possible;
Jaccard is not localization accuracy, and pairwise overlaps are dependent.

## Output and stopping

Output is the new directory `results/evidence_paths/inference-rng-v1`; existing
directories are not overwritten. Save normal metrics, per-stream attack metrics,
all events/rankings, all13 localization, across-inference-stream summaries,
Jaccard-by-event and summaries, exact-replay checks, model-state checks, prediction
hashes, source/input freeze and snapshots, schema mapping, runtime and status.
On failure preserve phase/traceback and, if the model is loaded, its state and the
latest inference input/RNG context. No further random streams, training, threshold
changes or model repair are automatically triggered by the result.

Run: `python experiments/evidence_paths/inference_rng.py`.
