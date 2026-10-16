# Frozen exploratory attack check of the matched LOO29 Ridge

2026-10-17. The normal-only `path-ridge-v1` fit and its680 controlled cases have
completed. This protocol permits one evaluation of that saved model on the two
already-observed HAI attack records. It is an exploratory baseline comparison,
not a new held-out result or a seed/hyperparameter search.

Use the saved29×15 coefficient matrix,15 intercepts and original pooled-normal
calibration q99 threshold. The fit used393216 points, mean-loss Ridge alpha.001,
435 free parameters and the original relations/CATCH scaler. Do not refit weights,
scales or thresholds, introduce another score, or use train4. Only the mean of15
squared float64 residuals is evaluated, with strict score>threshold.

Before any model inference, hash the fixed model, threshold, training manifest,
original fit source/data provenance, evaluation source/protocol, exact attack
feature arrays and normal validation reference. Hash eligibility and label files
as opaque bytes without parsing their contents. Save this freeze and the source
closure, model and threshold. Confirm attack data reuse the original scaler and
their array hashes match the paired-view data manifest.

First replay normal validation1 [198656,231424) from train1_real.npy. Import the
unchanged `path_ridge.residuals` helper and reproduce its8192-row slicing of the
original float32 50-column array; internally it uses only the first29 columns and
float64 arithmetic. Preserve the saved coefficient's C layout. Require exact
residual and score equality with the saved normal arrays. Save actual arrays and
maximum differences before checking, and stop with the failure evidence if exact
replay fails. Do not relax the tolerance or substitute a new numerical recipe.

Predict test1's frozen53248-row prefix and all229376 test2 rows from
`results/relations/attack-data-2021/test{1,2}_real.npy`, using the same8192-row
helper. Save both complete15-channel residual arrays and both score arrays,
verify unchanged model/source/data hashes, then write a prediction-completion
barrier. Only after that barrier may evaluation parse the eligibility table and
labels. No model or score decision depends on labels.

Use the same8-row common warmup exclusion as the CATCH reference evaluation.
Verify14 and38 event intervals exactly reconstruct the corresponding label
arrays. Report AP, ROC-AUC, frozen precision/recall/F1, normal-point FPR,
false-alarm episodes per normal hour, event hit count, and mean/median event
internal coverage. Episodes follow the reference definition, counting contiguous
label-normal alarm runs; event hit never replaces internal coverage.

Every one of52 events gets all15 channel ranks, ordered by descending mean
squared residual over the entire event with stable original-column tie breaking.
Save mean channel energies alongside ranks, including missed events and events
without direct-target truth. For the13 partially covered direct-target events
(4 in test1,9 in test2), report Hit@1/3/5, Recall@1/3/5 and joint detection/retrieval;
missed events contribute zero to every joint metric. Keep all13 as the combined
denominator, also report each record, and make no causal-root claim.

Output is a new `results/evidence_paths/ridge-attacks-v1` directory with
`exist_ok=False`. Save sources, frozen model/threshold, normal replay, complete
attack residuals/scores/labels, prediction hashes, metrics, event ranks and timing.
Record process CPU time and elapsed wall time, including verification/evaluation;
this is not training time. On failure preserve the output and traceback. Run via
the allocated container queue; do not execute this analysis on the login node.
