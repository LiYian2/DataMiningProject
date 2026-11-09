# Task 1: bounded CPU CATCH convergence screen on the frozen A2 task

User now authorizes BOTH CATCH training and partner-switching development. This
supersedes the earlier scope stop in A2; it does not change A2's frozen evidence.
The earlier instruction to defer genuinely GPU-dependent work remains in force.
No GPU, SSH, Slurm submission or new external message is authorized by this run.

## Scientific scope

Use the unchanged A2 generator and its stationary/opposing signed-relation
conditions. One fresh paired data/training seed41111 is the CPU screen. Four
channels,128 samples, normal fit1024/validation256/calibration2048/test2048.
Offsets10M/11M/12M/13M separate roles and all earlier draws. Data are generated
in float64 then cast to float32 for the neural model. Classical baselines receive
the identical float32 observations converted back to float64 for arithmetic.
No reused A2 test record, no new anomaly definition or test-conditioned tuning.

Train all six arms in both conditions: upstream released attention/masks;
strict per-patch learned masks; one learned mask shared across patches; strict
diagonal; all-open; privileged true pair0/1. Other channels are independent.
The oracle mask is identical across bands here and permits self reconstruction.
Shared masks retain content-dependent per-patch attention and are not equivalent
to pooled regression. Do not infer frequency-varying connectivity is necessary.

The CATCHModel is imported from the unchanged pinned submodule. The small profile
is16-dimensional, one layer,2 heads,128 samples and nonoverlapping16-bin patches.
This is a more-trained small model, not the paper's full benchmark reproduction.
Preserve time MSE, complex frequency MAE and channel discovery loss with fixed
coefficients0.005/0.005, main/mask Adam LR0.001/0.0001. Retain released mask
optimizer step/zero BEFORE the current backward; at16 batches/epoch its period
is1. Every arm consumes the same full mask RNG count to pair later dropout;
initial tensors, normal records, per-epoch order and RNG seed schedule match.

## Training adequacy and resource limits

Batch64. Minimum40, maximum150 epochs. Select the absolute lowest normal
validation MSE checkpoint. Track significant improvement as >0.5% relative to
the last significant best; after40 epochs, stop once20 consecutive epochs have
not achieved that improvement. Validation mask RNG is fixed. The stopping rule
is normal-only and common to all arms. Final update counts may differ and must
be reported; this is not an equal-update ablation.

Each fit has60s wall budget including setup/validation, and the whole training
round600s. Save completed history/checkpoint on a fit cap, report it as capped
rather than converged. If total budget expires, list unstarted cells explicitly.
No automatic budget extension, restarts, extra seeds or GPU fallback. A fixture
preflight uses seed999,20 warmup+50 timed updates; it never sees formal splits.

Meeting the plateau criterion is an operational observation, not proof of
optimization/global convergence. If capped fits still improve, the claim of
adequate training remains unresolved and a larger coordinated run is pending.
With one seed, all outcomes are preliminary; no zero-SD uncertainty or
statistical significance claims. Multiple-seed confirmation belongs to a later
frozen compute round and is not silently represented as done here.

## Evaluation and integrity

Finish all initiated fits before generating test records. Fit all classical
models and normal-calibration q95 thresholds before any test generation. Keep
all A2 families: relation sign flip, amplitude2, pair flip, nuisance flip,
common phase90 and clean. Only relation_flip/amplitude2 are anomaly positives.
Use time, local32/stride16 frequency, and time+0.05*frequency scores; joint is
primary, all other forms retained. Whole-record evaluation, AP at50% prevalence,
recall at frozen threshold, actual clean/benign FPR and newly alarming fraction.
Report Wilson95% intervals conditional on threshold, not full calibration error.

Retain the four normal-only/known A2 controls on the same new draws. Do not tune
thresholds, masks or epoch budgets based on any test result. Record a paired
prediction-follow gain and residual-response ratio for relation_flip, interpreted
descriptively, not as proof of a unique failure mechanism. Float32 perturbation
power magnitude differences must remain<1e-5. No point adjustment or event claims.

Freeze and commit source/config/protocol before preflight and formal execution.
Track per-fit history, best epoch, stop reason, update count, initialization and
order-prefix hashes. Different stopping epochs imply different prefix hashes;
the order/RNG formula remains paired on their common prefix. Preserve weight,
data and score hashes; audit deterministic inference and metrics afterward.
Keep small evidence in Git; raw models/scores remain ignored. Preserve failures
and prior STOP decisions. A favorable single-seed result does not promote a new
detector or establish a CATCH mask advantage.
