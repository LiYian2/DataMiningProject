# Frozen synthetic replay and separate phase sensitivity

This wrapper reuses `experiments/target_visibility` and the unchanged
`relation_closeout`/`relation_cancellation` generator. It does not fit a model,
change historical code, select a new checkpoint, refit a threshold on attacks or
apply the industrial redesign to the independent synthetic task.

## Historical identity and acceptance

The source archive is issue4 `synthetic-13911960`: 3 conditions
(positive/negative/mixed) × 2 arms (visible_fixed/hidden_fixed) × 3 paired replicates
(141111/142222/143333). Each archived fit terminates at epoch 80, update 1280;
the total is 18 fits and 23,040 model updates. These are terminal checkpoints,
not checkpoints selected by minimum validation error.

The archive's main manifest must match the versioned copy in
`experiments/issue4/evidence/synthetic-13911960`. Every output SHA listed in that
manifest is verified, including all checkpoints, baseline states, score NPZs,
training histories and metrics. Additional files are hashed; versioned supplemental
budget-audit files must also match their source copies. The archived source freeze
must be `bbbc6e6e905ace8e6e186bd8642218f802c046426c39ea6315ef55002659a0af` and every
source listed by it must remain byte-identical. The equal-update adapter
`experiments/issue4/synthetic.py`, which is outside that earlier freeze, is also
checked against the source commit recorded by the archive. All 18 fit manifests,
80-row update histories, paired initial state digests, deterministic epoch orders
and terminal validation errors are checked.

Normal fit/validation/calibration and every original test family are regenerated
with the archived generator, split sizes and seed offsets. Their dtype/shape/value
SHA256 must be exact. Fit means and standard deviations must be exact. The
classical baseline is rebuilt from normal fit and its entire state compared with
the archived state; coefficients use predeclared `rtol=1e-10, atol=1e-12`.

CUDA replay loads each authenticated checkpoint with the unchanged historical
adapter. It checks the rebuilt initial state and parameter count, regenerates
validation predictions, and re-evaluates calibration and all six original test
families. Each batch retains the original inference size 128 and Torch seed
`replicate + 500000 + batch_start`. All four target views, oracle relation graph,
fixed selected-target statistics, other-channel RevIN, strict attention and old
TIME/FREQ/JOINT arithmetic remain unchanged. The wrapper handles sibling-import
names temporarily; it does not edit the archived sources or disable their freeze.

The primary numerical check compares **every original score array** with the
saved NPZ values using predeclared `rtol=1e-5, atol=1e-6`. All decisions at the
archived normal q95 must remain identical. Metrics are independently recomputed
and compared within the same tolerance. Recomputed calibration q95 values are
recorded, while the archived thresholds remain the thresholds used for evaluation.
Prediction digests separately report exact versus nonexact replay. A nonexact
prediction digest with numerically agreeing scores is reported as numerical
reproduction, never as bit-exact reproduction. Source/data identity failures,
numerical failures or changed alarm decisions stop before the new phase panel.

The complete original 50% normal/anomaly window classification, q95 operation,
all4 JOINT primary, pair01 descriptive secondary, normal MSE and benign controls
remain available. The regenerated figure shows all three conditions, both arms
and all three replicates. Whiskers are sample SD, not confidence intervals.
The benign panel uses the maximum alarm fraction over the three fixed benign
transformations for each replicate; the complete family table is also retained.

## Optional, separately saved phase panel

Execute only after the industrial main factorials and after successful historical
replay, as specified in §8 of the design. `--include-local-phase` enables the
complete frozen 45°/180° × 32/128-sample panel. It never alters historical results.
Every condition and replicate reuses the same original clean test windows,
frozen checkpoints, classical baseline and normal q95. No threshold is refitted.

For channel 1, multiply the **entire** rFFT coefficients, including noise, in the
original low `[4,28)` and high `[36,60)` bands by `exp(iφ)`, inverse transform, and
replace only the selected temporal interval in the original window. Other
channels and points outside the interval remain bit-identical. For duration 128,
start=0. For duration 32, starts are uniform integer draws from 0 through 96,
using `seed=64000000 + replicate + duration`. These starts are paired across
angles, conditions and methods and are saved explicitly. This random stream is
separate from training and original data generation.

Full-window 180° must agree with the original relation flip to maximum absolute
float32 error ≤1e-5. The local switch can introduce boundary and amplitude-spectrum
changes. Save its measured spectral change and treat it as perturbation
sensitivity; spectrum-preservation claims apply only to the original whole-window
intervention (up to floating point error). The weak 45° and local 32-point cases
are predeclared sensitivity checks, not newly optimized attacks.

`local_phase/metrics.csv` reports AP, detection fraction at unchanged q95, clean
FPR, paired new-alarm fraction and the maximum original benign-control alarm
fraction for all methods/forms/conditions/replicates. The 50% prevalence remains
explicit. Its figure uses all4 JOINT and all conditions; all variants remain in
the tables regardless of outcome. New inputs, predictions, starts and scores have
integrity hashes and a separate manifest.

## Commands and products

Run commands from the repository root in the frozen environment. Root orchestration
submits any CUDA work to the authorized allocated container's task spooler.
The wrapper itself never submits work or invokes a training loop.

```bash
python -B experiments/redesign20261118/synthetic_replay.py --self-test
python -B experiments/redesign20261118/synthetic_replay.py --archive /data/synthetic-13911960 --out /data/replay-audit --audit-only
python -B experiments/redesign20261118/synthetic_replay.py --archive /data/synthetic-13911960 --out /data/replay-cpu --cpu-only
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B experiments/redesign20261118/synthetic_replay.py --archive /data/synthetic-13911960 --out /data/replay-full
# Later, the complete phase block (including a fresh historical replay gate):
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B experiments/redesign20261118/synthetic_replay.py --archive /data/synthetic-13911960 --out /data/replay-phase --include-local-phase
```

Outputs include archive/source audit, generated-data and prediction hashes,
reconstructed baseline NPZs, all replayed score NPZs, array-level numerical
comparisons, prediction-digest comparisons, validation errors, complete metrics
and summaries, the replay gate, PNG/PDF figures and their unrounded input CSV.
The final manifest hashes every generated artifact. Partial failures retain their
output directory and a failed status; reruns require a fresh directory.

`--cpu-only` authenticates all archived outputs and regenerates all data and
classical results, but its gate explicitly states that neural score arrays were
not recomputed. It is not a substitute for the CUDA replay. `--audit-only` verifies
source and archive identity without executing the generator or a model.

Local self-checks validate exact historical generation for all four roles,
whole-window phase180 equivalence, shared phase placement RNG and unchanged
unselected channels/time positions. Full historical checkpoint reproduction
remains a separate runtime result; implementation completion does not imply it.
