# Extension A: known band-dependent channel relationships (CPU pilot)

Frozen before new training or evaluation. User scope: finish A, inspect results,
then decide; B/C are not authorized by this experiment. Latest steering: use local
CPU for small tests and defer ALL GPU jobs to the user's later coordinated round.
No SSH compute, GPU, or Slurm submission is used here.

## Question and construction

Can CATCH use relationships that change across frequency bands to distinguish
joint anomalies invisible in each channel's marginal spectral power? This is a
mechanism screen with known truth, not an industrial benchmark or claimed new
algorithm. Normal reconstruction quality alone is not the success criterion.

Each independent example is an entire periodic128-sample,8-channel record. The
positive-frequency bins4..27 and36..59 carry low/high components. Within low
band, shared latent groups are(0,1),(2,3),(4,5); in high band they are(0,2),(1,4),
(3,5). Channels6/7 are independent nuisance channels. Every latent coefficient
is circular complex Gaussian; each measurement adds independent complex noise
SD0.2. Hermitian completion gives real time samples, with expected variance1.
Guard bins keep every active bin within the corresponding CATCH mask patch,
including mirrored negative frequencies. Normal pair correlation is1/1.04.

Primary anomalies rotate ONE of channels0..5 by90 degrees in ONE band. Targets
cycle by sample index, independent of values/scores. Both bands are retained.
Secondary anomalies use45 degrees and a separate whole-channel amplitude x2
positive control. Phase changes preserve every channel's power spectrum to
float32 precision; the single-channel process distribution is unchanged **in
law**, not necessarily its finite sample histogram. Scores based only on marginal
spectral power should have no reliable discrimination. Entire records are
transformed; no anomalous segment is spliced into normal data, avoiding the
earlier artificial circular-shift splice problem. This does not simulate physical
attacks, onset detection, online timing, or partial-event coverage.

Benign controls rotate all channels together in either band, or rotate one of
the independent nuisance channels. They preserve the normal joint distribution.
We retain their false-positive rates, including unfavorable values. A low score
on a single benign example is not evidence of robustness.

## Independent splits and replicates

Each of3 paired replicates2021/3021/4021 generates1024 normal fit records,256
normal validation,512 normal calibration and512 clean test records from separate
seed offsets in config.json. All arms in a replicate share data, initialization,
training orders and the number of mask random draws. Replicates change both data
and training initialization; their sample SD is combined synthetic-data/training
variability, not industrial generalization or purely training-seed uncertainty.
Test corruptions share the clean test backgrounds and are paired, not independent
new datasets. Test draws are generated only after all18 neural fits have finished;
normal calibration thresholds are fixed before the transformed test data are scored.
Fixture seed999 is for analytic/source tests only and never enters the experiment.

## Models and fidelity boundary

Use the pinned unmodified upstream CATCHModel source, with a small declared
CPU profile:128 input length,8 channels,16-bin nonoverlapping frequency patches,
one transformer layer,16-dimensional attention and8-dimensional head parameter.
All8 channels are reconstructed. Training retains time MSE, explicit frequency
reconstruction MAE and channel-discovery loss, coefficients0.005/0.005. This
avoids silently borrowing the old HAI time-only training objective.

Retain the released mask-update ordering: main optimizer each batch; mask
optimizer step/zero before the current backward every max(1,min(batches//10,100))
batches, accumulating mask gradients in between. The CPU profile uses20 epochs,
batch32, constant main/mask LR1e-3/1e-4, and normal-validation MSE checkpoint
selection. These size, data, LR and fixed-budget choices are NOT the published
benchmark hyperparameters or a claim of full CATCH reproduction. No early stop,
test-driven epoch selection, hyperparameter search, or seed rescue.

Six arms share parameter tensors at initialization:

1. **released**: upstream finite masking and original learned per-patch masks.
2. **frequency**: learned per-patch masks with exact blocked attention (paper
   masking semantics). This is the primary mechanism candidate.
3. **shared**: exact masking; average generator probabilities over patches, draw
   one mask per example and share it across all patches.
4. **independent**: exact diagonal masks. No cross-channel forward information.
5. **all_open**: all channels allowed at every frequency patch.
6. **oracle_mask**: privileged fixed mask given the true generating groups.

Fixed controls retain unused mask-generator parameters to match nominal size,
but effective capacity/trainable behavior differ. Every arm consumes the full
mask RNG draw count before applying its control, pairing subsequent dropout.
Shared mask does NOT remove all band-specific attention: content-dependent
attention still differs between patches. Oracle mask is privileged and does not
force use of the other channel; self paths remain. Learned mask probabilities
are recorded descriptively, not equated with a recovered causal graph.

Four simple controls: true-group discrepancy (privileged positive control),
normal-trained channel-power deviation, normal-trained leave-one-channel-out
complex ridge with separate low/high coefficients, and the same ridge pooling
both bands. Ridge penalty0.01 and training-residual scaling are fixed. No test
labels or true edges enter learned ridge. Its band partition is supplied, as is
the model's patch partition; it is a diagnostic baseline, not a new method.

## Scoring, integrity and interpretation

Evaluation unit is the **whole independent record**, not timestamp. CATCH reports
mean time residual energy, local32/stride16 frequency residual magnitude with
geometric overlap counting, and time+0.05*frequency (primary). This scoring fixes
the upstream zero-overlap-count numerical issue without data-dependent choices.
All forms are retained. Each method/form uses its own normal calibration q95,
strict greater-than.5% is a WINDOW false-positive budget, not a point FPR.

For each anomalous family, report AP against its paired clean set (50% anomaly
prevalence), recall at frozen threshold, clean FPR and newly-alarming fraction
after removing background alarms. Benign families have FPR only, not fictitious
positive labels. Keep all512 examples/family and all3 replicates. Report per-seed
rows, mean/sample SD and paired frequency-minus-control differences; no test of
statistical significance with3 replicates. Compare anomaly tracking by the
frozen model: projection of prediction change onto input change and residual
response/input norm, with paired evaluation RNG. These are descriptive response
diagnostics, not causal explanations of every miss.

Construction checks: Hermitian real signals, correct mirrored masks, reproducible
separate draws, nonzero modifications, phase-power preservation, known-score
invariance to benign transformations, shared-mask equality, exact blocking,
diagonal forward isolation, paired initial tensors, deterministic inference,
finite nonzero learned-mask gradients and zero-error scoring.

Known-relation positive control should show >=95% recall on both90-degree tasks
and <=8% clean/benign FPR in each replicate. If this entrance check fails, report
an inadequate construction/control and stop scientific promotion, keeping neural
results descriptive. It is not a threshold-tuning invitation. If it succeeds,
report whether the learned frequency arm improves over shared/independent, and
what the oracle/simple controls show, including null/negative results. No claim
that the task mathematically requires a frequency-varying binary mask: the
all-open attention model can also express varying relationships.

## Execution

Source/configuration/protocol and upstream SHA256s are committed before training.
Normal-only preflight checks shapes/finite losses and measures20 update costs;
it does not inspect formal test draws. Each full fit has a240-second CPU wall
limit and records20epochs/640updates, best epoch, losses, checkpoint hash, peak
RSS and elapsed time. One fit at a time,2 CPU threads. No GPU fallback under the
latest user instruction; retain a failure receipt if the pilot exceeds budget.
Dataset arrays/weights/predictions stay outside Git. Small evidence, plots, source
hashes, all seeds and a result-based next-step recommendation are committed.
GPU confirmation is deferred, not silently marked complete by this CPU pilot.

Source: [CATCH v5](https://arxiv.org/abs/2410.12261v5), equations14-16 and released
training code. Frequency modeling, ridge, oracle controls and phase perturbation
are not claimed as inventions. The contribution is a controlled test of what
information exists and whether the frozen CATCH variants exploit it.
